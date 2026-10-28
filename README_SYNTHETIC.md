# Full160 synthetic-only experiment

The canonical `src/pfn_ts/synthetic/` package implements this independent synthetic-only entry point. It replaces the previous default continuation package; existing continuation loaders are retained under `synthetic/legacy/`. It initializes the temporal encoder, one time-query cross-attention block and shared projection from the architecture configuration and seed, and loads only the original pretrained tabular PFN manifest. It does not accept an ETT `best.pt`, `initial.pt`, continuation parent, optimizer or normalization statistics.

The default configuration is `configs/experiment/synthetic_full160.yaml`: frozen PFN, FP32, L=96, H=96, C_train=160, p=4, d_psi=9, episode batch 1, target chunk 1, 50,000 optimizer updates, validation/save every 500, accumulation 1 and disabled early stopping. That update budget is a user-selected budget, not a TimePFN paper budget. Large generation and training are explicit commands and are never launched by a test or by setup.

## Model and objective

Each observed channel passes through the same value/time encoder, temporal block, time-query cross-attention and projection. The channel count comes from `batch.inputs.z_context.shape[-1]`, not ETTh column configuration. The generated feature table remains `x(t)=[psi(t);x^(1)(t);...;x^(C)(t)]`: P_train=649 and P_eval=37. No channel subsampling, input-feature clipping, fixed 160-channel output layer, CNN/patching weight, artificial 160-channel ETTh padding or autoregressive rollout is used.

Each target task still receives all P=649 features during training. The exact two-stage VJP computes the feature-generator graph once, backpropagates each frozen-PFN target chunk into detached differentiable X leaves, accumulates dL/dX and backpropagates it through the original feature graph once. PFN activation graphs are released per chunk. Loss is the sum of all context-std-scaled squared errors divided by B*H*C, with std floor `module.context_std_eps` (default 0.001). The final small chunk uses its actual element count. Optimizer stepping and gradient clipping occur after all 160 targets and all accumulation microbatches. Frozen parameters retain input derivatives.

`global_update` counts successful optimizer steps. A finite strict improvement updates `best.pt`, even when smaller than early-stopping `min_delta`; ties retain the earlier best. `initial.pt` is step 0, and can also be the selected best with phase `initial`. `last.pt` contains the latest completed update and optimizer/sampler/RNG resume state. Disabled early stopping runs to max_updates even if validation worsens. Enabled patience counts validations against a separate min_delta anchor. Nonfinite loss/validation is fatal. A final non-periodic validation runs once. The implemented LR policy is `scheduler.name: none`; other schedulers/AMP fail explicitly rather than silently changing resume semantics.

## One training run on two GPUs

`--target-devices cuda:4 cuda:6` splits the existing ordered PFN target chunks
between two persistent processes. Both GPUs see every input feature. The primary
GPU builds the temporal feature graph once and handles the first half of the
chunks; the worker computes the remaining chunks with an identical frozen PFN.
The primary accumulates each worker chunk's loss and common-X gradients in the
original single-GPU order, then performs the one temporal backward and optimizer
update. A receiver thread drains results while the primary computes, so pipe
backpressure does not serialize the two halves.

Batch size, gradient accumulation, target chunk size, data/noise order, loss
normalization, learning rate, clipping, precision and optimizer-step count are
unchanged. Validation, selection, logging and checkpoints remain on the primary
GPU. Only execution placement changes, including on same-run resume. There is no
DDP gradient averaging or automatic batch-size increase. The ordinary single-GPU
configuration remains available.

```bash
conda run --no-capture-output -n pfn-ts python -u scripts/synthetic_experiments.py train \
  --config configs/experiment/synthetic_full160.yaml \
  --target-devices cuda:4 cuda:6 --run runs/synthetic/full160_gpu46_seed0

# Resume the same run with unchanged training settings and sampler/AdamW state:
conda run --no-capture-output -n pfn-ts python -u scripts/synthetic_experiments.py train \
  --config configs/experiment/synthetic_full160.yaml \
  --target-devices cuda:4 cuda:6 --run runs/synthetic/full160_gpu46_seed0 \
  --resume runs/synthetic/full160_gpu46_seed0/last.pt
```

Device indices are relative to `CUDA_VISIBLE_DEVICES`. With
`CUDA_VISIBLE_DEVICES=4,6`, use `--target-devices cuda:0 cuda:1`. The first target
device is also `run.device`; an explicit conflicting `--device` is rejected.
Two matching GPUs are required for the tested exact-result contract. The worker
uses a separate PFN replica and returns ordered FP32 contributions rather than
pre-summed partial gradients. Worker failure aborts the current update; the
runner restores its previous completed-update boundary and closes the worker.

Run the actual corpus/PFN comparison before relying on a new hardware or software
combination:

```bash
conda run --no-capture-output -n pfn-ts python -u scripts/benchmark_target_parallel.py \
  --devices cuda:4 cuda:6 --warmup 1 --steps 3 \
  --out artifacts/target_parallel_gpu4_gpu6.json
```

This performs a warmup pair and at least three measured update pairs, alternating
execution order. Each pair starts from identical model, AdamW and RNG snapshots
and uses the same real corpus episodes and target chunks. It requires exact
`torch.equal` agreement for raw/clipped gradients, updated parameters, optimizer
state and training RNG, plus exact loss and clipping norm. A failed equality or
speed check exits with an error and records the result. Timings include result
transfer, ordered accumulation, backward, clipping and optimizer stepping;
process/model startup is reported separately. The ordinary `profile` command
rejects target-parallel settings and directs users to this paired benchmark.

The 2026-10-28 real-corpus check on GPU 4 and GPU 6 (RTX A6000, PyTorch
2.9.1+cu126, FP32, batch 1, accumulation 1, target chunk 1) passed the warmup and
all three measured pairs with zero-tolerance equality for all checked training
state. Median update time was **121.47 s single GPU / 60.76 s two GPUs**, a
**1.999x** speedup; worker startup took 2.20 s. This measures training updates;
validation remains single-device. The compact [verification record](artifacts/target_parallel_gpu46_verification_20261028.json)
preserves the tested computational-source hashes and all per-pair equality checks.
Use [synthetic_full160_gpu46.yaml](configs/experiment/synthetic_full160_gpu46.yaml)
for the verified placement with every training/data/model setting inherited
unchanged from the ordinary recipe:

```bash
conda run --no-capture-output -n pfn-ts python -u scripts/synthetic_experiments.py train \
  --config configs/experiment/synthetic_full160_gpu46.yaml \
  --run runs/synthetic/full160_gpu46_seed0
```

## Verified official source and recipe differences

The inspected official source is pinned to commit `e11d5c2982b0e49b87873cbddcb7712641861268` of [egetaga/TimePFN](https://github.com/egetaga/TimePFN/tree/e11d5c2982b0e49b87873cbddcb7712641861268). The two actual generator files are [LMC_Synth.py](https://github.com/egetaga/TimePFN/blob/e11d5c2982b0e49b87873cbddcb7712641861268/synthetic_data_generation/LMC_Synth.py) and [kernel-synth.py](https://github.com/egetaga/TimePFN/blob/e11d5c2982b0e49b87873cbddcb7712641861268/synthetic_data_generation/kernel-synth.py). The directory contains no generation shell script. The adapters were compared with [Dataset_GaussianP / Dataset_GaussianPCoregionalization](https://github.com/egetaga/TimePFN/blob/e11d5c2982b0e49b87873cbddcb7712641861268/data_provider/data_loader.py) and [data_factory.py](https://github.com/egetaga/TimePFN/blob/e11d5c2982b0e49b87873cbddcb7712641861268/data_provider/data_factory.py).

The [paper](https://arxiv.org/html/2502.16294v1) describes 15,000 correlated length-1024, 160-channel MTS, plus independent data roughly 25% of the correlated windows. The checked independent script instead defaults to 20,000 univariate GP rows. The checked pretraining recipe uses correlated crop stride 8 and independent crop stride 1. The independent adapter forms overlapping groups of 160 base rows at group stride 20 and reproduces the upstream default exclusion of the final base row. With L=H=96 these defaults give:

| Family | Source rows | 160-channel trajectories/groups | Windows per trajectory | Available windows |
| --- | ---: | ---: | ---: | ---: |
| Correlated | 15,000 MTS | 15,000 | floor((1024-192)/8)+1 = 105 | 1,575,000 |
| Independent | 20,000 GP rows, 19,999 after explicit exclusion | floor((19,999-160)/20)+1 = 992 | 1024-192+1 = 833 | 826,336 |

The independent/correlated window ratio is about 52.5%, rather than 25%. This implementation chooses the inspected source defaults and records computed inventories; it does not label them an exact reproduction of the paper's full recipe. `data.crop_stride` is a per-family mapping. `independent_first_updates: null` exhausts the independent window pool before the correlated pool in each corpus epoch, matching the source loader order. Setting 0 uses a combined pool; a positive number explicitly chooses an initial independent optimizer-update budget. These choices are checkpointed.

Different model architectures can use exactly the same training corpus. The differences here are separate experimental choices: regenerated realizations instead of the authors' original files, explicitly selected LMC constants, the source-default corpus inventory, and a finite optimizer-update budget. For example, batch1/accumulation4/5,000 updates visits 20,000 of the 2,401,336 available windows; it does not exhaust or cap the stored corpus. Matching data exposure across models requires the same corpus bytes, window selection, augmentation and total episode budget. Architecture changes the computational cost, not the requirement to use different data.

With the full source-default corpus, batch_size=1 and grad_accum_steps=1, the default 50,000-update budget stops inside the 826,336-window independent phase: **zero correlated training windows have been visited at that point**. All correlated windows remain eligible later; the exposure report distinguishes available inventory from actual visits. To visit both families within a short budget, explicitly choose a combined-pool schedule or a shorter independent update phase. For example, the following 10,000-update independent phase is a researcher-selected budget conversion, not a reproduction of upstream full-epoch curriculum:

```bash
conda run --no-capture-output -n pfn-ts python -u scripts/synthetic_experiments.py train \
  --config configs/experiment/synthetic_full160.yaml --device cuda:4 \
  --run runs/synthetic/budgeted_curriculum_seed0 --max-updates 50000 \
  --set data.independent_first_updates=10000
```

The official kernel bank, sum/product kernel composition, Weibull latent count clipped to [max(2,C//20),C], uniformly drawn Dirichlet concentration and Dirichlet channel mixing are used through the source functions. Four LMC constants (`dirichlet_min`, `dirichlet_max`, `weibull_shape`, `weibul_scale`) have no upstream argument defaults and were not verified as author values. They must be chosen explicitly. The wrapper adds reproducible row/latent seeds, bounded-memory sequential or ordered process execution and float32 Arrow storage; it records those changes. This uses the TimePFN data prior, not the TimePFN CNN model or a reproduction of all TimePFN training decisions.

The author corpus has **not been acquired in this implementation session**. No unverified public download URL is supplied. Origins remain distinct:

- `author_corpus`: an obtained author artifact with documented recipe/source metadata.
- `official_generator_regenerated`: new seeded realizations from the pinned official generator functions. Author realizations and the missing author recipe constants remain unverified.
- `inspired_pilot`: the older independent local implementation; rejected by this fresh full profile.

Both correlated and independent sources are required. Correlated-only input cannot be called a complete corpus.

As of 2026-10-15, the local `experiment_recipe_parallel_v1` generation has produced and imported both full banks: 15,000 correlated and 20,000 independent training rows, plus 256 correlated and 500 independent validation rows. These are `official_generator_regenerated` data with the experimental constants below. Generated corpora under `assets/synthetic/`, run checkpoints and local transfer snapshots are excluded from Git; a checkout contains the preparation code and recipe, and needs local generation or a separately transferred corpus before training.

## Prepare the source and separate generator environment

The final directories `assets/synthetic/timepfn_train` and `assets/synthetic/timepfn_validation` are created by **import-corpus after generation**, not by `official-generate`. The preparation sequence is four complete Arrow files (train correlated/independent and validation correlated/independent), recipe manifests, two imports, then split/integrity audit.

For the explicitly selected experiment recipe, the wrapper below performs that sequence and stops on the first error. It uses `assets/synthetic/raw/experiment_recipe_v1` so an earlier interrupted file such as `assets/synthetic/raw/train_independent.arrow` is preserved. It refuses existing/incomplete outputs instead of overwriting them.

```bash
cd /home/jongboklee/pfn_ts_lab
export TIMEPFN_DIRICHLET_MIN=0.1
export TIMEPFN_DIRICHLET_MAX=5.0
export TIMEPFN_WEIBULL_SHAPE=1.5
export TIMEPFN_WEIBULL_SCALE=3.5
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
bash scripts/prepare_timepfn_data.sh --check
# Start the full CPU generation/import/audit explicitly, preferably inside tmux:
bash scripts/prepare_timepfn_data.sh
```

`--check` checks dependencies, pinned source, numeric recipe, destinations and CLI configuration without generating trajectories. Full generation uses the separate `timepfn-generator` environment; import/audit use `pfn-ts`. Both environments and the pinned source must already be prepared using the setup below. Use `bash scripts/prepare_timepfn_data.sh --help` for output-path options.

Generation is CPU NumPy/SciPy GP sampling, so a GPU is not needed for preparation. The wrapper sets bounded BLAS/OpenMP threads and uses unbuffered Python with `conda run --no-capture-output` so progress is visible. Do not treat silence while one GP is sampled as completion. A successful raw file has `.manifest.json` and `.realizations.jsonl` sidecars. An interrupted Arrow without its manifest is incomplete and cannot be imported into the full profile. To retry after interruption, choose a new raw directory with `--raw-root assets/synthetic/raw/experiment_recipe_v2`; retain the partial directory for inspection.

For faster preparation, add `--workers 8` to run eight CPU processes. The default is one. Each worker uses one numerical-library thread; completed rows are written in their original order, with unchanged row seeds, GP kernels and mixing parameters. The task queue is bounded. Worker count is execution metadata, not a change to the training prior. This uses CPU cores rather than eight GPUs.

On 2026-10-14, a small official-source speed diagnostic on this AMD EPYC 9354 host measured correlated 0.62 rows/s sequential versus 4.88 rows/s with eight workers, and independent 2.12 versus 13.57 rows/s (including process startup). The first 16 rows and identity sidecars matched exactly in each family under one numerical thread. The full 15,000/20,000 training and 256/500 validation recipe is therefore estimated at 9–11 hours sequential or about 1.5–2 hours with eight workers, including some import/audit allowance. This is a small-sample extrapolation, not a completed full-corpus timing; machine load and sampled kernels affect runtime. See [speed diagnostic](artifacts/timepfn_generation_speed_20261014_workers8.json).

```bash
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
bash scripts/prepare_timepfn_data.sh --check --workers 8 \
  --raw-root assets/synthetic/raw/experiment_recipe_parallel_v1
bash scripts/prepare_timepfn_data.sh --workers 8 \
  --raw-root assets/synthetic/raw/experiment_recipe_parallel_v1
```

If a sequential preparation is already running, let it finish or stop it in its terminal before starting the alternative above. Changing the script or setting environment variables in another terminal does not change the running process. The new raw directory preserves its partial files; interrupted generation is not resumed. Standalone `official-generate` also accepts `--workers N`.

Run from the repository root. Existing LimiX jobs use the `pfn-ts` environment. Keep the upstream NumPy/Python/Torch dependency versions in their separate environment:

```bash
conda env create -f environment-timepfn-generator.yml
conda run --no-capture-output -n timepfn-generator python -u scripts/synthetic_experiments.py official-source --out vendor/timepfn_pinned
conda run --no-capture-output -n pfn-ts python -u scripts/synthetic_experiments.py check-config --config configs/experiment/synthetic_full160.yaml
```

The four constants below were explicitly selected for this experiment on 2026-10-14: Dirichlet min0.1/max5.0, Weibull shape1.5/scale3.5. They are researcher choices, not verified author defaults. The official generator functions are still used; generation manifests retain `exact_author_recipe_verified=false`. `export` assigns the values. The `: "${VAR:?message}"` lines only check an already assigned variable and do not assign a value.

The following manual commands are an alternative to the wrapper. Use one workflow; both target the same files. The raw directory is the new `experiment_recipe_v1` subdirectory, preserving earlier interrupted files directly under `assets/synthetic/raw`.

```bash
export TIMEPFN_DIRICHLET_MIN=0.1
export TIMEPFN_DIRICHLET_MAX=5.0
export TIMEPFN_WEIBULL_SHAPE=1.5
export TIMEPFN_WEIBULL_SCALE=3.5
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

: "${TIMEPFN_DIRICHLET_MIN:?Set an explicit positive recipe value}"
: "${TIMEPFN_DIRICHLET_MAX:?Set an explicit value at least the minimum}"
: "${TIMEPFN_WEIBULL_SHAPE:?Set an explicit positive recipe value}"
: "${TIMEPFN_WEIBULL_SCALE:?Set an explicit positive recipe value}"

conda run --no-capture-output -n timepfn-generator python -u scripts/synthetic_experiments.py official-generate \
  --source vendor/timepfn_pinned --out assets/synthetic/raw/experiment_recipe_v1/train_correlated.arrow \
  --family correlated --purpose train --num-series 15000 --channels 160 --length 1024 --max-kernels 5 \
  --seed 310001 --namespace timepfn-train \
  --dirichlet-min "$TIMEPFN_DIRICHLET_MIN" --dirichlet-max "$TIMEPFN_DIRICHLET_MAX" \
  --weibull-shape "$TIMEPFN_WEIBULL_SHAPE" --weibull-scale "$TIMEPFN_WEIBULL_SCALE"
conda run --no-capture-output -n timepfn-generator python -u scripts/synthetic_experiments.py official-generate \
  --source vendor/timepfn_pinned --out assets/synthetic/raw/experiment_recipe_v1/train_independent.arrow \
  --family independent --purpose train --num-series 20000 --channels 160 --length 1024 --max-kernels 5 \
  --seed 310002 --namespace timepfn-train
```

Generate a new validation bank with the same prior choices, new seeds and a separate latent/RNG namespace. Its size is an explicit validation recipe, independent of the 32 fixed episodes used for checkpoint selection:

```bash
conda run --no-capture-output -n timepfn-generator python -u scripts/synthetic_experiments.py official-generate \
  --source vendor/timepfn_pinned --out assets/synthetic/raw/experiment_recipe_v1/val_correlated.arrow \
  --family correlated --purpose validation --num-series 256 --channels 160 --length 1024 --max-kernels 5 \
  --seed 910101 --namespace timepfn-validation \
  --dirichlet-min "$TIMEPFN_DIRICHLET_MIN" --dirichlet-max "$TIMEPFN_DIRICHLET_MAX" \
  --weibull-shape "$TIMEPFN_WEIBULL_SHAPE" --weibull-scale "$TIMEPFN_WEIBULL_SCALE"
conda run --no-capture-output -n timepfn-generator python -u scripts/synthetic_experiments.py official-generate \
  --source vendor/timepfn_pinned --out assets/synthetic/raw/experiment_recipe_v1/val_independent.arrow \
  --family independent --purpose validation --num-series 500 --channels 160 --length 1024 --max-kernels 5 \
  --seed 910102 --namespace timepfn-validation
```

Create recipe manifests explicitly. Generation sidecars additionally contain the exact generator parameters, source hashes and row/latent identities:

```bash
mkdir -p assets/synthetic/raw/experiment_recipe_v1
cat > assets/synthetic/raw/experiment_recipe_v1/train_recipe.json <<'JSON'
{"expected_rows":{"correlated":15000,"independent":20000},"source_revision":"e11d5c2982b0e49b87873cbddcb7712641861268","recipe_choice":"checked source defaults and explicit LMC parameters from generation sidecars; author constants unverified","crop_stride":{"correlated":8,"independent":1},"time_mapping":"synthetic integer sample index maps to elapsed hours at step_hours=1; query horizon does not change scale"}
JSON
cat > assets/synthetic/raw/experiment_recipe_v1/val_recipe.json <<'JSON'
{"expected_rows":{"correlated":256,"independent":500},"source_revision":"e11d5c2982b0e49b87873cbddcb7712641861268","recipe_choice":"separate seeded realizations with training prior parameters; fixed validation corpus","crop_stride":{"correlated":8,"independent":1},"time_mapping":"synthetic integer sample index maps to elapsed hours at step_hours=1; query horizon does not change scale"}
JSON

conda run --no-capture-output -n pfn-ts python -u scripts/synthetic_experiments.py import-corpus \
  --correlated assets/synthetic/raw/experiment_recipe_v1/train_correlated.arrow \
  --independent assets/synthetic/raw/experiment_recipe_v1/train_independent.arrow \
  --out assets/synthetic/timepfn_train --origin official_generator_regenerated \
  --namespace timepfn-train --purpose train --recipe assets/synthetic/raw/experiment_recipe_v1/train_recipe.json --time-step-hours 1
conda run --no-capture-output -n pfn-ts python -u scripts/synthetic_experiments.py import-corpus \
  --correlated assets/synthetic/raw/experiment_recipe_v1/val_correlated.arrow \
  --independent assets/synthetic/raw/experiment_recipe_v1/val_independent.arrow \
  --out assets/synthetic/timepfn_validation --origin official_generator_regenerated \
  --namespace timepfn-validation --purpose validation --recipe assets/synthetic/raw/experiment_recipe_v1/val_recipe.json --time-step-hours 1
conda run --no-capture-output -n pfn-ts python -u scripts/synthetic_experiments.py corpus-audit \
  --train assets/synthetic/timepfn_train --val assets/synthetic/timepfn_validation --lookback 96 --horizon 96
```

The training environment needs PyArrow for Arrow import (`conda run -n pfn-ts python -m pip install 'pyarrow>=18,<25'`, also available through the `synthetic-full` extra), without applying upstream requirements to it. Import streams bounded record batches into mmap shards; it never materializes the whole Arrow as pandas/list/np.stack. No max_series or max_channels limit exists. Manifests record original and used rows, source/checkpoint hashes, layout, explicit last-row exclusion, family, realization/latent identities, namespace/seeds and transformations. Nonfinite trajectories are rejected: the upstream full-trajectory NaN filling would use future values, so it is not silently applied here.

If independent generation is impossible, explicit `corpus-holdout` splits original correlated rows and independent base GP rows before grouping. It records `full_original_training_corpus_preserved: false`; it is not the default protocol:

```bash
conda run --no-capture-output -n pfn-ts python -u scripts/synthetic_experiments.py corpus-holdout \
  --bank assets/synthetic/timepfn_train \
  --train-out assets/synthetic/timepfn_holdout_train --val-out assets/synthetic/timepfn_holdout_validation \
  --val-fraction 0.1 --seed 910002
```

## Profile, train, resume and evaluate

First profile the actual raw LimiX at L=H=96, C=160, P=649. Choose a free device explicitly. The profile writes one-update time, peak GPU memory, target coverage 160/160, X gradients, module gradients and frozen state hashes. A missing GPU or feature-cap failure is reported as not run/blocked or an error; debug_ridge does not certify LimiX. The diagnostic input fixture is random full160 context/targets, not a generated full corpus or a training result. The inspected legacy native LimiX label-mask implementation confuses the target-task batch axis with the time axis for overly large chunks; this path explicitly rejects chunk sizes above L=96. The default chunk size 1 respects that constraint and keeps every target.

Both the training target-chunk path and `backbone.task_chunk_size` used by ordinary validation/evaluation are guarded. "FP32" means FP32 parameters, feature-generator computation and no AMP: the inspected native LimiX label encoder contains an explicit float16 intermediate, which is separately disclosed in numerical evidence rather than described as entirely FP32 arithmetic.

```bash
conda run --no-capture-output -n pfn-ts python -u scripts/synthetic_experiments.py profile \
  --config configs/experiment/synthetic_full160.yaml --device cuda:4 --out artifacts/synthetic_full160_profile.json
conda run --no-capture-output -n pfn-ts python -u scripts/synthetic_experiments.py train \
  --config configs/experiment/synthetic_full160.yaml --device cuda:4 \
  --run runs/synthetic/full160_seed0 --max-updates 50000
conda run --no-capture-output -n pfn-ts python -u scripts/synthetic_experiments.py train \
  --config configs/experiment/synthetic_full160.yaml --device cuda:4 \
  --run runs/synthetic/full160_seed0 --resume runs/synthetic/full160_seed0/last.pt --max-updates 75000
conda run --no-capture-output -n pfn-ts python -u scripts/synthetic_experiments.py validate \
  --checkpoint runs/synthetic/full160_seed0/best.pt --device cuda:4 --out artifacts/synthetic_validation.json
conda run --no-capture-output -n pfn-ts python -u scripts/synthetic_experiments.py evaluate \
  --checkpoint runs/synthetic/full160_seed0/best.pt --datasets ETTh1 ETTh2 \
  --variants B2 \
  --data-root assets/data --split test --allow-test --stride 1 --device cuda:4 \
  --out runs/synthetic/eval/full160_seed0
```

To evaluate the final optimization state separately, use the same `evaluate` command with `last.pt` and a separate output directory. B1 is always this fresh run's step-0 `initial.pt`; another run's initial checkpoint or a legacy ETTh B1 is refused. B2 uses the exact stored feature-generator state. No module/head reinitialization or parameter update takes place during ETTh prediction. Each dataset uses its original 7 channels and every valid stride-1 test origin. Model normalization uses observed context only. ETTh train std is passed only to metric computation, and future truth reaches only metric/loss calculation. Test evaluation requires `--allow-test` and never occurs inside training.

Evaluation writes `metrics.json`, `predictions.npz`, `origins.csv`, `per_horizon.csv`, `per_variable.csv` per dataset/variant, plus `evaluation_protocol.json`, with checkpoint identity and training/selection exposure. Shape compatibility for C=160,7,1,16 is distinct from any measured 160-to-7 performance generalization.

## Fixed validation and protocol guards

Training defaults to independent synthetic validation with immutable episode/crop/noise manifest (32 episodes, seed 910001). Multiplicative N(1,0.1) noise is drawn separately for context and targets; validation noise seeds are fixed, while training noise follows checkpointed sampler RNG. Train/val share no source row, GP realization or latent realization. Overlapping independent channel groups are formed only after the base banks are separated. Within each trajectory a crop contains [96 observed | 96 future]; trajectories are never concatenated. TimeFeatures maps each synthetic sample index to one elapsed hour and retains scale_hours=96 irrespective of query horizon.

Family metrics and overall loss are separate; the fixed mixture uses available-window proportions with at least one episode per family. Overall weighting is uniform over equal-size episodes/horizons/targets and does not vary with curriculum. Validation restores training mode and Python/NumPy/Torch CPU/CUDA RNG and does not advance training sampler state. Better synthetic validation measures generalization under that synthetic prior; it does not guarantee better ETTh performance.

Modes are `synthetic`, `real`, `both`, `none`. In `both`, `selection_source` chooses one metric and they are not implicitly averaged. Real validation is a target-informed protocol with explicit opt-out, for example:

```bash
conda run --no-capture-output -n pfn-ts python -u scripts/synthetic_experiments.py train \
  --config configs/experiment/synthetic_full160.yaml --run runs/synthetic/target_informed_seed0 \
  --validation-mode both --selection-source real --allow-real-validation \
  --set 'validation.real_datasets=[ETTh1,ETTh2]' --max-updates 50000 --device cuda:4
conda run --no-capture-output -n pfn-ts python -u scripts/synthetic_experiments.py train \
  --config configs/experiment/synthetic_full160.yaml --run runs/synthetic/no_selection_seed0 \
  --validation-mode none --selection-source none --device cuda:4
```

`none` creates last/initial states but no validation-best `best.pt`, and requires disabled early stopping. Strict mode cannot open any real validation CSV or use real statistics for training/selection. `--selection-source real` explicitly records `validation.metric=target_train_standardized_mse`; synthetic selection requires `context_normalized_mse`. Direct YAML/--set changes must also specify the matching metric. Real gradient, selection and monitoring exposure are separate checkpoint provenance fields. Strict describes this run's gradient and selection protocol; earlier architecture/hyperparameter exploration using ETT and unaudited raw PFN pretraining data remain disclosed.

Fresh checkpoints use format_version=3 and `fresh_suite=pfn-ts-synthetic-fresh-full160-v1`. They atomically save module state/config, raw PFN source/checksum/frozen digest, optimizer/update state, RNG, sampler/curriculum cursor, fixed validation/corpus identities, selection/best phase and step, patience count, runtime/coverage. Opt-out real validation additionally fingerprints the CSV, benchmark train statistics and selected origins and verifies them during validation and resume. An interrupted partial optimizer update rolls weights, optimizer, sampler and RNG back to the last completed update. Same-run resume can extend max_updates and change execution device; changing data identity, C, seed, selection protocol or architecture is refused. Legacy checkpoints are not reclassified as fresh; their original loaders remain available. Training never reads test result files.

## Migration and validation evidence

`src/pfn_ts/synthetic/` is the only canonical synthetic package; the former separate `synthetic_fresh` package has been removed. Use `scripts/synthetic_experiments.py train --config configs/experiment/synthetic_full160.yaml --run ...` for random new modules plus the raw PFN manifest, both uncapped official source families at all 160 channels, and independent synthetic selection.

Existing real-parent continuation checkpoints retain their format and protocol. Their loaders live in `src/pfn_ts/synthetic/legacy/`, and their commands now use `scripts/synthetic_continuation.py train --init-from <real best.pt> --mode mixed|synthetic|real ...`. See [SYNTHETIC_CONTINUATION.md](docs/SYNTHETIC_CONTINUATION.md) for generation, training, resume and evaluation commands. This compatibility path may use seven selected channels and corpus caps; it remains a real-ancestor continuation.

New corpus and run defaults are `assets/synthetic/timepfn_train`, `assets/synthetic/timepfn_validation` and `runs/synthetic/full160_seed0`. Existing data/run/checkpoint artifacts are not moved or rewritten. The previous pilot bank uses its own bank names under `assets/synthetic/`. Stored `fresh_suite` identifiers remain unchanged for checkpoint compatibility.

CPU verification can be run independently of any official corpus or GPU:

```bash
conda run -n pfn-ts python -m pytest tests/test_fresh_corpus.py tests/test_fresh_optimization.py tests/test_fresh_runner.py tests/test_fresh_cli_eval.py -q
conda run -n pfn-ts python -m pytest tests/test_synthetic_extension.py tests/test_ett_extension.py -q
```

CPU debug fixtures are reduced-row, explicitly labeled smoke corpora and retain 160 channels. They verify initialization, leakage boundaries, exact gradients, frozen-state invariance, checkpoint/sampler/RNG behavior, scripted selection curves and ETTh evaluation output. They do not constitute official corpus generation or a GPU training success. The implementation session's exact executed checks and any real LimiX GPU evidence are reported separately in the final implementation report; no peak-memory or throughput value is invented here.
