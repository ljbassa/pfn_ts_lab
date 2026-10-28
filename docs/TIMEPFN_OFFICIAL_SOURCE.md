# Official TimePFN corpus source audit

The canonical `src/pfn_ts/synthetic/` path consumes the TimePFN **data prior** and retains this repository's temporal feature generator plus frozen tabular PFN. It does not reproduce TimePFN's CNN, patches, model weights, optimization or entire training experiment. The authors' original synthetic corpus has not been acquired. As of 2026-10-15, the pinned official generators have produced new realizations under the explicit experimental recipe, and both full training and validation banks have been imported locally. Their manifests record `official_generator_regenerated` and `exact_author_recipe_verified=false`.

The inspected official repository is [egetaga/TimePFN](https://github.com/egetaga/TimePFN), pinned to [`e11d5c2982b0e49b87873cbddcb7712641861268`](https://github.com/egetaga/TimePFN/tree/e11d5c2982b0e49b87873cbddcb7712641861268). The paper version is [arXiv:2502.16294v1](https://arxiv.org/html/2502.16294v1). The audit tool verifies the exact bytes of the files below against that commit before generation.

## Verified files and differences

| Verified upstream file | Behavior at pinned commit |
| --- | --- |
| `synthetic_data_generation/LMC_Synth.py` | Correlated MTS; defaults `-N 15000 -J 5 -C 160 -L 1024`; output through `-D directory -O filename`. Required distribution arguments are `-M/--dirichlet_min`, `-X/--dirichlet_max`, `-W/--weibull_shape`, `-Z/--weibul_scale` (spelling as upstream). These have **no defaults**. |
| `synthetic_data_generation/kernel-synth.py` | Independent **univariate GP rows**, default `-N 20000 -J 5`, length 1024; output is `synthetic_data_generation/ind-kernelsynth-largechannel.arrow`. No upstream output or seed flag. |
| `data_provider/data_loader.py`, `Dataset_GaussianPCoregionalization` | One flattened channel-major `[C,T]` Arrow target becomes `[T,C]`. Time crop stride is configurable. Default noise multiplies context and target independently by `Normal(1,0.1)`. Upstream replaces missing values across channels; the fresh importer rejects nonfinite rows instead. |
| `data_provider/data_loader.py`, `Dataset_GaussianP` | Consecutive groups of 160 univariate rows, group stride `min(C//2,20)=20`. Groups overlap within one corpus. Time crop stride is 1. `synthetic_length=-1` produces `dataset[:-1]`, dropping the final base row. Adapter preserves this explicitly by default; `--no-independent-drop-last` is an explicit recipe change. |
| `data_provider/data_factory.py` | Curriculum constructs `IterativeDataLoader(independent,correlated)`. Each loader is exhausted sequentially, rather than alternating batches. Existing upstream path constructs ETTh data before replacing the train loader; the fresh path has no such real-data initialization. |
| `pfn_scripts/train/train_w_LMC_curriculum.sh` | `L=H=96,C=160`, correlated crop stride8, both families, one epoch. Contains swapped synthetic path arguments and a malformed shell continuation after `ETTh1.csv`; the new CLI uses verified Python functions and does not run this shell script. |

Upstream README mentions generation bash directives, but the pinned `synthetic_data_generation/` contains only the two Python scripts. No generation shell script or synthetic corpus download URL was verified. The README's public dataset archive is a benchmark dataset link, not evidence of author synthetic corpus availability.

LMC's exact code samples latent count as `rint(Weibull(shape)*scale+1)`, clipped to `[max(2,C//20),C]`; at C160 the minimum is8. It composes 1..J kernels per latent, using addition/multiplication with equal probability; each channel's weights follow a Dirichlet with concentration sampled uniformly between the explicit bounds. The shared kernel bank contains periodic, DotProduct, RBF, RationalQuadratic, WhiteKernel and ConstantKernel instances. These are delegated to the original source, without guessing unknown constants or normalizing the prior covariance. The paper gives the algorithm but the inspected code/paper do not establish the actual author Weibull/Dirichlet parameter values. Users must supply their chosen values, and the manifest records `exact_author_recipe_verified=false`.

The paper describes 15,000 correlated trajectories of length1024 and C160, with independent augmentation approximately25% **relative to correlated data**. The checked code defaults and indexing give different counts. With `L=H=96`:

- Correlated: `floor((1024-192)/8)+1=105` windows each, or `15000*105=1,575,000`.
- Independent default20,000 base rows, with the official last-row drop: `floor((19999-160)/20)+1=992` multivariate groups, each with833 time starts, or826,336 windows.
- Independent windows are approximately52.5% of correlated windows, or34.4% of combined windows. The paper's25% cannot be recovered from these defaults without another explicit quantity/stride choice.

Our documented executable recipe chooses the checked source defaults: 15,000 correlated rows, 20,000 independent base rows, group stride20, last-row drop enabled, correlated crop stride8, independent crop stride1. It records computed inventory instead of hardcoding the paper's approximate1.5M figure. Unused base rows induced by grouping or the explicit last-row drop are reported; no2048-row cap or channel subset is applied. Distinct author corpus counts may be imported with explicit verified inventory and recipe metadata, without relabeling regenerated rows as author corpus.

## Reproducible generator wrapper

The original generators use `Parallel(n_jobs=-1)` and retain all realizations before Arrow writing. The correlated latent sampling uses `default_rng(None)`, so merely setting NumPy's global seed does not reproduce it. `official-generate` calls the pinned functions and streams rows to Arrow. It supplies a deterministic 128-bit per-realization seed (SHA256 first16bytes, expanded into four uint32 words for NumPy) and a deterministic LMC latent seed via a runtime hook to the original sampling function. It records the hook, row seeds, latent IDs and source hashes. Kernel/mixing functions remain the original code. Storage is float32. This is `official_generator_regenerated`, a documented reproducible regeneration recipe, **not the author's original realizations or verified exact author recipe**.

The default execution is sequential. Optional `--workers N` uses separate CPU processes with one numerical-library thread each and a bounded task queue. The writer consumes results in row order, preserving row seeds, latent identities, Arrow ordering and independent group construction. Worker settings are execution metadata outside the prior recipe. The preparation helper accepts the same flag; start with eight workers on this machine, using a fresh raw directory when replacing an interrupted sequential run. A running generator retains its original settings.

Use the separate `environment-timepfn-generator.yml`. It pins NumPy 1.26.4 to fix invalid eigendecomposition results reproduced with the older NumPy 1.23.5 wheel's OpenBLAS 0.3.20 Cooperlake backend. Other generator dependencies remain pinned; the existing LimiX training environment is unchanged. Generation checks a deterministic RBF covariance's eigenvector orthogonality and eigen-equation residual before writing outputs and in each worker. Manifests include NumPy/BLAS versions and probe errors. The official sampling functions, kernel/mixing distributions and row seeds are unchanged, but bitwise numerical results are backend-dependent. Regenerate complete banks after repairing a broken backend; never reuse the interrupted rows. Run generation via `PYTHONPATH=src` rather than installing the training package into that Python3.10 environment. The training package continues to use its existing Python3.12+ requirements.

The new generator exposes real upstream distribution parameter names with normalized CLI spelling (`--weibull-scale`, rather than upstream `--weibul_scale`). `--out` is the actual Arrow file. Beside it the wrapper writes `<file>.manifest.json` and `<file>.realizations.jsonl`. Re-running over an existing destination is rejected.

## Prepare source, regenerate and import

The source package, CLI and new corpus destinations use `synthetic`. Existing bank/run/checkpoint artifacts are not moved or rewritten; C160 corpus names remain separate from the earlier pilot bank names.

Run these commands from the repository root. They are deliberately separate from tests and training. The four environment variables must contain **explicitly selected recipe values**; no author values have been invented. For the user-selected experimental recipe0.1/5.0/1.5/3.5, use the assigned values in the canonical [README_SYNTHETIC.md](../README_SYNTHETIC.md) or `scripts/prepare_timepfn_data.sh`. These are not verified author defaults.

```bash
conda env create -f environment-timepfn-generator.yml
PYTHONPATH=src conda run --no-capture-output -n timepfn-generator python -u -m pfn_ts.synthetic.cli official-source --out vendor/timepfn_pinned

export TIMEPFN_DIRICHLET_MIN=0.1
export TIMEPFN_DIRICHLET_MAX=5.0
export TIMEPFN_WEIBULL_SHAPE=1.5
export TIMEPFN_WEIBULL_SCALE=3.5
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

: "${TIMEPFN_DIRICHLET_MIN:?set an explicit recipe value}"
: "${TIMEPFN_DIRICHLET_MAX:?set an explicit recipe value}"
: "${TIMEPFN_WEIBULL_SHAPE:?set an explicit recipe value}"
: "${TIMEPFN_WEIBULL_SCALE:?set an explicit recipe value}"

PYTHONPATH=src conda run --no-capture-output -n timepfn-generator python -u -m pfn_ts.synthetic.cli official-generate \
  --source vendor/timepfn_pinned --out assets/synthetic/raw/experiment_recipe_v1/train_correlated.arrow \
  --family correlated --num-series 15000 --seed 310001 --namespace timepfn-train --purpose train \
  --dirichlet-min "$TIMEPFN_DIRICHLET_MIN" --dirichlet-max "$TIMEPFN_DIRICHLET_MAX" \
  --weibull-shape "$TIMEPFN_WEIBULL_SHAPE" --weibull-scale "$TIMEPFN_WEIBULL_SCALE"
PYTHONPATH=src conda run --no-capture-output -n timepfn-generator python -u -m pfn_ts.synthetic.cli official-generate \
  --source vendor/timepfn_pinned --out assets/synthetic/raw/experiment_recipe_v1/train_independent.arrow \
  --family independent --num-series 20000 --seed 310002 --namespace timepfn-train --purpose train

PYTHONPATH=src conda run --no-capture-output -n timepfn-generator python -u -m pfn_ts.synthetic.cli official-generate \
  --source vendor/timepfn_pinned --out assets/synthetic/raw/experiment_recipe_v1/val_correlated.arrow \
  --family correlated --num-series 256 --seed 910101 --namespace timepfn-validation --purpose validation \
  --dirichlet-min "$TIMEPFN_DIRICHLET_MIN" --dirichlet-max "$TIMEPFN_DIRICHLET_MAX" \
  --weibull-shape "$TIMEPFN_WEIBULL_SHAPE" --weibull-scale "$TIMEPFN_WEIBULL_SCALE"
PYTHONPATH=src conda run --no-capture-output -n timepfn-generator python -u -m pfn_ts.synthetic.cli official-generate \
  --source vendor/timepfn_pinned --out assets/synthetic/raw/experiment_recipe_v1/val_independent.arrow \
  --family independent --num-series 500 --seed 910102 --namespace timepfn-validation --purpose validation

conda run --no-capture-output -n pfn-ts python -u - <<'PY'
import json
from pathlib import Path
root=Path('assets/synthetic/raw/experiment_recipe_v1')
for purpose,counts in [('train',{'correlated':15000,'independent':20000}),('val',{'correlated':256,'independent':500})]:
    recipe={'choice':'verified-source-default-counts-v1','expected_rows':counts,
            'generation':[json.loads((root/f'{purpose}_{family}.arrow.manifest.json').read_text())['recipe']
                          for family in ['correlated','independent']],
            'crop_stride':{'correlated':8,'independent':1},'independent_group_stride':20,
            'author_distribution_constants_verified':False}
    (root/f'{purpose}_recipe.json').write_text(json.dumps(recipe,indent=2))
PY

conda run --no-capture-output -n pfn-ts python -u -m pfn_ts.synthetic.cli import-corpus \
  --correlated assets/synthetic/raw/experiment_recipe_v1/train_correlated.arrow \
  --independent assets/synthetic/raw/experiment_recipe_v1/train_independent.arrow \
  --out assets/synthetic/timepfn_train --purpose train --origin official_generator_regenerated \
  --namespace timepfn-train --recipe assets/synthetic/raw/experiment_recipe_v1/train_recipe.json --time-step-hours 1
conda run --no-capture-output -n pfn-ts python -u -m pfn_ts.synthetic.cli import-corpus \
  --correlated assets/synthetic/raw/experiment_recipe_v1/val_correlated.arrow \
  --independent assets/synthetic/raw/experiment_recipe_v1/val_independent.arrow \
  --out assets/synthetic/timepfn_validation --purpose validation --origin official_generator_regenerated \
  --namespace timepfn-validation --recipe assets/synthetic/raw/experiment_recipe_v1/val_recipe.json --time-step-hours 1
conda run --no-capture-output -n pfn-ts python -u -m pfn_ts.synthetic.cli corpus-audit \
  --train assets/synthetic/timepfn_train --val assets/synthetic/timepfn_validation --lookback 96 --horizon 96
```

The importer streams bounded Arrow batches into `.npy` shards. Runtime uses read-only mmap and a bounded shard cache. It does not call `to_table().to_pandas()` or stack the complete corpus in RAM. Default `max_series=None,max_channels=None`; supplying either cap is rejected in this protocol. The independent adapter materializes only one 160-channel group at a time. Model timestamps use absolute trajectory index × 1 hour, an explicit experiment mapping from the generator's `[0,1]` grid; changing forecast horizon never changes that scale.

A reduced-row official smoke uses the same generator commands with, for example, two correlated rows and161independent base rows, always C160/T1024. Import the train bank with `--smoke`, and use the explicit debug smoke configuration; a full training profile rejects it. `inspired_pilot` is rejected even when smoke is allowed. The unit tests use honestly labeled `test_fixture` banks and do not claim to run the official generator.

## Validation isolation and exhaustive exposure

Training preserves its official imported row inventory. Validation uses a separate generator namespace, new seeds and new latent pools. Audit rejects overlapping trajectory/base GP IDs, latent realization IDs, source values, generation seeds and latent pools. Independent train/validation isolation occurs before group construction, so overlapping group adapters cannot share a base GP across splits. Generated identities and source files are checksummed. Author-provided rows without latent sidecars cannot reveal latent identities from values alone; their metadata records row identities rather than claiming introspection of hidden author GP states. Separate regenerated validation has a new explicit latent pool. Two separately supplied author banks with only row identities are rejected because different mixed rows can share a hidden latent realization. That case requires complete latent identity sidecars, separately regenerated validation, or an explicit base-row holdout with the same recorded parent corpus.

Validation episodes, crop positions, family counts and augmentation seeds are persisted in one immutable episode manifest. Validation uses local RNGs and does not consume the training sampler RNG. Family metrics remain separate and the overall objective equally weights episode/horizon/target elements. The fixed subset count is a validation compute budget, never a cap on usable corpus.

Sampler default `independent_first_updates: null` preserves upstream independent-exhaustion then correlated-exhaustion ordering, each family shuffled, repeating whole corpus epochs as needed. Explicit `0` requests a shuffled combined pool; a positive integer specifies an independent-only update budget before the combined pool. Both overrides are recorded. All valid windows are eligible; actual visited trajectories/windows, unique episodes, duplicate exposure and160-target element counts are tracked separately from available inventory. Checkpoints preserve permutation RNG, cursor and augmentation RNG so resumption continues the same data order.

If separate validation generation cannot be performed, the explicit alternative is:

```bash
conda run --no-capture-output -n pfn-ts python -u -m pfn_ts.synthetic.cli corpus-holdout \
  --bank assets/synthetic/timepfn_train \
  --train-out assets/synthetic/timepfn_train_holdout --val-out assets/synthetic/timepfn_validation_holdout \
  --val-fraction 0.1 --seed 910003
```

This splits correlated trajectories and independent **base GP rows** before grouping, preserving original realization IDs. Both resulting manifests say `validation_mode=holdout_from_corpus` and `full_original_training_corpus_preserved=false`. Existing cross-split tasks are never retained. Neither a same-trajectory crop split nor randomly partitioned overlapping independent groups is accepted.
