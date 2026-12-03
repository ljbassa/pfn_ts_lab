# Chronos-2-style local reference prior

`prior.name: chronos2_style` selects an independent NumPy CPU implementation of
the supplied `CHRONOS2_STYLE_PRIOR_CODEX_SPEC.md`. It is not Amazon's official
generator, an exact reconstruction of its undisclosed sampling distributions,
or a Chronos model. No external generator code, model, TempoPFN, SynForecast,
Triton or CuPy dependency was imported. Optional backends remain unimplemented
and disabled; selecting an unsupported backend fails explicitly.

The original TimePFN and Apollo generators, corpus files and checkpoints remain
available. The model, frozen LimiX, temporal/channel attention, calendar14,
shared feature projection, per-target PFN calls and existing context-normalized
MSE are reused. This implementation makes no forecasting accuracy claim.

## Generator and information boundary

Core package: `src/pfn_ts/synthetic/chronos2_style/`.

- `sample_system(config, master_seed, split, system_id)` samples length-independent
  parameters using canonical UTF-8 JSON, SHA256's first 16 bytes interpreted as
  little-endian uint32 words, SeedSequence and explicit PCG64 generators.
- AR, innovations-form ETS, TSI and exact dense KernelSynth-style GP bases use
  separate parameter and innovation streams. GP uses only the specified six
  Cholesky jitter attempts; no FFT/RFF approximation or family fallback exists.
- Instantaneous linear (dense/sparse/sign/aggregation), random MLP, sparse
  positive-lag forced VAR-style TCM, and exact local tanh/GRU RNN are supported.
- Drivers are calibrated only on their pre-return burn-in prefix. Coupling
  processes the full burn-in plus requested trajectory. Independent measurement
  noise is added after coupling and never fed back into simulator state.
- Raw output is exactly float32 `[N,C]`; intermediate arithmetic is float64.
  Periods are measured in sample steps. Requested dimensions are never silently
  reduced. `C=1` explicitly bypasses multivariate coupling.
- Raw system parameters and diagnostics are separate from observed values,
  timestamps and future loss targets. No hidden future values or graph is
  supplied to the model. No full-return-trajectory normalization is fitted.

The all-target adapter `chronos2_corpus.py` keeps full trajectories in a bounded
LRU and uses disjoint complete-system train/val namespaces. Source hashes,
NumPy version and actual BLAS build metadata are identity/resume guards. The
core's canonical streams also seed the Chronos-only private crop, window-order,
length-order and fixed-panel streams (`chronos2-style-crop-v1`). A reserved system
ID 0 plus distinct `crop/...` component names identifies these inventory streams.
Existing legacy and Apollo RNG expressions remain unchanged. The existing
checkpointed trainer order/state machinery and observed multiplicative noise
augmentation are reused; that augmentation is distinct from generator
measurement noise. Uniform valid starts use `crop_stride=1`. The inventory is
shuffled exhaustively without replacement within each epoch.

All returned C channels are loss targets. Chronos configs reject `channel_mix`,
event/seasonal/target overlays, implicit channel truncation and incompatible
loss settings. Hidden system lineage and full fixed validation references are
recorded outside model inputs.

## Profiles and experiment settings

`configs/prior/chronos2_style_v1.yaml` includes all four base families with equal
weights and branch weights 5/5/7/7. These are explicitly local reference choices.
`chronos2_style_fast_proxy_v1.yaml` excludes GP as a named distribution ablation;
it is never selected automatically as a substitute for the full profile.

The production experiment is
`configs/experiment/synthetic_chronos2_style_calendar14_mixed.yaml`:

| Setting | Value |
|---|---|
| Raw trajectory | N=1024, C=40, burn-in=256 |
| Driver count | min(C,8); TCM uses all C drivers |
| Length mixture | context 96/192/336/512, horizon 96 |
| Targets | All 40 channels at every update |
| Model | Existing calendar14, p=4, frozen original LimiX |
| Initialization | Fresh frontend seed 20261116; no parent checkpoint |
| Prior master seed | 20261203 |
| Inventory | 35,000 train / 756 validation systems, lazy cache=2 |
| Optimizer | Existing AdamW, LR 3e-6, weight decay 1e-4, clip=1 |
| Batch / accumulation | 1 / 4; one visit per length per four microbatches |
| Stop / schedule | 50,000 updates, constant LR, early stopping disabled |
| Validation | Synthetic only every 250 updates; 16 per length, 64 total |
| Checkpoints | Best by synthetic MSE; last every 10 updates |
| GPUs | Physical 4/5/7 for one target-parallel experiment |
| CPUs | 61–63 for training, numerical threads=1 per process |

The all-target condition removes the former 7/16/24/40 channel mixture. It does
not change the model or reduce the raw C40 trajectory. Calendar timestamps are
known model inputs, but arbitrary generated phases are not claimed to be
conditioned on absolute calendar dates.

## Executed checks and measured scope

Detailed evidence is in `artifacts/chronos2_style_validation_20261203/`.

- Base recurrence/period/noise/Cholesky fixtures; coupling lag direction,
  forward causality, exogenous independence, TCM decay, exact RNN cell fixtures.
- Subprocess and reordered worker determinism; split and component isolation;
  calibration and observed-only feature/normalization invariance; exact CPU
  model/optimizer/sampler/RNG resume; all-channel gradient/loss coverage.
- Required six raw shapes tested through all four branches with the explicitly
  named fast proxy. All 16 base-family/branch pairs tested with exact GP enabled
  at small shape. Full mixture TCM tested separately at 1024x40 and 1024x160.
- Sixteen unfiltered base-family/branch sample cases, driver/output replay,
  ACF, spectra, variance/differences, lag correlation and bounded hidden-state
  saturation diagnostics. See `sample_grid.png`, `diagnostics.json`, `shapes.json`.
- CPU58 one-core full-profile TCM examples generated 1024x40 in about 1.02s
  (13 GP drivers) and 1024x160 in about 3.07s (39 GP drivers), with Linux VmHWM
  about 105.9 and 107.4 MiB respectively. These are fixed-example measurements,
  not a throughput distribution. The all-160-GP stress case was not run.
- Actual three-GPU LimiX smoke processes all C40 targets at each of the four
  context lengths, accumulates four microbatches and performs one optimizer
  update. It checks finite gradients, changed frontend and unchanged frozen
  backbone. See `gpu_smoke_final.json` for exact source/config hashes and memory.
- Final CPU regression: **653 passed, 0 failed/errors/skipped**, 116.87 seconds,
  one CPU core with numerical threads=1. Output and JUnit are
  `final_cpu_regression.log/.xml`.
  An earlier bounded regression was interrupted with SIGTERM and is not counted
  as a completed pass; the isolated final regression is the authoritative run.

C160 native-PFN GPU training was not attempted. Tempo/CauKer/SynForecast backends
and new ETTh accuracy evaluations are outside these checks. No claim that this
prior improves on TimePFN or Apollo follows from functional smoke tests.

## Commands

Run in the prepared pfn-ts environment from the repository root. Every command
must keep CPU affinity bounded. Preserve old run/output directories.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONNOUSERSITE=1
CFG=configs/experiment/synthetic_chronos2_style_calendar14_mixed.yaml

taskset -c 59 python scripts/synthetic_experiments.py check-config --config "$CFG"

# Standalone stream generation. S,N,C and batch axis are independent.
taskset -c 59 python scripts/chronos2_prior.py \
  --config configs/prior/chronos2_style_v1.yaml \
  --length 1024 --channels 40 --context-length 512 --prediction-length 96 \
  --num-tables 4 --batch-size 1 --out artifacts/new_chronos2_tables

# Fresh training: choose a new output, omit --init-from and --resume.
CUDA_VISIBLE_DEVICES=4,5,7 taskset -c 61-63 \
  python -u scripts/synthetic_experiments.py train --config "$CFG" --run "$RUN"

# Exact same-run continuation, retaining the same source/config/environment.
CUDA_VISIBLE_DEVICES=4,5,7 taskset -c 61-63 \
  python -u scripts/synthetic_experiments.py train --run "$RUN" --resume "$RUN/last.pt"

# Evaluation through the unchanged repository evaluator (fresh output required).
CUDA_VISIBLE_DEVICES=4 taskset -c 59 python scripts/synthetic_experiments.py evaluate \
  --checkpoint "$RUN/best.pt" --datasets ETTh1 ETTh2 --split val \
  --context-length 96 --prediction-length 96 --batch-size 1 \
  --task-chunk-size 1 --device cuda:0 --out "$EVAL_OUT"
```

The evaluator also accepts context 512; test evaluation requires explicit
`--split test --allow-test`. Run evaluations on available GPU memory after
checking running jobs. The active launched run stores a complete
`launch_plan.json`, frozen source, resolved config and explicit operational
commands, which are authoritative for that experiment.

The direct user request to stop Apollo and run this prior on its GPUs authorizes
the long run after validation; the supplied document's default smoke-only limit
does not block this explicitly requested experiment. Prior references and local
distribution details are retained in the run's copied original specification.
