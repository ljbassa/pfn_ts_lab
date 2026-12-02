# ApolloPFN-inspired prototype prior

This implements the supplied prototype's `prototype_compat_v1` distribution. It
does not reproduce the authors' internal ApolloPFN implementation or model.
The original TimePFN GP/LMC path is unchanged when `prior` is absent. Explicit
`prior.name: legacy` also selects that path; unknown names fail.

The NumPy generator in `synthetic/apollopfn_like.py` retains the prototype's RNG
draw order, SRNGN graph, nine activations, float64 intermediate calculations and
final float32 trajectory. Its default `PriorConfig()` remains N=192, C=40,
V=80, state_dim=6, rho=.25, noise_std=.05, seed=0. The graph is instantaneous:
there are no added lag edges, stateful events or autoregressive transitions.

## Adapter and training configuration

`configs/experiment/synthetic_apollopfn_like_shape_calendar.yaml` selects an
indexed online inventory of 35,000 training systems and 756 validation systems.
These counts are wrapper choices, not an official ApolloPFN recipe. No large
offline corpus generation is required before training. Each system generates
one full N=1024, C=40 trajectory with V=80 and internal state_dim=6; a bounded
LRU holds two trajectories. Eviction regenerates the same full trajectory from
the same seed. Crops never call a shorter generator or redraw a channel count.

The seed policy is exactly
`SeedSequence([base_seed, split_tag, system_id]).generate_state(1, uint64)`;
train/validation/test tags are 0/1/2. Both split inventories are checked for
duplicate derived seeds and cross-split overlap. Worker order and global
NumPy/Python/Torch RNG do not select system parameters. The immutable manifest
records the prototype/source digest, NumPy version, resolved generator config,
inventory, namespaces and seed policy. A NumPy/source change fails the same-run
data-identity guard rather than silently changing the distribution.

The model/trainer retain the original calendar14 setup:

| Setting | Value |
| --- | --- |
| Context lengths / horizon | 96, 192, 336, 512 / 96 |
| Source channels / selected channels | 40 / 7, 16, 24, 40 |
| Shape schedule | One of each L and C per four microbatches; all 16 pairs per four updates |
| Episode crop stride | 8, an explicit wrapper choice |
| Model time | One index = one hour, inherited random calendar starts in 2000–2035 |
| Observation perturbation | Existing multiplicative Normal(1, .1), separate from generator node noise .05 |
| Frontend / native PFN | Fresh seed 20261116 / original frozen LimiX |
| Loss / optimizer | Existing context-normalized MSE / AdamW, lr=3e-6, clip=1 |
| Accumulation / maximum | Four microbatches / 50,000 optimizer updates |
| Synthetic validation | Every 250 updates; 16 episodes per (L,C), 256 total |

The root uses `linspace(0,1,N)` internally. Hourly timestamps do not make the
generated frequencies daily/weekly calendar processes. Calendar shifts change
known timestamps only. There is no frequency clipping, full-trajectory
normalization, fan-in scaling, flat-channel deletion or rejection sampling.
Nonfinite generation fails with its seed/config; it is never replaced by a
new sample. All selected future channels are loss targets; future values,
graph, node IDs and generator parameters stay outside `ForecastInputs`.

`prior_diagnostics/{train,validation}_systems.jsonl` records each generated
system's graph/root/selected nodes/frequencies, seed/config, finite/variance
diagnostics. Matching `_episodes.jsonl` files record system lineage, crop,
lengths, noise seed and selected channels. These append-only diagnostics are
separate from model inputs and selection. They may contain repeated validation
episodes; they do not change the immutable manifest or RNG sequence.

## Commands

Run from the repository root in the prepared `pfn-ts` environment. Set CPU
affinity to cores permitted on your machine and keep numerical threads at one.
These commands do not run merely by installing or importing the package.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONNOUSERSITE=1
CFG=configs/experiment/synthetic_apollopfn_like_shape_calendar.yaml

# CPU config inspection: no model, generation or training.
taskset -c 58 python scripts/synthetic_experiments.py check-config --config "$CFG"

# Optional explicit one-update real-LimiX GPU functional check; saves JSON only.
# Physical GPUs 4/5/7 become logical cuda:0/1/2 for this one experiment.
CUDA_VISIBLE_DEVICES=4,5,7 taskset -c 66-68 python scripts/check_apollopfn_gpu.py \
  --config "$CFG" --out artifacts/apollopfn_gpu_smoke.json

# Fresh training, only after selecting a new output directory. No --init-from.
RUN=runs/synthetic/apollopfn_like_shape_calendar_seed20261116
CUDA_VISIBLE_DEVICES=4,5,7 taskset -c 66-68 python -u scripts/synthetic_experiments.py train \
  --config "$CFG" --run "$RUN"

# Exact same-run continuation: keep source/NumPy/prior/validation config fixed.
CUDA_VISIBLE_DEVICES=4,5,7 taskset -c 66-68 python -u scripts/synthetic_experiments.py train \
  --run "$RUN" --resume "$RUN/last.pt"
```

The existing evaluator can load `best.pt` with `--checkpoint`, explicit device,
`--context-length`, `--prediction-length` and a fresh `--out`. ETTh is not used
for Apollo system selection or gradients. `best.pt` remains selected by the
independent synthetic panel. These instructions make no forecasting-accuracy
claim and do not authorize test-driven sample selection.

## Validation scope

`tests/test_apollopfn_like.py` checks the full oracle output across multiple
seeds/configurations, graph/activation rules, finite failures and the supplied
matrix including C=160. Adapter tests check full-trajectory cropping, fixed
noise, split lineage, worker-order independence, bounded caching, validation
panels and balanced scheduling. CPU debug-backbone training tests verify
frontend updates, frozen backend, future-target mutation isolation and exact
model/Adam/sampler/RNG continuation. CPU debug tests are not native-PFN GPU
training or evidence of real-data accuracy. Actual GPU checks must be reported
separately when executed.
