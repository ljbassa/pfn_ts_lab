# Conditional event prior: independent experiment

새 v2.1 명세의 system-level SCM, 반복 이벤트, normal carrier와 quiet-horizon sampling은 [README_V2.md](README_V2.md)를 따른다. 아래의 v1 설명과 실행 경로는 그대로 유지한다.

The existing `events.py`, TimePFN corpus files, event/seasonal A/B/C/D suite,
model architecture, normalization and loss policy are preserved. Only an
explicit `conditional_events` config selects the new adapter. This study uses
the existing trainer/evaluator and a fresh seeded frontend with frozen LimiX.
Seasonal residual is off in the supplied config.

## Mechanism

One existing, model-visible channel is the driver. Its direction is fixed per
derived trajectory. Driver mean/std and response median/std come from the
first 64 observations only, with a scale floor of `1e-6`. The driver is excluded
from affected channels and remains a forecasting target. No extra channel,
event label, driver index, state, gate, onset or release is fed to the model.

The driver runs through EMA (`beta=0.8`) and hysteresis (`on=1.0`, `off=0.25`).
An accepted non-clean candidate must have exactly one root rising edge over
the entire trajectory, after calibration plus 32 warmup ticks. Its target
onset is the source onset plus **16 ticks**. There is no independent random
onset or duration in conditional mode. Delay is independent of horizon.

* Shock: one impulse, followed by exponential decay with `tau=32` ticks.
  Source/gate release does not erase its tail.
* Shift: an exact permanent offset latch; release does not remove it.
* Suppression: gain `0.1` around the fixed calibration median while the delayed
  source state is active; release restores the current original value.
* Hold: repeat the last emitted, already noisy observation while the gate is
  active; release resumes the current original observation.

For shock/shift, the sign follows the driver's trigger direction. Magnitude is
`direction * channel_scale * (1 + 0.5 * load)`, where load is the positive
excess above the off threshold averaged over the last 8 driver inputs through
the source onset, clipped to 4. All payload parameters are fixed using that
past information. No future target statistics are used.

The outer mixture remains 50/15/10/15/10 percent clean/shock/shift/suppression/hold.
Sampling is categorical, so finite counts fluctuate. Single/subset/all channel
groups retain 20/60/20 percent probabilities. Here “all” excludes the driver.
For partial groups the adapter can reserve a correlated unaffected sibling.
The available corpus sidecars do not expose LMC weights: observed calibration
correlation is explicitly a proxy, and independent-base response identity
remains unknown before an event.

## Isolation, sampling and interpretation

The original CLI continues using the original `CorpusBank` unchanged. The new
CLI offers `off`, `legacy_random` and `conditional` **matched experimental
controls**. Within these new controls, the same candidate acceptance and
full-trajectory noise are shared, and only the event renderer changes. Thus
the new `off` control is a matching control on accepted bases, not a claim that
its selected-base distribution equals the unconditional original prior.
Use the original config/CLI for the original unconditional prior.

Candidate selection tries 16 driver/mechanism proposals per base, then up to
8 cached base candidates **within the same independent/correlated regime**.
No-trigger, multiple roots, early roots and out-of-range target onset are
rejected and counted. Exhaustion raises an error; it never inserts a random
event or silently changes the family. This acceptance condition changes the
sampled distribution, and actual accepted base IDs/hashes are recorded.

The default `original_unconditional` clean policy returns its selected base
unchanged, without trigger filtering. `conditioned_no_event` is a separate
experiment: clean candidates must have no trigger. It changes the clean base
distribution and uses a separate output directory.

Whole trajectories and multiplicative observation noise are deterministic
from named streams. Mechanism identity includes the canonical selected channel
set, not crop, L, H or per-window noise seed. That channel set defines a derived
trajectory. Overlapping crops of the same derived trajectory share values,
filter history, shift latch and hold anchor. Original corpus storage is never
rewritten. Calendar feature behavior stays inherited from the working config.

Initial crops retain the existing uniform/stride policy. The common synthetic
selection panel is conditional and identical across the three controls; it
uses original uniform crops and does not condition on a future outcome. A
family-fixed diagnostic (`--family observed_hold`, etc.) has its own directory
and a single-family validation panel. All visible targets remain in the loss.

Source-visible does not imply perfectly predictable: mixed families and
unconditional clean branches can respond differently to similar histories.
No event classification head is added. Validation includes forecast MSE/MAE
for affected/unaffected targets, source visibility, continuation and +/-8 tick
onset/release windows. Missing subsets remain absent rather than fabricated.

## Commands

Each command runs only the selected mode. `inspect` and `preflight` do not train.
The launcher limits CPU affinity and numerical threads to one core. Without
`--device`, training checks `nvidia-smi` and chooses an idle GPU with at least
38,000 MiB free. It does not reserve GPUs or submit a job matrix.

```bash
# Run from the root of your cloned pfn_ts_lab repository.
conda activate pfn-ts
export PYTHONNOUSERSITE=1
DEVICE=cuda:4  # Choose an available GPU you are permitted to use.

python scripts/run_conditional_events.py --stage inspect
python scripts/run_conditional_events.py --stage preflight --num-trajectories 50

# Optional: two-update functional run of ONE chosen mode.
python -u scripts/run_conditional_events.py --stage smoke --mode conditional --device "$DEVICE"

# Train ONE selected mode; replace with off or legacy_random for matched controls.
python -u scripts/run_conditional_events.py --stage train --mode conditional --profile proxy --device "$DEVICE"
```

Smoke/proxy/full budgets are 2/1,000/inherited 1,000,000 optimizer updates.
All modes inherit source C=40, channel mix 7/16/24/40, L=96/192/336/512, H=96,
batch=1, accumulation=4, AdamW lr=3e-6, full-target loss and chunk size 2.
Smoke/proxy panels contain 160 episodes; full panels contain 1,280 episodes.

```bash
RUN=runs/conditional_events/conditional_event_v1/proxy/original_unconditional/mixed/conditional/seed_0

python -u scripts/run_conditional_events.py --stage train --mode conditional --profile proxy --device "$DEVICE" \
  --resume "$RUN/last.pt"

# Cutoff-aware synthetic diagnostics for the selected checkpoint.
python -u scripts/run_conditional_events.py --stage validate --mode conditional --profile proxy --device "$DEVICE" \
  --checkpoint "$RUN/best.pt"

# Existing real-data evaluator: observed values only, no event overlay.
python -u scripts/run_conditional_events.py --stage evaluate --mode conditional --profile proxy --device "$DEVICE" \
  --checkpoint "$RUN/best.pt" --datasets ETTh1 ETTh2 --context-len 96 --pred-len 96 --stride 96

# A separate no-trigger clean experiment and a separate family diagnostic.
python scripts/run_conditional_events.py --stage preflight --clean-mode conditioned_no_event
python scripts/run_conditional_events.py --stage preflight --family observed_hold
```

Resume requires the same mode, family, clean policy, seed, method and update
budget in the same run directory. Existing runs/checkpoints are not overwritten.
Inspect the resolved config before selecting `full`.

## Verification records

`tests/test_conditional_events.py` checks the document's exact numeric fixture
(source `[60,84)`, destination `[108,132)`), four response rules, causal prefix,
non-circular delay, exact noisy hold, crop consistency, matched bases, driver
preservation, clean policies, explicit rejection and cutoff indexing.
`test_conditional_training.py` and `test_conditional_cli.py` exercise the actual
trainer/CLI with a tiny **debug-ridge CPU fixture**, including exact interrupted
resume and changed-method rejection. That fixture is not pretrained LimiX.

Actual corpus preflight records:

* `artifacts/conditional_event_v1_preflight.json`: 100 requests, 50 per regime;
  accepted clean/shock/shift/suppression/hold = 55/16/7/12/10; no exhausted
  requests. 27 bases were resampled. Candidate rejection reasons are recorded.
* `artifacts/conditional_event_v1_validation_preflight.json`: common 160-episode
  panel; 4 source-visible future onsets and 0 source-visible future releases.
  This small uniform panel cannot support a release-prediction conclusion.
* `artifacts/conditional_event_v1_tests.log`: broader existing/new regression suite.
  284 tests passed. After final audit/config refinements, 77 related checks
  passed in `artifacts/conditional_event_v1_focused_tests.log`.
* `artifacts/conditional_event_v1_gpu_smoke.json`: bounded actual-LimiX GPU checks;
  each family and an exact-flat hold stress case perform one update, with
  C=40, L=H=96, finite/nonzero frontend gradients and unchanged frozen backbone.
  GPU 7 was used and released; CPU affinity and numerical threads were limited
  to one. Flat-context hold losses can be very large under the inherited
  `1e-3` context-scale floor (the hold check had MSE about `1.03e8`). This
  implementation preserves that loss policy; finite does not mean well-scaled.
* `artifacts/conditional_event_v1_conditioned_clean_preflight.json`: the separate
  no-trigger clean policy also passed on 20 actual-corpus requests.

The GPU check is reproducible with:

```bash
python scripts/check_conditional_events_gpu.py --device "$DEVICE"
```

These are records from the initial implementation's functional checks. They do
not demonstrate that the model learned precursor timing or improved real-data
accuracy; this document adds no later training or accuracy results.
