# ETT: dataset adaptation, transfer, and balanced multi-dataset training

This is an **additive extension** to the previously supplied `pfn_ts_lab` project.
It does not change the feature generator, LimiX adapter, existing commands, or old runs.
Run all commands from the original project root with its working Python environment activated.
The default experiment remains a frozen PFN with trainable new modules, 96 input points and 96 forecast points.

## Installation

```bash
cd /path/to/pfn_ts_lab
# The archive contains only NEW paths. -n does not overwrite local files.
unzip -n /path/to/pfn_ts_ett_extension.zip -d .
python scripts/ett_experiments.py --help
python -m pytest -q tests/test_ett_extension.py
```

No new Python dependencies or pretrained weights are required. Keep the already working
`assets/checkpoints/limix16m/manifest.json` and `vendor/limix/` intact.
Set `CUDA_VISIBLE_DEVICES` as needed; `--device cuda:0` means the first visible GPU.
There is no silent fallback from LimiX to the debug ridge model.

## Datasets and leakage groups

| Dataset | Source station | Interval | Numeric variables | Train/validation/test points | 96->96 duration |
|---|---|---:|---:|---|---|
| ETTh1 | station1 | 1 hour | 7 | 8640 / 2880 / 2880 | 4 days -> 4 days |
| ETTh2 | station2 | 1 hour | 7 | 8640 / 2880 / 2880 | 4 days -> 4 days |
| ETTm1 | station1 | 15 minutes | 7 | 34560 / 11520 / 11520 | 1 day -> 1 day |
| ETTm2 | station2 | 15 minutes | 7 | 34560 / 11520 / 11520 | 1 day -> 1 day |

Columns: HUFL, HULL, MUFL, MULL, LUFL, LULL, OT. All seven are forecast targets here.
ETTh1/ETTm1 and ETTh2/ETTm2 are resolution variants of the same two stations. These are
NOT four independent sites. Training on ETTh1 and testing on ETTm1 is **same-station
cross-resolution**, not unseen-station generalization. The evaluator labels this explicitly.
`--require-unseen-station` rejects such a comparison when an unseen station was requested.

The public 12/4/4-month convention uses 30-day month counts. Each dataset retains
its own contiguous time split. Episode context: [origin-L, origin); labels:
[origin, origin+H). Labels must remain completely inside their split. Different
CSV files are NEVER concatenated into an artificial continuous sequence.

Time encoding is in actual HOURS: ETTm uses 0.25-hour increments, NOT fake hourly indices.
The daily seasonal baseline repeats 24 points for ETTh and 96 points for ETTm.
The reported output name is `seasonal_day`, not a misleading 24-step baseline on ETTm.

## Download and inspect

```bash
python scripts/ett_experiments.py prepare --datasets ETTh1 ETTh2 ETTm1 ETTm2
python scripts/ett_experiments.py audit --datasets ETTh1 ETTh2 ETTm1 ETTm2
```

New downloads pin the official repository revision and record SHA256. Existing files
must retain their `.source.json` provenance (as written by the original downloader).
No files are overwritten when a checksum disagrees. Download failures are explicit.

## Experiment 1: existing ETTh1 checkpoint -> ETTh2, with NO new fitting

```bash
python scripts/ett_experiments.py evaluate \
  --checkpoint runs/etth1_B2_seed0/best.pt \
  --datasets ETTh2 --variants B0 B1 B2 \
  --split test --allow-test --stride 1 --device cuda:0 \
  --require-unseen-station \
  --out runs/ett_extension/eval/h1_to_h2_seed0
```

B0 uses only time features. B1 uses the **actual original companion `initial.pt`**.
B2 uses the supplied checkpoint (and reports `phase=initial` if the source validation
selected the initial state). Source files, column order, split interpretation,
pretrained weight identity, source code identity, and backbone state hashes are verified.
Target data has a separate manifest. Source verification is NOT bypassed to enable transfer.

Here the new modules have never optimized on station2. Inference still sees the recent
96 **observed** target-station values, as required for forecasting and scalar ICL.
It does not see the next 96 labels or update any weights. The target's official
training split mean/std is used only to calculate standardized benchmark scores;
model.forward uses context-local normalization and does not receive those global stats.
A test changes the metric scale and verifies bitwise-identical forecasts.

This is zero-shot **with respect to new-module training on ETTh2**. It is not a
certificate about the underlying pretrained PFN's original training corpus.
All test calls require explicit `--allow-test`; none occur within training.

## Experiment 2: does the same module learn on ETTh2?

```bash
python scripts/ett_experiments.py train \
  --sources ETTh2 --run runs/ett_extension/ETTh2_only_seed0 \
  --seed 0 --device cuda:0

python scripts/ett_experiments.py evaluate \
  --checkpoint runs/ett_extension/ETTh2_only_seed0/best.pt \
  --datasets ETTh2 --variants B0 B1 B2 \
  --split test --allow-test --stride 1 --device cuda:0 \
  --out runs/ett_extension/eval/h2_to_h2_seed0
```

By default, new modules start from the seed initialization, NOT the old ETTh1 module weights.
The pretrained PFN is reused and frozen. Test after the source-validation choices
are fixed. To inspect source validation instead, use `--split val` without `--allow-test`.
This checks repeatability of the architecture on another dataset, NOT foundation-model transfer.

## Synthetic checkpoint → supervised ETTh1/ETTh2 adaptation

`train --init-from SYNTHETIC.pt` loads the existing frontend and frozen backbone
before initial validation, and starts a new optimizer at step zero. The source
module schema and backbone identity must match. This transfer path accepts
synthetic-only parents; same-run continuation uses `--resume` instead. Source
path, SHA256, step and provenance are retained in the new protocol/checkpoints.

For four independent runs (ETTh1/ETTh2 × L96/L512, H96):

```bash
conda activate pfn-ts
cd /home/jongboklee/pfn_ts_lab

SOURCE="$PWD/runs/synthetic/c40_continuous14_96x96_100h_lr1e5_gpu0123_20261109_164837/best.pt"
bash scripts/run_ett_finetune.sh \
  --init-from "$SOURCE" \
  --gpu-etth1 4 --gpu-etth2 5 \
  --lr 0.00001 --updates 5000 \
  --val-every 250 --val-origins 256 --patience 8 \
  --evaluate
```

The launcher snapshots the parent once so all four runs use identical initial
weights even if synthetic training continues updating its `best.pt`. GPU4 runs
ETTh1 L96 then L512; GPU5 runs ETTh2 L96 then L512 concurrently with GPU4. Each
process sees its assigned GPU as `cuda:0`. CPU affinities default to `4,5` and
`6,7`, with OMP/MKL/OpenBLAS/NumExpr threads limited to one. Set `ETT_PYTHON`
to select an explicit Python executable. `--dry-run` checks the source/schema
and prints commands without creating runs or starting GPU work.

Only the frontend trains, at constant LR 1e-5 and batch size one. Each run has
a maximum of 5,000 updates, selects on 256 fixed spread-out SOURCE validation
origins every 250 updates, and stops after eight checks without improvement.
The transferred step-zero checkpoint is also a selection candidate. Official
train/val/test boundaries are unchanged. `--val-origins 0` uses full validation.

`--evaluate` scores the saved initial checkpoint (B1) and validation-selected
best checkpoint (B2) on all stride-one test origins after training. The launcher
writes `runs/ett_finetune/current14_TIMESTAMP/results.csv` plus per-run logs,
checkpoints, metrics and prediction arrays. Omit `--evaluate` for training only.
These are supervised ETT adaptation results, since ETT train labels are used.

## Experiment 3: does additional source data help? Matched-update control

```bash
# Control above: ETTh2 only, selected on ETTh2 validation.
python scripts/ett_experiments.py train \
  --sources ETTh1 ETTh2 --select-on ETTh2 \
  --run runs/ett_extension/h1h2_select_h2_seed0 --seed 0 --device cuda:0

python scripts/ett_experiments.py evaluate \
  --checkpoint runs/ett_extension/h1h2_select_h2_seed0/best.pt \
  --datasets ETTh2 --variants B0 B1 B2 \
  --split test --allow-test --stride 1 --device cuda:0 \
  --out runs/ett_extension/eval/h1h2_to_h2_seed0
```

Single and pooled controls use the same architecture, initialization seed, total
1536 optimizer updates, 256-update validation schedule, and ETTh2 validation selection.
The pooled run alternates balanced shuffled source cycles: one dataset per batch,
768 updates per source at 1536 total. A large minute dataset cannot dominate by having
more rows. Training losses are normalized per source using its allowed training prefix.

Without `--select-on`, checkpoint selection is the macro average of source validation
MSE, one vote per source, NOT a sample-count weighted average. Only source names are
accepted: selecting on a supposedly held-out ETTh2 validation set is rejected.

A pooled result is **not unseen-dataset performance** on ETTh2: ETTh2 train labels were used.
It tests data-diversity benefit under a fixed computation budget. If it fails, this may
also reflect fewer ETTh2 updates or negative transfer, not necessarily insufficient capacity.
For an optional equal-ETTh2-exposure control run the pooled model with `--updates 3072`;
also run the single-source model with 3072 to separate extra computation from diversity.

To run fresh ETTh1-only, ETTh2-only and joint controls with one command (NO tests run):

```bash
bash scripts/run_ett_phase1.sh 0 cuda:0
```

This generates fresh ETTh1-only controls because the old run used different validation
sampling/early stopping. Do not treat these protocols as identical by only matching seeds.

## Experiment 4: stronger within-ETT held-out-station test

```bash
# Same station, two sampling resolutions. Entire station2 is held out from selection.
python scripts/ett_experiments.py train \
  --sources ETTh1 ETTm1 --select-on ETTh1 --exclude-station station2 \
  --run runs/ett_extension/station1_mixed_seed0 --seed 0 --device cuda:0

python scripts/ett_experiments.py evaluate \
  --checkpoint runs/ett_extension/station1_mixed_seed0/best.pt \
  --datasets ETTh2 ETTm2 --variants B0 B1 B2 \
  --require-unseen-station --split test --allow-test --stride 1 --device cuda:0 \
  --out runs/ett_extension/eval/station1_to_station2_seed0
```

Compare to a fresh ETTh1-only run evaluated on both targets using the same source
validation setup and total updates. Reverse station1/station2 for the complementary fold.
Hourly and minute 96->96 have DIFFERENT physical durations. Report their scores separately;
this also tests time-scale transfer. Do not describe this as four independent datasets,
an arbitrary-variable-count result, or a cross-domain foundation-model proof.

A simpler reverse hourly transfer needs no additional training beyond ETTh2-only:

```bash
python scripts/ett_experiments.py evaluate \
  --checkpoint runs/ett_extension/ETTh2_only_seed0/best.pt \
  --datasets ETTh1 --variants B0 B1 B2 --require-unseen-station \
  --split test --allow-test --stride 1 --device cuda:0 \
  --out runs/ett_extension/eval/h2_to_h1_seed0
```

## Optional: learning curve for available training duration

```bash
for F in 0.25 0.50 1.00; do
  python scripts/ett_experiments.py train \
    --sources ETTh2 --train-fraction "$F" --updates 1536 \
    --run "runs/ett_extension/h2_fraction_${F}_seed0" --seed 0 --device cuda:0
done
```

The fractions are prefixes of the source train interval only; validation/test boundaries
never move. At 96->96 ETTh2 has 1969 / 4129 / 8449 available window pairs, respectively.
Windows overlap: they are not independent sample counts. Prefixes change season coverage
and distance to validation as well as label amount. Interpret this as an available-history
learning curve, not a definitive causal identification of data scarcity.
The training loss std is estimated on the allowed prefix, not withheld train suffix.
Validation/test metrics use the conventional complete training-split scale for comparability.

## Budget, selection, and resumability

Defaults: fixed 1536 updates, validate every 256, 240 deterministic spread-out validation
origins PER selected source. This avoids evaluating only midnight origins with stride 24.
`--val-origins 0` evaluates every source validation origin at stride 1. Use the same option
for all controls. The sampled list is recorded under `validation/step_*.json` via counts,
and is reproducibly determined by split bounds and origin cap. Test always uses an explicit
stride with NO hidden origin cap. Checkpoint selection includes the initial weights.
`--patience 0` means no early stopping (fixed computation budget), not a zero patience limit.
Change the shared training controls together rather than tuning one variant on target test.

```bash
# Resume the SAME run directory; preserve its initial/best/history/source manifests.
python scripts/ett_experiments.py train \
  --sources ETTh2 --run runs/ett_extension/ETTh2_only_seed0 \
  --seed 0 --device cuda:0 --updates 3072 \
  --resume runs/ett_extension/ETTh2_only_seed0/last.pt
```

This continuation changes the budget; evaluate it under a new output directory and
report that difference. Resume allows increasing `--updates` only; other options must match.
The experiment checkpoints have format_version=2. Use **this script**, not legacy
`pfn-ts evaluate`, for new pooled checkpoints. This script can evaluate both formats.

## Results

```bash
python scripts/ett_experiments.py summarize \
  --root runs/ett_extension/eval --out runs/ett_extension/summary.csv
```

Train folders: config.json, protocol.json, split_audit.json, backbone.json,
initial.pt, best.pt, last.pt, history.csv, validation/step_*.json, training_summary.json.
Summary reports balanced source update counts, unique sampled origins, best step,
initial/trained phase and frozen-state checks.
Evaluation folders: dataset/B0_test, B1_test, B2_test, persistence_test, seasonal_day_test.
Each has metrics.json, per_variable.csv, per_horizon.csv, origins.csv, predictions.npz.
Use `--no-save-predictions` only when storage is a concern; predictions enable diagnosis.
Existing result folders are not overwritten. Use distinct `--out` for every protocol.

Compare B2 vs its own saved B1 and B0 within each target dataset. For transfer compare
source-trained B2 to target B0/B1. For diversity compare fresh single vs pooled runs
with matched budget and checkpoint-selection datasets. Never compare raw MSE across
differently-scaled datasets. Multiple ETT successes are preliminary transfer evidence;
future work still needs independent domains, unseen variable counts, lengths and seeds.

## Sources and validation limits

- Official data: https://github.com/zhouhaoyi/ETDataset
- Conventional ETT splits: https://github.com/thuml/Time-Series-Library/blob/main/data_provider/data_loader.py
- Uses the exact existing pfn_ts_lab module and backbone code, unchanged.
- Existing pretrained code/weight licenses remain applicable; this extension ships neither.
- See docs/ETT_EXTENSION_VERIFICATION.md for tests actually run and checks NOT performed.
