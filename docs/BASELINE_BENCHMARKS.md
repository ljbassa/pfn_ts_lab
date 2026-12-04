# Baseline comparisons and resumable runs

`scripts/benchmark_full.py` runs the same suite interface for `pfn_ts`,
`tabpfn_ts`, `tabpfn_ts_mv`, `timestral`, `timepfn` and `chronos_2`. It defaults
to context 96, uses point forecasts, fills missing history from observed context
and replaces entirely missing channels with zero. It requests no future
covariates. Select an explicit `--device`, such as `cuda:0`. TimePFN and Chronos-2
adapters currently require context 96. Read `BENCHMARKS.md` for data and official
evaluator setup and for restrictions on interpreting these scores.

Models have different dependencies. Install the appropriate model's package in
the Python environment used for evaluation; do not mix packages from another
virtualenv by adding that environment's site-packages to `PYTHONPATH`. Weight
files, upstream repositories and datasets are not shipped in this repository.

- `pfn_ts`: pass `--checkpoint PATH` to a compatible PFN-TS checkpoint.
- `tabpfn_ts`, `tabpfn_ts_mv`: set `PFN_TS_TABPFN_SOURCE` to the local
  `etth_pfn_benchmark` implementation containing `pfn_bench/backend.py` and
  `pfn_bench/forecast.py`. Install its TabPFN dependencies in the active
  environment. The checkpoint defaults to `models/tabpfn-v2-regressor-2noar4o2.ckpt`
  in that checkout; override using `PFN_TS_TABPFN_CHECKPOINT`. These are local
  implementations, and TS-MV is a paper-based reimplementation rather than an
  official TS-MV release. Both use 8 estimators. Evaluation calls can be slow:
  the local backend can reload TabPFN on each forecast.
- `timestral`: install Timestral and set `PFN_TS_TIMESTRAL_CHECKPOINT` to the
  local Timestral-209M snapshot containing `config.json` and `model.safetensors`.
- `timepfn`: install the pinned upstream TimePFN dependencies and set
  `PFN_TS_TIMEPFN_SOURCE` to its checkout. By default the checkpoint is
  `checkpoints/TimePFN/checkpoint.pth` under that checkout; override with
  `PFN_TS_TIMEPFN_CHECKPOINT`.
- `chronos_2`: install `chronos-forecasting` with Chronos-2 support and set
  `PFN_TS_CHRONOS2_CHECKPOINT` to a local Chronos-2 snapshot containing
  `config.json` and `model.safetensors`.

For example, after separately preparing each model environment and the GIFT
local dataset root:

```bash
export PFN_TS_TABPFN_SOURCE=/path/to/etth_pfn_benchmark
PYTHONPATH=src python scripts/benchmark_full.py --suite gift --model tabpfn_ts \
  --gift-root /path/to/gift-eval --output-root artifacts/tabpfn-gift \
  --device cuda:0 --context-length 96
```

Use `--time-root` or `--fev-root` instead of `--gift-root` for that suite. The
fev root must contain the local dataset mirror expected by `FEV_DATASETS_PREFIX`.
Repeat with the same output directory to resume complete tasks. `--task` and
`--limit` select a subset of complete tasks; this is not a whole-benchmark score.
The runner returns a nonzero exit status if a selected task fails. It keeps
failed attempts and retries them on the next run.

A completed task is reused only if its model metadata, evaluator source and
package versions, and local dataset identity match. The dataset identity uses
file names, sizes and modification times; it is **not a cryptographic checksum
of file contents**, nor does it verify the source revision. Store externally
verified dataset revisions and content checksums alongside results for a fully
reproducible study. Place the output directory outside the dataset root.
Forecasts are cached by their exact input and model metadata. Never run two
workers for the same model and output root simultaneously.

Older attempts lack this identity and are rerun by default. To reuse old
attempts with matching model metadata and dataset root, explicitly opt into
`--trust-legacy-resume`. Those results are marked `legacy_unverified_resume`:
their original evaluator and data contents cannot be verified. Older joint
attempts did not record the dataset root either, so the caller must verify it
before using this option. Old cache files are left untouched.

GIFT's native protocol expands multivariate data into separate univariate
series. To study multivariate context separately, use
`scripts/run_gift_joint_full.py --list` and then run, for example:

```bash
PYTHONPATH=src python scripts/run_gift_joint_full.py --model pfn_ts \
  --checkpoint /path/to/best.pt --dataset-root /path/to/gift-eval \
  --output-root artifacts/pfn-gift-joint --device cuda:0 --context-length 96
```

The joint-context experiment retains GIFT origins, univariate targets and
metrics, but supplies all channels of each item to the model. It is **not** the
native GIFT channel-independent protocol and must be reported separately.
Probabilistic metrics computed by replicating a point forecast across quantiles
measure a degenerate forecast, not calibrated uncertainty.
