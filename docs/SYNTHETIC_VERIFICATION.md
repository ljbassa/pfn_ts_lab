# Verification of the synthetic continuation addon

This is the historical verification report for the original continuation addon. Its compatibility implementation is now `src/pfn_ts/synthetic/legacy/`, with `scripts/synthetic_continuation.py` as the command entry point. Current independent C160 training is documented in [README_SYNTHETIC.md](../README_SYNTHETIC.md), with separate verification in [FRESH_SYNTHETIC_VERIFICATION.md](FRESH_SYNTHETIC_VERIFICATION.md).

## What was actually run

Reference integration: the previously supplied `pfn_ts_lab.zip` plus
`pfn_ts_ett_extension.zip`, extracted into an isolated directory. No user experiment
checkpoint or local server changes were assumed.

Environment: Linux x86_64; Python 3.13.5; PyTorch 2.10.0+cpu; NumPy 2.3.5.
`torch.cuda.is_available()` was false. This is NOT a verification of the user's
Python 3.12 / PyTorch 2.9.1 / CUDA environment.

- Combined base, ETT-extension and addon pytest suite: **47 passed, 1 skipped**.
- Addon-only suite: **10 passed, 1 skipped**.
- CLI Gaussian-process/LMC generation with two processes: 4 training and 2
  validation trajectories, length 256, 7 channels. Completed successfully.
- Shell syntax and Python imports/compilation checked.

Logs and JUnit results are included beside this document. `docs/ADDON_SHA256.json` is the original archive checksum manifest, retained as historical evidence; it is not a checksum inventory of the current consolidated source tree.

## Covered by the tests

- Deterministic synthetic generation, configurable channel count and trajectory length.
- Train/validation simulation identities separated before creating any windows.
- Forecast episodes stay within a single simulation and use one consistent channel subset.
- Future targets are separated from `ForecastInputs` and do not supply normalization statistics.
- Data-bank checksum tampering is rejected.
- Warm-start feature weights match the supplied parent; the parent is not mislabeled as B1.
- Frozen backbone parameter/buffer state remains unchanged in the tested training path.
- Gradients reach the feature generator through a frozen, differentiable debug backbone.
- Real/synthetic update allocation and inherited real-data provenance.
- Continued-training checkpoint save/load and bitwise matching interrupted/resumed training.
- Evaluation records the inherited source exposure; unseen-target model selection is rejected.

Training integration tests use a **debug ridge backbone and synthetic fixture CSVs**.
The debug backbone is NOT LimiX or a pretrained PFN. These tests verify plumbing,
not forecasting performance or a pretrained model's input-gradient behavior.

## Not verified here

- Actual LimiX-16M loading, GPU training, GPU memory use, speed or forecast accuracy.
- Full 2,048/128-series production bank generation (only the small CLI smoke was run).
- The complete authors' LMC generation script or reproduction of the published TimePFN corpus.
- Actual Arrow import: the corresponding test was **skipped because PyArrow is not installed**.
  The flattened channel-major schema was checked against the official TimePFN loader.
  Install PyArrow and rerun `python -m pytest -q tests/test_synthetic_extension.py`
  before using this path on a large source file.
- Fresh synthetic-only pretraining or partial/full backbone fine-tuning: these are deliberately
  outside this addon. The runner requires an existing frozen parent checkpoint.
- Other user modifications to the base project not included in the supplied archives.

## Reproduction terminology

The bundled generator is an independent, **TimePFN-inspired LMC pilot**, not an exact
reproduction. Its prior amplitude normalization, Weibull/Dirichlet pilot parameters,
channel count, simulation length, data volume and training schedule differ. See
[SYNTHETIC_CONTINUATION.md](SYNTHETIC_CONTINUATION.md) and [SYNTHETIC_SOURCES.md](SYNTHETIC_SOURCES.md).

The official-Arrow importer is a separate path; it does not make the pilot generator
identical to the authors' generator. Row-level split checks cannot detect undocumented
latent paths reused across multiple upstream rows; those must be grouped before splitting.
