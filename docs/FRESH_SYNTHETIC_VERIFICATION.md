# Fresh full160 verification and scope

The canonical `src/pfn_ts/synthetic/` entry point initializes this repository's temporal generator from configuration and seed and loads only the original pretrained tabular PFN. The old real-only, mixed and real-parent continuation checkpoint formats and loaders are retained in `src/pfn_ts/synthetic/legacy/`, exposed by `scripts/synthetic_continuation.py`. Existing experiment directories were not changed by this implementation.

## Changed files

- `src/pfn_ts/synthetic/{__init__,config,corpus,official,optimization,validation,checkpoints,runner,evaluator,cli}.py`: independent protocol/config/schema; official-source provenance and streaming storage; exhaustive resumable curriculum; fixed validation; all-target two-stage VJP; atomic fresh checkpoints; separate ETTh evaluation and commands.
- `configs/experiment/synthetic_full160.yaml`: L96/H96/C160, p4/d_psi9, frozen raw PFN, FP32, batch1/chunk1, 50,000 update example, accumulation and explicit validation/early stopping rules.
- `scripts/synthetic_experiments.py`: new entry point; no legacy parent argument.
- `tests/test_fresh_{corpus,optimization,runner,cli_eval}.py`: corpus/split/cursor, gradients, fresh lineage, update/selection/resume and evaluation tests.
- `README_SYNTHETIC.md`, `README.md`, `docs/TIMEPFN_OFFICIAL_SOURCE.md`, this report: commands, migration, source differences and measured evidence.
- `environment-timepfn-generator.yml`: isolated upstream generator dependencies; `pyproject.toml`: optional `synthetic-full` PyArrow dependency.

The feature model, temporal modules, LimiX adapter/native source and existing checkpoints were not changed. Package consolidation moved the legacy runner to `synthetic/legacy/`; its protocol remains unchanged. New training reads C from the actual batch, uses all C targets, and keeps P=d_psi+C*p for every target chunk. Data and evaluation schemas remain separate.

## Executed CPU verification

Full repository test command:

```bash
/tmp/pfn_ts_fresh_test_env/bin/python -m pytest -q \
  --junitxml=artifacts/fresh_full160_cpu_tests_20261014.xml
```

Final result: **140 passed in6.55seconds, zero skipped/failed/error tests**. The test environment was created with the existing `pfn-ts` Python and system site packages. PyArrow 24.0.0 was added as an optional import dependency; no upstream generator requirement set was applied to the existing LimiX environment. The XML artifact records the final test count/results, including legacy real/mixed/continuation regression tests. CPU corpus fixtures are explicitly `test_fixture`/smoke and retain 160 channels; they are not author or official-generator data.

Meaningful checks include all649 features/all160 targets, exact final chunk weighting, loss/every new-parameter gradient/one-update equivalence against deterministic monolithic fixtures, dropout RNG, accumulation weighting, context-only inputs/loss scale, fixed validation noise/distribution, GP/latent overlap rejection, immutable manifests, all four validation modes, strict real-CSV guard, true minimum/ties/min_delta/final validation, disabled stopping, interruption after a partially mutating optimizer step, and continuous versus resumed weights/RNG/sampler order. Explicit real-validation opt-out stores source bytes/statistics/origins identity and rejects changes on resume and during validation.

## Actual LimiX GPU diagnostic

Executed on 2026-10-14, isolated physical GPU5 (NVIDIA RTX A6000), with the original raw LimiX manifest, fresh temporal module seed0, diagnostic random context/targets, L96/H96/C160 and all649 features. No ETT checkpoint or CSV/statistics was used.

The diagnostic was run before the package consolidation using `scripts/fresh_synthetic_experiments.py` and `configs/experiment/synthetic_fresh_full160.yaml`. The equivalent current command uses the canonical names below; the measured artifact and its recorded original arguments are unchanged:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/jongboklee/.conda/envs/pfn-ts/bin/python scripts/synthetic_experiments.py profile \
  --config configs/experiment/synthetic_full160.yaml --device cuda:0 \
  --out artifacts/fresh_full160_cli_profile_20261014.json
```

| CLI diagnostic | Measured value |
|---|---:|
| Successful optimizer updates | 1 |
| Targets / target chunks | 160/160; 160 chunks of1 |
| Common input feature count | 649 for every chunk |
| Runtime, update including clipping; excludes setup | 120.9813 seconds |
| Peak GPU allocation | 18,151,202,304 bytes = 16.9046 GiB |
| Peak GPU reservation | 18,517,852,160 bytes = 17.2461 GiB |
| Target throughput | 1.3225 scalar target tasks/second |
| Forecast-element throughput | 126.9618 elements/second |
| Xc / Xq gradient norm | 22.0912 / 1.90338 |
| Frozen PFN digest unchanged | Yes |
| All25 new parameter tensors with finite/nonzero gradient | Yes |
| New temporal weights changed | Yes |
| Same parameter state outputs | C160,7,1,16; [1,96,C] |

See [`fresh_full160_cli_profile_20261014.json`](../artifacts/fresh_full160_cli_profile_20261014.json) for complete measurements and raw pretrained identity. A separate direct helper diagnostic measured120.7084seconds and16.9046GiB; [`fresh_full160_gpu_profile_20261014.json`](../artifacts/fresh_full160_gpu_profile_20261014.json) additionally records strict saved-state shape reloading, native chunk randomness and compact gradient comparisons.

Native P649 chunk randomness was checked on a separate C160/L16/H4 diagnostic with all160 tasks and chunk sizes1/7/16: maximum prediction difference4.1723e-6. This shorter audit is not the required96/96 update; the full96/96 update above is independent evidence. An optional full96/96 multi-task audit was stopped after the full update and shape checks completed because larger native task batches require substantially more memory.

The compact actual native gradient comparison measured maximum absolute parameter-gradient difference9.0122e-4, relative aggregate gradient L2 error1.2562e-4, and maximum SGD weight difference8.9407e-8. It passed explicitly recorded gradient atol1e-3/rtol1e-3 and weight atol1e-7/rtol1e-6. A stricter elementwise tolerance failed and is retained in the JSON; no claim of bit-identical native gradients is made. The deterministic CPU fixtures pass substantially tighter tolerances and establish the full-target VJP weighting/math.

Parameters/inputs are FP32 and AMP is disabled. The unchanged pinned native core explicitly casts its label-embedding intermediate to FP16; this upstream behavior is recorded, not silently called a fully FP32 internal graph. The inspected legacy native core also masks `y[eval_pos:]` along the task-batch axis. The new path explicitly refuses unsafe target/validation task chunks larger than lookback, keeps small default chunks and still includes all input channels/features/targets. It does not patch the native source used by existing jobs.

## Evidence unavailable at the 2026-10-14 diagnostic

The following list records the scope of the original diagnostic, not the current local corpus status. The subsequent generation/import and repository checks are recorded below.

- Author synthetic corpus acquisition: not performed; no verified synthetic-corpus download URL was invented.
- Official generator environment creation and GP/LMC realization generation: not performed. Verified source paths and isolated commands are provided.
- Official full corpus import/audit on real generated artifacts: not performed; streamed importer and guards were exercised on honestly labeled fixtures.
- Full50,000-update synthetic training and synthetic checkpoint selection: not started automatically.
- Final ETTh1/ETTh2 accuracy for an officially synthetic-trained checkpoint: not measured. Shape160→7 compatibility is not real-data performance generalization.

Official source commit `e11d5c2982b0e49b87873cbddcb7712641861268` and six actual files were read and byte/hash audited. The required LMC Dirichlet/Weibull author constants have no verified defaults, so the generator requires explicit values and reports `exact_author_recipe_verified=false`. The checked independent source defaults produce a different corpus-window ratio from the paper; the exact counts and chosen executable recipe are documented in [TIMEPFN_OFFICIAL_SOURCE](TIMEPFN_OFFICIAL_SOURCE.md).

At this diagnostic rate,50,000 updates alone are approximately70days on this one GPU, before validation and other work. This is a one-fixture estimate, not a completed full-training measurement. The default independent-first ordering has826,336 independent windows, so a50,000-update budget with batch1/accumulation1 does not yet reach correlated windows. The README provides an explicit budgeted curriculum override and records actual family exposure; retaining the full corpus does not imply every row/window was visited.

## 2026-10-15 repository publication checks

The local `experiment_recipe_parallel_v1` source manifests and imported banks now contain 15,000 correlated and 20,000 independent training rows, and 256 correlated and 500 independent validation rows. Generation used eight CPU workers and the explicit experimental LMC constants documented in the README. These are new official-generator realizations, not the authors' original corpus. The dated diagnostic JSON files above retain their original scope and have not been rewritten to claim later work.

The following CPU-only regression command passed **104 tests in 10.67 seconds** in the `pfn-ts` environment, with CUDA hidden and numerical-library threads limited to one:

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m pytest tests/test_fresh_corpus.py tests/test_fresh_optimization.py \
  tests/test_fresh_runner.py tests/test_fresh_cli_eval.py \
  tests/test_fresh_official_parallel.py tests/test_synthetic_extension.py \
  tests/test_ett_extension.py -q
```

Both CLI entry points imported successfully, the full160 configuration passed `check-config`, and both shell helpers passed `bash -n`. These publication checks did not launch GPU training. Large generated data and checkpoint artifacts are excluded from the source commit.
