#!/usr/bin/env bash
# Prepare C20/40/80/160 banks with an explicitly selected experimental prior.
# 0.1/5.0/1.5/3.5 are researcher choices, not verified TimePFN author defaults.
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: bash scripts/prepare_timepfn_data.sh [--check] [--channels 20|40|80|160] [--workers N] [--raw-root DIRECTORY]

Generate four complete Arrow sources, import both banks, and audit them.
  --check              Validate dependencies, source, parameters and destinations
                       without generating data or writing a corpus.
  --workers N          Number of CPU generator processes (positive integer; default: 1).
  --channels C         Generate all channels at width 20, 40, 80 or 160 (default: 160).
  --raw-root DIRECTORY Use a new raw-output directory (relative to repository root).
                       C160 default: assets/synthetic/raw/experiment_recipe_v1
                       Other C: assets/synthetic/raw/experiment_recipe_full${C}_v1
  --help               Show this help.

Final destinations: assets/synthetic/timepfn_train
                    assets/synthetic/timepfn_validation
With C=20/40/80:     assets/synthetic/timepfn${C}_train
                    assets/synthetic/timepfn${C}_validation
Existing output files/directories are never overwritten or removed. After an
interrupted run, preserve its files and select a new --raw-root for a retry.

Experimental defaults (not verified author values):
  TIMEPFN_DIRICHLET_MIN=0.1  TIMEPFN_DIRICHLET_MAX=5.0
  TIMEPFN_WEIBULL_SHAPE=1.5  TIMEPFN_WEIBULL_SCALE=3.5
Set these environment variables explicitly to choose a different prior.
Generation uses the CPU in timepfn-generator; import/audit use pfn-ts.
USAGE
}

fail() {
  printf 'Error: %s\n' "$*" >&2
  exit 1
}

task_repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$task_repo_root"
task_raw_root=''
task_check_only=false
task_workers='1'
task_channels='160'
while (($#)); do
  case "$1" in
    --check) task_check_only=true; shift ;;
    --workers)
      (($# >= 2)) && [[ -n "$2" && "$2" != --* ]] || fail '--workers needs a positive integer.'
      task_workers="$2"
      shift 2
      ;;
    --channels)
      (($# >= 2)) && [[ "$2" == 20 || "$2" == 40 || "$2" == 80 || "$2" == 160 ]] || fail '--channels must be 20, 40, 80 or 160.'
      task_channels="$2"
      shift 2
      ;;
    --raw-root)
      (($# >= 2)) && [[ -n "$2" && "$2" != --* ]] || fail '--raw-root needs a directory.'
      task_raw_root="$2"
      shift 2
      ;;
    --help|-h) usage; exit 0 ;;
    *) fail "Unknown argument: $1 (use --help)." ;;
  esac
done

command -v conda >/dev/null || fail 'Conda is unavailable. Open a shell with Conda initialized.'
command -v git >/dev/null || fail 'Git is required to verify the pinned official source.'

# Limit BLAS threads per worker to avoid oversubscribing parallel GP processes.
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$task_repo_root/src${PYTHONPATH:+:$PYTHONPATH}"
export TIMEPFN_DIRICHLET_MIN="${TIMEPFN_DIRICHLET_MIN:-0.1}"
export TIMEPFN_DIRICHLET_MAX="${TIMEPFN_DIRICHLET_MAX:-5.0}"
export TIMEPFN_WEIBULL_SHAPE="${TIMEPFN_WEIBULL_SHAPE:-1.5}"
export TIMEPFN_WEIBULL_SCALE="${TIMEPFN_WEIBULL_SCALE:-3.5}"

generator_python() {
  conda run --no-capture-output -n timepfn-generator python -u "$@"
}

training_python() {
  conda run --no-capture-output -n pfn-ts python -u "$@"
}

task_source='vendor/timepfn_pinned'
task_train='assets/synthetic/timepfn_train'
task_validation='assets/synthetic/timepfn_validation'
task_config='configs/experiment/synthetic_full160.yaml'
if [[ "$task_channels" != 160 ]]; then
  task_raw_root="${task_raw_root:-assets/synthetic/raw/experiment_recipe_full${task_channels}_v1}"
  task_train="assets/synthetic/timepfn${task_channels}_train"
  task_validation="assets/synthetic/timepfn${task_channels}_validation"
  task_config="configs/experiment/synthetic_full${task_channels}.yaml"
else
  task_raw_root="${task_raw_root:-assets/synthetic/raw/experiment_recipe_v1}"
fi

# Validate everything before creating outputs or acquiring a missing source.
if ! generator_python - "$task_source" "$task_raw_root" "$task_train" "$task_validation" "$task_check_only" "$task_workers" <<'PY'
import math
import os
from pathlib import Path
import sys

import gluonts
import joblib
import numpy
import pandas
import pyarrow
import scipy
import sklearn
import torch
import tqdm
import yaml

from pfn_ts.synthetic.official import _load_generator, verify_numerical_backend, verify_source

backend = verify_numerical_backend()
print(f'Numerical backend verified: NumPy {backend["numpy_version"]}, {backend["blas_libraries"]}')

source, raw, train, val = map(Path, sys.argv[1:5])
check_only = sys.argv[5] == 'true'
if not sys.argv[6].isdecimal() or int(sys.argv[6]) < 1:
    raise ValueError('--workers must be a positive integer.')
workers = int(sys.argv[6])
names = ('TIMEPFN_DIRICHLET_MIN', 'TIMEPFN_DIRICHLET_MAX',
         'TIMEPFN_WEIBULL_SHAPE', 'TIMEPFN_WEIBULL_SCALE')
values = [float(os.environ[name]) for name in names]
if any(not math.isfinite(value) or value <= 0 for value in values) or values[1] < values[0]:
    raise ValueError('All experimental parameters must be positive and finite; Dirichlet max must be >= min.')
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    if int(os.environ[name]) < 1:
        raise ValueError(f'{name} must be a positive integer.')
for destination in (train, val):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f'{destination} already exists; this helper preserves existing banks.')
if raw.exists() and not raw.is_dir():
    raise NotADirectoryError(raw)
planned = [raw / name for name in ('train_recipe.json', 'val_recipe.json')]
for stem in ('train_correlated', 'train_independent', 'val_correlated', 'val_independent'):
    arrow = raw / f'{stem}.arrow'
    planned.extend((arrow, Path(str(arrow) + '.manifest.json'), Path(str(arrow) + '.realizations.jsonl')))
for destination in planned:
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f'{destination} already exists, possibly incomplete; preserve it and choose a new --raw-root.')
if source.exists():
    audit = verify_source(source)
    # Import both official modules without drawing any GP samples.
    _load_generator(source, 'correlated')
    _load_generator(source, 'independent')
    print(f'Generator environment and source verified: {audit["source_revision"]}')
elif check_only:
    raise FileNotFoundError('Pinned source is missing. Run: conda run -n timepfn-generator python scripts/synthetic_experiments.py official-source --out vendor/timepfn_pinned')
else:
    print('Generator environment verified; execution will acquire the pinned source.')
print('Selected experimental parameters (author defaults unverified):', dict(zip(names, values)))
print(f'CPU generator workers: {workers}')
PY
then
  fail 'Generator preflight failed. If dependencies are missing, run: conda env update -n timepfn-generator -f environment-timepfn-generator.yml'
fi

if ! training_python - "$task_config" <<'PY'
import sys
import pyarrow
import torch
import yaml
from pfn_ts.synthetic.cli import build_parser
from pfn_ts.synthetic.config import load_config, validate_config

parser = build_parser()
parser.parse_args(['check-config', '--config', sys.argv[1]])
validate_config(load_config(sys.argv[1]))
print(f'Training environment, canonical CLI and {sys.argv[1]} verified.')
PY
then
  fail 'Import environment preflight failed. Check pfn-ts; for missing PyArrow run: conda run -n pfn-ts python -m pip install "pyarrow>=18,<25"'
fi

printf 'Plan: CPU generation, workers=%s, L=1024, C=%s, max-kernels=5\n' "$task_workers" "$task_channels"
printf 'Train: 15000 correlated / 20000 independent base GP rows\n'
printf 'Validation: 256 correlated / 500 independent base GP rows\n'
printf 'Raw output: %s\nFinal banks: %s and %s\n' "$task_raw_root" "$task_train" "$task_validation"
printf 'CPU thread limits: OpenBLAS=%s OMP=%s MKL=%s\n' "$OPENBLAS_NUM_THREADS" "$OMP_NUM_THREADS" "$MKL_NUM_THREADS"
if "$task_check_only"; then
  printf 'Preflight passed. No GP generation, Arrow output or corpus write was performed.\n'
  exit 0
fi

if [[ ! -e "$task_source" ]]; then
  generator_python scripts/synthetic_experiments.py official-source --out "$task_source"
fi

task_lmc_args=(
  --dirichlet-min "$TIMEPFN_DIRICHLET_MIN" --dirichlet-max "$TIMEPFN_DIRICHLET_MAX"
  --weibull-shape "$TIMEPFN_WEIBULL_SHAPE" --weibull-scale "$TIMEPFN_WEIBULL_SCALE"
)

printf 'Stage 1/7: generate train correlated with %s workers. This CPU task can take a long time.\n' "$task_workers"
generator_python scripts/synthetic_experiments.py official-generate \
  --source "$task_source" --out "$task_raw_root/train_correlated.arrow" \
  --family correlated --purpose train --num-series 15000 --channels "$task_channels" --length 1024 --max-kernels 5 --workers "$task_workers" \
  --seed 310001 --namespace timepfn-train "${task_lmc_args[@]}"
printf 'Stage 2/7: generate train independent with %s workers.\n' "$task_workers"
generator_python scripts/synthetic_experiments.py official-generate \
  --source "$task_source" --out "$task_raw_root/train_independent.arrow" \
  --family independent --purpose train --num-series 20000 --channels "$task_channels" --length 1024 --max-kernels 5 --workers "$task_workers" \
  --seed 310002 --namespace timepfn-train
printf 'Stage 3/7: generate validation correlated with %s workers.\n' "$task_workers"
generator_python scripts/synthetic_experiments.py official-generate \
  --source "$task_source" --out "$task_raw_root/val_correlated.arrow" \
  --family correlated --purpose validation --num-series 256 --channels "$task_channels" --length 1024 --max-kernels 5 --workers "$task_workers" \
  --seed 910101 --namespace timepfn-validation "${task_lmc_args[@]}"
printf 'Stage 4/7: generate validation independent with %s workers.\n' "$task_workers"
generator_python scripts/synthetic_experiments.py official-generate \
  --source "$task_source" --out "$task_raw_root/val_independent.arrow" \
  --family independent --purpose validation --num-series 500 --channels "$task_channels" --length 1024 --max-kernels 5 --workers "$task_workers" \
  --seed 910102 --namespace timepfn-validation

# Derive recipe metadata from completed source sidecars, including the actual
# constants, seeds, source revision and row counts used by the generator.
training_python - "$task_raw_root" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
for prefix, purpose, namespace in (('train', 'train', 'timepfn-train'),
                                   ('val', 'validation', 'timepfn-validation')):
    sources = {}
    for family in ('correlated', 'independent'):
        path = root / f'{prefix}_{family}.arrow'
        manifest = json.loads(Path(str(path) + '.manifest.json').read_text())
        if (manifest['family'], manifest['purpose'], manifest['namespace']) != (family, purpose, namespace):
            raise ValueError(f'Unexpected generation identity: {path}')
        sources[family] = dict(source_file=str(path), source_revision=manifest['source_revision'],
                               seed=manifest['seed'], namespace=manifest['namespace'],
                               purpose=manifest['purpose'], recipe=manifest['recipe'],
                               sha256=manifest['sha256'])
    revisions = {source['source_revision'] for source in sources.values()}
    if len(revisions) != 1:
        raise ValueError('Generation source revisions differ.')
    recipe = {
        'expected_rows': {family: source['recipe']['num_series'] for family, source in sources.items()},
        'source_revision': revisions.pop(),
        'recipe_choice': 'Explicit experimental LMC values; author constants unverified',
        'exact_author_recipe_verified': False,
        'generation': sources,
        'crop_stride': {'correlated': 8, 'independent': 1},
        'time_mapping': 'synthetic integer sample index maps to elapsed hours at step_hours=1; query horizon does not change scale',
    }
    with (root / f'{prefix}_recipe.json').open('x') as stream:
        json.dump(recipe, stream, indent=2)
        stream.write('\n')
PY

printf 'Stage 5/7: import complete training bank.\n'
training_python scripts/synthetic_experiments.py import-corpus \
  --correlated "$task_raw_root/train_correlated.arrow" \
  --independent "$task_raw_root/train_independent.arrow" \
  --out "$task_train" --origin official_generator_regenerated \
  --namespace timepfn-train --purpose train --recipe "$task_raw_root/train_recipe.json" --channels "$task_channels" --time-step-hours 1
printf 'Stage 6/7: import separate validation bank.\n'
training_python scripts/synthetic_experiments.py import-corpus \
  --correlated "$task_raw_root/val_correlated.arrow" \
  --independent "$task_raw_root/val_independent.arrow" \
  --out "$task_validation" --origin official_generator_regenerated \
  --namespace timepfn-validation --purpose validation --recipe "$task_raw_root/val_recipe.json" --channels "$task_channels" --time-step-hours 1
printf 'Stage 7/7: audit training/validation identities and inventories.\n'
training_python scripts/synthetic_experiments.py corpus-audit \
  --train "$task_train" --val "$task_validation" --lookback 96 --horizon 96
printf 'Data preparation complete: %s/manifest.json and %s/manifest.json\n' "$task_train" "$task_validation"
