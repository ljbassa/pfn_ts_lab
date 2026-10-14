#!/usr/bin/env bash
set -euo pipefail
# Keep packages in ~/.local from satisfying this environment's dependencies.
export PYTHONNOUSERSITE=1
cd "$(dirname "$0")/.."
FLAVOR="${1:-cu126}"
case "$FLAVOR" in cu126|cu128|cu130|cpu) ;; *) echo "Usage: bash scripts/install.sh [cu126|cu128|cu130|cpu]"; exit 2;; esac
python - <<'PYCODE'
import sys
if sys.version_info[:2] != (3,12):
    raise SystemExit('Use a NEW Python 3.12 environment (conda env create -f environment.yml).')
PYCODE
python -m pip install --upgrade pip setuptools wheel
python -m pip install 'torch==2.9.1' --index-url "https://download.pytorch.org/whl/${FLAVOR}"
python -m pip install -r requirements-tested-range.txt
python -m pip install --no-deps -e .
python -m pip check
mkdir -p artifacts
python -m pip freeze > artifacts/pip-freeze.txt
python - <<'PYCODE'
from pfn_ts.engine.repro import atomic_json, environment_info
atomic_json('artifacts/environment.json', environment_info())
PYCODE
python -m pytest -q
echo "Core environment ready. Next: download_data.py, bootstrap_limix.py, then pfn-ts smoke."
