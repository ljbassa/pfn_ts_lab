#!/usr/bin/env python3
"""Prepare Causilo 1.5 for the existing pfn-ts environment, outside site-packages."""
import argparse
from hashlib import file_digest
from importlib.metadata import distributions
from pathlib import Path
from shutil import copyfileobj
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import yaml


ROOT = Path(__file__).resolve().parents[1]
REVISION = '4ca2275bae85014a19422e8c18fcf8f24c5c14e1'
BASE = f'https://huggingface.co/nums-ai/causilo-1.5/resolve/{REVISION}/regressor'
VENDOR = ROOT / 'vendor' / 'causilo15'
PACKAGES = {'causilo': '1.5.1', 'psutil': '7.2.2', 'safetensors': '0.8.0'}


def ensure_packages(check_only):
    # Upstream's estimator pins a newer torch. Use only the tested native
    # blocks with the lab's torch, and never change the shared environment.
    if not VENDOR.exists() and not check_only:
        VENDOR.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=VENDOR.parent) as tmp:
            target = Path(tmp) / 'packages'
            subprocess.run([sys.executable, '-m', 'pip', 'install', '--target', str(target),
                            '--only-binary=:all:', '--no-deps',
                            *(f'{k}=={v}' for k, v in PACKAGES.items())], check=True)
            target.rename(VENDOR)
    installed = {dist.name: dist.version for dist in distributions(path=[str(VENDOR)])}
    for name, version in PACKAGES.items():
        if installed.get(name) != version:
            raise SystemExit(f'Expected {name}=={version} in {VENDOR}. Check the vendor directory.')


def verify(path, expected):
    with path.open('rb') as source:
        if file_digest(source, 'sha256').hexdigest() != expected:
            raise SystemExit(f'Unexpected SHA256 for {path}')


def ensure_file(path, expected, check_only):
    if path.is_file() or check_only:
        verify(path, expected)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        candidate = Path(tmp) / path.name
        with urlopen(f'{BASE}/{path.name}', timeout=120) as response, candidate.open('wb') as out:
            copyfileobj(response, out, 1024 * 1024)
        verify(candidate, expected)
        candidate.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true', help='verify local files offline')
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / 'configs/backbone/causilo15.yaml').read_text())['backbone']
    ensure_packages(args.check_only)
    for key in ('config', 'checkpoint'):
        ensure_file(ROOT / cfg[key + '_path'], cfg[key + '_sha256'], args.check_only)
    print('Verified Causilo 1.5 regression weights and package versions.')
    print('Run from the repository root with export PYTHONPATH="$PWD/vendor/causilo15:${PYTHONPATH:-}"')


if __name__ == '__main__':
    main()
