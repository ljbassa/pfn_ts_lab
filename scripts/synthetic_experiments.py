#!/usr/bin/env python
"""Canonical full160 synthetic-only entry point, with fresh temporal initialization."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from pfn_ts.synthetic.cli import main

if __name__ == '__main__':
    main()
