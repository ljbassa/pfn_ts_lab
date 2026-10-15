#!/usr/bin/env python
"""Explicit legacy real-parent continuation; existing checkpoint formats supported."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from pfn_ts.synthetic.legacy.cli import main

if __name__ == '__main__':
    main()
