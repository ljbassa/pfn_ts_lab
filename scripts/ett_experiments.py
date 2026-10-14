#!/usr/bin/env python
"""Run from existing pfn_ts_lab root; added source path is explicit."""
from pathlib import Path
import sys
root=Path(__file__).resolve().parents[1]
if not (root/'src/pfn_ts/model.py').exists():
    raise SystemExit('Unzip this ADDITIVE extension inside the existing pfn_ts_lab directory first.')
sys.path.insert(0,str(root/'src'))
from pfn_ts.multidata.cli import main
if __name__=='__main__':main()
