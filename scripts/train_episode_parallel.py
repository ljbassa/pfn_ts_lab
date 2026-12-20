#!/usr/bin/env python
"""Launch under torchrun with one process per visible GPU."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from pfn_ts.synthetic.config import load_config
from pfn_ts.synthetic.episode_parallel import train


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--validation-manifest', required=True, type=Path)
    parser.add_argument('--share-gpu', action='store_true',
                        help='Keep two independent ranks on one GPU with CPU Gloo reduction')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--set', action='append', default=[])
    args = parser.parse_args()
    train(load_config(args.config, args.set), args.run, args.validation_manifest, args.resume, share_gpu=args.share_gpu)
