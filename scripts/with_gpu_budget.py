#!/usr/bin/env python
"""Run a Python entry point with a per-process CUDA allocator limit and free-memory check."""
import argparse
from pathlib import Path
import runpy
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--max-gib', type=float, default=14.0)
    parser.add_argument('--reserve-gib', type=float, default=8.0)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command or not Path(command[0]).is_file():
        parser.error('Provide an existing Python script after --')
    import math
    if (not math.isfinite(args.max_gib) or args.max_gib <= 0 or
            not math.isfinite(args.reserve_gib) or args.reserve_gib < 0):
        parser.error('GPU budget must be positive and reserve must be nonnegative')
    import torch
    device = torch.device(args.device)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable')
        index = device.index if device.index is not None else torch.cuda.current_device()
        torch.cuda.set_device(index)
        free, total = torch.cuda.mem_get_info(index)
        limit = args.max_gib * 2**30
        if limit > total or free < limit + args.reserve_gib * 2**30:
            raise RuntimeError(f'GPU has {free/2**30:.2f} GiB free; require '
                               f'{args.max_gib:.2f} GiB budget + {args.reserve_gib:.2f} GiB reserve')
        torch.cuda.set_per_process_memory_fraction(limit/total, index)
        print(f'GPU budget: {args.max_gib:g} GiB PyTorch allocator; '
              f'{free/2**30:.2f} GiB currently free', flush=True)
    sys.argv = command
    sys.path.insert(0, str(Path(command[0]).resolve().parent))
    runpy.run_path(command[0], run_name='__main__')


if __name__ == '__main__':
    main()
