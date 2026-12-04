"""Run GIFT-Eval, TIME, or fev-bench with an existing PFN-TS checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .predictor import PFNForecaster


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('benchmark', choices=('gift', 'time', 'fev'))
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--context-length', type=int, default=96)
    parser.add_argument('--task-chunk-size', type=int, default=1)
    parser.add_argument('--all-missing', choices=('reject', 'zero'), default='reject',
                        help='Policy for a context channel with no observed values; zero matches the earlier full benchmark runs')
    parser.add_argument('--dataset', action='append', dest='datasets', help='Official dataset name; may be repeated')
    parser.add_argument('--term', action='append', dest='terms', choices=('short', 'medium', 'long'))
    parser.add_argument('--full', action='store_true', help='Select all official benchmark tasks')
    parser.add_argument('--max-items', type=int, help='Limit forecast instances per GIFT/TIME task')
    parser.add_argument('--max-windows', type=int, help='Limit fev windows per task')
    parser.add_argument('--dataset-root', type=Path, help='GIFT/TIME data directory')
    parser.add_argument('--download', action='store_true', help='Download selected GIFT/TIME datasets')
    args = parser.parse_args()
    if args.benchmark == 'fev' and (args.terms or args.max_items is not None or args.dataset_root or args.download):
        parser.error('fev does not use --term, --max-items, --dataset-root or --download')
    if args.benchmark != 'fev' and args.max_windows is not None:
        parser.error('--max-windows is only supported by fev')
    if args.full and args.datasets:
        parser.error('--full cannot be combined with --dataset')
    if args.full and args.benchmark == 'gift' and args.terms:
        parser.error('GIFT --full already selects every official term; omit --term')
    forecaster = PFNForecaster(args.checkpoint, device=args.device,
                               context_length=args.context_length, task_chunk_size=args.task_chunk_size,
                               all_missing=args.all_missing)
    common = dict(output_dir=args.output_dir, datasets=args.datasets, full=args.full)
    if args.benchmark == 'gift':
        from .gift_eval import run_gift_eval
        result = run_gift_eval(forecaster, **common, terms=args.terms or ('short',),
                               dataset_root=args.dataset_root, max_items=args.max_items, download=args.download)
    elif args.benchmark == 'time':
        from .time_bench import run_time_bench
        result = run_time_bench(forecaster, **common, terms=args.terms,
                                dataset_root=args.dataset_root, max_items=args.max_items, download=args.download)
    else:
        from .fev_bench import run_fev_bench
        result = run_fev_bench(forecaster, **common, max_windows=args.max_windows)
    forecaster.verify_unchanged()
    print(json.dumps({'benchmark': args.benchmark, 'status': result['status'],
                      'output_dir': str(args.output_dir),
                      'complete_benchmark': result.get('complete_benchmark'),
                      'complete_task_coverage': result.get('complete_task_coverage')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
