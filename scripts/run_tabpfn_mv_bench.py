"""Evaluate local TabPFN-TS-MV with the project benchmark evaluators."""
import argparse
import json
from pathlib import Path
from pfn_ts.benchmarks.tabpfn_mv_predictor import TabPFNMVForecaster

p = argparse.ArgumentParser()
p.add_argument('benchmark', choices=['gift','time','fev'])
p.add_argument('--output-dir', type=Path, required=True)
p.add_argument('--dataset', action='append')
p.add_argument('--term', action='append')
p.add_argument('--dataset-root', type=Path)
p.add_argument('--max-items', type=int)
p.add_argument('--max-windows', type=int)
p.add_argument('--device', default='cpu')
p.add_argument('--download', action='store_true')
p.add_argument('--full', action='store_true')
a = p.parse_args()
f = TabPFNMVForecaster(device=a.device)
k = dict(output_dir=a.output_dir, datasets=a.dataset, full=a.full, model_name='tabpfn_ts_mv')
if a.benchmark == 'gift':
    from pfn_ts.benchmarks.gift_eval import run_gift_eval
    r = run_gift_eval(f, **k, dataset_root=a.dataset_root, terms=a.term or ('short',), max_items=a.max_items, download=a.download)
elif a.benchmark == 'time':
    from pfn_ts.benchmarks.time_bench import run_time_bench
    r = run_time_bench(f, **k, dataset_root=a.dataset_root, terms=a.term, max_items=a.max_items, download=a.download)
else:
    from pfn_ts.benchmarks.fev_bench import run_fev_bench
    r = run_fev_bench(f, **k, max_windows=a.max_windows)
f.verify_unchanged()
print(json.dumps({'status': r['status'], 'output_dir': str(a.output_dir)}))
