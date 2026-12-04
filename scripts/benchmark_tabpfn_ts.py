"""Run one selected official benchmark task with the local TabPFN-TS."""
import argparse
from pathlib import Path
from pfn_ts.benchmarks.tabpfn_predictor import TabPFNTSForecaster

p = argparse.ArgumentParser()
p.add_argument('benchmark', choices=['gift','time','fev'])
p.add_argument('--dataset', required=True)
p.add_argument('--term', choices=['short','medium','long'], default='short')
p.add_argument('--output-dir', type=Path, required=True)
p.add_argument('--device', default='cpu')
p.add_argument('--limit', type=int)
p.add_argument('--dataset-root', type=Path)
p.add_argument('--download', action='store_true')
a = p.parse_args()
f = TabPFNTSForecaster(device=a.device)
if a.benchmark == 'gift':
    from pfn_ts.benchmarks.gift_eval import run_gift_eval
    result = run_gift_eval(f, output_dir=a.output_dir, datasets=[a.dataset], terms=[a.term], dataset_root=a.dataset_root, max_items=a.limit, download=a.download, model_name='TabPFN-TS')
elif a.benchmark == 'time':
    from pfn_ts.benchmarks.time_bench import run_time_bench
    result = run_time_bench(f, output_dir=a.output_dir, datasets=[a.dataset], terms=[a.term], dataset_root=a.dataset_root, max_items=a.limit, download=a.download, model_name='TabPFN-TS')
else:
    from pfn_ts.benchmarks.fev_bench import run_fev_bench
    result = run_fev_bench(f, output_dir=a.output_dir, datasets=[a.dataset], max_windows=a.limit, model_name='TabPFN-TS')
f.verify_unchanged()
print(result['status'], flush=True)
