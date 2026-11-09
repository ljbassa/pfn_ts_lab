"""Bounded evaluation batching check on validation inputs, with fixed weights."""
from pathlib import Path
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import torch
from pfn_ts.synthetic.checkpoints import load_model
from pfn_ts.multidata.data import read_table
from pfn_ts.data.episodes import EpisodeDataset, collate_episodes
from pfn_ts.engine.repro import atomic_json, state_digest


def main():
    torch.set_num_threads(2)
    out = ROOT / 'artifacts/context512_eval_probe_20261022.json'
    if out.exists():
        raise FileExistsError(out)
    model, saved, cfg = load_model(ROOT / 'runs/synthetic/full40_pfn_only/best.pt', 'cuda:0')
    before = state_digest(model)
    report = dict(checkpoint='runs/synthetic/full40_pfn_only/best.pt',
                  update=saved['global_update'], train_lookback=cfg['data']['lookback'],
                  eval_lookback=512, horizon=96, split='val',
                  purpose='Execution timing and numerical equivalence only; no model selection or fitting',
                  max_train_standardized_difference_tolerance=1e-4, cases=[])
    for name in ('ETTh1', 'ETTh2'):
        table = read_table(name, ROOT / 'assets/data', lookback=512, horizon=96,
                           time_feature_mode=cfg['module'].get('time_feature_mode','relative'),
                           calendar_timezone=cfg['data'].get('calendar_timezone'))
        ds = EpisodeDataset(table, 'val')
        indices = [round(i * (len(ds)-1) / 7) for i in range(8)]
        items = [ds[i] for i in indices]
        reference = None
        for batch_size, chunk in ((1, 1), (1, 7), (2, 14), (4, 28)):
            model.chunk = chunk
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            # Warm up the execution shape before timing.
            with torch.no_grad():
                model(collate_episodes(items[:batch_size]).to('cuda:0').inputs)
                torch.cuda.synchronize()
                started = time.perf_counter()
                predictions = []
                for start in range(0, len(items), batch_size):
                    batch = collate_episodes(items[start:start+batch_size]).to('cuda:0')
                    predictions.append(model(batch.inputs).cpu())
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            prediction = torch.cat(predictions)
            if reference is None:
                reference = prediction
            difference = (prediction-reference).double() / table.train_std.double()[None,None,:]
            maximum = difference.abs().max().item()
            row = dict(dataset=name, batch_size=batch_size, task_chunk_size=chunk,
                       origins=[int(item.origins) for item in items],
                       seconds=elapsed, seconds_per_origin=elapsed/len(items),
                       peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                       peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                       max_train_standardized_difference=maximum,
                       rms_train_standardized_difference=difference.square().mean().sqrt().item(),
                       passed=maximum <= 1e-4)
            report['cases'].append(row)
            atomic_json(out, report)
            print(json.dumps(row), flush=True)
    report['model_state_unchanged'] = before == state_digest(model)
    if not report['model_state_unchanged']:
        raise RuntimeError('Evaluation changed model state')
    atomic_json(out, report)


if __name__ == '__main__':
    main()
