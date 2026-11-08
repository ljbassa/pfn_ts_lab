"""Bounded random-input memory probes; no training corpus or saved model is used.

Run from the repository root with the existing pfn-ts environment.  The GPU may
be shared: the 10% allocator cap and 20 GiB free guard limit this disposable probe.
Wall-clock timings include contention and are not throughput benchmarks.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import subprocess
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from pfn_ts.data.episodes import EpisodeBatch, ForecastInputs
from pfn_ts.engine.repro import seed_all
from pfn_ts.model import TemporalPFN
from pfn_ts.synthetic.config import _read
from pfn_ts.synthetic.optimization import profile_full_update


GIB = 1024 ** 3


def gpu_snapshot():
    free, total = torch.cuda.mem_get_info(0)
    result = {'free_bytes': free, 'total_bytes': total,
              'probe_allocated_bytes': torch.cuda.memory_allocated(0),
              'probe_reserved_bytes': torch.cuda.memory_reserved(0)}
    for key, query in [
        ('gpu', '--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu'),
        ('processes', '--query-compute-apps=pid,process_name,used_gpu_memory'),
    ]:
        result[key] = subprocess.check_output(
            ['nvidia-smi', query, '--format=csv,noheader'], text=True).strip().splitlines()
    return result


def probe(base, *, name, batch_size, channels, backend, target_chunk_size):
    before = gpu_snapshot()
    if before['free_bytes'] < 20 * GIB:
        return {'name': name, 'status': 'skipped_low_free_memory', 'before': before}
    cfg = deepcopy(base)
    cfg['module'].update(d_model=64, n_heads=4, n_layers=1,
                         features_per_variable=4, dropout=0.0)
    cfg['policy'].update(feature_mode='trainable', mode='full' if backend == 'mlp' else 'frozen',
                         pfn_lr=1e-4)
    cfg['training'].update(lr=1e-4, batch_size=batch_size, target_chunk_size=target_chunk_size)
    cfg['backbone'].update(name=backend, task_chunk_size=target_chunk_size,
                         mlp_hidden_dims=[128, 128], mlp_dropout=0.0,
                         checkpoint_tasks=False if backend == 'mlp' else True)
    cfg['data'].update(lookback=96, horizon=96, channels=channels)
    model = optimizer = batch = None
    result = {'name': name, 'batch_size': batch_size, 'channels': channels,
              'lookback': 96, 'horizon': 96, 'target_chunk_size': target_chunk_size,
              'feature_mode': 'trainable', 'backbone': backend,
              'backbone_mode': cfg['policy']['mode'], 'before': before}
    try:
        seed_all(20261021, deterministic=True)
        model = TemporalPFN(cfg).to('cuda:0').float()
        optimizer = torch.optim.AdamW(model.optimizer_groups(), weight_decay=1e-4)
        context = torch.randn(batch_size, 96, channels, device='cuda:0')
        future = torch.randn(batch_size, 96, channels, device='cuda:0')
        times = torch.arange(192, device='cuda:0', dtype=torch.float64)[None].expand(batch_size, -1)
        batch = EpisodeBatch(ForecastInputs(context, times[:, :96], times[:, 96:]),
                             future, torch.arange(batch_size, device='cuda:0'))
        report = profile_full_update(model, batch, target_chunk_size=target_chunk_size,
                                     optimizer=optimizer, grad_clip=1.0,
                                     require_full_profile=False)
        gradients = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        report['all_present_gradients_finite'] = all(bool(torch.isfinite(g).all()) for g in gradients)
        report['trainable_parameter_tensors_with_gradient'] = len(gradients)
        report['all_model_parameters_finite_after_update'] = all(
            bool(torch.isfinite(p).all()) for p in model.parameters())
        assert report['all_present_gradients_finite']
        assert report['all_model_parameters_finite_after_update']
        assert report['feature_generator_state_changed']
        assert report['backbone_state_changed'] == (backend == 'mlp')
        assert report['frozen_state_unchanged']
        result.update(status='passed', update=report, after_update=gpu_snapshot())
    except torch.cuda.OutOfMemoryError as exc:
        result.update(status='allocator_cap_oom', error=str(exc))
    finally:
        optimizer = model = batch = None
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    result['after_cleanup'] = gpu_snapshot()
    print(json.dumps({key: value for key, value in result.items()
                      if key not in {'before', 'after_update', 'after_cleanup', 'update'}}, ensure_ascii=False), flush=True)
    if result['status'] == 'passed':
        print(json.dumps({key: result['update'][key] for key in [
            'loss', 'runtime_seconds', 'peak_gpu_allocated_bytes', 'peak_gpu_reserved_bytes',
            'feature_generator_state_changed', 'backbone_state_changed',
            'all_present_gradients_finite', 'all_model_parameters_finite_after_update',
        ]}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='artifacts/mixed_mlp_pfn_profile.json')
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite existing report: {out}')
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.10, device=0)
    base = _read('configs/experiment/synthetic_full160.yaml')
    # These historical probes measure the original nine-dimensional frontend.
    base['module']['time_feature_mode'] = 'relative'
    report = {
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'One disposable random-input FP32 AdamW update per case; no corpus/checkpoint mutation',
        'timing_note': 'Shared GPU already at 100% utilization; timings are contention-dependent, not benchmarks',
        'allocator_fraction_cap': 0.10, 'minimum_free_bytes_before_case': 20 * GIB,
        'module': {'d_model': 64, 'n_heads': 4, 'n_layers': 1, 'features_per_variable': 4},
        'mlp_hidden_dims': [128, 128], 'cases': [],
    }
    for batch_size in [4, 2, 1]:
        case = probe(base, name=f'mlp_c160_b{batch_size}', batch_size=batch_size,
                     channels=160, backend='mlp', target_chunk_size=1)
        report['cases'].append(case)
        if case['status'] != 'allocator_cap_oom':
            break
    report['cases'].append(probe(base, name='frozen_limix_front_train_c40_b1_chunk1',
                                batch_size=1, channels=40, backend='limix', target_chunk_size=1))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x') as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    print(out, flush=True)


if __name__ == '__main__':
    main()
