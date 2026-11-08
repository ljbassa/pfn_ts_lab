"""Additional bounded capacity probes; preserves the original profile report."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import time

import torch

from mixed_mlp_pfn_profile import GIB, gpu_snapshot, probe
from pfn_ts.data.episodes import EpisodeBatch, ForecastInputs
from pfn_ts.engine.repro import seed_all, state_digest
from pfn_ts.model import TemporalPFN
from pfn_ts.synthetic.config import _read
from pfn_ts.synthetic.optimization import full_target_backward


def mixed_cycle(base):
    before = gpu_snapshot()
    if before['free_bytes'] < 20 * GIB:
        return {'name': 'mlp_b16_balanced_five_channel_cycle',
                'status': 'skipped_low_free_memory', 'before': before}
    cfg = deepcopy(base)
    cfg['module'].update(d_model=64, n_heads=4, n_layers=1,
                         features_per_variable=4, dropout=0.0)
    cfg['policy'].update(feature_mode='trainable', mode='full', pfn_lr=1e-4)
    cfg['training'].update(lr=1e-4, batch_size=16, target_chunk_size=1)
    cfg['backbone'].update(name='mlp', task_chunk_size=1,
                         mlp_hidden_dims=[128, 128], mlp_dropout=0.0,
                         checkpoint_tasks=False)
    cfg['data'].update(lookback=96, horizon=96, channels=160)
    result = {'name': 'mlp_b16_balanced_five_channel_cycle',
              'batch_size': 16, 'channels': [10, 20, 40, 80, 160],
              'lookback': 96, 'horizon': 96, 'grad_accum_steps': 5,
              'optimizer_updates': 1, 'episodes_per_update': 80,
              'objective': 'equal weight mean of five per-C normalized MSE values',
              'before': before}
    model = optimizer = batches = gradients = None
    try:
        seed_all(20261021, deterministic=True)
        model = TemporalPFN(cfg).to('cuda:0').float().train()
        optimizer = torch.optim.AdamW(model.optimizer_groups(), weight_decay=1e-4)
        batches = []
        for channels in result['channels']:
            context = torch.randn(16, 96, channels, device='cuda:0')
            future = torch.randn(16, 96, channels, device='cuda:0')
            times = torch.arange(192, device='cuda:0', dtype=torch.float64)[None].expand(16, -1)
            batches.append(EpisodeBatch(ForecastInputs(context, times[:, :96], times[:, 96:]),
                                        future, torch.arange(16, device='cuda:0')))
        front_before, back_before = state_digest(model.feature_generator), state_digest(model.backbone)
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started = time.perf_counter()
        losses = []
        for batch in batches:
            loss, _ = full_target_backward(model, batch, target_chunk_size=1, loss_divisor=5)
            losses.append(loss)
        norm = torch.nn.utils.clip_grad_norm_(
            (p for p in model.parameters() if p.requires_grad), 1.0, error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        gradients = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        result.update(
            status='passed', losses=losses, loss=sum(losses) / 5,
            gradient_norm_before_clipping=float(norm), runtime_seconds=elapsed,
            peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),
            feature_generator_state_changed=state_digest(model.feature_generator) != front_before,
            backbone_state_changed=state_digest(model.backbone) != back_before,
            all_present_gradients_finite=all(bool(torch.isfinite(g).all()) for g in gradients),
            all_model_parameters_finite_after_update=all(bool(torch.isfinite(p).all()) for p in model.parameters()),
            after_update=gpu_snapshot(),
        )
        assert result['feature_generator_state_changed'] and result['backbone_state_changed']
        assert result['all_present_gradients_finite'] and result['all_model_parameters_finite_after_update']
    except torch.cuda.OutOfMemoryError as exc:
        result.update(status='allocator_cap_oom', error=str(exc))
    finally:
        gradients = optimizer = model = batches = None
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    result['after_cleanup'] = gpu_snapshot()
    print(json.dumps({key: value for key, value in result.items()
                      if key not in {'before', 'after_update', 'after_cleanup'}}), flush=True)
    return result


def main():
    out = Path('artifacts/mixed_mlp_pfn_profile_extended.json')
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.10, device=0)
    base = _read('configs/experiment/synthetic_full160.yaml')
    # These historical probes measure the original nine-dimensional frontend.
    base['module']['time_feature_mode'] = 'relative'
    report = {
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'previous_report': 'artifacts/mixed_mlp_pfn_profile.json',
        'scope': 'Additional disposable random-input FP32 AdamW memory probes; no real training data or saved model',
        'timing_note': 'Contended GPU with two existing training jobs; times are not throughput benchmarks',
        'allocator_fraction_cap': 0.10, 'minimum_free_bytes_before_case': 20 * GIB,
        'cases': [],
    }
    case = probe(base, name='mlp_c160_b16', batch_size=16, channels=160,
                 backend='mlp', target_chunk_size=1)
    report['cases'].append(case)
    if case['status'] == 'passed':
        report['cases'].append(mixed_cycle(base))
    report['cases'].append(probe(base, name='frozen_limix_front_train_c40_b1_chunk2',
                                batch_size=1, channels=40, backend='limix', target_chunk_size=2))
    with out.open('x') as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    print(out, flush=True)


if __name__ == '__main__':
    main()
