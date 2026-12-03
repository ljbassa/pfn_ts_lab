#!/usr/bin/env python3
"""One fresh, four-microbatch Chronos2-style-prior GPU check; JSON only, no saved weights."""
from __future__ import annotations

import os
THREADS = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
           'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS')
for _key in THREADS:
    os.environ[_key] = '1'
os.environ['PYTHONNOUSERSITE'] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
CASES = ((96, 96, 40), (192, 96, 40), (336, 96, 40), (512, 96, 40))


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, 'tolist'):
        return value.tolist()
    return value


def write_new(path, value):
    with path.open('x') as stream:
        json.dump(jsonable(value), stream, indent=2, allow_nan=False)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.config, args.out = args.config.resolve(), args.out.resolve()
    assert 1 <= len(os.sched_getaffinity(0)) <= 3, 'Set a bounded CPU affinity externally'
    assert all(os.environ[key] == '1' for key in THREADS)
    assert not args.out.exists(), 'Preserve an existing smoke report; no automatic retry'
    args.out.parent.mkdir(parents=True, exist_ok=True)
    claim = args.out.with_suffix(args.out.suffix + '.claim.json')
    os.chdir(ROOT)
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from pfn_ts.engine.repro import seed_all, state_digest, python_source_digest
    from pfn_ts.model import TemporalPFN
    from pfn_ts.synthetic.config import load_config, normalize_config, validate_config
    from pfn_ts.synthetic.mixed import _select_channels
    from pfn_ts.synthetic.parallel import TargetParallelExecutor
    from pfn_ts.synthetic.runner import _banks

    cfg = normalize_config(load_config(args.config))
    validate_config(cfg)
    assert cfg.get('prior', {}).get('name') == 'chronos2_style'
    assert cfg['backbone']['name'] == 'limix' and cfg['policy']['mode'] == 'frozen'
    assert cfg['policy'].get('feature_mode', 'trainable') == 'trainable'
    assert cfg['run']['variant'] == 'B2' and cfg['data']['channels'] == 40
    assert cfg['module']['time_feature_mode'] == 'continuous_calendar14'
    assert cfg['module']['features_per_variable'] == 4
    assert cfg['training']['grad_accum_steps'] == 4 and cfg['training']['batch_size'] == 1
    assert cfg['run']['device'] == 'cuda:0'
    assert cfg['run']['target_devices'] == ['cuda:0', 'cuda:1', 'cuda:2']
    assert torch.cuda.is_available() and torch.cuda.device_count() == 3
    print(json.dumps(dict(status='validated_Chronos2-style_smoke_config', config=str(args.config),
          prior=cfg['prior'], devices=cfg['run']['target_devices'],
          CPU_affinity=sorted(os.sched_getaffinity(0)), threads=1)), flush=True)
    write_new(claim, dict(status='claimed_one_fresh_Chronos2-style_GPU_smoke',
              config=str(args.config), config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
              script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), automatic_retries=0))
    records = []
    started = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory(prefix='chronos2_gpu_smoke_') as directory:
            bank, val_bank, fixed, identity = _banks(cfg, Path(directory))
            assert bank.channels == 40 and bank.length >= 608
            assert bank.manifest['prior_name'] == 'chronos2_style'
            assert bank.manifest['origin'] == 'chronos2_style_independent_reference'
            assert fixed is not None and val_bank is not None
            # Same fresh constructor/seed order as runner.train; no parent/resume checkpoint.
            seed_all(cfg['run']['seed'], cfg['run']['deterministic'])
            model = TemporalPFN(cfg).to(cfg['run']['device']).train()
            initial_frontend = state_digest(model.feature_generator)
            initial_native = state_digest(model.backbone)
            assert not any(p.requires_grad for p in model.backbone.parameters())
            assert model.backbone.fixed_input_features == 14
            trainable = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(model.optimizer_groups(), weight_decay=cfg['training']['weight_decay'])
            native_ids = {id(p) for p in model.backbone.parameters()}
            assert not native_ids.intersection(id(p) for g in optimizer.param_groups for p in g['params'])
            optimizer.zero_grad(set_to_none=True)
            with TargetParallelExecutor(model, cfg['run']['target_devices']) as executor:
                for system_id, (lookback, horizon, channels) in enumerate(CASES):
                    ref = dict(family='chronos2_style', trajectory=system_id,
                               start=0, noise_seed=910700 + system_id)
                    full = bank.batch([ref], lookback, horizon, noise=cfg['data']['noise'])
                    assert tuple(full.inputs.z_context.shape) == (1, lookback, 40)
                    batch = _select_channels(full, [list(range(channels))]).to(cfg['run']['device'])
                    assert tuple(batch.target.shape) == (1, horizon, channels)
                    assert torch.isfinite(batch.inputs.z_context).all() and torch.isfinite(batch.target).all()
                    torch.cuda.reset_peak_memory_stats(0)
                    tick = time.perf_counter()
                    loss, detail = executor.backward(batch,
                        target_chunk_size=cfg['training']['target_chunk_size'], loss_divisor=4)
                    torch.cuda.synchronize(0)
                    assert math.isfinite(loss) and detail['input_grad_finite']
                    assert detail['target_tasks'] == channels and detail['target_coverage'] == f'{channels}/{channels}'
                    assert detail['feature_count'] == 14 + 4 * channels
                    assert detail['active_devices'] == cfg['run']['target_devices']
                    assert detail['backbone_parameter_gradients_absent']
                    assert all(p.grad is None for p in model.backbone.parameters())
                    records.append(dict(system_id=system_id, episode_ref=ref,
                        L=lookback, H=horizon, C=channels, loss=loss,
                        seconds=time.perf_counter()-tick, target_report=detail,
                        primary_peak_allocated_bytes=torch.cuda.max_memory_allocated(0),
                        primary_peak_reserved_bytes=torch.cuda.max_memory_reserved(0),
                        episode_metadata=getattr(bank, 'last_episode_metadata', None)))
                    print(json.dumps(dict(status='passed_Chronos2-style_smoke_microbatch',
                          L=lookback, H=horizon, C=channels, loss=loss,
                          worker_memory=detail['worker_memory'])), flush=True)
            gradients = [p.grad for p in trainable]
            assert gradients and all(g is not None and torch.isfinite(g).all() for g in gradients)
            assert any(bool(g.abs().sum() > 0) for g in gradients)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable,
                cfg['training']['clip_grad_norm'], error_if_nonfinite=True))
            optimizer.step()
            assert state_digest(model.backbone) == initial_native
            assert state_digest(model.feature_generator) != initial_frontend
            assert all(p.grad is None for p in model.backbone.parameters())
            result = dict(status='passed_fresh_Chronos2-style_three_GPU_one_update_smoke',
                recorded_utc=datetime.now(timezone.utc).isoformat(), config=str(args.config),
                config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                source_sha256=python_source_digest(ROOT/'src/pfn_ts'),
                prior=cfg['prior'], corpus_identity=identity, prior_manifest=bank.manifest,
                fixed_validation_manifest_created=True, fixed_validation_evaluations=0,
                devices=cfg['run']['target_devices'], visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                CPU_affinity=sorted(os.sched_getaffinity(0)), numerical_threads=1,
                initial_fresh_frontend_digest=initial_frontend, initial_native_digest=initial_native,
                final_frontend_digest=state_digest(model.feature_generator), native_unchanged=True,
                frontend_weights_changed=True, frontend_gradients_finite=True,
                frozen_native_gradients_absent=True, optimizer_updates=1, microbatches=4,
                loss_divisor=4, mean_microbatch_loss=sum(row['loss'] for row in records)/4,
                gradient_norm_before_clip=grad_norm, records=records,
                seconds=time.perf_counter()-started, training_checkpoints_saved=False,
                initialized_from_checkpoint=False, ETTh_reads=0, TEST=False, automatic_retries=0)
        write_new(args.out, result)
        print(json.dumps(dict(status=result['status'], report=str(args.out))), flush=True)
    except BaseException as error:
        write_new(args.out, dict(status='failed_Chronos2-style_GPU_smoke_no_retry',
                  error=repr(error), traceback=traceback.format_exc(), records=records,
                  training_checkpoints_saved=False, TEST=False, automatic_retries=0))
        raise


if __name__ == '__main__':
    main()
