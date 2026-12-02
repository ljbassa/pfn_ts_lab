#!/usr/bin/env python
"""One arm at a time, using the existing synthetic runner and evaluator."""
from __future__ import annotations

import os
for _var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_var, '1')
os.environ.setdefault('PYTHONNOUSERSITE', '1')

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import torch
import yaml

from pfn_ts.synthetic.config import load_config, normalize_config, validate_config
from pfn_ts.engine.repro import atomic_json, seed_all, sha256_file, state_digest, python_source_digest

ARMS = {'A': (False, False), 'B': (True, False), 'C': (False, True), 'D': (True, True)}


def read_suite(path):
    suite = yaml.safe_load(Path(path).read_text())
    if not isinstance(suite, dict) or not suite.get('suite_id'):
        raise ValueError('Invalid suite configuration')
    return suite


def resolve(suite, arm, profile, seed, device):
    from pfn_ts.synthetic.events import validate_event_config
    cfg = load_config(suite['base_config'])
    profile_cfg = suite['profiles'][profile]
    cfg['events'] = validate_event_config(dict(suite['events'], enabled=ARMS[arm][0]))
    cfg['seasonal_residual'] = dict(suite['seasonal_residual'], enabled=ARMS[arm][1])
    cfg['validation']['event_panel'] = dict(suite['validation_event_panel'])
    for name in ('max_updates', 'val_every', 'save_last_every'):
        if name in profile_cfg:
            cfg['training'][name] = profile_cfg[name]
    if 'num_episodes' in profile_cfg:
        cfg['validation']['num_episodes'] = profile_cfg['num_episodes']
    path = Path(suite['output_root']) / suite['suite_id'] / profile / arm / f'seed_{seed}'
    cfg['run'].update(seed=seed, device=device, target_devices=[device], output_dir=str(path))
    cfg['ablation'] = {'suite_id': suite['suite_id'], 'profile': profile, 'arm': arm,
                       'base_config': suite['base_config'], 'init': 'fresh_same_seed',
                       'gpu_assignment': suite['gpu_assignment'],
                       'python_source_sha256': python_source_digest(ROOT/'src'/'pfn_ts'),
                       'launcher_sha256': sha256_file(Path(__file__))}
    cfg = normalize_config(cfg)
    validate_config(cfg)
    return cfg, path


def revision():
    return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True,
                          capture_output=True, check=True).stdout.strip()


def write_manifest(path, cfg):
    from pfn_ts.synthetic import checkpoints
    initial = checkpoints.read(path / 'initial.pt')
    saved = checkpoints.read(path / 'last.pt')
    # Hash the actual initial frontend state, independent of checkpoint serialization.
    h = hashlib.sha256()
    for key, tensor in sorted(initial['feature_state'].items()):
        tensor = tensor.detach().cpu().contiguous()
        h.update(key.encode()); h.update(str(tensor.dtype).encode())
        h.update(str(tuple(tensor.shape)).encode()); h.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    common = json.loads(json.dumps(cfg))
    common['events']['enabled'] = False
    common['seasonal_residual']['enabled'] = False
    common['ablation'].pop('arm', None)
    for key in ('device', 'target_devices', 'output_dir'):
        common['run'].pop(key, None)
    common_hash = hashlib.sha256(json.dumps(common, sort_keys=True).encode()).hexdigest()
    env = json.loads((path / 'environment.json').read_text())
    dirty = bool(subprocess.run(['git', 'status', '--porcelain'], cwd=ROOT, text=True,
                                capture_output=True, check=True).stdout.strip())
    atomic_json(path / 'run_manifest.json', dict(
        **cfg['ablation'], code_revision=revision(), common_config_sha256=common_hash,
        executed_python_source_sha256=env['source_sha256'], git_worktree_dirty=dirty,
        initial_frontend_sha256=h.hexdigest(), backbone=initial['backbone_identity'],
        backbone_initial_sha256=initial['backbone_current_digest'],
        train_corpus_sha256=initial.get('train_corpus_sha256'),
        validation_corpus_sha256=initial.get('validation_corpus_sha256'),
        fixed_validation_sha256=initial.get('fixed_validation_sha256'),
        event_config=cfg['events'], seasonal_residual=cfg['seasonal_residual'],
        seed=cfg['run']['seed'], training=cfg['training'], data=cfg['data'],
        pairing_lineage=saved.get('throughput', {}).get('pairing_lineage'),
        best_checkpoint_sha256=sha256_file(path/'best.pt'),
        global_update=saved['global_update'], selection=saved['selection'],
        note='Fresh seeded frontend; no trained arm checkpoint used for initialization.'))


def inspect(cfg, path):
    from pfn_ts.model import TemporalPFN
    from pfn_ts.modules.time import time_feature_dim
    seed_all(cfg['run']['seed'], cfg['run']['deterministic'])
    model = TemporalPFN(cfg).cpu()
    return dict(run=str(path), config=cfg,
                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                frozen_backbone=not any(p.requires_grad for p in model.backbone.parameters()),
                frontend_initial_sha256=state_digest(model.feature_generator),
                feature_widths={str(c): time_feature_dim(cfg['module']) + c * cfg['module']['features_per_variable']
                                for c in cfg['data']['channel_mix']},
                time_mapping='synthetic manifest/data.time_step_hours; model timestamps in hours')


def evaluate(args, cfg, path):
    from pfn_ts.synthetic import checkpoints
    from pfn_ts.synthetic.evaluator import evaluate as evaluate_checkpoint
    from pfn_ts.multidata.data import read_table
    from pfn_ts.engine.evaluator import evaluate as evaluate_table
    from pfn_ts.modules.normalization import context_stats
    from pfn_ts.modules.seasonal import fit_seasonal_baseline

    checkpoint = Path(args.checkpoint or path / 'best.pt')
    saved = checkpoints.read(checkpoint)
    meta = saved['config'].get('ablation', {})
    if any(meta.get(k) != cfg['ablation'].get(k) for k in ('arm', 'suite_id', 'profile')):
        raise ValueError('Checkpoint arm/suite/profile does not match request')
    if saved['config']['run']['seed'] != args.seed:
        raise ValueError('Checkpoint seed does not match request')
    out = Path(args.out) if args.out else path / 'evaluation' / f'L{args.context_len}_H{args.pred_len}_s{args.stride}'
    results = evaluate_checkpoint(checkpoint, args.datasets, out=out, device=args.device,
        split='test', allow_test=True, stride=args.stride, batch_size=1,
        context_length=args.context_len, prediction_length=args.pred_len, variants=('B2',))

    class SeasonalOnly(torch.nn.Module):
        def forward(self, inputs):
            stats = context_stats(inputs.z_context, saved['config']['module']['context_std_eps'])
            z = stats.normalize(inputs.z_context)
            _, future, _ = fit_seasonal_baseline(z, inputs.t_context, inputs.t_query,
                                                  saved['config']['seasonal_residual'])
            return stats.denormalize(future)

    baseline = SeasonalOnly().to(args.device)
    rows = []
    for name, result in zip(args.datasets, results):
        table = read_table(name, 'assets/data', lookback=args.context_len, horizon=args.pred_len,
                           time_feature_mode=saved['config']['module'].get('time_feature_mode', 'relative'),
                           calendar_timezone=saved['config']['data'].get('calendar_timezone'))
        e_cfg = json.loads(json.dumps(saved['config']))
        e_cfg['data'] = table.cfg
        e_cfg['run']['device'] = args.device
        e_cfg['evaluation'].update(stride=args.stride, batch_size=1, allow_test=True, save_predictions=False)
        base_result = evaluate_table(baseline, table, 'test', e_cfg, outdir=out/name/'seasonal_baseline',
                                     metadata={'dataset':name, 'variant':'seasonal_baseline'})
        origin_file = out/name/'B2_test'/'origins.csv'
        base_origin_file = out/name/'seasonal_baseline'/'origins.csv'
        if sha256_file(origin_file) != sha256_file(base_origin_file):
            raise RuntimeError('Baseline and model origin lists differ')
        for method, m in [('model', result), ('seasonal_baseline', base_result)]:
            rows.append(dict(dataset=name, L=args.context_len, H=args.pred_len, stride=args.stride,
                             method=method, mse=m['mse'], mae=m['mae'], raw_mse=m['raw_mse'],
                             raw_mae=m['raw_mae'], n_origins=m['n_origins'],
                             metric_scale='train_std_ddof0', origin_sha256=sha256_file(origin_file),
                             target_file_sha256=table.file_sha256,
                             checkpoint_sha256=sha256_file(checkpoint)))
    with (out/'evaluation.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    return {'evaluation_dir':str(out), 'results':rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite', default='configs/ablations/event_seasonal_v1.yaml')
    p.add_argument('--arm', required=True, choices=list(ARMS))
    p.add_argument('--stage', required=True, choices=['inspect', 'smoke', 'train', 'evaluate'])
    p.add_argument('--profile', choices=['smoke','proxy','full'], default='proxy')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', help='Explicit torch device; default is the suite assignment')
    p.add_argument('--resume', help='Same arm run/last.pt only; sampler and optimizer restored')
    p.add_argument('--checkpoint')
    p.add_argument('--datasets', nargs='+', default=['ETTh1','ETTh2'], choices=['ETTh1','ETTh2'])
    p.add_argument('--context-len', type=int, default=96)
    p.add_argument('--pred-len', type=int, default=96)
    p.add_argument('--stride', type=int, default=96)
    p.add_argument('--out')
    args = p.parse_args()
    os.chdir(ROOT)
    torch.set_num_threads(1)
    suite = read_suite(args.suite)
    profile = 'smoke' if args.stage == 'smoke' else args.profile
    args.device = args.device or f"cuda:{suite['gpu_assignment'][args.arm]}"
    cfg, path = resolve(suite, args.arm, profile, args.seed, args.device)
    if args.stage == 'inspect':
        result = inspect(cfg, path)
    elif args.stage in ('train', 'smoke'):
        from pfn_ts.synthetic.runner import train
        if args.resume:
            from pfn_ts.synthetic.checkpoints import read
            saved = read(args.resume)
            if saved['config']['training']['max_updates'] != cfg['training']['max_updates']:
                raise ValueError('Ablation resume must preserve the original optimizer update budget')
        result_path = train(cfg, path, resume=args.resume)
        write_manifest(path, cfg)
        result = {'run':str(result_path), 'profile':profile, 'manifest':str(path/'run_manifest.json')}
    else:
        result = evaluate(args, cfg, path)
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))


if __name__ == '__main__':
    main()
