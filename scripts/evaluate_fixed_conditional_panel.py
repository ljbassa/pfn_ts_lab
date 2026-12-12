#!/usr/bin/env python3
"""Build portable held-out episodes once; evaluate checkpoints on identical tensors."""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_key, '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import torch

from pfn_ts.data.episodes import EpisodeBatch, ForecastInputs
from pfn_ts.engine.repro import atomic_json, sha256_file, seed_all
from pfn_ts.synthetic.validation import context_normalized_mse

FORMAT = 'pfn-ts-portable-conditional-panel-v1'
INPUT_KEYS = ('z_context', 't_context', 't_query', 'time_features_context', 'time_features_query')


def announce(**record):
    print(json.dumps(record, sort_keys=True, allow_nan=False), flush=True)


def batch_tensors(batch):
    return {**{key: getattr(batch.inputs, key) for key in INPUT_KEYS},
            'target': batch.target, 'origins': batch.origins}


def tensor_digest(episodes):
    digest = hashlib.sha256()
    for episode in episodes:
        digest.update(json.dumps(episode['metadata'], sort_keys=True, separators=(',', ':')).encode())
        for key, value in sorted(episode['tensors'].items()):
            digest.update(key.encode())
            if value is None:
                digest.update(b'null')
                continue
            value = value.detach().cpu().contiguous()
            digest.update(str(value.dtype).encode())
            digest.update(str(tuple(value.shape)).encode())
            digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def unpack(episode):
    tensors = episode['tensors']
    return EpisodeBatch(ForecastInputs(*(tensors[key] for key in INPUT_KEYS)),
                        tensors['target'], tensors['origins'])


def build(args):
    from pfn_ts.synthetic.config import load_config
    from pfn_ts.synthetic.conditional_v2_corpus import ConditionalV2CorpusBank
    from pfn_ts.synthetic.conditional_v2_validation import FixedConditionalV2Panel
    from pfn_ts.synthetic.lengths import LengthFixedValidation, resolve_length_pairs

    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    cfg = load_config(args.config)
    data, validation = cfg['data'], cfg['validation']
    method = deepcopy(cfg['conditional_events'])
    method.update(seed=int((validation.get('event_panel') or {}).get('seed', 910125)),
                  split='holdout', normal_carrier=True, sampling='natural')
    if not method.get('global_hold', {}).get('enabled'):
        raise ValueError('Common panel requires conditional_v2 with global hold enabled')
    bank = ConditionalV2CorpusBank(data['validation_corpus'], conditional_events=method,
        strict=True, calendar_start=data['calendar_start'],
        time_feature_mode=cfg['module']['time_feature_mode'], calendar_shift=data.get('calendar_shift'))
    if bank.manifest['purpose'] != 'validation':
        raise ValueError('Held-out validation corpus required')
    out.parent.mkdir(parents=True, exist_ok=True)
    base = LengthFixedValidation.create(bank, out.with_suffix('.base.json'), resolve_length_pairs(data),
        num_episodes=validation['num_episodes'], seed=validation['fixed_seed'],
        stride=data['crop_stride'], noise=validation['noise'], channel_mix=data['channel_mix'])
    announce(event='building_panel', base_episodes=len(base.refs), expected_episodes=7 * len(base.refs))
    fixed = FixedConditionalV2Panel.create(bank, base, out.with_suffix('.manifest.json'), method)
    episodes = []
    for index, (entry, batch) in enumerate(zip(fixed.refs, fixed.batches(batch_size=1)), 1):
        meta = entry['event_metadata']
        _, L, C = batch.inputs.z_context.shape
        H = batch.target.shape[1]
        boundary = int(meta['accepted_crop']['start']) + L
        metadata = dict(index=index, pool=entry['evaluation_pool'], stratum=meta['family'],
            response_family=meta['response_family'], system_id=meta['system']['system_id'],
            regime=entry['family'], L=L, H=H, C=C,
            forecast_onset=any(boundary <= e['target_onset'] < boundary + H for e in meta['events']))
        tensors = {key: None if value is None else value.detach().cpu().contiguous()
                   for key, value in batch_tensors(batch).items()}
        if any(value is not None and not torch.isfinite(value).all() for value in tensors.values()):
            raise FloatingPointError(f'Nonfinite panel tensors at episode {index}')
        episodes.append(dict(metadata=metadata, tensors=tensors))
        if index == 1 or index % 32 == 0:
            announce(event='materializing_panel', episodes=index, total=len(fixed.refs))
    bundle = dict(format=FORMAT, episodes=episodes, input_sha256=tensor_digest(episodes),
        metric_eps=float(cfg['module']['context_std_eps']), fixed_manifest_sha256=fixed.digest,
        base_manifest_sha256=base.digest, validation_corpus_sha256=bank.digest,
        evaluation_spec=dict(conditional_events=method, time_feature_mode=cfg['module']['time_feature_mode'],
            calendar_shift=data.get('calendar_shift'), length_pairs=resolve_length_pairs(data),
            channel_mix=data['channel_mix'], seed=validation['fixed_seed'], noise=validation['noise']),
        stratified_weights=fixed.manifest['event_weights'])
    temporary = out.with_suffix(out.suffix + '.tmp')
    torch.save(bundle, temporary)
    temporary.replace(out)
    announce(event='panel_ready', path=str(out), episodes=len(episodes), input_sha256=bundle['input_sha256'],
             panel_file_sha256=sha256_file(out))


def aggregate(rows, weights=None):
    """Equal shape groups, then equal episodes within each shape."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row['L'], row['H'], row['C'])].append(row['context_normalized_mse'])
    means = {f'L{L}_H{H}_C{C}': sum(values) / len(values) for (L, H, C), values in groups.items()}
    if weights is not None:
        for L, H, C in groups:
            strata = defaultdict(list)
            for row in rows:
                if (row['L'], row['H'], row['C']) == (L, H, C):
                    strata[row['stratum']].append(row['context_normalized_mse'])
            if set(strata) != set(weights):
                raise ValueError('Incomplete stratified shape group')
            means[f'L{L}_H{H}_C{C}'] = sum(weights[key] * sum(values) / len(values)
                                                   for key, values in strata.items())
    return dict(episodes=len(rows), normalized_mse=sum(means.values()) / len(means) if means else None,
                by_shape=means)


def summarize(rows, weights):
    result = {}
    for pool in ('natural', 'stratified'):
        selected = [row for row in rows if row['pool'] == pool]
        pool_weights = weights if pool == 'stratified' else None
        by_stratum = {key: aggregate([row for row in selected if row['stratum'] == key])
                      for key in sorted({row['stratum'] for row in selected})}
        by_mechanism = {key: aggregate([row for row in selected if row['response_family'] == key])
                        for key in sorted({row['response_family'] for row in selected})}
        result[pool] = dict(**aggregate(selected, pool_weights), by_event_stratum=by_stratum,
            by_response_family=by_mechanism,
            by_context_length={str(key): aggregate([r for r in selected if r['L'] == key], pool_weights)
                               for key in sorted({r['L'] for r in selected})},
            by_channel_count={str(key): aggregate([r for r in selected if r['C'] == key], pool_weights)
                              for key in sorted({r['C'] for r in selected})})
    strata = result['stratified']['by_event_stratum']
    if set(strata) != set(weights):
        raise ValueError('Incomplete stratified diagnostic panel')
    result['stratified']['normalized_mse'] = sum(weights[key] * strata[key]['normalized_mse'] for key in weights)
    result['stratified']['weighting'] = weights
    result['primary_metric'] = result['natural']['normalized_mse']
    result['primary_weighting'] = 'natural episodes; equal (L,H,C) groups; equal episodes within group'
    return result


def evaluate(args):
    from pfn_ts.model import TemporalPFN
    from pfn_ts.synthetic import checkpoints
    from pfn_ts.synthetic.config import normalize_config

    out = Path(args.out)
    csv_path, progress_path = out.with_suffix('.episodes.csv'), out.with_suffix('.progress.json')
    for path in (out, csv_path, progress_path):
        if path.exists():
            raise FileExistsError(path)
    bundle = torch.load(args.panel, map_location='cpu', weights_only=True)
    if bundle['format'] != FORMAT or tensor_digest(bundle['episodes']) != bundle['input_sha256']:
        raise ValueError('Portable panel format/input digest mismatch')
    device = torch.device(args.device)
    if args.memory_fraction is not None:
        if device.type != 'cuda' or not 0 < args.memory_fraction <= 1:
            raise ValueError('--memory-fraction requires CUDA and a value in (0,1]')
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device)
    # Read/hash one opened inode: an ongoing trainer may atomically replace last.pt.
    saved = checkpoints.read_initialization(args.checkpoint)
    checkpoint_sha256 = saved.pop('_initialization_sha256')
    cfg = normalize_config(deepcopy(saved['config']))
    if float(cfg['module']['context_std_eps']) != bundle['metric_eps']:
        raise ValueError('Checkpoint normalization epsilon differs from the common panel metric')
    if cfg['module'].get('time_feature_mode', 'relative') != bundle['evaluation_spec']['time_feature_mode']:
        raise ValueError('Checkpoint time-feature schema differs from the common panel')
    cfg['run']['device'] = str(device)
    if args.backbone_manifest:
        cfg['backbone']['manifest'] = args.backbone_manifest
    seed_all(cfg['run']['seed'], deterministic=True)
    model = TemporalPFN(cfg).to(device)
    checkpoints.restore_weights(model, saved)
    model.chunk = args.task_chunk_size
    model.requires_grad_(False)
    model.eval()
    flags = dict(cfg['module'])
    flags.setdefault('temporal_rope', False)
    flags.setdefault('temporal_rope_base', 10000.0)
    flags.setdefault('temporal_time_embedding', True)
    generator = model.feature_generator
    if (getattr(generator, 'temporal_rope', False) != flags['temporal_rope']
            or getattr(generator, 'temporal_time_embedding', True) != flags['temporal_time_embedding']):
        raise ValueError('This repository implementation does not support the checkpoint temporal settings')
    header = dict(checkpoint=str(args.checkpoint), global_update=saved['global_update'],
        checkpoint_sha256=checkpoint_sha256, panel=str(args.panel),
        input_sha256=bundle['input_sha256'], panel_file_sha256=sha256_file(args.panel),
        fixed_manifest_sha256=bundle['fixed_manifest_sha256'],
        validation_corpus_sha256=bundle['validation_corpus_sha256'],
        temporal_rope=flags['temporal_rope'], temporal_rope_base=flags['temporal_rope_base'],
        temporal_time_embedding=flags['temporal_time_embedding'],
        time_feature_mode=flags.get('time_feature_mode', 'relative'),
        metric_eps=bundle['metric_eps'], device=str(device), task_chunk_size=args.task_chunk_size,
        torch_version=str(torch.__version__), checkpoint_identity_verified=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows, started = [], time.monotonic()
    announce(event='evaluation_started', episodes=len(bundle['episodes']), **header)
    atomic_json(progress_path, dict(status='running', completed=0, total=len(bundle['episodes']), **header))
    try:
        with csv_path.open('x', newline='') as stream, torch.no_grad():
            writer = None
            for episode in bundle['episodes']:
                batch = unpack(episode).to(device)
                prediction = model(batch.inputs)
                if prediction.shape != batch.target.shape or not torch.isfinite(prediction).all():
                    raise FloatingPointError('Nonfinite or incorrect prediction shape')
                loss = float(context_normalized_mse(prediction, batch, bundle['metric_eps']))
                if not math.isfinite(loss):
                    raise FloatingPointError('Nonfinite evaluation loss')
                row = dict(episode['metadata'], context_normalized_mse=loss)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                rows.append(row)
                progress = dict(status='running', completed=len(rows), total=len(bundle['episodes']),
                    last_episode=row, seconds=time.monotonic()-started, **header)
                atomic_json(progress_path, progress)
                if len(rows) == 1 or len(rows) % 16 == 0:
                    announce(event='evaluation_progress', completed=len(rows), total=len(bundle['episodes']),
                             loss=loss, seconds=progress['seconds'])
                del prediction, batch
        result = dict(status='completed', **header, **summarize(rows, bundle['stratified_weights']),
            seconds=time.monotonic()-started, episode_csv=str(csv_path))
        if device.type == 'cuda':
            result['peak_allocated_bytes'] = torch.cuda.max_memory_allocated(device)
        atomic_json(out, result)
        atomic_json(progress_path, dict(status='completed', completed=len(rows), total=len(rows), result=str(out), **header))
        announce(event='evaluation_completed', out=str(out), primary_metric=result['primary_metric'])
    except BaseException as exc:
        atomic_json(progress_path, dict(status='failed', completed=len(rows), error=repr(exc), **header))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('build')
    p.add_argument('--config', required=True)
    p.add_argument('--out', required=True)
    p = commands.add_parser('evaluate')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--panel', required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--out', required=True)
    p.add_argument('--task-chunk-size', type=int, default=1)
    p.add_argument('--memory-fraction', type=float)
    p.add_argument('--backbone-manifest')
    args = parser.parse_args()
    if getattr(args, 'task_chunk_size', 1) < 1:
        parser.error('--task-chunk-size must be positive')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    (build if args.command == 'build' else evaluate)(args)


if __name__ == '__main__':
    main()
