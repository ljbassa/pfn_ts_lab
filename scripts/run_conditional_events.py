#!/usr/bin/env python3
"""One isolated conditional-prior experiment at a time; no matrix submission."""
from __future__ import annotations

import os
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
os.environ['PYTHONNOUSERSITE'] = '1'

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from pfn_ts.synthetic.config import load_config, normalize_config, validate_config
from pfn_ts.synthetic.conditional_events import FAMILIES, validate_conditional_config
from pfn_ts.engine.repro import atomic_json, sha256_file, python_source_digest


def select_device(explicit=None):
    if explicit:
        return explicit
    result = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free,memory.used,utilization.gpu',
                             '--format=csv,noheader,nounits'], check=True, text=True, capture_output=True)
    candidates = []
    for line in result.stdout.splitlines():
        index, free, used, utilization = map(int, line.split(','))
        if free >= 38000 and used <= 1024 and utilization <= 5:
            candidates.append((free, -index, index))
    if not candidates:
        raise RuntimeError('No idle GPU with >=38000 MiB free. Use --device explicitly or retry later; nothing was started.')
    return f'cuda:{max(candidates)[2]}'


def resolve(args, device):
    cfg = load_config(args.config)
    method = deepcopy(cfg.get('conditional_events', {}))
    method.update(event_mode=args.mode, clean_mode=args.clean_mode,
                  family=None if args.family == 'mixed' else args.family)
    cfg['conditional_events'] = validate_conditional_config(method)
    profile = 'smoke' if args.stage == 'smoke' else args.profile
    if profile in ('smoke', 'proxy'):
        cfg['training'].update(max_updates=2 if profile == 'smoke' else 1000,
            val_every=2 if profile == 'smoke' else 250,
            save_last_every=1 if profile == 'smoke' else 10)
        cfg['validation']['num_episodes'] = 2
    run = Path(args.output_root)/'conditional_event_v1'/profile/args.clean_mode/args.family/args.mode/f'seed_{args.seed}'
    cfg['run'].update(seed=args.seed, device=device, target_devices=[device], output_dir=str(run))
    cfg['conditional_study'] = dict(suite_id='conditional_event_v1', profile=profile,
        mode=args.mode, clean_mode=args.clean_mode, family=args.family, seed=args.seed,
        python_source_sha256=python_source_digest(ROOT/'src/pfn_ts'),
        launcher_sha256=sha256_file(Path(__file__)))
    cfg = normalize_config(cfg)
    validate_config(cfg)
    return cfg, run


def preflight(cfg, count):
    from pfn_ts.synthetic.conditional_corpus import ConditionalCorpusBank, ConditionalSamplingError
    from pfn_ts.synthetic.lengths import resolve_length_pairs
    method = cfg['conditional_events']
    d = cfg['data']
    bank = ConditionalCorpusBank(d['train_corpus'], conditional_events=method,
        allow_smoke=bool(cfg.get('debug_smoke', False)),
        time_feature_mode=cfg['module'].get('time_feature_mode', 'relative'),
        calendar_shift=d.get('calendar_shift'))
    families, regimes, rejected, evidence, accepted_bases = Counter(), Counter(), Counter(), Counter(), Counter()
    failures, examples = [], []
    requested = Counter()
    pairs = resolve_length_pairs(d)
    widths = d.get('channel_mix') or [d['channels']]
    for regime in ('independent', 'correlated'):
        inventory = bank.family_inventory[regime]['trajectories']
        for index in range(count):
            # Categorical mixture is measured; fixed-family diagnostics use --family.
            ref = dict(family=regime, trajectory=index % inventory, start=0,
                       channel_indices=list(range(widths[index % len(widths)])))
            try:
                values, clean, audit = bank.trajectory_with_events(ref, d['noise'])
            except ConditionalSamplingError as exc:
                failures.append(exc.audit)
                rejected.update(exc.audit['rejections'])
                requested[exc.audit['requested_family']] += 1
                continue
            requested[audit['requested_family']] += 1
            families[audit['family']] += 1
            regimes[regime] += 1
            accepted_bases['resampled' if audit['accepted_base_attempt'] else 'original'] += 1
            rejected.update(audit['rejected_candidates'])
            L, H = pairs[index % len(pairs)]
            crop_rng = __import__('numpy').random.default_rng(cfg['run']['seed'] + index)
            ref['start'] = int(crop_rng.integers(bank.length-L-H+1))
            bank.episode(ref, L, H, noise=d['noise'])
            detail = bank.last_event_stats
            for key in ('source_onset_in_context','source_release_in_context','destination_onset_in_future',
                        'source_visible_onset','source_visible_release','context_affected',
                        'effect_visible_in_future','no_affected_values','phase_sibling_visible'):
                evidence[key] += int(detail[key])
            if len(examples) < 10:
                examples.append(deepcopy(bank.last_conditional_audit))
    return dict(status='passed' if not failures else 'failed', config=method,
        sampling='categorical accepted-trajectory requests; fixed regime quotas; uniform crops',
        requested_per_regime=count, requested_families=dict(requested), accepted_families=dict(families),
        accepted_regimes=dict(regimes), rejected_candidates=dict(rejected), accepted_bases=dict(accepted_bases),
        crop_evidence=dict(evidence), failures=failures, examples=examples,
        note='Acceptance conditions change the base distribution; matched controls share that selection. '
             'Legacy existing configs do not use this adapter. Source-visible is not perfectly predictable.')


def manifest(run, cfg):
    from pfn_ts.synthetic import checkpoints
    import hashlib
    import torch
    initial, last = checkpoints.read(run/'initial.pt'), checkpoints.read(run/'last.pt')
    digest = hashlib.sha256()
    for name, tensor in sorted(initial['feature_state'].items()):
        tensor = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    atomic_json(run/'run_manifest.json', dict(**cfg['conditional_study'],
        conditional_events=cfg['conditional_events'], training=cfg['training'], data=cfg['data'],
        initial_frontend_sha256=digest.hexdigest(),
        backbone_initial_sha256=initial['backbone_current_digest'],
        train_corpus_sha256=initial['train_corpus_sha256'],
        fixed_validation_sha256=initial['fixed_validation_sha256'],
        validation_corpus_sha256=initial['validation_corpus_sha256'],
        best_checkpoint_sha256=sha256_file(run/'best.pt'),
        global_update=last['global_update'], pairing_lineage=last['throughput'].get('pairing_lineage'),
        selection=last['selection'], note='New seeded frontend, shared candidate selection, no trained arm initialization'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/conditional_events/conditional_v1.yaml')
    parser.add_argument('--stage', required=True, choices=['inspect','preflight','smoke','train','validate','evaluate'])
    parser.add_argument('--mode', choices=['off','legacy_random','conditional'], default='conditional')
    parser.add_argument('--clean-mode', choices=['original_unconditional','conditioned_no_event'], default='original_unconditional')
    parser.add_argument('--family', choices=['mixed', *FAMILIES], default='mixed')
    parser.add_argument('--profile', choices=['smoke','proxy','full'], default='proxy')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device')
    parser.add_argument('--cpu-core', type=int)
    parser.add_argument('--output-root', default='runs/conditional_events')
    parser.add_argument('--num-trajectories', type=int, default=20, help='Preflight requests per base regime')
    parser.add_argument('--resume')
    parser.add_argument('--checkpoint')
    parser.add_argument('--max-runtime-hours', type=float)
    parser.add_argument('--datasets', nargs='+', choices=['ETTh1','ETTh2'], default=['ETTh1','ETTh2'])
    parser.add_argument('--context-len', type=int, default=96)
    parser.add_argument('--pred-len', type=int, default=96)
    parser.add_argument('--stride', type=int, default=96)
    parser.add_argument('--out')
    args = parser.parse_args()
    os.chdir(ROOT)
    if hasattr(os, 'sched_getaffinity'):
        allowed = os.sched_getaffinity(0)
        core = args.cpu_core if args.cpu_core is not None else min(allowed)
        if core not in allowed:
            parser.error('--cpu-core is outside the allowed CPU affinity')
        os.sched_setaffinity(0, {core})
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    device = (args.device or 'cpu') if args.stage in ('inspect','preflight') else select_device(args.device)
    cfg, run = resolve(args, device)
    if args.stage == 'inspect':
        result = dict(run=str(run), config=cfg, cpu_cores=1,
            input_schema='Existing ForecastInputs only; audit never passed to model',
            stages='No training starts until smoke or train is explicitly selected')
    elif args.stage == 'preflight':
        if args.num_trajectories < 1:
            parser.error('--num-trajectories must be positive')
        result = preflight(cfg, args.num_trajectories)
        target = Path(args.out) if args.out else run/'preflight.json'
        atomic_json(target, result)
        print(json.dumps(dict(path=str(target), **{k:v for k,v in result.items() if k not in ('examples','config','failures')}), indent=2))
        if result['status'] != 'passed':
            raise SystemExit(1)
        return
    elif args.stage in ('train','smoke'):
        from pfn_ts.synthetic import runner, checkpoints
        if args.resume and checkpoints.read(args.resume)['config']['training']['max_updates'] != cfg['training']['max_updates']:
            raise ValueError('Resume must preserve the original optimizer update budget')
        runner.train(cfg, run, resume=args.resume, max_runtime_hours=args.max_runtime_hours)
        manifest(run, cfg)
        result = dict(run=str(run), checkpoint=str(run/'best.pt'), device=device)
    else:
        from pfn_ts.synthetic import checkpoints, runner
        checkpoint = Path(args.checkpoint) if args.checkpoint else run/'best.pt'
        saved = checkpoints.read(checkpoint)
        expected = cfg['conditional_study']
        actual = saved['config'].get('conditional_study', {})
        if any(actual.get(k) != expected[k] for k in ('mode','clean_mode','family','profile','seed')):
            raise ValueError('Checkpoint does not match requested conditional study')
        if args.stage == 'validate':
            target = Path(args.out) if args.out else run/'conditional_validation.json'
            result = runner.validate_checkpoint(checkpoint, target, device=device)
        else:
            from pfn_ts.synthetic.evaluator import evaluate
            target = Path(args.out) if args.out else run/'evaluation'/f'L{args.context_len}_H{args.pred_len}_s{args.stride}'
            result = evaluate(checkpoint, args.datasets, out=target, device=device,
                split='test', allow_test=True, stride=args.stride, batch_size=1,
                context_length=args.context_len, prediction_length=args.pred_len, variants=('B2',))
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))


if __name__ == '__main__':
    main()
