"""Resume benchmark suites one complete official task at a time.

Inputs must already be downloaded into the supplied roots. Successful tasks
are never rerun; failed/incomplete attempts are kept and can be retried. Each
attempt retains the shared evaluator's protocol.json and native outputs.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import re
import time
import traceback

from pfn_ts.benchmarks.gift_eval import resolve_tasks as gift_tasks, run_gift_eval
from pfn_ts.benchmarks.time_bench import _dependencies as time_deps, resolve_tasks as time_tasks, run_time_bench
from pfn_ts.benchmarks.fev_bench import _load_tasks as fev_tasks
from pfn_ts.benchmarks.fev_dirac import run_fev_dirac
from pfn_ts.benchmarks.cache import CachedForecaster

def make_model(name, device, checkpoint, context_length=96):
    if name == 'pfn_ts':
        from pfn_ts.benchmarks.predictor import PFNForecaster
        if checkpoint is None:
            raise ValueError('--checkpoint is required for pfn_ts')
        return PFNForecaster(checkpoint, device=device, context_length=context_length, all_missing='zero')
    if name == 'timestral':
        from pfn_ts.benchmarks.timestral_predictor import TimestralPointPredictor
        return TimestralPointPredictor(device=device, context_length=context_length, all_missing='zero')
    if name == 'tabpfn_ts':
        from pfn_ts.benchmarks.tabpfn_predictor import TabPFNTSForecaster
        return TabPFNTSForecaster(device=device, context_length=context_length, all_missing='zero')
    if name == 'tabpfn_ts_mv':
        from pfn_ts.benchmarks.tabpfn_mv_predictor import TabPFNMVForecaster
        return TabPFNMVForecaster(device=device, context_length=context_length, all_missing='zero')
    if name == 'timepfn':
        from timepfn_benchmark_predictor import TimePFNForecaster
        return TimePFNForecaster(device=device, context_length=context_length, all_missing='zero')
    if name == 'chronos_2':
        from chronos2_benchmark_predictor import Chronos2Forecaster
        return Chronos2Forecaster(device=device, context_length=context_length, all_missing='zero')
    raise ValueError(f'Unknown model: {name}')


def write_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(tmp, path)


def slug(key):
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', key)[:100] + '_' + hashlib.sha256(key.encode()).hexdigest()[:10]


def data_identity(root):
    """Detect ordinary local dataset changes; this is not a content checksum."""
    root = Path(root).resolve()
    digest = hashlib.sha256()
    count = 0
    for path in sorted(root.rglob('*')):
        if path.is_file():
            stat = path.stat()
            digest.update(json.dumps([str(path.relative_to(root)), stat.st_size, stat.st_mtime_ns]).encode())
            count += 1
    return {'root': str(root), 'file_count': count, 'path_size_mtime_sha256': digest.hexdigest(),
            'note': 'Local file names, sizes and mtimes only; content and upstream revision are unverified.'}


def evaluator_identity():
    """Record evaluator sources and relevant package versions for resume safety."""
    from pfn_ts.benchmarks import gift_eval, time_bench, fev_bench, fev_dirac
    files = [Path(x.__file__) for x in (gift_eval, time_bench, fev_bench, fev_dirac)] + [Path(__file__)]
    versions = {}
    for name in ('salesforce-gift-eval', 'timebench', 'fev', 'gluonts', 'datasets', 'numpy', 'pandas'):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            'package_versions': versions}


def specs(suite):
    if suite == 'gift':
        return [(x.name + '/' + x.term, (x.name, x.term), 1) for x in gift_tasks(full=True)]
    if suite == 'time':
        return [(name + '/' + term, (name, term), 1) for name, term in time_tasks(time_deps().load_dataset_config(), full=True)]
    counts = Counter(x['dataset_config'] for x in fev_tasks())
    return [(name, (name,), count) for name, count in counts.items()]


def complete(protocol, expected):
    return (protocol.get('status') == 'completed' and len(protocol.get('results', [])) == expected and
            all(x.get('complete_task', x.get('complete_task_windows', x.get('scope') == 'complete_task'))
                for x in protocol['results']))


def model_matches(saved, current, *, legacy=False):
    if saved == current:
        return True
    # Earlier TabPFN adapters did not record the adapter source hash.
    return bool(legacy and isinstance(saved, dict) and isinstance(current, dict)
                and 'adapter_sha256' not in saved
                and saved == {k: v for k, v in current.items() if k != 'adapter_sha256'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', required=True, choices=('gift', 'time', 'fev'))
    parser.add_argument('--model', required=True, choices=('pfn_ts', 'timestral', 'tabpfn_ts', 'tabpfn_ts_mv', 'timepfn', 'chronos_2'))
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--gift-root', type=Path)
    parser.add_argument('--time-root', type=Path)
    parser.add_argument('--fev-root', type=Path)
    parser.add_argument('--checkpoint', type=Path, help='PFN-TS checkpoint; baseline paths use environment variables')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--context-length', type=int, default=96)
    parser.add_argument('--limit', type=int, help='limit groups for a smoke run; no task-window truncation')
    parser.add_argument('--task', action='append', help='select exact task keys (repeatable)')
    parser.add_argument('--trust-legacy-resume', action='store_true',
                        help='reuse matching old attempts without dataset/evaluator identity; local data changes cannot be verified')
    args = parser.parse_args()
    data_root = getattr(args, f'{args.suite}_root')
    if data_root is None or not data_root.is_dir():
        parser.error(f'--{args.suite}-root must point to the local dataset directory')
    if args.output_root.resolve().is_relative_to(data_root.resolve()):
        parser.error('--output-root must be outside the dataset root')
    if args.suite == 'fev':
        os.environ['FEV_DATASETS_PREFIX'] = str(data_root.resolve())
    if args.context_length < 1:
        parser.error('--context-length must be positive')
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    all_specs = specs(args.suite)
    if args.task:
        missing = set(args.task) - {key for key, _, _ in all_specs}
        if missing:
            parser.error(f'unknown task keys: {sorted(missing)}')
    selected = [x for x in all_specs if not args.task or x[0] in args.task]
    if args.limit:
        selected = selected[:args.limit]
    args.output_root.mkdir(parents=True, exist_ok=True)
    f = CachedForecaster(make_model(args.model, args.device, args.checkpoint, args.context_length), args.output_root / 'forecast_cache_v2.sqlite')
    run_identity = {'dataset': data_identity(data_root), 'evaluator': evaluator_identity(),
                    'suite': args.suite, 'model': args.model, 'forecaster': f.metadata}
    progress = {'suite': args.suite, 'model': args.model, 'official_task_count': sum(n for _, _, n in all_specs),
                'group_count': len(all_specs), 'selected_group_count': len(selected),
                'complete_benchmark': False, 'completed_tasks': 0, 'tasks': [],
                'forecaster': f.metadata, 'context_length_max': args.context_length,
                'forecast_distribution': 'degenerate_point_forecast',
                'covariates_used': False,
                'missing_context_policy': 'ffill then bfill within selected context; all-missing channels set to zero',
                'run_identity': run_identity,
                'forecast_cache': str(f.path)}
    write_json(args.output_root / 'progress.json', progress)
    for i, (key, params, expected) in enumerate(selected, 1):
        progress['current_task'] = key
        progress['current_group_index'] = i
        write_json(args.output_root / 'progress.json', progress)
        root = args.output_root / slug(key)
        root.mkdir(parents=True, exist_ok=True)
        previous = []
        for path in sorted(root.glob('attempt_*/protocol.json')):
            try:
                data = json.loads(path.read_text())
                metadata = data.get('forecaster', data.get('model_metadata'))
                identity_path = path.parent / 'runner_identity.json'
                identity = json.loads(identity_path.read_text()) if identity_path.exists() else None
                legacy_root = data.get('dataset_root')
                legacy_match = (args.trust_legacy_resume and identity is None and legacy_root is not None
                                and Path(legacy_root).resolve() == data_root.resolve())
                if complete(data, expected) and model_matches(metadata, f.metadata, legacy=legacy_match) and (identity == run_identity or legacy_match):
                    previous.append((path, legacy_match))
            except (OSError, ValueError, TypeError):
                pass
        if previous:
            previous_path, legacy_match = previous[-1]
            item = {'key': key, 'status': 'completed', 'protocol': str(previous_path.relative_to(args.output_root)), 'count': expected, 'resumed': True,
                    'legacy_unverified_resume': legacy_match}
            print(f'[{i}/{len(selected)}] {key}: already complete', flush=True)
        else:
            attempt = 1
            while (root / f'attempt_{attempt:03}').exists():
                attempt += 1
            out = root / f'attempt_{attempt:03}'
            out.mkdir(parents=True)
            write_json(out / 'runner_identity.json', run_identity)
            started = time.monotonic()
            print(f'[{i}/{len(selected)}] {key}: starting', flush=True)
            try:
                if args.suite == 'gift':
                    result = run_gift_eval(f, output_dir=out, datasets=[params[0]], terms=[params[1]],
                                           dataset_root=args.gift_root, download=False, model_name=args.model)
                elif args.suite == 'time':
                    result = run_time_bench(f, output_dir=out, datasets=[params[0]], terms=[params[1]],
                                            dataset_root=args.time_root, download=False, model_name=args.model)
                else:
                    result = run_fev_dirac(f, output_dir=out, datasets=[params[0]], model_name=args.model,
                                           data_revision=None, data_root=args.fev_root)
                if not complete(result, expected):
                    raise RuntimeError(f'Expected {expected} completed tasks, got {len(result.get("results", []))}')
                item = {'key': key, 'status': 'completed', 'protocol': str((out / 'protocol.json').relative_to(args.output_root)),
                        'count': expected, 'seconds': time.monotonic() - started}
            except Exception as exc:
                item = {'key': key, 'status': 'failed', 'protocol': str((out / 'protocol.json').relative_to(args.output_root)),
                        'count': 0, 'error': f'{type(exc).__name__}: {exc}', 'seconds': time.monotonic() - started}
                print(traceback.format_exc(), flush=True)
            print(f'[{i}/{len(selected)}] {key}: {item["status"]} ({item.get("seconds", 0):.1f}s)', flush=True)
        progress['tasks'].append(item)
        progress['completed_tasks'] += item['count']
        progress['forecast_cache_hits'] = f.cache_hits
        progress['forecast_cache_misses'] = f.cache_misses
        progress['all_missing_context_channels_seen'] = f.all_missing_context_channels_seen
        write_json(args.output_root / 'progress.json', progress)
    f.verify_unchanged()
    progress['complete_benchmark'] = (len(selected) == len(all_specs) and
                                      progress['completed_tasks'] == progress['official_task_count'])
    progress['current_task'] = None
    write_json(args.output_root / 'progress.json', progress)
    f.close()
    print(json.dumps({'suite': args.suite, 'complete_benchmark': progress['complete_benchmark'],
                      'completed_tasks': progress['completed_tasks'],
                      'official_task_count': progress['official_task_count']}), flush=True)
    if any(item['status'] != 'completed' for item in progress['tasks']):
        raise SystemExit(1)

if __name__ == '__main__':
    main()
