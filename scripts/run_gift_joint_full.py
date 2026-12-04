"""Resume the 43 multivariate GIFT tasks in the joint-context experiment.

Run one worker per model. This is separate from the native channel-independent
GIFT experiment and only selects tasks with multiple channels per item.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time
import traceback

from benchmark_full import data_identity, evaluator_identity, make_model, model_matches
from gift_multivariate_context import run_joint
from pfn_ts.benchmarks.cache import CachedForecaster
from pfn_ts.benchmarks.gift_eval import resolve_tasks


def write(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(temp, path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=['pfn_ts','timestral','tabpfn_ts','tabpfn_ts_mv','timepfn','chronos_2'])
    p.add_argument('--device', default='cpu')
    p.add_argument('--output-root', type=Path)
    p.add_argument('--dataset-root', type=Path)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--context-length', type=int, default=96)
    p.add_argument('--task', action='append', help='exact GIFT task name/term')
    p.add_argument('--list', action='store_true')
    p.add_argument('--trust-legacy-resume', action='store_true',
                   help='reuse matching old attempts lacking dataset identity; local data changes cannot be verified')
    args = p.parse_args()
    tasks = [x for x in resolve_tasks(full=True) if x.properties[-1] > 1]
    keyed = [(f'{x.name}/{x.term}', x) for x in tasks]
    if args.list:
        for key, task in keyed:
            print(key, 'channels=', task.properties[-1])
        return
    if not args.model or not args.output_root or not args.dataset_root or not args.dataset_root.is_dir():
        p.error('--model, --output-root and an existing --dataset-root are required unless --list is used')
    if args.context_length < 1:
        p.error('--context-length must be positive')
    if args.output_root.resolve().is_relative_to(args.dataset_root.resolve()):
        p.error('--output-root must be outside the dataset root')
    unknown = set(args.task or ()) - {key for key, _ in keyed}
    if unknown:
        p.error(f'unknown multivariate task(s): {sorted(unknown)}')
    selected = [(key, task) for key, task in keyed if not args.task or key in args.task]
    root = args.output_root
    root.mkdir(parents=True, exist_ok=True)
    predictor = make_model(args.model, args.device, args.checkpoint, args.context_length)
    identity = {'dataset': data_identity(args.dataset_root), 'evaluator': evaluator_identity(),
                'joint_evaluator_sha256': hashlib.sha256(Path(__file__).with_name('gift_multivariate_context.py').read_bytes()).hexdigest(),
                'model': predictor.metadata}
    progress = {'benchmark': 'GIFT-Eval joint context experiment', 'model': args.model,
                'full_multivariate_task_count': len(tasks), 'selected_task_count': len(selected),
                'complete_multivariate_experiment': False, 'completed_tasks': 0,
                'model_metadata': predictor.metadata, 'run_identity': identity, 'tasks': []}
    write(root / 'progress.json', progress)
    for i, (key, task) in enumerate(selected, 1):
        progress['current_task'] = key
        progress['current_task_index'] = i
        write(root / 'progress.json', progress)
        slug = re.sub(r'[^A-Za-z0-9_.-]+', '_', key)[:100] + '_' + hashlib.sha256(key.encode()).hexdigest()[:10]
        group = root / slug
        group.mkdir(parents=True, exist_ok=True)
        completed = []
        for path in sorted(group.glob('attempt_*/protocol.json')):
            try:
                r = json.loads(path.read_text())
                identity_path = path.parent / 'runner_identity.json'
                old_identity = json.loads(identity_path.read_text()) if identity_path.exists() else None
                old_root = r.get('dataset_root')
                legacy_match = (args.trust_legacy_resume and old_identity is None and
                                (old_root is None or Path(old_root).resolve() == args.dataset_root.resolve()))
                if r.get('status') == 'completed' and r.get('complete_task') and model_matches(r.get('model'), predictor.metadata, legacy=legacy_match) and (old_identity == identity or legacy_match):
                    completed.append((path, legacy_match))
            except (OSError, ValueError, TypeError):
                continue
        if completed:
            completed_path, legacy_match = completed[-1]
            item = {'task': key, 'status': 'completed', 'protocol': str(completed_path.relative_to(root)), 'resumed': True,
                    'legacy_unverified_resume': legacy_match}
        else:
            n = 1
            while (group / f'attempt_{n:03}').exists():
                n += 1
            out = group / f'attempt_{n:03}'
            out.mkdir(parents=True)
            write(out / 'runner_identity.json', identity)
            cached = CachedForecaster(predictor, group / 'forecast_cache_v2.sqlite')
            start = time.monotonic()
            try:
                r = run_joint(cached, output_dir=out, dataset_root=args.dataset_root,
                              dataset=task.name, term=task.term)
                if not r['complete_task']:
                    raise RuntimeError('joint task was not complete')
                item = {'task': key, 'status': 'completed', 'protocol': str((out / 'protocol.json').relative_to(root)),
                        'seconds': time.monotonic() - start}
            except Exception as exc:
                traceback.print_exc()
                item = {'task': key, 'status': 'failed', 'protocol': str((out / 'protocol.json').relative_to(root)),
                        'error': f'{type(exc).__name__}: {exc}', 'seconds': time.monotonic() - start}
            finally:
                cached.close()
        print(f'[{i}/{len(selected)}] {key}: {item["status"]}', flush=True)
        progress['tasks'].append(item)
        progress['completed_tasks'] += item['status'] == 'completed'
        write(root / 'progress.json', progress)
    progress['current_task'] = None
    progress['complete_multivariate_experiment'] = len(selected) == len(tasks) and progress['completed_tasks'] == len(tasks)
    write(root / 'progress.json', progress)
    predictor.verify_unchanged()
    if any(item['status'] != 'completed' for item in progress['tasks']):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
