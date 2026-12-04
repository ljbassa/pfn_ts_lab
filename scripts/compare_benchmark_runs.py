#!/usr/bin/env python3
"""Compare complete tasks in benchmark_full.py progress files, on their common subset.

The geometric mean is of raw task MASE values, not a normalized leaderboard
score. Dataset content identity cannot be proven from the runner metadata.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def load(path):
    return json.loads(path.read_text())


def _score_and_signature(suite, protocol, row):
    if suite == 'gift':
        key = row['dataset']
        score = row['metrics'].get('MASE[0.5]')
        fields = ('dataset', 'prediction_length', 'frequency', 'seasonality',
                  'official_windows', 'official_forecast_instances', 'evaluated_forecast_instances')
        complete = row.get('complete_task') is True
        settings = {k: protocol.get(k) for k in ('protocol_revision', 'to_univariate', 'axis', 'mask_invalid_label')}
    elif suite == 'time':
        key = f"{row['dataset']}/{row['term']}"
        score = row['metrics'].get('MASE')
        fields = ('dataset', 'term', 'prediction_length', 'frequency', 'seasonality',
                  'official_windows', 'official_forecast_instances', 'evaluated_forecast_instances')
        complete = row.get('scope') == 'complete_task'
        settings = {k: protocol.get(k) for k in ('protocol_revision', 'quantile_levels')}
    elif suite == 'fev':
        key = row['task_name']
        score = row.get('MASE')
        fields = ('task_name', 'dataset_config', 'horizon', 'num_windows', 'initial_cutoff',
                  'window_step_size', 'seasonality', 'target', 'num_forecasts', 'dataset_fingerprint',
                  'official_num_windows', 'evaluated_num_windows')
        complete = row.get('complete_task_windows') is True
        settings = {k: protocol.get(k) for k in ('protocol_revision', 'protocol_sha256')}
    else:
        raise ValueError(f'Unsupported suite: {suite}')
    if not complete:
        raise ValueError(f'Incomplete task in completed protocol: {key}')
    return key, score, {'task': {k: row.get(k) for k in fields}, 'evaluator': settings}


def read_run(path):
    path = Path(path).resolve()
    progress = load(path)
    suite = progress['suite']
    tasks = {}
    for group in progress['tasks']:
        if group.get('status') != 'completed':
            continue
        protocol_path = Path(group['protocol'])
        if not protocol_path.is_absolute():
            protocol_path = path.parent / protocol_path
        protocol = load(protocol_path)
        if protocol.get('status') != 'completed':
            raise ValueError(f'Progress references an incomplete protocol: {protocol_path}')
        if len(protocol['results']) != group.get('count'):
            raise ValueError(f'Task count does not match protocol: {protocol_path}')
        for row in protocol['results']:
            key, score, signature = _score_and_signature(suite, protocol, row)
            if key in tasks:
                raise ValueError(f'Duplicate task {key} in {path}')
            tasks[key] = {'score': score, 'signature': signature,
                          'legacy_unverified_resume': group.get('legacy_unverified_resume') is True}
    return progress, tasks


def compare(runs, allow_unverified_data=False):
    if len(runs) < 2:
        raise ValueError('At least two model runs are required')
    loaded = {name: read_run(path) for name, path in runs.items()}
    progresses = [progress for progress, _ in loaded.values()]
    for field in ('suite', 'context_length_max', 'forecast_distribution', 'covariates_used', 'missing_context_policy'):
        if any(p.get(field) != progresses[0].get(field) for p in progresses[1:]):
            raise ValueError(f'Incompatible run setting: {field}')
    common = set.intersection(*(set(tasks) for _, tasks in loaded.values()))
    legacy_common = {key: [name for name, (_, tasks) in loaded.items()
                           if tasks[key]['legacy_unverified_resume']]
                     for key in sorted(common)}
    legacy_common = {key: names for key, names in legacy_common.items() if names}
    dataset_ids = [p.get('run_identity', {}).get('dataset', {}).get('path_size_mtime_sha256') for p in progresses]
    verified_local_metadata = bool(all(dataset_ids) and len(set(dataset_ids)) == 1 and not legacy_common)
    if not verified_local_metadata and not allow_unverified_data:
        raise ValueError('Dataset metadata missing or different, or a common task was resumed without legacy identity verification. Confirm data provenance and pass --allow-unverified-data to proceed.')
    valid = []
    excluded = {}
    for key in sorted(common):
        entries = [tasks[key] for _, tasks in loaded.values()]
        if any(item['signature'] != entries[0]['signature'] for item in entries[1:]):
            raise ValueError(f'Incompatible task protocol: {key}')
        if any(not isinstance(item['score'], (int, float)) or isinstance(item['score'], bool)
               or not math.isfinite(item['score']) or item['score'] < 0 for item in entries):
            excluded[key] = 'A model has missing, nonfinite, or negative MASE'
        else:
            valid.append(key)
    models = {}
    for name, (_, tasks) in loaded.items():
        scores = [tasks[key]['score'] for key in valid]
        models[name] = {'completed_task_count': len(tasks),
                        'common_mase_arithmetic_mean': sum(scores) / len(scores) if scores else None,
                        'common_mase_geometric_mean': math.exp(sum(math.log(x) for x in scores) / len(scores))
                        if scores and all(x > 0 for x in scores) else None}
    return {'suite': progresses[0]['suite'], 'context_length_max': progresses[0].get('context_length_max'),
            'common_complete_task_count': len(common), 'common_valid_mase_task_count': len(valid),
            'common_valid_mase_tasks': valid, 'excluded_tasks': excluded,
            'dataset_local_metadata_matches': verified_local_metadata,
            'legacy_unverified_common_tasks': legacy_common,
            'notes': ['Comparison uses complete tasks shared by all runs. Partial scores are not leaderboard scores.',
                      'Each task has equal weight, including distinct fev tasks sharing a dataset_config.',
                      'MASE uses an in-sample seasonal-naive scale; this geometric mean is not a ratio to seasonal-naive forecast MASE or a normalized leaderboard score.',
                      'Dataset identity checks names, sizes and mtimes, not file content or upstream revision.',
                      'Legacy-resumed common tasks lack verified dataset and evaluator identity, even if the current run identities match.'],
            'models': models,
            'task_mase': {key: {name: tasks[key]['score'] for name, (_, tasks) in loaded.items()} for key in valid}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='append', required=True, metavar='MODEL=PROGRESS_JSON')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--allow-unverified-data', action='store_true')
    args = parser.parse_args()
    runs = {}
    for item in args.run:
        name, sep, path = item.partition('=')
        if not sep or not name or not path or name in runs:
            parser.error('--run must be unique MODEL=PROGRESS_JSON')
        runs[name] = path
    summary = compare(runs, allow_unverified_data=args.allow_unverified_data)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / 'summary.json'
    table_path = args.output_dir / 'task_mase.csv'
    if summary_path.exists() or table_path.exists():
        raise FileExistsError('Output already exists; choose another directory')
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    with table_path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=['task', *runs])
        writer.writeheader()
        for task, scores in summary['task_mase'].items():
            writer.writerow({'task': task, **scores})
    print(json.dumps({'output_dir': str(args.output_dir), 'common_valid_mase_task_count':
                      summary['common_valid_mase_task_count']}))


if __name__ == '__main__':
    main()
