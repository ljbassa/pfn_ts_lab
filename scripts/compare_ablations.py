#!/usr/bin/env python
"""Compare completed, compatible arms; never launch missing runs."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path

ARMS = ('A', 'B', 'C', 'D')
CHECK_KEYS = ('suite_id', 'profile', 'seed', 'common_config_sha256',
              'python_source_sha256', 'launcher_sha256',
              'initial_frontend_sha256', 'backbone_initial_sha256',
              'train_corpus_sha256', 'validation_corpus_sha256', 'fixed_validation_sha256')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite-dir', required=True, help='Suite/profile directory')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    root = Path(args.suite_dir)
    runs = {}
    for arm in ARMS:
        path = root/arm/f'seed_{args.seed}'
        manifest = path/'run_manifest.json'
        status = path/'status.json'
        if not manifest.exists() or not status.exists():
            continue
        m, s = json.loads(manifest.read_text()), json.loads(status.read_text())
        if (s.get('status') != 'max_updates' or
                int(m.get('global_update', -1)) != int(m['training']['max_updates'])):
            continue
        evals = {}
        for csv_path in (path/'evaluation').glob('*/evaluation.csv'):
            with csv_path.open(newline='') as f:
                for row in csv.DictReader(f):
                    if row['method'] == 'model':
                        key = (row['dataset'], row['L'], row['H'], row['stride'])
                        if key in evals:
                            raise ValueError(f'Duplicate evaluation {key}: {path}')
                        evals[key] = row
        runs[arm] = {'manifest':m, 'evaluations':evals}
    contrasts = {'event_direct':('B','A'), 'event_residual':('D','C'),
                 'residual_base':('C','A'), 'residual_event':('D','B')}
    keys = sorted({key for run in runs.values() for key in run['evaluations']})
    output = {'existing_completed_arms':sorted(runs), 'missing_or_incomplete':sorted(set(ARMS)-set(runs)),
              'results':[], 'note':'negative delta means lower error; missing runs are never started'}
    for key in keys:
        record = {'dataset':key[0], 'L':key[1], 'H':key[2], 'stride':key[3], 'contrasts':{}}
        for label, (left,right) in contrasts.items():
            if left not in runs or right not in runs:
                record['contrasts'][label] = {'status':'unavailable', 'reason':'missing arm'}
                continue
            a,b = runs[left],runs[right]
            mismatches = [k for k in CHECK_KEYS if a['manifest'].get(k) is None or
                          a['manifest'].get(k) != b['manifest'].get(k)]
            left_lineage = a['manifest'].get('pairing_lineage') or {}
            right_lineage = b['manifest'].get('pairing_lineage') or {}
            for lineage_key in ('episodes', 'base_crop_sha256'):
                if (left_lineage.get(lineage_key) is None or
                        left_lineage.get(lineage_key) != right_lineage.get(lineage_key)):
                    mismatches.append('pairing_lineage.' + lineage_key)
            if {left, right} == {'B', 'D'}:
                k = 'event_realization_sha256'
                if left_lineage.get(k) is None or left_lineage.get(k) != right_lineage.get(k):
                    mismatches.append('pairing_lineage.' + k)
            if key not in a['evaluations'] or key not in b['evaluations']:
                record['contrasts'][label] = {'status':'unavailable', 'reason':'missing evaluation'}
                continue
            ea,eb = a['evaluations'][key],b['evaluations'][key]
            for k in ('metric_scale','origin_sha256','target_file_sha256'):
                if not ea.get(k) or ea[k] != eb.get(k):
                    mismatches.append(k)
            for arm_name, run, row in ((left, a, ea), (right, b, eb)):
                if (not run['manifest'].get('best_checkpoint_sha256') or
                        row.get('checkpoint_sha256') != run['manifest']['best_checkpoint_sha256']):
                    mismatches.append(arm_name + '.checkpoint_is_not_selected_best')
            if mismatches:
                record['contrasts'][label] = {'status':'incompatible', 'fields':mismatches}
            else:
                record['contrasts'][label] = {'status':'ok', 'mse_delta':float(ea['mse'])-float(eb['mse']),
                                               'mae_delta':float(ea['mae'])-float(eb['mae'])}
        ec,ed = record['contrasts']['event_direct'],record['contrasts']['event_residual']
        record['interaction_mse'] = (ed['mse_delta']-ec['mse_delta']
                                     if all(c['status']=='ok' for c in record['contrasts'].values()) else None)
        output['results'].append(record)
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
