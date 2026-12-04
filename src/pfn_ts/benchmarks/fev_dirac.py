"""Score deterministic point forecasts with the official fev-bench metrics.

The identical point is supplied for every quantile: it is a degenerate
distribution, not an uncertainty model. Official task settings, origins,
quantiles, SQL and extra metrics are otherwise preserved.
"""
from __future__ import annotations

import csv
from importlib import metadata
import json
from pathlib import Path
import time
from typing import Any

from .fev_bench import (_deps, _load_tasks, _predict_window, _json_safe,
                        PROTOCOL_URL, PROTOCOL_REVISION, PROTOCOL_SHA256)


def run_fev_dirac(forecaster: Any, *, output_dir, datasets, model_name,
                  data_revision=None, data_root=None):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'protocol.json').exists():
        raise FileExistsError(f'Output already exists: {out}')
    versions = {}
    for name in ('fev', 'datasets', 'numpy', 'pandas'):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    record = {
        'benchmark': 'fev-bench', 'status': 'running', 'complete_benchmark': False,
        'leaderboard_submission_ready': False, 'protocol_url': PROTOCOL_URL,
        'protocol_revision': PROTOCOL_REVISION, 'protocol_sha256': PROTOCOL_SHA256,
        'dataset_revision': data_revision, 'dataset_root': str(data_root) if data_root else None,
        'forecast_distribution': 'degenerate_point_forecast',
        'uncertainty_note': 'All quantiles equal the point forecast; SQL/WQL are official scores for a degenerate distribution, not calibrated uncertainty.',
        'covariates_note': 'Known, past and static covariates ignored for every model.',
        'forecaster': getattr(forecaster, 'metadata', {}), 'versions': versions,
        'requested_datasets': list(datasets), 'results': [],
    }

    def save():
        (out / 'protocol.json').write_text(json.dumps(_json_safe(record), indent=2, ensure_ascii=False, allow_nan=False) + '\n')

    save()
    try:
        fev = _deps()
        configs = [c for c in _load_tasks() if c.get('dataset_config') in datasets]
        if not configs:
            raise ValueError(f'Unknown fev-bench dataset: {datasets}')
        for config in configs:
            task = fev.Task(**config)
            start = time.monotonic()
            predictions = []
            for window in task.iter_windows():
                point_predictions = _predict_window(forecaster, task, window)
                for column in point_predictions.values():
                    for item in column:
                        for q in task.quantile_levels:
                            item[str(q)] = list(item['predictions'])
                predictions.append(point_predictions)
            summary = task.evaluation_summary(predictions, model_name=model_name,
                                              inference_time_s=time.monotonic() - start)
            summary['trained_on_this_dataset'] = None
            summary['official_eval_metric'] = task.eval_metric
            summary['official_num_windows'] = task.num_windows
            summary['evaluated_num_windows'] = task.num_windows
            summary['complete_task_windows'] = True
            summary['target_covariates_used'] = False
            summary['forecast_distribution'] = 'degenerate_point_forecast'
            record['results'].append(summary)
            forecaster.verify_unchanged()
            save()
        keys = sorted({k for row in record['results'] for k in row})
        with (out / 'results.csv').open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=keys)
            writer.writeheader()
            for row in record['results']:
                writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v
                                 for k, v in _json_safe(row).items()})
        record['status'] = 'completed'
        save()
        return record
    except Exception as exc:
        record['status'] = 'failed'
        record['error'] = {'type': type(exc).__name__, 'message': str(exc)}
        save()
        raise
