"""GIFT scoring on its univariate targets with a joint multivariate context.

This is a separate experiment: GIFT's native dataset/window definitions and
univariate target metrics are retained, while all observed channels belonging
to an original item are made available to the model at each forecast origin.
It must not be mixed with the existing channel-independent GIFT results.
"""
from __future__ import annotations

import argparse
import json
import os
from itertools import islice
from pathlib import Path

import numpy as np

from pfn_ts.benchmarks import gift_eval as gift
from pfn_ts.benchmarks.cache import CachedForecaster
from benchmark_full import make_model


class JointContextPredictor:
    """Expand joint predictions in the exact order of official target entries."""

    def __init__(self, model, dataset, deps, context_length=96):
        self.model, self.dataset, self.deps = model, dataset, deps
        self.context_length = context_length
        self.joint = {}
        self.predictions = {}
        self.predicted_items = 0
        for entry in dataset.test_data.input:
            y = np.asarray(entry['target'], dtype=np.float32)
            if y.ndim != 2 or y.shape[0] != dataset.target_dim or y.shape[1] < 2:
                raise ValueError('Expected [channels,time] for original GIFT input')
            key = (str(entry['item_id']), str(entry['start']), y.shape[1])
            if key in self.joint:
                raise ValueError(f'Duplicate multivariate origin: {key}')
            selected = y[:, -context_length:].T.copy()
            self.joint[key] = (selected, entry['start'] + (y.shape[1] - len(selected)))

    def predict(self, data, **kwargs):
        for entry in data:
            name = str(entry['item_id'])
            parent, sep, dim = name.rpartition('_dim')
            if not sep or not dim.isdecimal():
                raise ValueError(f'Unexpected official channel item id: {name}')
            channel = int(dim)
            uni = np.asarray(entry['target'], dtype=np.float32)
            key = (parent, str(entry['start']), len(uni))
            if uni.ndim != 1 or key not in self.joint:
                raise ValueError(f'Unmatched GIFT original multivariate origin: {key}')
            history, start = self.joint[key]
            if channel >= history.shape[1] or not np.array_equal(
                    uni[-len(history):], history[:, channel], equal_nan=True):
                raise ValueError(f'Univariate channel history does not align: {name}')
            if key not in self.predictions:
                pred = np.asarray(self.model.predict(history, self.dataset.prediction_length,
                                  freq=self.dataset.freq, start=start), dtype=np.float32)
                if pred.shape != (self.dataset.prediction_length, history.shape[1]) or not np.isfinite(pred).all():
                    raise ValueError('Invalid joint point forecast')
                self.predictions[key] = pred
            point = self.predictions[key][:, channel]
            self.predicted_items += 1
            yield self.deps.QuantileForecast(
                forecast_arrays=np.repeat(point[None, :], len(gift.FORECAST_KEYS), axis=0),
                forecast_keys=list(gift.FORECAST_KEYS),
                start_date=self.deps.forecast_start(entry), item_id=entry.get('item_id'))


def run_joint(model, *, output_dir, dataset_root, dataset, term, max_items=None):
    tasks = gift.resolve_tasks([dataset], [term])
    if max_items is not None and max_items < 1:
        raise ValueError('max_items must be positive')
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'protocol.json'
    if path.exists():
        raise FileExistsError(path)
    record = {'benchmark': 'GIFT-Eval', 'status': 'running', 'model': model.metadata,
              'dataset_root': str(Path(dataset_root).resolve()),
              'dataset': dataset, 'term': term, 'protocol_revision': gift.PROTOCOL_REVISION,
              'channel_protocol': 'joint observed context; official univariate labels, origins and GluonTS metrics',
              'leaderboard_submission_ready': False, 'complete_task': False,
              'point_forecast_quantiles': 'all quantiles equal point estimate',
              'context_length_max': model.metadata['context_length_max'], 'future_covariates': False}
    path.write_text(json.dumps(record, indent=2) + '\n')
    old = os.environ.get('PFN_TS_GIFT_JOINT_ROOT')
    os.environ['PFN_TS_GIFT_JOINT_ROOT'] = str(Path(dataset_root).resolve())
    try:
        deps = gift._dependencies()
        original = deps.Dataset(name=dataset, term=term, to_univariate=False,
                                storage_env_var='PFN_TS_GIFT_JOINT_ROOT')
        if original.target_dim <= 1:
            raise ValueError('This separate experiment requires a genuinely multivariate item')
        univariate = deps.Dataset(name=dataset, term=term, to_univariate=True,
                                  storage_env_var='PFN_TS_GIFT_JOINT_ROOT')
        data = univariate.test_data
        count = len(data)
        if count != len(original.test_data) * original.target_dim:
            raise ValueError('Original and expanded GIFT test instances do not match')
        if max_items is not None:
            data = gift._LimitedTestData(data, max_items)
        predictor = JointContextPredictor(model, original, deps, model.metadata['context_length_max'])
        result = deps.evaluate_model(predictor, test_data=data, metrics=deps.metrics,
            batch_size=32, axis=None, mask_invalid_label=True, allow_nan_forecast=False,
            seasonality=deps.get_seasonality(original.freq))
        metrics = {k: float(np.asarray(result[k]).reshape(-1)[0]) for k in gift.METRIC_NAMES}
        record.update(status='completed', official_forecast_instances=count,
                      evaluated_forecast_instances=predictor.predicted_items,
                      original_joint_origins=len(predictor.joint),
                      predicted_joint_origins=len(predictor.predictions),
                      target_dim=original.target_dim,
                      complete_task=predictor.predicted_items == count,
                      metrics={k: v if np.isfinite(v) else None for k, v in metrics.items()})
        if hasattr(model, 'verify_unchanged'):
            model.verify_unchanged()
    except Exception as exc:
        record['status'] = 'failed'
        record['error'] = {'type': type(exc).__name__, 'message': str(exc)}
        raise
    finally:
        if old is None:
            os.environ.pop('PFN_TS_GIFT_JOINT_ROOT', None)
        else:
            os.environ['PFN_TS_GIFT_JOINT_ROOT'] = old
        path.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['pfn_ts','timestral','tabpfn_ts','tabpfn_ts_mv','timepfn','chronos_2'], required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--term', choices=['short','medium','long'], required=True)
    parser.add_argument('--device', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--context-length', type=int, default=96)
    parser.add_argument('--max-items', type=int)
    args = parser.parse_args()
    model = CachedForecaster(make_model(args.model, args.device, args.checkpoint, args.context_length), args.output_dir / 'joint_forecasts.sqlite')
    try:
        result = run_joint(model, output_dir=args.output_dir, dataset_root=args.dataset_root,
                           dataset=args.dataset, term=args.term, max_items=args.max_items)
        print(json.dumps(result, indent=2))
    finally:
        model.close()


if __name__ == '__main__':
    main()
