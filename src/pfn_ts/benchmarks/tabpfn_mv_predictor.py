"""Benchmark interface for the local paper-based TabPFN-TS-MV implementation."""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .tabpfn_calendar_features import build_ts_features
from .tabpfn_predictor import local_source, model_digest


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


class TabPFNMVForecaster:
    def __init__(self, device='cpu', context_length=96, all_missing='reject'):
        root = local_source()
        checkpoint = Path(os.environ.get('PFN_TS_TABPFN_CHECKPOINT', root / 'models/tabpfn-v2-regressor-2noar4o2.ckpt')).expanduser().resolve()
        if not checkpoint.is_file():
            raise ValueError(f'TabPFN checkpoint not found: {checkpoint}; set PFN_TS_TABPFN_CHECKPOINT')
        sys.path.insert(0, str(root))
        from pfn_bench.backend import BackendConfig, TabPFNBackend
        import pfn_bench.backend as backend_module
        if Path(backend_module.__file__).resolve() != (root / 'pfn_bench/backend.py').resolve():
            raise RuntimeError('A different pfn_bench source is already imported; use a fresh process')
        import pfn_bench.forecast as local_forecast
        # Allow variable-length calendar intervals while retaining the original features.
        local_forecast.build_ts_features = build_ts_features
        self.forecast_config = local_forecast.ForecastConfig
        self.forecast_window = local_forecast.forecast_window
        self.checkpoint = checkpoint
        self.context_length = context_length
        if all_missing not in ('reject', 'zero'):
            raise ValueError('all_missing must be reject or zero')
        self.all_missing = all_missing
        self.backend = TabPFNBackend(BackendConfig(device=device, model_path=str(checkpoint),
                                                  n_estimators=8, seed=0, point='mean'))
        self.initial_hash = sha(checkpoint)
        self.initial_model_digest = None
        self.calls = 0
        source_hashes = {str(p): sha(p) for p in sorted((root / 'pfn_bench').glob('*.py'))}
        self.metadata = {'model': 'TabPFN-TS-MV', 'implementation': 'local paper-based reimplementation; not official TS-MV code',
                         'local_source': str(root), 'source_file_sha256': source_hashes,
                         'adapter_sha256': sha(Path(__file__)),
                         'calendar_feature_copy_sha256': sha(Path(__file__).with_name('tabpfn_calendar_features.py')),
                         'calendar_feature_change': 'allow strictly increasing timestamps with variable calendar interval lengths',
                         'checkpoint': str(checkpoint), 'checkpoint_sha256': self.initial_hash,
                         'context_length_max': context_length, 'n_estimators': 8, 'seed': 0,
                         'point': 'mean', 'asf_top_k': 5,
                         'normalization': 'per channel mean and std computed on selected context',
                         'missing_history': 'forward fill then backfill leading gaps in selected context; all-missing channel policy: ' + all_missing,
                         'channel_handling': 'flatten context and channel as training rows, categorical channel id; per-channel ranked seasonal features',
                         'parameter_updates': False, 'probabilistic_forecast': False}
        self.source_hashes = source_hashes

    def predict(self, history, prediction_length, freq=None, *, timestamps=None, start=None):
        values = np.asarray(history, dtype=np.float32)
        if values.ndim == 1:
            values = values[:, None]
        if values.ndim != 2 or not len(values) or not values.shape[1]:
            raise ValueError('history must be nonempty [time, channel]')
        n = len(values)
        values = values[-self.context_length:].copy()
        if np.isinf(values).any():
            raise ValueError('infinite history values are unsupported')
        if np.isnan(values).any():
            values = pd.DataFrame(values).ffill().bfill().to_numpy(dtype=np.float32)
            if self.all_missing == 'zero':
                values = np.nan_to_num(values, nan=0.0)
        if not np.isfinite(values).all():
            raise ValueError('a context channel contains no observed values')
        if timestamps is not None:
            dates = pd.DatetimeIndex(timestamps)
            if len(dates) != n + prediction_length:
                raise ValueError('timestamps must include past and forecast')
        elif isinstance(start, pd.Period):
            dates = pd.period_range(start=start, periods=n + prediction_length).to_timestamp()
        elif freq is not None and start is not None:
            dates = pd.date_range(start=start, periods=n + prediction_length, freq=freq)
        else:
            raise ValueError('timestamps or start and freq required')
        dates = dates[-(len(values) + prediction_length):]
        config = self.forecast_config(method='ts-mv', context=len(values), horizon=prediction_length,
                                protocol='strict', asf_top_k=5)
        pred, _ = self.forecast_window(values, dates, config, self.backend)
        self.calls += 1
        if self.initial_model_digest is None:
            self.initial_model_digest = model_digest(next(iter(self.backend._models.values())).model_)
        if self.calls % 50 == 0:
            print(f'TabPFN-TS-MV forecasts completed: {self.calls}', flush=True)
        return pred

    def verify_unchanged(self):
        if sha(self.checkpoint) != self.initial_hash or any(sha(Path(p)) != h for p, h in self.source_hashes.items()):
            raise RuntimeError('model checkpoint or local source changed during evaluation')
        if self.initial_model_digest is not None:
            if model_digest(next(iter(self.backend._models.values())).model_) != self.initial_model_digest:
                raise RuntimeError('model weights changed during inference')
