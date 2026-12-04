"""Adapt the existing etth_pfn_benchmark TabPFN-TS to benchmark forecast origins."""
from __future__ import annotations
import hashlib
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .tabpfn_calendar_features import build_ts_features

def local_source():
    value = os.environ.get('PFN_TS_TABPFN_SOURCE')
    if not value:
        raise ValueError('Set PFN_TS_TABPFN_SOURCE to the etth_pfn_benchmark checkout')
    root = Path(value).expanduser().resolve()
    if not (root / 'pfn_bench/backend.py').is_file():
        raise ValueError(f'PFN_TS_TABPFN_SOURCE does not contain pfn_bench/backend.py: {root}')
    return root


def sha256_file(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def model_digest(model):
    h = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class TabPFNTSForecaster:
    def __init__(self, device='cpu', context_length=96, all_missing='reject'):
        root = local_source()
        checkpoint = Path(os.environ.get('PFN_TS_TABPFN_CHECKPOINT', root / 'models/tabpfn-v2-regressor-2noar4o2.ckpt')).expanduser().resolve()
        if not checkpoint.is_file():
            raise ValueError(f'TabPFN checkpoint not found: {checkpoint}; set PFN_TS_TABPFN_CHECKPOINT')
        sys.path.insert(0, str(root))
        from pfn_bench.backend import BackendConfig, make_backend
        import pfn_bench.backend as backend_module
        if Path(backend_module.__file__).resolve() != (root / 'pfn_bench/backend.py').resolve():
            raise RuntimeError('A different pfn_bench source is already imported; use a fresh process')
        self.checkpoint = checkpoint
        self.context_length = context_length
        if all_missing not in ('reject', 'zero'):
            raise ValueError('all_missing must be reject or zero')
        self.all_missing = all_missing
        self.backend = make_backend(BackendConfig(name='tabpfn', device=device,
            n_estimators=8, seed=0, point='mean', model_path=str(checkpoint), cpu_threads=4))
        self._checkpoint_digest = sha256_file(checkpoint)
        self._initial_digest = None
        self.calls = 0
        self.metadata = {
            'model': 'TabPFN-TS', 'implementation': 'local etth_pfn_benchmark TS 1.0.4 independent feature reimplementation',
            'implementation_note': 'Calendar features are identical to the local implementation; spacing validation accepts calendar frequencies with variable month/year durations.',
            'checkpoint': str(checkpoint), 'checkpoint_sha256': self._checkpoint_digest,
            'backend_sha256': sha256_file(root / 'pfn_bench/backend.py'),
            'local_features_sha256': sha256_file(root / 'pfn_bench/ts_features.py'),
            'evaluation_features_sha256': sha256_file(Path(__file__).with_name('tabpfn_calendar_features.py')),
            'adapter_sha256': sha256_file(Path(__file__)),
            'context_length_max': context_length, 'n_estimators': 8, 'seed': 0, 'point': 'mean',
            'asf_top_k': 5, 'device': device, 'cpu_threads': 4,
            'missing_history': 'context only: ffill then bfill; all-missing channel policy: ' + all_missing + '; reject infinity',
            'normalization': 'local TS adapter raw scale with TabPFN internal preprocessing',
            'channels': 'independent per channel', 'parameter_updates': False,
            'torch_version': torch.__version__, 'probabilistic_forecast': False,
        }

    def predict(self, history, prediction_length, freq=None, *, timestamps=None, start=None):
        raw = np.asarray(history, dtype=np.float32)
        if raw.ndim == 1: raw = raw[:, None]
        if raw.ndim != 2 or len(raw) < 2 or not raw.shape[1]:
            raise ValueError('TabPFN-TS requires [time>=2, channel>=1]')
        values = raw[-self.context_length:].copy()
        if np.isinf(values).any(): raise ValueError('infinite values')
        values = pd.DataFrame(values).ffill().bfill().to_numpy(dtype=np.float64)
        if self.all_missing == 'zero': values = np.nan_to_num(values, nan=0.0)
        if not np.isfinite(values).all(): raise ValueError('all-missing context channel')
        if timestamps is not None:
            dates = pd.DatetimeIndex(timestamps)
            if len(dates) != len(raw) + prediction_length:
                raise ValueError('timestamps length mismatch')
        elif isinstance(start, pd.Period):
            dates = pd.period_range(start=start, periods=len(raw)+prediction_length).to_timestamp()
        elif start is not None and freq:
            dates = pd.date_range(start=start, periods=len(raw)+prediction_length, freq=freq)
        else: raise ValueError('actual timestamps or start and frequency required')
        dates = dates[-(len(values)+prediction_length):]
        out = np.empty((prediction_length, values.shape[1]), dtype=np.float64)
        for channel in range(values.shape[1]):
            x, q, _ = build_ts_features(values[:, channel], dates, prediction_length, top_k=5)
            out[:, channel] = self.backend.predict(x, values[:, channel], q)
            self.calls += 1
            if self._initial_digest is None:
                self._initial_digest = model_digest(self.backend._models[()].model_)
            if self.calls % 50 == 0:
                print(f'TabPFN-TS channel forecasts completed: {self.calls}', flush=True)
        if not np.isfinite(out).all(): raise ValueError('nonfinite forecast')
        return out

    def verify_unchanged(self):
        if sha256_file(self.checkpoint) != self._checkpoint_digest: raise RuntimeError('checkpoint changed')
        if self._initial_digest is not None:
            if model_digest(self.backend._models[()].model_) != self._initial_digest:
                raise RuntimeError('model weights changed during inference')
