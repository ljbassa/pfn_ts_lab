"""Local pretrained TimePFN adapter for the shared point benchmark.

Uses the pinned upstream 96->96 model; the official wrapper's zero-left-pad
is applied to shorter inputs, and longer forecast horizons are autoregressive.
"""
from __future__ import annotations
import hashlib
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import torch

from pfn_ts.benchmarks.predictor import _prepare_history, _time_data
from pfn_ts.engine.repro import state_digest

class TimePFNForecaster:
    def __init__(self, device='cpu', context_length=96, all_missing='zero'):
        if context_length != 96:
            raise ValueError('The supplied pretrained checkpoint requires context 96')
        source = os.environ.get('PFN_TS_TIMEPFN_SOURCE')
        if not source:
            raise ValueError('Set PFN_TS_TIMEPFN_SOURCE to the pinned TimePFN checkout')
        vendor = Path(source).expanduser().resolve()
        checkpoint = Path(os.environ.get('PFN_TS_TIMEPFN_CHECKPOINT', vendor / 'checkpoints/TimePFN/checkpoint.pth')).expanduser().resolve()
        if not (vendor / 'model/TimePFN.py').is_file() or not checkpoint.is_file():
            raise ValueError('TimePFN source or checkpoint not found; check PFN_TS_TIMEPFN_SOURCE and PFN_TS_TIMEPFN_CHECKPOINT')
        sys.path.insert(0, str(vendor))
        from model.TimePFN import Model
        from evaluate_pretrained_timepfn import MODEL_CONFIG, source_identity, sha256
        self.device = str(device)
        self.context_length = context_length
        torch.manual_seed(2021)
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.model = Model(SimpleNamespace(**MODEL_CONFIG)).float()
        self.model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
        self.model.to(self.device).eval().requires_grad_(False)
        self._digest = state_digest(self.model)
        adapter_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        self.metadata = {
            'model': 'TimePFN official pretrained', 'checkpoint': str(checkpoint),
            'checkpoint_sha256': sha256(checkpoint), 'source_identity': source_identity(vendor),
            'adapter_sha256': adapter_hash, 'context_length_max': 96,
            'native_context_length': 96, 'native_horizon': 96,
            'short_context': 'left zero-padding, matching upstream TimePFN_wrapper',
            'long_horizon': 'recursive non-overlapping 96-step blocks',
            'channels': 'joint channel inference, maximum 160 per contiguous group',
            'time_features': 'upstream frequency-dependent calendar encoding; no external covariates',
            'missing_history': 'ffill then bfill within observed context, all-missing channels zero',
            'normalization': 'official model context-only per-channel mean and standard deviation',
            'parameter_updates': False, 'probabilistic_forecast': False,
            'torch_version': torch.__version__,
        }

    def predict(self, history, prediction_length, freq=None, *, timestamps=None, start=None):
        if isinstance(prediction_length, bool) or int(prediction_length) != prediction_length or prediction_length < 1:
            raise ValueError('prediction_length must be a positive integer')
        values = _prepare_history(history, self.context_length, all_missing='zero')
        _, _, dates, _ = _time_data(len(history), len(values), int(prediction_length), freq, start, timestamps)
        # Upstream's official timeenc=1 calendar features, grouped by cadence.
        # Calendar timestamps are known in advance, never future target values.
        from utils.timefeatures import (SecondOfMinute, MinuteOfHour, HourOfDay,
            DayOfWeek, DayOfMonth, DayOfYear, MonthOfYear, WeekOfYear)
        delta = float(np.median((dates[1:] - dates[:-1]).total_seconds()))
        if delta < 60:
            classes = (SecondOfMinute, MinuteOfHour, HourOfDay, DayOfWeek, DayOfMonth, DayOfYear)
        elif delta < 3600:
            classes = (MinuteOfHour, HourOfDay, DayOfWeek, DayOfMonth, DayOfYear)
        elif delta < 86400:
            classes = (HourOfDay, DayOfWeek, DayOfMonth, DayOfYear)
        elif delta < 6*86400:
            classes = (DayOfWeek, DayOfMonth, DayOfYear)
        elif delta < 27*86400:
            classes = (DayOfMonth, WeekOfYear)
        elif delta < 330*86400:
            classes = (MonthOfYear,)
        else:
            classes = ()
        marks = (np.stack([np.asarray(cls()(dates), dtype=np.float32) for cls in classes], axis=1)
                 if classes else np.empty((len(dates), 0), dtype=np.float32))
        past_marks, future_marks = marks[:len(values)], marks[len(values):]
        if len(values) < 96:
            pad = 96-len(values)
            values = np.pad(values, ((pad, 0), (0, 0)))
            past_marks = np.pad(past_marks, ((pad, 0), (0, 0)))
        outputs = []
        remaining = int(prediction_length)
        with torch.inference_mode():
            while remaining:
                forecasts = []
                for first in range(0, values.shape[1], 160):
                    x = torch.from_numpy(values[None, :, first:first+160].copy()).to(self.device)
                    mark = torch.from_numpy(past_marks[None].copy()).to(self.device) if past_marks.shape[1] else None
                    result = self.model(x, mark, None, None).detach().cpu().numpy()[0]
                    forecasts.append(result)
                block = np.concatenate(forecasts, axis=1)
                if block.shape != (96, values.shape[1]) or not np.isfinite(block).all():
                    raise ValueError('TimePFN returned nonfinite or malformed prediction')
                count = min(remaining, 96)
                outputs.append(block[:count])
                remaining -= count
                values = np.concatenate([values, block[:count]], axis=0)[-96:]
                past_marks = np.concatenate([past_marks, future_marks[:count]], axis=0)[-96:]
                future_marks = future_marks[count:]
        return np.concatenate(outputs, axis=0)

    def verify_unchanged(self):
        if state_digest(self.model) != self._digest:
            raise RuntimeError('TimePFN state changed during evaluation')
