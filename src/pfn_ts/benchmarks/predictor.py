"""Zero-shot point forecasts from an existing synthetic PFN-TS checkpoint."""
from __future__ import annotations

import hashlib
import subprocess
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pfn_ts.data.episodes import ForecastInputs
from pfn_ts.data.calendar import running_calendar_features
from pfn_ts.data.continuous_calendar import continuous_calendar_features
from pfn_ts.engine.repro import state_digest
from pfn_ts.synthetic.checkpoints import read, restore_weights
from pfn_ts.model import TemporalPFN


def _source_identity():
    """Identify the checked-out model and the uncommitted evaluation adapter."""
    src = Path(__file__).resolve().parents[2]
    digest = hashlib.sha256()
    for path in sorted((src / 'pfn_ts').rglob('*.py')):
        digest.update(str(path.relative_to(src)).encode('utf-8') + b'\0')
        digest.update(path.read_bytes())
        digest.update(b'\0')
    try:
        revision = subprocess.check_output(
            ['git', '-C', str(src), 'rev-parse', 'HEAD'], text=True,
            stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    return {'git_revision': revision, 'pfn_ts_python_tree_sha256': digest.hexdigest()}


def _prepare_history(history, context_length, *, all_missing='reject'):
    if all_missing not in ('reject', 'zero'):
        raise ValueError('all_missing must be reject or zero')
    values = np.asarray(history, dtype=np.float32)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or not values.shape[0] or not values.shape[1]:
        raise ValueError('history must be a nonempty [time, channel] array')
    values = values[-context_length:].copy()
    if np.isinf(values).any():
        raise ValueError('infinite history values are unsupported')
    # Use only observations available at the forecast origin. Backfill leading
    # gaps with the first observed value; never inspect forecast labels.
    if np.isnan(values).any():
        values = pd.DataFrame(values).ffill().bfill().to_numpy(dtype=np.float32)
        if all_missing == 'zero':
            values = np.nan_to_num(values, nan=0.0)
    if not np.isfinite(values).all():
        raise ValueError('a context channel contains no observed values')
    return values


def _time_data(history_length, context_length, prediction_length, freq, start, timestamps):
    if timestamps is not None:
        ts = pd.DatetimeIndex(timestamps)
        if len(ts) != history_length + prediction_length:
            raise ValueError('timestamps must include all history and forecast times')
    else:
        if freq is None:
            raise ValueError('freq or explicit history and forecast timestamps are required')
        # A GluonTS Period carries the exact offset and calendar anchor.
        if isinstance(start, pd.Period):
            periods = pd.period_range(start=start, periods=history_length + prediction_length)
            ts = periods.to_timestamp()
        else:
            ts = pd.date_range(start=start if start is not None else '1900-01-01',
                               periods=history_length + prediction_length, freq=freq)
    if ts.hasnans or not ts.is_monotonic_increasing or ts.has_duplicates:
        raise ValueError('timestamps must be finite and strictly increasing')
    # Subtract before converting to float, preserving sub-hour resolutions.
    selected = ts[-(context_length + prediction_length):]
    hours = np.asarray((selected - selected[0]).total_seconds(), dtype=np.float64) / 3600.0
    global_hours = np.asarray((selected - ts[0]).total_seconds(), dtype=np.float64) / 3600.0
    return hours[:context_length], hours[context_length:], selected, global_hours


def _time_coordinates(history_length, context_length, prediction_length, freq, start, timestamps):
    tc, tq, _, _ = _time_data(history_length, context_length, prediction_length, freq, start, timestamps)
    return tc, tq


def _calendar_metadata(mode, selected, history_length, context_length, global_hours):
    if mode == 'relative':
        return None, None
    if mode == 'running_calendar':
        indices = np.arange(history_length - context_length, history_length - context_length + len(selected))
        features = running_calendar_features(selected, observation_indices=indices, elapsed_hours=global_hours)
    elif mode == 'continuous_calendar14':
        features = continuous_calendar_features(selected[:context_length], selected[context_length:])
    else:
        raise ValueError(f'Unsupported time feature mode: {mode}')
    return features[None, :context_length], features[None, context_length:]


def _load_compatible_model(path, device):
    # Legacy checkpoints predate the channel-attention block. Its replacement
    # by Identity recreates that architecture while keeping strict weight checks.
    saved = read(path)
    cfg = deepcopy(saved['config'])
    cfg['run']['device'] = str(device)
    model = TemporalPFN(cfg).to(device)
    feature_state = saved['feature_state']
    has_channel_state = any(k.startswith('channel_interaction.') for k in feature_state)
    if (not has_channel_state and cfg['module'].get('time_feature_mode', 'relative') == 'relative'
            and hasattr(model.feature_generator, 'channel_interaction')):
        model.feature_generator.channel_interaction = torch.nn.Identity()
    restore_weights(model, saved)
    model._fresh_real_validation_manifest = saved.get('real_validation_manifest', {})
    model.eval()
    return model, saved, cfg


class PFNForecaster:
    def __init__(self, checkpoint, *, device='cuda:0', context_length=512, task_chunk_size=1, all_missing='reject'):
        if context_length < 1 or task_chunk_size < 1:
            raise ValueError('context_length and task_chunk_size must be positive')
        self.checkpoint = Path(checkpoint).expanduser().resolve()
        self.device = str(device)
        self.context_length = int(context_length)
        if all_missing not in ('reject', 'zero'):
            raise ValueError('all_missing must be reject or zero')
        self.all_missing = all_missing
        torch.manual_seed(0)
        np.random.seed(0)
        torch.set_num_threads(4)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.model, saved, cfg = _load_compatible_model(self.checkpoint, device=self.device)
        if getattr(self.model.backbone, 'debug_only', False):
            raise ValueError('Benchmark requires a pretrained PFN, not a debug model')
        self.time_feature_mode = cfg['module'].get('time_feature_mode', 'relative')
        self.model.eval().requires_grad_(False)
        self.model.chunk = task_chunk_size
        self._digest = state_digest(self.model)
        with self.checkpoint.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        provenance = saved.get('provenance', {})
        self.metadata = {
            'model': 'PFN-TS', 'checkpoint': str(self.checkpoint), 'checkpoint_sha256': digest,
            'global_update': saved.get('global_update'), 'phase': saved.get('phase'),
            'checkpoint_selection': saved.get('selection'),
            'backbone': self.model.backbone.identity(),
            'context_length_max': self.context_length, 'task_chunk_size': task_chunk_size,
            'normalization': 'context-only per-channel mean and standard deviation',
            'missing_history': 'forward fill then backfill leading missing values within observed context; all-missing channel policy: ' + all_missing,
            'time_coordinate': 'elapsed hours from selected context start, derived from dataset timestamps',
            'time_feature_mode': self.time_feature_mode,
            'calendar_timestamps': 'dataset-provided timestamps or start and frequency; start is required for calendar modes',
            'parameter_updates': False, 'probabilistic_forecast': False,
            'source_identity': _source_identity(),
            'training_exposure': {k: provenance.get(k) for k in ('strict_synthetic',
                'real_gradient_exposure', 'real_selection_exposure', 'real_monitoring_exposure',
                'architecture_search_disclosure', 'pretrained_pfn_pretraining')},
            'channel_interaction': (hasattr(self.model.feature_generator, 'channel_interaction')
                                    and not isinstance(self.model.feature_generator.channel_interaction,
                                                       torch.nn.Identity)),
            'torch_version': torch.__version__,
        }

    def predict(self, history, prediction_length, freq=None, *, timestamps=None, start=None):
        if isinstance(prediction_length, bool) or int(prediction_length) != prediction_length or prediction_length < 1:
            raise ValueError('prediction_length must be a positive integer')
        prediction_length = int(prediction_length)
        if self.time_feature_mode != 'relative' and timestamps is None and start is None:
            raise ValueError('calendar modes require actual timestamps or a dataset start time')
        original_length = len(history)
        values = _prepare_history(history, self.context_length, all_missing=self.all_missing)
        tc, tq, selected, global_hours = _time_data(
            original_length, len(values), prediction_length, freq, start, timestamps)
        fc, fq = _calendar_metadata(self.time_feature_mode, selected, original_length,
                                    len(values), global_hours)
        inputs = ForecastInputs(torch.from_numpy(values[None]),
                                torch.from_numpy(tc[None]), torch.from_numpy(tq[None]),
                                fc, fq).to(self.device)
        with torch.no_grad():
            result = self.model(inputs).detach().cpu().numpy()[0]
        if result.shape != (prediction_length, values.shape[1]) or not np.isfinite(result).all():
            raise ValueError('model returned nonfinite forecasts or an unexpected shape')
        return result

    def verify_unchanged(self):
        if state_digest(self.model) != self._digest:
            raise RuntimeError('model parameters or buffers changed during evaluation')
