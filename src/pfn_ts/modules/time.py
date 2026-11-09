"""Legacy time bases and bounded, episode-local continuous calendar features."""
import math
import torch
from torch import nn


class TimeFeatures(nn.Module):
    def __init__(self, periods_hours=(6.,24.,168.,720.), scale_hours=96.):
        super().__init__()
        self.register_buffer('periods',torch.tensor(periods_hours,dtype=torch.float32))
        self.scale_hours=float(scale_hours)

    @property
    def out_dim(self): return 1+2*self.periods.numel()

    def forward(self, times, origin):
        # origin is the last observed timestamp, never the last requested query.
        tau=(times-origin).float()
        angle=2*math.pi*tau.unsqueeze(-1)/self.periods
        return torch.cat([tau.unsqueeze(-1)/self.scale_hours,angle.sin(),angle.cos()],dim=-1)


# Keep TimeFeatures above unchanged: historical checkpoints include its periods
# buffer and depend on the original context-relative arithmetic.
def validate_time_feature_config(cfg):
    """Validate a module config without adding keys to saved legacy configs."""
    mode = cfg.get('time_feature_mode', 'relative')
    if mode not in ('relative', 'running_calendar', 'continuous_calendar14'):
        raise ValueError('module.time_feature_mode must be relative, running_calendar or continuous_calendar14')
    if mode == 'relative':
        periods = cfg.get('periods_hours', (6., 24., 168., 720.))
        if (not isinstance(periods, (list, tuple)) or not periods or
                any(isinstance(value, bool) or not isinstance(value, (int, float)) or
                    not math.isfinite(value) or value <= 0 for value in periods)):
            raise ValueError('Time periods must be finite and positive')
        scale = cfg.get('time_scale_hours', 96.)
        if (isinstance(scale, bool) or not isinstance(scale, (int, float)) or
                not math.isfinite(scale) or scale <= 0):
            raise ValueError('time_scale_hours must be finite and positive')


def time_feature_dim(cfg):
    """Return d_psi for a module config; a missing selector means legacy mode."""
    validate_time_feature_config(cfg)
    if cfg.get('time_feature_mode', 'relative') == 'continuous_calendar14':
        from ..data.continuous_calendar import CONTINUOUS_CALENDAR_FEATURE_NAMES
        return len(CONTINUOUS_CALENDAR_FEATURE_NAMES)
    if cfg.get('time_feature_mode', 'relative') == 'running_calendar':
        from ..data.calendar import RUNNING_CALENDAR_FEATURE_NAMES
        return len(RUNNING_CALENDAR_FEATURE_NAMES)
    return 1 + 2 * len(cfg.get('periods_hours', (6., 24., 168., 720.)))


def time_feature_names(cfg):
    """Names in the actual feature-table order, including legacy sin/cos order."""
    validate_time_feature_config(cfg)
    if cfg.get('time_feature_mode', 'relative') == 'continuous_calendar14':
        from ..data.continuous_calendar import CONTINUOUS_CALENDAR_FEATURE_NAMES
        return tuple(CONTINUOUS_CALENDAR_FEATURE_NAMES)
    if cfg.get('time_feature_mode', 'relative') == 'running_calendar':
        from ..data.calendar import RUNNING_CALENDAR_FEATURE_NAMES
        return tuple(RUNNING_CALENDAR_FEATURE_NAMES)
    periods = cfg.get('periods_hours', (6., 24., 168., 720.))
    return ('relative_hours_scaled',
            *(f'relative_sin_{period:g}h' for period in periods),
            *(f'relative_cos_{period:g}h' for period in periods))


class RunningCalendarTimeFeatures(nn.Module):
    """Pass through dataset-aligned running/calendar features without scaling.

    Calendar values are derived from known timestamps before batching, rather
    than inferred from episode-relative hours or requested forecast lengths.
    """

    @property
    def out_dim(self):
        from ..data.calendar import RUNNING_CALENDAR_FEATURE_NAMES
        return len(RUNNING_CALENDAR_FEATURE_NAMES)

    def forward(self, times, origin, precomputed=None):
        if not isinstance(times, torch.Tensor) or times.ndim != 2:
            raise ValueError('Running/calendar timestamps must have shape [B,T]')
        expected = (*times.shape, self.out_dim)
        if not isinstance(precomputed, torch.Tensor) or tuple(precomputed.shape) != expected:
            actual = tuple(precomputed.shape) if isinstance(precomputed, torch.Tensor) else None
            raise ValueError(f'Running/calendar features must align with timestamps: '
                             f'expected {expected}, got {actual}')
        if not torch.isfinite(times).all() or not torch.isfinite(precomputed).all():
            raise ValueError('Running/calendar timestamps and features must be finite')
        # Raw index, elapsed hours and year are intentionally not normalized.
        features = precomputed.to(device=times.device, dtype=torch.float32)
        if not torch.isfinite(features).all():
            raise ValueError('Running/calendar features must remain finite in float32')
        return features


class ContinuousCalendarTimeFeatures(nn.Module):
    """Fourteen bounded inputs; running coordinates follow the current horizon."""

    out_dim = 14

    def forward(self, context_times, query_times, precomputed=None):
        from ..data.continuous_calendar import assemble14
        if (not isinstance(context_times, torch.Tensor) or context_times.ndim != 2 or
                not isinstance(query_times, torch.Tensor) or query_times.ndim != 2 or
                context_times.shape[0] != query_times.shape[0]):
            raise ValueError('Continuous calendar context/query times must have matching [B,T] shapes')
        expected = (context_times.shape[0], context_times.shape[1] + query_times.shape[1], self.out_dim)
        if not isinstance(precomputed, torch.Tensor) or tuple(precomputed.shape) != expected:
            actual = tuple(precomputed.shape) if isinstance(precomputed, torch.Tensor) else None
            raise ValueError(f'Continuous calendar metadata must align with timestamps: '
                             f'expected {expected}, got {actual}')
        if not torch.isfinite(precomputed).all():
            raise ValueError('Continuous calendar metadata must be finite')
        # Recompute rather than reuse the cached normalized index/elapsed pair:
        # shortening/reordering the known query changes its normalization domain.
        return assemble14(precomputed[..., 2:], context_times, query_times)


def build_time_features(cfg):
    """Select the explicit new frontend or the exact historical TimeFeatures."""
    validate_time_feature_config(cfg)
    if cfg.get('time_feature_mode', 'relative') == 'continuous_calendar14':
        return ContinuousCalendarTimeFeatures()
    if cfg.get('time_feature_mode', 'relative') == 'running_calendar':
        return RunningCalendarTimeFeatures()
    return TimeFeatures(cfg.get('periods_hours', (6., 24., 168., 720.)),
                        cfg.get('time_scale_hours', 96.))
