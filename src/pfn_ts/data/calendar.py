"""Calendar metadata with series-global running indices and elapsed hours.

These features depend only on known timestamps, never on observed or future
values. Cyclical pairs are interleaved sine/cosine; year remains unscaled.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import torch
from torch import Tensor


DEFAULT_CALENDAR_START = '2000-01-01 00:00:00'
_CALENDAR_COMPONENTS = (
    'second', 'minute', 'hour', 'weekday', 'day_of_month',
    'day_of_year', 'iso_week', 'month',
)
RUNNING_CALENDAR_FEATURE_NAMES = (
    't_index', 't_elapsed',
    *(name for component in _CALENDAR_COMPONENTS
      for name in (f'{component}_sin', f'{component}_cos')),
    'year',
)


def _numeric_vector(values, name, length=None):
    if isinstance(values, Tensor):
        values = values.detach().cpu().numpy()
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 1 or (length is not None and result.shape[0] != length):
        raise ValueError(f'{name} must be a one-dimensional vector with one entry per timestamp')
    if not np.isfinite(result).all():
        raise ValueError(f'{name} must contain only finite values')
    return result


def running_calendar_features(timestamps, *, observation_indices=None,
                              elapsed_hours=None) -> Tensor:
    """Return CPU float32 ``[N,19]`` features for a complete series or a crop.

    Defaults are zero-based indices and hours since the first supplied timestamp.
    When supplying a crop, pass its series-global indices and elapsed hours so
    these two running coordinates keep their original series origin. Calendar
    components follow each timestamp's timezone without converting it.
    """
    times = pd.DatetimeIndex(pd.to_datetime(timestamps, errors='raise'))
    if times.hasnans:
        raise ValueError('Calendar timestamps must not contain missing values')
    n = len(times)
    indices = (np.arange(n, dtype=np.float64) if observation_indices is None else
               _numeric_vector(observation_indices, 'observation_indices', n))
    if (indices < 0).any() or not np.equal(indices, np.floor(indices)).all():
        raise ValueError('observation_indices must be nonnegative integers')
    if elapsed_hours is None:
        elapsed = ((times - times[0]).total_seconds().to_numpy(dtype=np.float64) / 3600
                   if n else np.empty(0, dtype=np.float64))
    else:
        elapsed = _numeric_vector(elapsed_hours, 'elapsed_hours', n)
    if not n:
        return torch.empty((0, len(RUNNING_CALENDAR_FEATURE_NAMES)), dtype=torch.float32)

    iso = times.isocalendar()
    iso_years = iso['year'].to_numpy(dtype=np.int64)
    # December 28 always belongs to the last ISO week of its ISO year.
    weeks_by_year = {year: date(int(year), 12, 28).isocalendar().week
                     for year in np.unique(iso_years)}
    weeks_in_iso_year = np.asarray([weeks_by_year[year] for year in iso_years], dtype=np.float64)
    components = (
        (times.second.to_numpy(dtype=np.float64), 60.0),
        (times.minute.to_numpy(dtype=np.float64), 60.0),
        (times.hour.to_numpy(dtype=np.float64), 24.0),
        (times.dayofweek.to_numpy(dtype=np.float64), 7.0),
        (times.day.to_numpy(dtype=np.float64) - 1, times.days_in_month.to_numpy(dtype=np.float64)),
        (times.dayofyear.to_numpy(dtype=np.float64) - 1, np.where(times.is_leap_year, 366.0, 365.0)),
        (iso['week'].to_numpy(dtype=np.float64) - 1, weeks_in_iso_year),
        (times.month.to_numpy(dtype=np.float64) - 1, 12.0),
    )
    columns = [indices, elapsed]
    for values, period in components:
        angle = 2 * np.pi * values / period
        columns.extend((np.sin(angle), np.cos(angle)))
    columns.append(times.year.to_numpy(dtype=np.float64))
    return torch.from_numpy(np.column_stack(columns).astype(np.float32))


def synthetic_time_features(hours, *, calendar_start=DEFAULT_CALENDAR_START) -> Tensor:
    """Return features for a full synthetic trajectory's CPU hour timeline.

    ``hours`` are elapsed hours from the trajectory's start; indices are ``0..N-1``.
    Build this table once for the full trajectory and slice crops afterwards, so
    neither the running index nor elapsed hours restarts at a crop boundary.
    """
    hours = _numeric_vector(hours, 'hours')
    start = pd.Timestamp(calendar_start)
    if pd.isna(start):
        raise ValueError('calendar_start must be a valid timestamp')
    timestamps = start + pd.to_timedelta(hours, unit='h')
    return running_calendar_features(timestamps, elapsed_hours=hours)
