"""Bounded continuous calendar phases and episode-local running coordinates.

Only known timestamps enter these features. Calendar periods follow local
boundaries, while their fractions use actual elapsed time between boundaries.
"""
from __future__ import annotations

import math
import numpy as np
import pandas as pd
import torch
from torch import Tensor

from .calendar import DEFAULT_CALENDAR_START


CONTINUOUS_CALENDAR_FEATURE_NAMES = (
    'index_normalized', 'elapsed_normalized',
    *(name for component in ('minute', 'hour', 'day', 'week', 'month', 'year')
      for name in (component + '_sin', component + '_cos')),
)


def _timezone_key(timezone):
    return getattr(timezone, 'zone', getattr(timezone, 'key', str(timezone)))


def _timestamps(values, name='timestamps'):
    """Keep supplied timezone/resolution; reject NaT and mixed timezone inputs."""
    try:
        if isinstance(values, pd.DatetimeIndex):
            result = values
        else:
            stamps = [pd.Timestamp(value) for value in values]
            if stamps and any(pd.isna(value) for value in stamps):
                raise ValueError(f'{name} must not contain missing timestamps')
            if stamps and any(_timezone_key(value.tz) != _timezone_key(stamps[0].tz) for value in stamps):
                raise ValueError(f'{name} must use one consistent timezone')
            try:
                result = pd.DatetimeIndex(stamps)
            except (ValueError, OverflowError):
                # A second/microsecond resolution supports year-spaced synthetic
                # dates beyond pandas' nanosecond range (1677..2262).
                dtype = (pd.DatetimeTZDtype(unit='us', tz=stamps[0].tz)
                         if stamps and stamps[0].tz is not None else 'datetime64[us]')
                result = pd.DatetimeIndex(pd.array(stamps, dtype=dtype))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'Invalid {name}: {exc}') from exc
    if result.hasnans:
        raise ValueError(f'{name} must not contain missing timestamps')
    return result


def _local_boundaries(wall, timezone):
    if timezone is None:
        return (wall,)
    # Both instants of a repeated local boundary are real boundaries. A missing
    # boundary starts at the first real instant after its clock gap.
    candidates = [wall.tz_localize(timezone, ambiguous=flag, nonexistent='NaT')
                  for flag in (True, False)]
    if all(pd.isna(value) for value in candidates):
        before = wall.tz_localize(timezone, ambiguous=True, nonexistent='shift_backward')
        return (before + pd.Timedelta(1, unit=before.unit),)
    return tuple(sorted(set(value for value in candidates if not pd.isna(value))))


def _period_boundaries(timestamp, period):
    if period == 'minute':
        start = timestamp - pd.Timedelta(seconds=timestamp.second,
                                        microseconds=timestamp.microsecond,
                                        nanoseconds=timestamp.nanosecond).as_unit(timestamp.unit)
        return start, start + pd.Timedelta(minutes=1).as_unit(start.unit)
    wall = timestamp.tz_localize(None) if timestamp.tz is not None else timestamp
    midnight = wall.replace(hour=0, minute=0, second=0, microsecond=0, nanosecond=0)
    if period == 'hour':
        floor = wall.replace(minute=0, second=0, microsecond=0, nanosecond=0)
        # Enumerating both folds handles repeated hours without interpreting an
        # ambiguous wall time as the other occurrence. It also covers half-hour
        # DST transitions such as Australia/Lord_Howe.
        candidates = sorted(set(value for offset in (-2, -1, 0, 1, 2)
            for value in _local_boundaries(
                floor + pd.Timedelta(hours=offset).as_unit(floor.unit), timestamp.tz)))
        before = [value for value in candidates if value <= timestamp]
        after = [value for value in candidates if value > timestamp]
        if not before or not after:
            raise ValueError('Cannot determine local hour boundaries')
        return before[-1], after[0]
    if period == 'day':
        start, end = midnight, midnight + pd.DateOffset(days=1)
    elif period == 'week':
        start = midnight - pd.Timedelta(days=midnight.dayofweek).as_unit(midnight.unit)
        end = start + pd.DateOffset(days=7)
    elif period == 'month':
        start = midnight.replace(day=1)
        end = start + pd.DateOffset(months=1)
    elif period == 'year':
        start = midnight.replace(month=1, day=1)
        end = start + pd.DateOffset(years=1)
    else:
        raise ValueError(f'Unknown calendar period: {period}')
    return _local_boundaries(start, timestamp.tz)[0], _local_boundaries(end, timestamp.tz)[0]


def calendar_phases(timestamps) -> Tensor:
    """Return CPU float32 ``[N,12]`` continuous sin/cos phase pairs.

    Order: minute, hour, day, Monday-based week, calendar month, calendar year.
    The ratio is (timestamp - period_start)/(period_end - period_start).
    Timezone-aware periods use actual elapsed durations, including 23/25-hour
    days and variable month/leap-year lengths. Local timestamp order is retained;
    duplicate timestamps have identical phases. Naive/aware mixtures and NaT
    are errors. Ambiguous local input strings must be localized explicitly.
    """
    dates = _timestamps(timestamps)
    result = np.empty((len(dates), 12), dtype=np.float64)
    for row, timestamp in enumerate(dates):
        for column, period in enumerate(('minute', 'hour', 'day', 'week', 'month', 'year')):
            start, end = _period_boundaries(timestamp, period)
            duration = end - start
            if duration <= pd.Timedelta(0):
                raise ValueError(f'Nonpositive {period} calendar interval')
            # Subtract timestamps before division: never subtract floating Unix
            # seconds, which would lose subsecond precision at modern dates.
            phase = float((timestamp - start) / duration)
            angle = 2 * math.pi * phase
            result[row, 2*column:2*column+2] = math.sin(angle), math.cos(angle)
    return torch.from_numpy(result.astype(np.float32))


def normalize_running_features(context_numeric_times, query_numeric_times) -> Tensor:
    """Return episode-local running coordinates ``[...,L+H,2]`` in [-1,1].

    Both inputs are 1D or matching 2D tensors. Context has at least one positive
    adjacent time difference; query can be empty or in supplied (unsorted) order.
    Index is the concatenation's row order, 0..L+H-1. Elapsed time is first scaled
    by the median context-only positive interval, then each running column is
    min-max normalized over all known context+query rows. A wholly identical
    timeline is the explicit degenerate exception: elapsed becomes zero, with
    no reference interval inferred from the future. Other invalid/singleton
    contexts fail. Duplicate or unsorted context rows are not sorted; only their
    positive adjacent differences determine the median reference interval. The
    output is float32 on the numeric context tensor's device.
    """
    context = torch.as_tensor(context_numeric_times)
    query = torch.as_tensor(query_numeric_times, device=context.device)
    if context.ndim not in (1, 2) or query.ndim != context.ndim:
        raise ValueError('Context/query times must be matching 1D or 2D vectors')
    if context.shape[:-1] != query.shape[:-1] or context.shape[-1] < 1:
        raise ValueError('Context/query timestamp batch dimensions must agree; context is nonempty')
    single = context.ndim == 1
    context = context.to(torch.float64)
    query = query.to(torch.float64)
    if single:
        context, query = context[None], query[None]
    times = torch.cat([context, query], -1)
    if not torch.isfinite(times).all():
        raise ValueError('Context/query timestamps must be finite')
    same = (times == times[:, :1]).all(-1)
    if context.shape[-1] < 2:
        if not same.all():
            raise ValueError('At least one positive context timestamp difference is required')
        reference = torch.ones_like(context[:, :1])
    else:
        differences = context[:, 1:] - context[:, :-1]
        valid = (differences > 0).any(-1)
        if not (valid | same).all():
            raise ValueError('No positive context timestamp difference for the median reference interval')
        positive = torch.where(differences > 0, differences, torch.full_like(differences, float('nan')))
        reference = torch.nanquantile(positive, 0.5, dim=-1, keepdim=True)
        reference = torch.where(same[:, None], torch.ones_like(reference), reference)
    elapsed = (times - times[:, :1]) / reference
    low, high = elapsed.amin(-1, keepdim=True), elapsed.amax(-1, keepdim=True)
    span = high - low
    elapsed = (elapsed - low) / torch.where(span > 0, span, torch.ones_like(span))
    elapsed = torch.where(span > 0, 2*elapsed-1, torch.zeros_like(elapsed))
    n = times.shape[-1]
    index = torch.arange(n, device=context.device, dtype=torch.float64)
    index = 2*index/(n-1)-1 if n > 1 else torch.zeros_like(index)
    output = torch.stack([index.expand_as(elapsed), elapsed], -1).float()
    return output[0] if single else output


def assemble14(calendar12, context_times, query_times) -> Tensor:
    """Join cached calendar phases with freshly computed episode coordinates."""
    running = normalize_running_features(context_times, query_times)
    calendar = torch.as_tensor(calendar12, device=running.device, dtype=torch.float32)
    if running.ndim == 3 and calendar.ndim == 2:
        calendar = calendar[None].expand(running.shape[0], -1, -1)
    if tuple(calendar.shape) != (*running.shape[:-1], 12):
        raise ValueError('Calendar phases must align with the full context+query timeline and have 12 columns')
    if not torch.isfinite(calendar).all():
        raise ValueError('Calendar phases must be finite')
    return torch.cat([running, calendar], -1)


def continuous_calendar_features(context_timestamps, query_timestamps) -> Tensor:
    """Build one CPU ``[L+H,14]`` episode from actual timestamp vectors."""
    context = _timestamps(context_timestamps, 'context timestamps')
    query = _timestamps(query_timestamps, 'query timestamps')
    if not len(context):
        raise ValueError('Context timestamps must be nonempty')
    if len(query) and _timezone_key(context.tz) != _timezone_key(query.tz):
        raise ValueError('Context/query timestamps must use the same timezone')
    if len(query) and context.tz is not None:
        query = query.tz_convert(context.tz)
    dates = context.append(query) if len(query) else context
    elapsed = torch.from_numpy((dates - dates[0]).total_seconds().to_numpy(dtype=np.float64))
    return assemble14(calendar_phases(dates), elapsed[:len(context)], elapsed[len(context):])


def pseudo_timestamps(hours, *, calendar_start=DEFAULT_CALENDAR_START, freq=None):
    """Make calendar labels, without modifying samples/targets.

    By default hours are elapsed from ``calendar_start``. Explicit ``freq`` uses
    true pandas calendar offsets (e.g. ``MS``/``YS``), returning dates only.
    Callers using such offsets must derive numeric elapsed times from those dates
    too; they must not retain an inconsistent original one-hour running grid.
    """
    if isinstance(hours, Tensor):
        hours = hours.detach().cpu().numpy()
    numeric = np.asarray(hours, dtype=np.float64)
    if numeric.ndim != 1 or not np.isfinite(numeric).all():
        raise ValueError('Pseudo timestamp hours must be a finite one-dimensional vector')
    start = pd.Timestamp(calendar_start)
    if pd.isna(start):
        raise ValueError('calendar_start must be a valid timestamp')
    try:
        if freq is not None:
            return pd.date_range(start=start, periods=len(numeric), freq=freq, unit=start.unit)
        return _timestamps([start + pd.Timedelta(hours=float(value)) for value in numeric])
    except (ValueError, OverflowError) as exc:
        raise ValueError(f'Cannot construct pseudo timestamps: {exc}') from exc
