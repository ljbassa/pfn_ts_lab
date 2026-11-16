"""Stateless calendar relabelling, independent of value/crop/noise RNG.

The generator's numeric grid is unchanged. A complete episode is translated to
one sampled calendar start using real elapsed hours, including across DST.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import math

import numpy as np
import pandas as pd
import torch

from ..data.continuous_calendar import pseudo_timestamps


DEFAULT_CALENDAR_SHIFT = dict(
    enabled=False, seed=0, start_year=2000, end_year=2035, timezone=None,
)


def _boundary(year, timezone):
    value = pd.Timestamp(year=year, month=1, day=1).as_unit('s')
    if timezone is not None:
        value = value.tz_localize(timezone, ambiguous=True, nonexistent='shift_forward')
    return value


def validate_calendar_shift(value):
    """Return an independent, normalized configuration; disabled is the default."""
    if value is None:
        value = {}
    if not isinstance(value, Mapping):
        raise ValueError('data.calendar_shift must be a mapping')
    unknown = set(value) - set(DEFAULT_CALENDAR_SHIFT)
    if unknown:
        raise ValueError(f'Unknown data.calendar_shift fields: {sorted(unknown)}')
    result = {**DEFAULT_CALENDAR_SHIFT, **value}
    if type(result['enabled']) is not bool:
        raise ValueError('calendar_shift.enabled must be boolean')
    if type(result['seed']) is not int or not 0 <= result['seed'] < 2**63:
        raise ValueError('calendar_shift.seed must be an integer in [0, 2**63)')
    first, last = result['start_year'], result['end_year']
    if (type(first) is not int or type(last) is not int
            or not 1 <= first <= last <= 9998):
        raise ValueError('calendar_shift years must satisfy 1 <= start_year <= end_year <= 9998')
    timezone = result['timezone']
    if timezone is not None and (not isinstance(timezone, str) or not timezone):
        raise ValueError('calendar_shift.timezone must be null or a valid timezone string')
    try:
        lower, upper = _boundary(first, timezone), _boundary(last + 1, timezone)
        if upper <= lower:
            raise ValueError('Nonpositive calendar range')
    except (TypeError, ValueError, KeyError, OverflowError) as exc:
        raise ValueError(f'Invalid calendar_shift timezone/date range: {exc}') from exc
    return result


class CalendarShift:
    """Hash an episode identity to a reproducible start, without mutable RNG.

    Hour bins are uniform over [Jan1(start_year), Jan1(end_year+1)) in real
    elapsed time. Most naive/whole-hour zones therefore retain minute=second=0.
    A zone with a fractional DST transition can change the local minute while
    the numeric intervals and actual elapsed hour grid remain unchanged.
    """

    def __init__(self, config, bank_digest):
        self.config = validate_calendar_shift(config)
        if not self.config['enabled']:
            raise ValueError('CalendarShift requires enabled=true')
        self.identity = dict(
            format='pfn-ts-calendar-shift-v1', **self.config,
            sampling='uniform real-hour start bins; half-open calendar-year range',
            episode_key='corpus_digest/family/trajectory/start/L/H/effective_noise_seed',
            values_changed=False, elapsed_grid_changed=False,
        )
        self.bank_digest = str(bank_digest)
        timezone = self.config['timezone']
        lower = _boundary(self.config['start_year'], timezone)
        upper = _boundary(self.config['end_year'] + 1, timezone)
        self._lower_seconds = int(lower.asm8.astype('int64'))
        self._upper_seconds = int(upper.asm8.astype('int64'))
        self._hour_bins = math.ceil((self._upper_seconds - self._lower_seconds) / 3600)

    def sample_start(self, episode_key):
        """Return the first timestamp for an explicit JSON-compatible episode key."""
        payload = dict(identity=self.identity, bank_digest=self.bank_digest, episode=episode_key)
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).digest()
        hour = int.from_bytes(digest, 'big') % self._hour_bins
        seconds = self._lower_seconds + hour * 3600
        value = pd.Timestamp(seconds, unit='s', tz='UTC')
        timezone = self.config['timezone']
        return value.tz_localize(None) if timezone is None else value.tz_convert(timezone)

    def timestamps(self, hours, episode_key):
        """Translate all rows equally; preserve their exact supplied time differences."""
        if isinstance(hours, torch.Tensor):
            hours = hours.detach().cpu().numpy()
        numeric = np.asarray(hours, dtype=np.float64)
        if numeric.ndim != 1 or not len(numeric) or not np.isfinite(numeric).all():
            raise ValueError('Calendar shift hours must be a nonempty finite 1D vector')
        return pseudo_timestamps(numeric - numeric[0], calendar_start=self.sample_start(episode_key))
