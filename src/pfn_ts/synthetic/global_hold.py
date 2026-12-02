"""Opt-in measurement outages applied after every ordinary observation term.

The outage clock sees neither data values nor forecasting windows.  Generate
the complete trajectory (or continue its serialized state), then crop it.  A
held tick copies the preceding *actual* observed vector, including all of its
noise.  The supplied normal process and its latent clock continue unchanged.
All intervals are absolute, zero-based, half open; release is already normal.
"""

from copy import deepcopy
import hashlib
import json
import math
from numbers import Integral, Real

import numpy as np

from .conditional_events import named_rng


DEFAULT_GLOBAL_HOLD = dict(enabled=False, duration_range=[4, 64],
                           onset_probability=1.0 / 128.0)


def validate_global_hold_config(config=None):
    """Normalize the separate outage opt-in without changing older priors."""
    if config is not None and not isinstance(config, dict):
        raise ValueError('global_hold must be a mapping')
    unknown = set(config or {}) - set(DEFAULT_GLOBAL_HOLD)
    if unknown:
        raise ValueError(f'Unknown global_hold keys: {sorted(unknown)}')
    cfg = deepcopy(DEFAULT_GLOBAL_HOLD)
    cfg.update(deepcopy(config or {}))
    if type(cfg['enabled']) is not bool:
        raise ValueError('global_hold.enabled must be a boolean')
    bounds = cfg['duration_range']
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
        raise ValueError('global_hold.duration_range must be an integer pair')
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral)
           for v in bounds):
        raise ValueError('global_hold durations must be positive integers')
    lo, hi = map(int, bounds)
    if not 1 <= lo <= hi:
        raise ValueError('global_hold durations must satisfy 1 <= low <= high')
    probability = cfg['onset_probability']
    if (isinstance(probability, (bool, np.bool_))
            or not isinstance(probability, Real)
            or not math.isfinite(float(probability))
            or not 0.0 <= probability <= 1.0):
        raise ValueError('global_hold.onset_probability must be in [0, 1]')
    cfg.update(duration_range=[lo, hi], onset_probability=float(probability))
    return cfg


def advance_global_hold(observed, *, seed=0, identity=None, config=None,
                        state=None):
    """Advance a crop-independent, recurring all-channel observed-hold clock.

    ``observed`` must already include normal observation noise.  Return a copy
    under ``observed``, boolean ``gate``/``onset``/``release`` arrays, cumulative
    ``events``, and JSON-compatible ``state`` for the next contiguous chunk.
    Duration is drawn uniformly from the inclusive configured integer range.
    On eligible ticks onset is an independent Bernoulli draw.  Tick zero and
    each release tick stay normal, ensuring a preceding actual observation and
    at least one measured tick between successive outages.  Scheduled releases
    are recorded immediately, even when they lie beyond the supplied chunk.

    The event stream depends only on seed, identity and config, not array
    values, channel count, chunk length, or a context/horizon boundary.  The
    identity should name a whole trajectory, never a selected forecasting crop.
    """
    cfg = validate_global_hold_config(config)
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError('global_hold seed must be a nonnegative integer')
    values = np.asarray(observed)
    if (values.ndim != 2 or min(values.shape) == 0
            or values.dtype.kind not in 'fiu' or not np.isfinite(values).all()):
        raise ValueError('global_hold observed must be a nonempty finite real [T,C] array')
    T, C = values.shape
    token = hashlib.sha256(json.dumps(
        [int(seed), identity, cfg, C, values.dtype.str], sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    rng = named_rng(seed, identity, 'global_observed_hold')
    if state is None:
        st = dict(version='global_observed_hold_v1', identity_token=token,
                  time=0, active_until=None, last_observation=None,
                  events=[], rng_state=deepcopy(rng.bit_generator.state))
    else:
        st = deepcopy(state)
        if (not isinstance(st, dict)
                or st.get('version') != 'global_observed_hold_v1'
                or st.get('identity_token') != token):
            raise ValueError('global_hold continuation belongs to another trajectory/config')
        if type(st.get('time')) is not int or st['time'] < 0:
            raise ValueError('Invalid global_hold continuation time')
        until = st.get('active_until')
        if until is not None and (type(until) is not int or until < st['time']):
            raise ValueError('Invalid global_hold active interval')
        previous = st.get('last_observation')
        if (st['time'] == 0 and previous is not None
                or st['time'] > 0 and (not isinstance(previous, list)
                    or len(previous) != C or not np.isfinite(previous).all())):
            raise ValueError('Invalid global_hold last observation')
        if not isinstance(st.get('events'), list):
            raise ValueError('Invalid global_hold event history')
        try:
            rng.bit_generator.state = deepcopy(st['rng_state'])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError('Invalid global_hold RNG continuation') from exc
    offset, until = st['time'], st['active_until']
    last = (None if st['last_observation'] is None
            else np.asarray(st['last_observation'], dtype=values.dtype))
    output = values.copy()
    gate, onset, release = (np.zeros(T, dtype=bool) for _ in range(3))
    lo, hi = cfg['duration_range']
    for local in range(T):
        tick = offset + local
        if until is not None and tick < until:
            gate[local] = True
        elif until is not None:
            # Release is a real measured tick, never a new onset at the same tick.
            release[local], until = True, None
        elif (cfg['enabled'] and tick >= 1
              and rng.random() < cfg['onset_probability']):
            duration = int(rng.integers(lo, hi + 1))
            until = tick + duration
            gate[local] = onset[local] = True
            st['events'].append(dict(family='global_observed_hold',
                onset=tick, release=until, target_onset=tick,
                target_release=until, duration=duration, channels=list(range(C))))
        if gate[local]:
            if last is None:
                raise ValueError('Global hold requires a preceding actual observation')
            output[local] = last
        last = output[local].copy()
    st.update(time=offset + T, active_until=until,
              last_observation=last.tolist(),
              rng_state=deepcopy(rng.bit_generator.state))
    return dict(observed=output, gate=gate, onset=onset, release=release,
                events=deepcopy(st['events']), state=st)
