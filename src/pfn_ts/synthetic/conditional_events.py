"""Opt-in conditional event mechanisms. No model inputs or future labels here.

The existing ``events.py`` random prior is deliberately left unchanged.
All state/response operations consume a complete trajectory, never a crop.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math

import numpy as np

from .events import FAMILIES, DEFAULT_EVENTS


DEFAULT_CONDITIONAL = dict(
    version='conditional_event_v1', event_mode='conditional', seed=20261125,
    family_probabilities=deepcopy(DEFAULT_EVENTS['family_probabilities']),
    family=None, clean_mode='original_unconditional',
    calibration_steps=64, scale_floor=1e-6, warmup_steps=32,
    ema_beta=.8, theta_on=1., theta_off=.25, delay_steps=16,
    max_root_events=1, mechanism_proposals_per_base=16, max_base_attempts=8,
    allow_right_censored_release=True, invalid_fallback='error',
    amplitude_base_scale=1., amplitude_load_scale=.5,
    load_window=8, load_cap=4., tau_steps=32., suppression_gamma=.1,
    channel_group_probabilities=deepcopy(DEFAULT_EVENTS['channel_group_probabilities']),
    subset_fraction_range=[.1, .5], reserve_correlated_sibling=True,
    sibling_min_abs_correlation=.3, filter_history_tolerance=1e-3,
    background_coupling_enabled=False, crop_policy='existing_uniform',
)


def validate_conditional_config(config=None):
    if config is not None and not isinstance(config, dict):
        raise ValueError('conditional_events must be a mapping')
    if (config or {}).get('version') == 'conditional_v2' or (config or {}).get('event_mode') == 'conditional_v2':
        from .conditional_v2 import validate_v2_config
        return validate_v2_config(config)
    cfg = deepcopy(DEFAULT_CONDITIONAL)
    for key, value in (config or {}).items():
        if key not in cfg:
            raise ValueError(f'Unknown conditional_events field: {key}')
        cfg[key] = deepcopy(value)
    if cfg['version'] != 'conditional_event_v1':
        raise ValueError('Unsupported conditional event version')
    if cfg['event_mode'] not in ('off', 'legacy_random', 'conditional'):
        raise ValueError('event_mode must be off, legacy_random or conditional')
    if cfg['clean_mode'] not in ('original_unconditional', 'conditioned_no_event'):
        raise ValueError('Unknown conditional clean_mode')
    if cfg['family'] is not None and cfg['family'] not in FAMILIES:
        raise ValueError('Unknown fixed diagnostic family')
    for name, names in (('family_probabilities', FAMILIES),
                        ('channel_group_probabilities', ('single', 'subset', 'all'))):
        values = cfg[name]
        if not isinstance(values, dict) or set(values) != set(names):
            raise ValueError(f'{name} must provide exactly {names}')
        if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
               for v in values.values()) or not math.isclose(sum(values.values()), 1., abs_tol=1e-10):
            raise ValueError(f'{name} must contain probabilities summing to one')
    for name in ('seed', 'warmup_steps'):
        if type(cfg[name]) is not int or cfg[name] < 0:
            raise ValueError(f'{name} must be a nonnegative integer')
    for name in ('calibration_steps', 'delay_steps', 'mechanism_proposals_per_base',
                 'max_base_attempts', 'load_window'):
        if type(cfg[name]) is not int or cfg[name] < 1:
            raise ValueError(f'{name} must be a positive integer')
    if cfg['calibration_steps'] < 2 or cfg['max_root_events'] != 1:
        raise ValueError('Require at least two calibration points and max_root_events=1')
    for name in ('scale_floor', 'load_cap', 'tau_steps'):
        if type(cfg[name]) not in (int, float) or not math.isfinite(cfg[name]) or cfg[name] <= 0:
            raise ValueError(f'{name} must be finite and positive')
    for name in ('theta_on', 'theta_off', 'amplitude_base_scale', 'amplitude_load_scale'):
        if type(cfg[name]) not in (int, float) or not math.isfinite(cfg[name]):
            raise ValueError(f'{name} must be finite')
    for name in ('ema_beta', 'suppression_gamma', 'sibling_min_abs_correlation', 'filter_history_tolerance'):
        if type(cfg[name]) not in (int, float) or not math.isfinite(cfg[name]):
            raise ValueError(f'{name} must be finite')
    if not 0 <= cfg['ema_beta'] < 1 or cfg['theta_off'] >= cfg['theta_on']:
        raise ValueError('Require 0<=ema_beta<1 and theta_off<theta_on')
    if min(cfg['amplitude_base_scale'], cfg['amplitude_load_scale']) < 0:
        raise ValueError('Amplitude scales must be nonnegative')
    if not 0 <= cfg['suppression_gamma'] < 1:
        raise ValueError('suppression_gamma must be in [0,1)')
    if not 0 <= cfg['sibling_min_abs_correlation'] <= 1:
        raise ValueError('Invalid sibling correlation threshold')
    if not 0 < cfg['filter_history_tolerance'] < 1:
        raise ValueError('filter_history_tolerance must be in (0,1)')
    fractions = cfg['subset_fraction_range']
    if not isinstance(fractions, (tuple, list)) or len(fractions) != 2 or not 0 < fractions[0] <= fractions[1] <= 1:
        raise ValueError('Invalid subset_fraction_range')
    for name in ('allow_right_censored_release', 'reserve_correlated_sibling', 'background_coupling_enabled'):
        if type(cfg[name]) is not bool:
            raise ValueError(f'{name} must be boolean')
    if cfg['background_coupling_enabled'] or cfg['invalid_fallback'] != 'error' or cfg['crop_policy'] != 'existing_uniform':
        raise ValueError('v1 supports unchanged background, error fallback and existing_uniform crops only')
    return cfg


def named_rng(seed, identity, stream, *indices):
    """Independent deterministic streams; identity never contains a crop or H."""
    payload = json.dumps([int(seed), identity, stream, indices], sort_keys=True,
                         separators=(',', ':'), allow_nan=False).encode()
    digest = hashlib.sha256(payload).digest()
    return np.random.default_rng(int.from_bytes(digest[:16], 'big'))


def driver_state(u, beta, theta_on, theta_off, r_initial=0., q_initial=False):
    u = np.asarray(u, dtype=np.float64)
    if u.ndim != 1 or not len(u) or not np.isfinite(u).all():
        raise ValueError('u must be a finite nonempty 1D array')
    if not 0 <= beta < 1 or not theta_off < theta_on:
        raise ValueError('Invalid EMA/hysteresis parameters')
    r, q = np.empty(len(u)), np.empty(len(u), dtype=bool)
    rp, qp = float(r_initial), bool(q_initial)
    for t, value in enumerate(u):
        rt = beta * rp + (1-beta) * value
        qt = rt >= theta_on if not qp else not (rt <= theta_off)
        r[t], q[t] = rt, qt
        rp, qp = rt, qt
    return r, q


def delayed_state(q, delay):
    q = np.asarray(q, dtype=bool)
    if q.ndim != 1 or type(delay) is not int or delay <= 0:
        raise ValueError('Expected 1D q and a positive integer delay')
    s = np.zeros_like(q)
    if delay < len(q):
        s[delay:] = q[:-delay]
    previous = np.r_[False, s[:-1]]
    return s, s & ~previous, ~s & previous


def render_event(base, family, s, affected, *, amplitude=0., rho=.8,
                 gamma=.1, center=0., observation_noise=None):
    """Process response followed by exact observation hold, preserving dtype."""
    base = np.asarray(base)
    if base.ndim != 2 or not len(base) or not np.issubdtype(base.dtype, np.floating) or not np.isfinite(base).all():
        raise ValueError('base must be finite floating [T,C]')
    T, C = base.shape
    s, idx = np.asarray(s, dtype=bool), np.asarray(affected, dtype=int)
    if family not in FAMILIES or s.shape != (T,):
        raise ValueError('Invalid family or state shape')
    if idx.ndim != 1 or len(np.unique(idx)) != len(idx) or np.any(idx < 0) or np.any(idx >= C):
        raise ValueError('Invalid affected channel set')
    if family != 'clean' and not len(idx):
        raise ValueError('Non-clean response requires affected channels')
    previous = np.r_[False, s[:-1]]
    rises, falls = s & ~previous, ~s & previous
    if rises.sum() > 1 or (family != 'clean' and not rises.any()):
        raise ValueError('v1 requires exactly one destination onset for non-clean')
    A = np.broadcast_to(np.asarray(amplitude, dtype=np.float64), (C,))
    gam = np.broadcast_to(np.asarray(gamma, dtype=np.float64), (C,))
    ctr = np.broadcast_to(np.asarray(center, dtype=np.float64), (T, C))
    if not all(np.isfinite(x).all() for x in (A, gam, ctr)):
        raise ValueError('Nonfinite response parameters')
    U = base.copy()
    aux = dict(rises=rises, falls=falls)
    if family == 'transient_shock':
        if not 0 < rho < 1:
            raise ValueError('rho must be in (0,1)')
        residual = np.zeros((T, C), dtype=np.float64)
        for t in range(T):
            if t:
                residual[t] = rho * residual[t-1]
            if rises[t]:
                residual[t, idx] += A[idx]
        active = np.flatnonzero(np.maximum.accumulate(rises))
        U[np.ix_(active, idx)] = base[np.ix_(active, idx)] + residual[np.ix_(active, idx)]
        aux['shock_residual'] = residual
    elif family == 'permanent_shift':
        latch = np.maximum.accumulate(rises)
        active = np.flatnonzero(latch)
        U[np.ix_(active, idx)] = base[np.ix_(active, idx)] + A[idx]
        aux['latch'] = latch
    elif family == 'amplitude_suppression':
        if np.any(gam[idx] < 0) or np.any(gam[idx] >= 1):
            raise ValueError('gamma must be in [0,1)')
        active = np.flatnonzero(s)
        locations = np.ix_(active, idx)
        U[locations] = ctr[locations] + gam[idx] * (base[locations] - ctr[locations])
        aux['gain'] = 1 - (1-gam[idx][None]) * s[:, None]
    if observation_noise is not None:
        noise = np.asarray(observation_noise)
        if noise.shape != U.shape or not np.isfinite(noise).all():
            raise ValueError('observation_noise must be finite [T,C]')
        Y = (U + noise).astype(base.dtype)
    else:
        Y = U.copy()
    if family == 'observed_hold':
        if s[0]:
            raise ValueError('Hold requires a previous observation')
        for t in np.flatnonzero(s):
            Y[t, idx] = Y[t-1, idx]
    return U, Y, aux


def episode_audit(audit, observed, clean, start, lookback, horizon, config):
    """Cutoff-aware information availability, not a claim of predictability."""
    cut, stop = start + lookback, start + lookback + horizon
    def inside(value, left, right):
        return value is not None and left <= value < right
    src, release = audit.get('source_onset'), audit.get('source_release')
    dst, dst_release = audit.get('destination_onset'), audit.get('destination_release')
    differences = observed != clean
    effect_context, effect_future = bool(differences[:lookback].any()), bool(differences[lookback:].any())
    beta = config['ema_beta']
    memory = 1 if beta == 0 else int(math.ceil(math.log(config['filter_history_tolerance']) / math.log(beta)))
    source_indices = np.arange(cut, stop) - config['delay_steps']
    visible = (source_indices >= start) & (source_indices < cut)
    gate_active_at_end = (dst is not None and dst <= cut-1 and
                          (dst_release is None or cut-1 < dst_release))
    family = audit['family']
    effect_end = dst_release if family in ('observed_hold', 'amplitude_suppression') else None
    return dict(crop_start=int(start), forecast_cut=int(cut), context_length=int(lookback),
        horizon=int(horizon), source_onset_in_context=inside(src, start, cut),
        source_release_in_context=inside(release, start, cut),
        destination_onset_in_context=inside(dst, start, cut),
        destination_onset_in_future=inside(dst, cut, stop),
        gate_release_in_future=inside(dst_release, cut, stop),
        source_visible_onset=inside(src, start, cut) and inside(dst, cut, stop),
        source_visible_release=inside(release, start, cut) and inside(dst_release, cut, stop),
        source_indices_visible_in_future=int(visible.sum()),
        driver_filter_history_covered=bool(src is not None and src < cut and src-start+1 >= memory),
        filter_history_steps=memory, filter_history_tolerance=config['filter_history_tolerance'],
        response_family_evidence='partial' if effect_context else 'unknown',
        mechanism_evidence='partial' if inside(src, start, cut) or effect_context else 'unknown',
        affected_target_count=len(audit.get('channels', [])),
        effect_visible_in_context=effect_context, effect_visible_in_future=effect_future,
        phase_sibling_visible=bool(audit.get('phase_sibling_channels')),
        no_affected_values=not bool(differences.any()), context_affected=effect_context,
        active_at_context_end=bool(gate_active_at_end),
        release_in_horizon=bool(inside(effect_end, cut, stop)),
        persists_to_horizon_end=bool(dst is not None and dst < stop and
                                    (effect_end is None or effect_end >= stop)),
        future_only_onset=inside(dst, cut, stop),
        full_flat_channels=int(np.all(observed[:lookback] == observed[0], axis=0).sum()),
        channels=int(observed.shape[1]), event_channels=len(audit.get('channels', [])),
        family=family, group=audit.get('group'))
