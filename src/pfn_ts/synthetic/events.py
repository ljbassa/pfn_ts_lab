"""Reproducible event overlays on complete synthetic trajectories.

This module does not expose event metadata or the clean trajectory to a model.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math

import numpy as np


FAMILIES = ('clean', 'transient_shock', 'permanent_shift',
            'amplitude_suppression', 'observed_hold')
DEFAULT_EVENTS = dict(
    enabled=False, version='event_v1', seed=0, max_events_per_trajectory=1,
    family_probabilities=dict(clean=.50, transient_shock=.15, permanent_shift=.10,
                              amplitude_suppression=.15, observed_hold=.10),
    prefix_steps=64, generator_scale_floor=1e-6,
    shift_magnitude_range=[.5, 3.0], channel_multiplier_range=[.8, 1.2],
    recovery_tau_loguniform=[8., 128.], duration_loguniform_steps=[8, 384],
    suppressed_gain_zero_probability=.5, suppressed_gain_nonzero_range=[.02, .2],
    channel_group_probabilities=dict(single=.2, subset=.6, all=.2),
    subset_fraction_range=[.1, .5], crop_policy='existing_uniform')


def validate_event_config(config=None):
    if config is not None and not isinstance(config, dict):
        raise ValueError('events must be a mapping')
    config = config or {}
    unknown = set(config) - set(DEFAULT_EVENTS)
    if unknown:
        raise ValueError(f'Unknown events fields: {sorted(unknown)}')
    result = deepcopy(DEFAULT_EVENTS)
    for k, v in config.items():
        if k in ('family_probabilities', 'channel_group_probabilities'):
            if not isinstance(v, dict) or set(v) != set(result[k]):
                raise ValueError(f'{k} must provide exactly {sorted(result[k])}')
        result[k] = deepcopy(v)
    if type(result['enabled']) is not bool:
        raise ValueError('events.enabled must be boolean')
    if result['version'] != 'event_v1' or result['max_events_per_trajectory'] != 1:
        raise ValueError('Only event_v1 with one event per trajectory is supported')
    if result['crop_policy'] != 'existing_uniform':
        raise ValueError('Only the existing crop policy is supported')
    for key in ('seed', 'prefix_steps'):
        if type(result[key]) is not int or result[key] < (1 if key == 'prefix_steps' else 0):
            raise ValueError(f'events.{key} must be a valid nonnegative integer')
    for key in ('family_probabilities', 'channel_group_probabilities'):
        vals = list(result[key].values())
        if any(not isinstance(v, (int, float)) or isinstance(v, bool) or
               not math.isfinite(v) or v < 0 for v in vals) or not math.isclose(sum(vals), 1., abs_tol=1e-10):
            raise ValueError(f'{key} must be finite probabilities summing to one')
    for key in ('shift_magnitude_range', 'channel_multiplier_range',
                'recovery_tau_loguniform', 'duration_loguniform_steps',
                'suppressed_gain_nonzero_range', 'subset_fraction_range'):
        bounds = result[key]
        if (not isinstance(bounds, (tuple, list)) or len(bounds) != 2 or
                any(isinstance(x, bool) or not isinstance(x, (int, float)) or
                    not math.isfinite(x) or x <= 0 for x in bounds) or bounds[0] > bounds[1]):
            raise ValueError(f'Invalid events.{key}')
        if key in ('suppressed_gain_nonzero_range', 'subset_fraction_range') and bounds[1] > 1:
            raise ValueError(f'events.{key} values must not exceed 1')
    if not 0 <= result['suppressed_gain_zero_probability'] <= 1:
        raise ValueError('Invalid suppressed_gain_zero_probability')
    if not math.isfinite(result['generator_scale_floor']) or result['generator_scale_floor'] <= 0:
        raise ValueError('generator_scale_floor must be finite and positive')
    return result


def keyed_rng(config, corpus_digest, ref, L, H, *, component='event'):
    """Independent RNG derived from the episode identity, never global state."""
    key = dict(version=config['version'], seed=config['seed'], corpus=corpus_digest,
               component=component, family=ref['family'], trajectory=int(ref['trajectory']),
               start=int(ref['start']), noise_seed=ref.get('noise_seed'), L=int(L), H=int(H))
    if component == 'event' and 'event_attempt' in ref:
        if type(ref['event_attempt']) is not int or ref['event_attempt'] < 0:
            raise ValueError('event_attempt must be a nonnegative integer')
        key['event_attempt'] = ref['event_attempt']
    digest = hashlib.sha256(json.dumps(key, sort_keys=True, separators=(',', ':')).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:16], 'big'))


def _loguniform(rng, bounds):
    return float(np.exp(rng.uniform(np.log(bounds[0]), np.log(bounds[1]))))


def apply_events(base, config, rng, *, forced_family=None):
    """Return a copy [T,C] and non-model debug metadata; no input mutation."""
    cfg = validate_event_config(config)
    base = np.asarray(base)
    if base.ndim != 2 or not np.issubdtype(base.dtype, np.floating) or not np.isfinite(base).all():
        raise ValueError('Event base must be a finite floating [T,C] array')
    T, C = base.shape
    if C < 1:
        raise ValueError('Event trajectory needs at least one channel')
    out = base.copy()
    if not cfg['enabled']:
        if forced_family not in (None, 'clean'):
            raise ValueError('Cannot force an event when augmentation is disabled')
        return out, dict(family='clean', enabled=False, channels=[])
    W = cfg['prefix_steps']
    if T <= W:
        raise ValueError('Event trajectory length must exceed prefix_steps')
    if forced_family is not None and forced_family not in FAMILIES:
        raise ValueError(f'Unknown event family: {forced_family}')
    family = forced_family or rng.choice(FAMILIES, p=[cfg['family_probabilities'][x] for x in FAMILIES])
    if family == 'clean':
        return out, dict(family='clean', enabled=True, channels=[])
    a = int(rng.integers(W, T))
    groups = cfg['channel_group_probabilities']
    group = rng.choice(('single', 'subset', 'all'), p=[groups[x] for x in ('single', 'subset', 'all')])
    if group == 'all':
        channels = np.arange(C)
    else:
        n = 1 if group == 'single' else max(1, min(C, int(round(C * rng.uniform(*cfg['subset_fraction_range'])))))
        channels = np.sort(rng.choice(C, size=n, replace=False))
    prefix = base[a-W:a, channels].astype(np.float64)
    med = np.median(prefix, axis=0)
    scale = np.maximum(np.std(prefix, axis=0, ddof=0), cfg['generator_scale_floor'])
    metadata = dict(family=str(family), enabled=True, start=a, end=None, persistent=False,
                    right_censored=False, channels=channels.tolist(), group=str(group))
    if family in ('transient_shock', 'permanent_shift'):
        sign = int(rng.choice([-1, 1]))
        amplitude = sign * rng.uniform(*cfg['shift_magnitude_range']) * rng.uniform(
            *cfg['channel_multiplier_range'], size=len(channels)) * scale
        metadata['amplitudes'] = amplitude.tolist()
        if family == 'transient_shock':
            tau = _loguniform(rng, cfg['recovery_tau_loguniform'])
            weights = np.exp(-np.arange(T-a, dtype=np.float64)/tau)
            out[a:, channels] = base[a:, channels] + weights[:, None] * amplitude
            metadata.update(tau=tau, effective_end=float(a + 3*tau), effective_threshold='3_tau')
        else:
            out[a:, channels] = base[a:, channels] + amplitude
            metadata['persistent'] = True
    else:
        duration = max(1, int(round(_loguniform(rng, cfg['duration_loguniform_steps']))))
        b = a + duration
        stop = min(b, T)
        metadata.update(end=b, duration=duration, right_censored=b > T)
        if family == 'amplitude_suppression':
            gain = np.where(rng.random(len(channels)) < cfg['suppressed_gain_zero_probability'],
                            0., rng.uniform(*cfg['suppressed_gain_nonzero_range'], size=len(channels)))
            out[a:stop, channels] = med + gain * (base[a:stop, channels] - med)
            metadata['gains'] = gain.tolist()
        else:
            out[a:stop, channels] = base[a-1, channels]
    return out, metadata


def event_episode_stats(metadata, observed, start, lookback, horizon, *, base_observed=None):
    """Describe episode exposure without adding event markers to the model."""
    a, b = metadata.get('start'), metadata.get('end')
    origin, stop = start + lookback, start + lookback + horizon
    if a is None:
        end = None
        context = active = future_onset = release = lasts = False
    else:
        end = (metadata.get('effective_end') if metadata['family'] == 'transient_shock'
               else float('inf') if metadata.get('persistent') else b)
        # Exponential shock has no hard cutoff. 3*tau is used only as an
        # exposure threshold for active/persistence reporting.
        affected_end = float('inf') if metadata['family'] == 'transient_shock' else end
        context = a < origin and affected_end > start
        active = a <= origin-1 < end
        future_onset = origin <= a < stop
        release = metadata['family'] in ('amplitude_suppression', 'observed_hold') and origin <= b < stop
        lasts = a < stop and end >= stop
    flat = np.all(observed[:lookback] == observed[0], axis=0)
    any_affected = context or (a is not None and a < stop and affected_end > origin)
    if base_observed is not None:
        if base_observed.shape != observed.shape:
            raise ValueError('base_observed shape must match the event episode')
        differences = observed != base_observed
        any_affected = bool(np.any(differences))
        context = bool(np.any(differences[:lookback]))
    return dict(no_affected_values=not any_affected,
                context_affected=bool(context), active_at_context_end=bool(active),
                release_in_horizon=bool(release), persists_to_horizon_end=bool(lasts),
                future_only_onset=bool(future_onset), full_flat_channels=int(flat.sum()),
                channels=int(observed.shape[1]), family=metadata['family'],
                event_channels=len(metadata.get('channels', [])),
                group=metadata.get('group'))
