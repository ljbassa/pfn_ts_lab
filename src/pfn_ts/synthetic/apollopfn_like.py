"""Compatibility implementation of the supplied ApolloPFN-inspired prototype.

This is not the authors' implementation. The prototype fixes the graph,
float64 arithmetic and RNG draw order; only the final observations are float32.
There are no time-lag edges, forecastability filters or automatic resampling.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
import math
from numbers import Integral, Real

import numpy as np


PRIOR_NAME = 'apollopfn_like'
PRIOR_PROFILE = 'prototype_compat_v1'
PRIOR_VERSION = PRIOR_PROFILE
PROTOTYPE_SHA256 = '838b0cee5a523f598c731cf49d72b2180d9d325efd2e245e8ef6bca88ea58451'


@dataclass
class PriorConfig:
    length: int = 192
    channels: int = 40
    nodes: int = 80
    rho: float = 0.25
    state_dim: int = 6
    noise_std: float = 0.05
    seed: int = 0


def _integer(value, name, minimum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f'{name} must be an integer >= {minimum}')
    value = int(value)
    if value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return value


def _real(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f'{name} must be a finite real number')
    try:
        value = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f'{name} must be a finite real number') from exc
    if not math.isfinite(value):
        raise ValueError(f'{name} must be a finite real number')
    return value


def validate_prior_config(config: PriorConfig | Mapping) -> PriorConfig:
    """Return a validated copy, without mutating the caller or consuming RNG.

    Mappings contain only the seven generator fields. Repository selection,
    split and episode options belong to the adapter, not this core config.
    """
    if isinstance(config, PriorConfig):
        values = asdict(config)
    elif isinstance(config, Mapping):
        unknown = set(config) - {field.name for field in fields(PriorConfig)}
        if unknown:
            raise ValueError(f'Unknown ApolloPFN-like prior fields: {sorted(map(str, unknown))}')
        values = {**asdict(PriorConfig()), **dict(config)}
    else:
        raise ValueError('prior config must be PriorConfig or a mapping')
    for name, minimum in (('length', 2), ('channels', 1), ('nodes', 2),
                          ('state_dim', 1), ('seed', 0)):
        values[name] = _integer(values[name], name, minimum)
    values['rho'] = _real(values['rho'], 'rho')
    values['noise_std'] = _real(values['noise_std'], 'noise_std')
    if not 0.0 <= values['rho'] <= 1.0:
        raise ValueError('rho must be in [0, 1]')
    if values['noise_std'] < 0.0:
        raise ValueError('noise_std must be nonnegative')
    if values['nodes'] < values['channels'] + 1:
        raise ValueError('nodes must be >= channels + 1; channels are never reduced')
    return PriorConfig(**values)


def srngn_parents(n_nodes: int, rho: float,
                  rng: np.random.Generator) -> list[list[int]]:
    """Exact prototype attachment order, including the initial edge 1 -> 0."""
    n_nodes = _integer(n_nodes, 'nodes', 2)
    rho = _real(rho, 'rho')
    if not 0.0 <= rho <= 1.0:
        raise ValueError('rho must be in [0, 1]')
    parents = [[] for _ in range(n_nodes)]
    parents[0] = [1]
    indegree = np.zeros(n_nodes, dtype=np.int64)
    indegree[0] = 1
    for n in range(2, n_nodes):
        weights = indegree[:n].astype(float) + 1.0
        target = int(rng.choice(n, p=weights / weights.sum()))
        source_choices = np.concatenate((np.arange(target), np.arange(target + 1, n)))
        source = int(rng.choice(source_choices))
        parents[n].append(source)
        if rng.random() < rho:
            parents[n].append(target)
        indegree[n] = len(parents[n])
    return parents


def nonlinearity(x: np.ndarray, name: str) -> np.ndarray:
    """The prototype's ordered activation family, without extra stabilization."""
    if name == 'tanh':
        return np.tanh(x)
    if name == 'sine':
        return np.sin(x)
    if name == 'abs':
        return np.abs(x)
    if name == 'identity':
        return x
    if name == 'log':
        return np.sign(x) * np.log1p(np.abs(x))
    if name == 'sigmoid':
        return 1 / (1 + np.exp(-np.clip(x, -30, 30)))
    if name == 'smooth_relu':
        return np.logaddexp(0, x)
    if name == 'modulo':
        return np.mod(x, 2.0)
    if name == 'step':
        return (x >= 0).astype(x.dtype)
    raise ValueError(name)


def _finite(value, cfg, node, stage):
    if not np.isfinite(value).all():
        raise FloatingPointError(
            f'Nonfinite ApolloPFN-like prior: node={node}, stage={stage}, '
            f'seed={cfg.seed}, config={asdict(cfg)}')


def generate(cfg: PriorConfig | Mapping) -> tuple[np.ndarray, dict]:
    """Return raw [N,C] observations and generator-private diagnostics.

    No full-trajectory normalization, channel deletion, target conditioning or
    retries are applied. Changing N or C is not a prefix/subset operation.
    """
    cfg = validate_prior_config(cfg)
    rng = np.random.default_rng(cfg.seed)
    parents = srngn_parents(cfg.nodes, cfg.rho, rng)
    T, d = cfg.length, cfg.state_dim
    t = np.linspace(0.0, 1.0, T, dtype=np.float64)
    frequencies = np.exp(rng.uniform(1.0, 10.0, size=(2, d)))
    amplitudes = rng.normal(0.0, 1.0, size=(2, d))
    states = [np.empty((T, d), dtype=np.float64) for _ in range(cfg.nodes)]
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        states[1] = (amplitudes[0] * np.sin(t[:, None] * frequencies[0])
                     + amplitudes[1] * np.cos(t[:, None] * frequencies[1]))
    _finite(states[1], cfg, 1, 'root')

    act_names = ['tanh', 'sine', 'abs', 'identity', 'log', 'sigmoid',
                 'smooth_relu', 'modulo', 'step']
    for n in [0, *range(2, cfg.nodes)]:
        p = np.concatenate([states[i] for i in parents[n]], axis=-1)
        w1 = rng.normal(size=(p.shape[1], d))
        w2 = rng.normal(size=(d, d))
        act = str(rng.choice(act_names))
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            hidden = p @ w1
        _finite(hidden, cfg, n, 'preactivation')
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            states[n] = (nonlinearity(hidden, act) @ w2
                         + rng.normal(scale=cfg.noise_std, size=(T, d)))
        _finite(states[n], cfg, n, 'node_state')

    selected = rng.choice([i for i in range(cfg.nodes) if i != 1],
                          size=cfg.channels, replace=False)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        readouts = [states[j] @ rng.normal(size=d) / np.sqrt(d)
                    for j in selected]
        raw = np.stack(readouts, axis=-1)
    for channel, value in enumerate(readouts):
        _finite(value, cfg, int(selected[channel]), 'scalar_readout')
    with np.errstate(over='ignore', invalid='ignore'):
        Z = raw.astype(np.float32)
    if not np.isfinite(Z).all():
        bad_channels = np.flatnonzero(~np.isfinite(Z).all(axis=0))
        _finite(Z[:, bad_channels[0]], cfg, int(selected[bad_channels[0]]),
                'float32_output')

    variance = np.var(Z.astype(np.float64), axis=0)
    meta = {'parents': parents, 'root': 1, 'selected_nodes': selected.tolist(),
            'time': t, 'root_frequencies': frequencies,
            'prior_name': PRIOR_NAME, 'prior_profile': PRIOR_PROFILE,
            'prior_version': PRIOR_VERSION, 'prototype_sha256': PROTOTYPE_SHA256,
            'seed': cfg.seed, 'resolved_prior_config': asdict(cfg),
            'numpy_version': np.__version__, 'finite_check': True,
            'time_grid_definition': 'np.linspace(0.0,1.0,length,dtype=np.float64)',
            'per_channel_variance_summary': {
                'minimum': float(np.min(variance)),
                'median': float(np.median(variance)),
                'maximum': float(np.max(variance)),
                'zero_variance_channels': int(np.count_nonzero(variance == 0.0)),
                'near_flat_variance_threshold': 1e-12,
                'near_flat_channels': int(np.count_nonzero(variance <= 1e-12)),
                'channel_filtering_applied': False}}
    return Z, meta
