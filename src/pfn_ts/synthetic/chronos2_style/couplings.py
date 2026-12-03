"""NumPy reference multivariatizers for the local ``chronos2_style_v1`` prior.

All parameters are sampled once per system with the supplied Generator. This
module adds no measurement noise, calibration, burn-in removal or quality filter.
Matrices use output-by-input layout, matching the column-vector specification.
"""
from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral, Real

import numpy as np


BRANCHES = (
    'instantaneous_linear', 'instantaneous_mlp', 'sequential_tcm', 'sequential_rnn',
)


def _integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def _real(value, name, *, minimum=None, maximum=None, strict_minimum=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f'{name} must be a finite real number')
    value = float(value)
    if (not np.isfinite(value) or
            (minimum is not None and (value <= minimum if strict_minimum else value < minimum)) or
            (maximum is not None and value >= maximum)):
        raise ValueError(f'{name} is outside its allowed range')
    return value


def _truncated_normal(rng, std=0.4, lower=-1., upper=1.):
    # Rejection, rather than clipping, preserves the specified truncated law.
    for _ in range(10_000):
        value = float(rng.normal(0., std))
        if lower <= value <= upper:
            return value
    raise RuntimeError('Truncated-normal parameter rejection exceeded 10000 draws')


def _normalize_rows(matrix):
    norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm == 0.):
        raise FloatingPointError('Cannot normalize a zero/nonfinite coupling row')
    return matrix / norm


def _dense(rng, outputs, inputs):
    return _normalize_rows(rng.normal(size=(outputs, inputs)))


def _matrix(rng, outputs, inputs):
    # N(0, 1/fan_in): NumPy scale is the square root of the variance.
    return rng.normal(0., 1. / np.sqrt(inputs), size=(outputs, inputs))


def _recurrent(rng, hidden):
    matrix = _matrix(rng, hidden, hidden)
    spectral_norm = float(np.linalg.norm(matrix, ord=2))
    if spectral_norm > .9:
        matrix *= .9 / spectral_norm
    return matrix


def sample_coupling(config: dict, branch: str, channels: int, latent_count: int,
                    rng: np.random.Generator) -> dict:
    """Sample length-independent parameters; report the required driver count.

    ``config`` may be the prior mapping or a complete mapping containing prior.
    Aggregation needs only K_agg drivers; TCM deliberately requires C drivers.
    The C=1 contract bypasses all four multivariate branches.
    """
    if not isinstance(config, Mapping):
        raise ValueError('coupling config must be a mapping')
    cfg = config.get('prior', config)
    if not isinstance(cfg, Mapping):
        raise ValueError('prior must be a mapping')
    if not isinstance(rng, np.random.Generator):
        raise ValueError('rng must be an explicit NumPy Generator')
    channels = _integer(channels, 'channels')
    requested = _integer(latent_count, 'latent_count')
    if branch not in BRANCHES:
        raise ValueError(f'Unknown multivariatizer branch {branch!r}')
    if channels == 1:
        return dict(branch='univariate', requested_branch=branch, channels=1,
                    used_driver_count=1)
    inputs = min(channels, requested)
    params = dict(branch=branch, channels=channels, used_driver_count=inputs)
    if branch == 'instantaneous_linear':
        subtype = str(rng.choice(('dense', 'sparse', 'sign', 'aggregation')))
        if subtype == 'dense':
            matrix = _dense(rng, channels, inputs)
        elif subtype == 'sign':
            matrix = _normalize_rows(rng.choice((-1., 1.), size=(channels, inputs)))
        elif subtype == 'sparse':
            matrix = np.zeros((channels, inputs), dtype=np.float64)
            for row in matrix:
                count = int(rng.integers(1, min(4, inputs) + 1))
                indices = rng.choice(inputs, size=count, replace=False)
                row[indices] = rng.normal(size=count)
            matrix = _normalize_rows(matrix)
        else:
            inputs = min(inputs, channels - 1)
            params['used_driver_count'] = inputs
            matrix = np.zeros((channels, inputs), dtype=np.float64)
            matrix[:inputs] = np.eye(inputs)
            mapping = {}
            for output in range(inputs, channels):
                count = int(rng.integers(1, inputs + 1))
                indices = rng.choice(inputs, size=count, replace=False)
                matrix[output, indices] = 1.
                mapping[str(output)] = indices.tolist()
            params.update(base_driver_indices=list(range(inputs)), aggregate_sources=mapping,
                          aggregation_driver_count=inputs)
        params.update(subtype=subtype, A=matrix)
    elif branch == 'instantaneous_mlp':
        layers = []
        width = inputs
        for _ in range(int(rng.integers(1, 4))):
            hidden = int(rng.choice((16, 32, 64)))
            layers.append(dict(weight=_matrix(rng, hidden, width),
                               bias=rng.normal(0., .1, size=hidden),
                               activation=str(rng.choice(('tanh', 'relu', 'sine')))))
            width = hidden
        layers.append(dict(weight=_matrix(rng, channels, width),
                           bias=rng.normal(0., .1, size=channels), activation='identity'))
        params['layers'] = layers
    elif branch == 'sequential_tcm':
        tcm = cfg.get('tcm', {})
        if not isinstance(tcm, Mapping):
            raise ValueError('tcm must be a mapping')
        lag_max = _integer(tcm.get('max_lag', 24), 'tcm.max_lag')
        max_exogenous = _integer(tcm.get('max_exogenous', 4), 'tcm.max_exogenous')
        budget = _real(tcm.get('endogenous_l1_budget', .9),
                       'tcm.endogenous_l1_budget', minimum=0., maximum=1., strict_minimum=True)
        q = int(rng.integers(1, min(max_exogenous, channels - 1) + 1))
        exogenous = rng.choice(channels, size=q, replace=False).tolist()
        endogenous = [j for j in range(channels) if j not in exogenous]
        edges, gains = [], np.zeros(channels, dtype=np.float64)
        for target in endogenous:
            edges.append(dict(source=target, target=target, lag=1,
                              weight=float(rng.uniform(.1, .8)), kind='endogenous'))
            parent = int(rng.choice(exogenous))
            lag = int(rng.integers(1, lag_max + 1))
            edges.append(dict(source=parent, target=target, lag=lag,
                              weight=_truncated_normal(rng), kind='exogenous'))
            candidates = [j for j in endogenous if j != target]
            count = int(rng.integers(0, min(2, len(candidates)) + 1))
            for parent in rng.choice(candidates, size=count, replace=False):
                edges.append(dict(source=int(parent), target=target,
                                  lag=int(rng.integers(1, lag_max + 1)),
                                  weight=_truncated_normal(rng), kind='endogenous'))
            gains[target] = rng.uniform(.3, 1.)
        endogenous_l1 = np.zeros(channels, dtype=np.float64)
        exogenous_l1 = np.zeros(channels, dtype=np.float64)
        for edge in edges:
            sums = endogenous_l1 if edge['kind'] == 'endogenous' else exogenous_l1
            sums[edge['target']] += abs(edge['weight'])
        raw_maximum = float(endogenous_l1.max())
        contraction = min(1., budget / (raw_maximum + 1e-12))
        for edge in edges:
            edge['raw_weight'] = edge['weight']
            if edge['kind'] == 'endogenous':
                edge['weight'] *= contraction
            else:
                edge['weight'] /= max(1., exogenous_l1[edge['target']])
        params.update(used_driver_count=channels, max_lag=lag_max,
                      max_exogenous=max_exogenous, exogenous_indices=exogenous,
                      endogenous_indices=endogenous, forcing_gain=gains, edges=edges,
                      endogenous_l1_budget=budget, raw_endogenous_max_l1=raw_maximum,
                      endogenous_contraction=contraction, process='forced_var_style')
    else:
        rnn = cfg.get('rnn', {})
        if not isinstance(rnn, Mapping):
            raise ValueError('rnn must be a mapping')
        gain = _real(rnn.get('residual_gain', .5), 'rnn.residual_gain', minimum=0.)
        layers, width = [], inputs
        for _ in range(int(rng.integers(1, 3))):
            hidden = int(rng.choice((16, 32, 64)))
            cell = str(rng.choice(('tanh_rnn', 'gru')))
            layer = dict(cell_type=cell, input_dim=width, hidden_dim=hidden)
            if cell == 'tanh_rnn':
                layer.update(W=_matrix(rng, hidden, width), R=_recurrent(rng, hidden),
                             b=rng.normal(0., .1, size=hidden))
            else:
                layer['gates'] = {gate: dict(W=_matrix(rng, hidden, width),
                                            R=_recurrent(rng, hidden),
                                            b=rng.normal(0., .1, size=hidden))
                                  for gate in ('r', 'z', 'n')}
            layers.append(layer)
            width = hidden
        params.update(layers=layers, W_out=_matrix(rng, channels, width),
                      residual_A=_dense(rng, channels, inputs), residual_gain=gain)
    return params


def _activation(x, name):
    if name == 'identity':
        return x
    if name == 'tanh':
        return np.tanh(x)
    if name == 'relu':
        return np.maximum(0., x)
    if name == 'sine':
        return np.sin(x)
    raise ValueError(f'Unknown coupling activation {name!r}')


def _array(value):
    return np.asarray(value, dtype=np.float64)


def _sigmoid(x):
    # Stable arithmetic for the same logistic function; no input clipping.
    result = np.empty_like(x)
    positive = x >= 0.
    result[positive] = 1. / (1. + np.exp(-x[positive]))
    exponential = np.exp(x[~positive])
    result[~positive] = exponential / (1. + exponential)
    return result


def _gru_step(x, previous, gates):
    def affine(gate, state):
        p = gates[gate]
        return _array(p['W']) @ x + _array(p['R']) @ state + _array(p['b'])
    reset = _sigmoid(affine('r', previous))
    update = _sigmoid(affine('z', previous))
    # The reset is applied BEFORE the candidate recurrent matrix multiplication.
    candidate = np.tanh(affine('n', reset * previous))
    return (1. - update) * candidate + update * previous


def _apply_tcm(U, params, initial_history=None):
    """Sparse positive-lag rollout; optional history is a deterministic fixture.

    Public apply_coupling always uses zero prehistory. Explicit fixture history
    affects endogenous states only; negative-time drivers remain zero.
    """
    channels = int(params['channels'])
    exogenous = list(params['exogenous_indices'])
    endogenous = list(params['endogenous_indices'])
    if sorted(exogenous + endogenous) != list(range(channels)):
        raise ValueError('TCM exogenous/endogenous sets must partition channels')
    gain = _array(params['forcing_gain'])
    if gain.shape != (channels,):
        raise ValueError('TCM forcing_gain must have shape [C]')
    edges = params['edges']
    for edge in edges:
        _integer(edge['lag'], 'TCM edge lag')
        if edge['target'] not in endogenous or edge['source'] not in (
                endogenous if edge['kind'] == 'endogenous' else exogenous):
            raise ValueError('TCM edge roles do not match the channel partition')
        if edge['kind'] not in ('endogenous', 'exogenous'):
            raise ValueError('Unknown TCM edge kind')
    Y = np.zeros_like(U)
    history = None if initial_history is None else _array(initial_history)
    if history is not None and (history.ndim != 2 or history.shape[1] != channels):
        raise ValueError('Fixture initial history must have shape [lag,C]')
    for t in range(len(U)):
        Y[t, endogenous] = gain[endogenous] * U[t, endogenous]
        Y[t, exogenous] = U[t, exogenous]
        for edge in edges:
            past = t - edge['lag']
            source = edge['source']
            if past >= 0:
                value = Y[past, source] if edge['kind'] == 'endogenous' else U[past, source]
            elif (edge['kind'] == 'endogenous' and history is not None and
                  past >= -len(history)):
                value = history[past, source]
            else:
                continue
            Y[t, edge['target']] += edge['weight'] * value
    return Y


def apply_coupling(U: np.ndarray, params: dict) -> np.ndarray:
    """Apply fixed parameters to calibrated drivers without looking ahead."""
    U = _array(U)
    channels = _integer(params['channels'], 'channels')
    count = _integer(params['used_driver_count'], 'used_driver_count')
    if U.ndim != 2 or U.shape[0] < 1 or U.shape[1] != count or not np.isfinite(U).all():
        raise ValueError('Coupling input must be finite [M,used_driver_count]')
    branch = params['branch']
    if branch == 'univariate':
        if channels != 1 or count != 1:
            raise ValueError('Univariate bypass requires C=K=1')
        Y = U.copy()
    elif branch == 'instantaneous_linear':
        Y = U @ _array(params['A']).T
    elif branch == 'instantaneous_mlp':
        Y = U
        for layer in params['layers']:
            Y = _activation(Y @ _array(layer['weight']).T + _array(layer['bias']),
                            layer['activation'])
    elif branch == 'sequential_tcm':
        if count != channels:
            raise ValueError('TCM requires one driver per output channel')
        Y = _apply_tcm(U, params)
    elif branch == 'sequential_rnn':
        layers = params['layers']
        states = [np.zeros(layer['hidden_dim'], dtype=np.float64) for layer in layers]
        Y = np.empty((len(U), channels), dtype=np.float64)
        output, residual = _array(params['W_out']), _array(params['residual_A'])
        gain = float(params['residual_gain'])
        for t, row in enumerate(U):
            current = row
            for i, layer in enumerate(layers):
                if layer['cell_type'] == 'tanh_rnn':
                    states[i] = np.tanh(_array(layer['W']) @ current +
                                        _array(layer['R']) @ states[i] + _array(layer['b']))
                elif layer['cell_type'] == 'gru':
                    states[i] = _gru_step(current, states[i], layer['gates'])
                else:
                    raise ValueError(f'Unknown RNN cell {layer["cell_type"]!r}')
                current = states[i]
            Y[t] = output @ current + gain * (residual @ row)
    else:
        raise ValueError(f'Unknown multivariatizer branch {branch!r}')
    if Y.shape != (len(U), channels):
        raise ValueError('Coupling returned a shape different from [M,C]')
    if not np.isfinite(Y).all():
        raise FloatingPointError('Multivariatizer produced nonfinite output')
    return Y
