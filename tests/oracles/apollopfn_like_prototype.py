"""Unofficial ApolloPFN-inspired temporal SCM prior prototype.

Implements the disclosed SRNGN attachment rule and sine/cosine root excitation.
Important: NOT the authors' code or an exact reproduction. The paper does not
fully specify node-MLP architecture, state readout, noise, rho distribution, or
time-coordinate normalization. This prototype makes explicit choices for them.

Usage:
    python apollopfn_like_prior.py
Requirements: numpy
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class PriorConfig:
    length: int = 192
    channels: int = 40
    nodes: int = 80          # prototype choice; paper trains with 20--150 nodes
    rho: float = 0.25       # prototype choice; paper does not state rho parameters
    state_dim: int = 6      # reported by paper
    noise_std: float = 0.05  # prototype choice; not stated by paper
    seed: int = 0


def srngn_parents(n_nodes: int, rho: float, rng: np.random.Generator) -> list[list[int]]:
    """Paper Algorithm 1: initialize 1 -> 0; each later n gets a prior parent.

    All edges to new nodes are forward in insertion order, except initial 1->0;
    therefore a valid topological order is [1, 0, 2, 3, ...].
    """
    if n_nodes < 2 or not (0 <= rho <= 1):
        raise ValueError('Require nodes>=2 and 0<=rho<=1')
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
    """Illustrative safe analogues of the activation family listed in the paper."""
    if name == 'tanh':
        return np.tanh(x)
    if name == 'sine':
        return np.sin(x)
    if name == 'abs':
        return np.abs(x)
    if name == 'identity':
        return x
    if name == 'log':
        return np.sign(x) * np.log1p(np.abs(x))  # *chosen* stable signed log
    if name == 'sigmoid':
        return 1 / (1 + np.exp(-np.clip(x, -30, 30)))
    if name == 'smooth_relu':
        return np.logaddexp(0, x)  # softplus
    if name == 'modulo':
        return np.mod(x, 2.0)  # *chosen* modulus; paper leaves it unspecified
    if name == 'step':
        return (x >= 0).astype(x.dtype)
    raise ValueError(name)


def generate(cfg: PriorConfig) -> tuple[np.ndarray, dict]:
    """Return synthetic multivariate trajectory Z with shape [length, channels].

    The root is 6-dimensional; non-root states result from random MLPs on parents.
    We *choose* a random linear readout from each node state to a scalar channel.
    This and all 'prototype choice' settings are not official ApolloPFN details.
    """
    rng = np.random.default_rng(cfg.seed)
    if cfg.nodes < cfg.channels + 1 or cfg.length < 2:
        raise ValueError('Need nodes >= channels + one root, length >= 2')
    parents = srngn_parents(cfg.nodes, cfg.rho, rng)
    T, d = cfg.length, cfg.state_dim

    # A *chosen* normalized time axis; the paper reports log phi ~ U(1,10)
    # but does not fully specify time-axis scaling. Changing this alters spectra.
    t = np.linspace(0.0, 1.0, T, dtype=np.float64)
    frequencies = np.exp(rng.uniform(1.0, 10.0, size=(2, d)))
    amplitudes = rng.normal(0.0, 1.0, size=(2, d))
    states = [np.empty((T, d), dtype=np.float64) for _ in range(cfg.nodes)]
    states[1] = (amplitudes[0] * np.sin(t[:, None] * frequencies[0])
                 + amplitudes[1] * np.cos(t[:, None] * frequencies[1]))

    act_names = ['tanh', 'sine', 'abs', 'identity', 'log', 'sigmoid',
                 'smooth_relu', 'modulo', 'step']
    for n in [0, *range(2, cfg.nodes)]:
        p = np.concatenate([states[i] for i in parents[n]], axis=-1)
        w1 = rng.normal(size=(p.shape[1], d))
        w2 = rng.normal(size=(d, d))
        act = str(rng.choice(act_names))
        states[n] = (nonlinearity(p @ w1, act) @ w2
                     + rng.normal(scale=cfg.noise_std, size=(T, d)))

    selected = rng.choice([i for i in range(cfg.nodes) if i != 1],
                          size=cfg.channels, replace=False)
    Z = np.stack([states[j] @ rng.normal(size=d) / np.sqrt(d)
                  for j in selected], axis=-1).astype(np.float32)
    meta = {'parents': parents, 'root': 1, 'selected_nodes': selected.tolist(),
            'time': t, 'root_frequencies': frequencies}
    return Z, meta


if __name__ == '__main__':
    cfg = PriorConfig()
    Z, meta = generate(cfg)
    assert Z.shape == (cfg.length, cfg.channels)
    assert np.isfinite(Z).all()
    assert meta['root'] == 1 and meta['parents'][1] == []
    print(f'Generated Z: shape={Z.shape}, mean={Z.mean():.3f}, std={Z.std():.3f}')
    print('For 96->96 training: observed=Z[:96], future=Z[96:192]')
    print('Note: this is an unofficial, approximate reimplementation.')
