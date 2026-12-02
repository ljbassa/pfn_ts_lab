"""Full prototype parity and generator contracts; CPU synthetic arrays only."""
from dataclasses import asdict, replace
import hashlib
import importlib.util
from pathlib import Path
import random
import sys

import numpy as np
import pytest

from pfn_ts.synthetic import apollopfn_like as prior


ORACLE = Path(__file__).parent / 'oracles/apollopfn_like_prototype.py'
spec = importlib.util.spec_from_file_location('_apollopfn_like_exact_oracle', ORACLE)
oracle = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = oracle
spec.loader.exec_module(oracle)


def exact_array(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert a.tobytes(order='C') == b.tobytes(order='C')


def compare_oracle(cfg):
    expected, old_meta = oracle.generate(oracle.PriorConfig(**asdict(cfg)))
    values, meta = prior.generate(cfg)
    exact_array(values, expected)
    for key in ('parents', 'root', 'selected_nodes'):
        assert meta[key] == old_meta[key]
    for key in ('time', 'root_frequencies'):
        exact_array(meta[key], old_meta[key])
    assert values.shape == (cfg.length, cfg.channels) and values.dtype == np.float32
    assert np.isfinite(values).all() and meta['finite_check']
    assert meta['seed'] == cfg.seed and meta['resolved_prior_config'] == asdict(cfg)
    assert meta['prior_profile'] == 'prototype_compat_v1'
    return values, meta


def test_appendix_source_hash_and_exact_defaults():
    assert hashlib.sha256(ORACLE.read_bytes()).hexdigest() == prior.PROTOTYPE_SHA256
    assert asdict(prior.PriorConfig()) == asdict(oracle.PriorConfig()) == dict(
        length=192, channels=40, nodes=80, rho=.25, state_dim=6, noise_std=.05, seed=0)


@pytest.mark.parametrize('cfg', [
    prior.PriorConfig(),
    prior.PriorConfig(length=1024),
    prior.PriorConfig(length=1024, channels=160, nodes=256),
    prior.PriorConfig(length=608, channels=7, seed=7),
    prior.PriorConfig(length=2, channels=1, nodes=2),
    prior.PriorConfig(length=29, channels=5, nodes=12, state_dim=3, rho=0., noise_std=0., seed=11),
    prior.PriorConfig(length=23, channels=8, nodes=9, state_dim=1, rho=1., noise_std=.12, seed=2**63+7),
    prior.PriorConfig(seed=1),
    prior.PriorConfig(seed=7),
    prior.PriorConfig(seed=123),
])
def test_full_output_and_original_metadata_bitwise_oracle(cfg):
    compare_oracle(cfg)


@pytest.mark.parametrize('split_tag,system_id', [(0, 0), (0, 127), (1, 0), (1, 127)])
def test_seedsequence_uint64_full_output_bitwise_oracle_and_global_rng(split_tag, system_id):
    np_before = np.random.get_state()
    py_before = random.getstate()
    seed = np.random.SeedSequence([937283, split_tag, system_id]).generate_state(
        1, dtype=np.uint64)[0]
    cfg = prior.PriorConfig(length=1024, channels=40, nodes=80, seed=seed)
    expected, _ = compare_oracle(cfg)
    actual, _ = prior.generate(cfg=cfg)
    exact_array(actual, expected)
    np_after = np.random.get_state()
    assert np_before[0] == np_after[0] and np_before[2:] == np_after[2:]
    exact_array(np_before[1], np_after[1])
    assert random.getstate() == py_before


def test_original_small_fixture_and_random_channel_order():
    values, meta = compare_oracle(prior.PriorConfig())
    assert meta['selected_nodes'][:8] == [77, 43, 68, 21, 0, 74, 40, 38]
    fixture = np.array([
        [-1.9964044094085693, 8.577756881713867, -.18424594402313232, .7415903806686401],
        [-.5974709391593933, 5.468307018280029, .1472356617450714, -3.4913740158081055],
    ], dtype=np.float32)
    exact_array(values[:2, :4], fixture)
    assert meta['selected_nodes'] != sorted(meta['selected_nodes'])
    assert any(row != sorted(row) for row in meta['parents'] if len(row) == 2)


@pytest.mark.parametrize('rho', [0., .25, 1.])
def test_single_root_graph_reachability_parent_counts_and_order(rho):
    cfg = prior.PriorConfig(length=17, channels=19, nodes=20, rho=rho, seed=43)
    _, meta = compare_oracle(cfg)
    parents = meta['parents']
    assert parents[0] == [1] and parents[1] == []
    assert [i for i, row in enumerate(parents) if not row] == [1]
    order = [1, 0, *range(2, cfg.nodes)]
    position = {node: i for i, node in enumerate(order)}
    reached = {1}
    for node in order[1:]:
        row = parents[node]
        assert len(row) in (1, 2) and len(row) == len(set(row))
        assert all(position[parent] < position[node] and parent in reached for parent in row)
        if node >= 2:
            assert all(0 <= parent < node for parent in row)
            if rho in (0., 1.):
                assert len(row) == (1 if rho == 0. else 2)
        reached.add(node)
    assert reached == set(range(cfg.nodes))
    assert len(set(meta['selected_nodes'])) == cfg.channels and 1 not in meta['selected_nodes']


@pytest.mark.parametrize('name', ['tanh', 'sine', 'abs', 'identity', 'log', 'sigmoid', 'smooth_relu', 'modulo', 'step'])
def test_activation_definitions_bitwise(name):
    x = np.array([-1e6, -31., -2., -1., -0., 0., .1, 1., 2., 31., 1e6], dtype=np.float64)
    exact_array(prior.nonlinearity(x, name), oracle.nonlinearity(x, name))
    with pytest.raises(ValueError):
        prior.nonlinearity(x, 'unknown')


def test_repeatability_diagnostics_and_no_global_rng_mutation():
    cfg = prior.PriorConfig(length=37, channels=4, nodes=11, seed=79)
    before_cfg = asdict(cfg)
    np_before = np.random.get_state()
    py_before = random.getstate()
    a, ma = prior.generate(cfg)
    b, mb = prior.generate(cfg)
    exact_array(a, b)
    for key in ('parents', 'selected_nodes', 'resolved_prior_config', 'per_channel_variance_summary'):
        assert ma[key] == mb[key]
    np_after = np.random.get_state()
    assert np_before[0] == np_after[0] and np_before[2:] == np_after[2:]
    exact_array(np_before[1], np_after[1])
    assert random.getstate() == py_before and asdict(cfg) == before_cfg
    variance = np.var(a.astype(np.float64), axis=0)
    stats = ma['per_channel_variance_summary']
    assert stats['minimum'] == float(variance.min()) and stats['maximum'] == float(variance.max())
    assert stats['near_flat_channels'] == int((variance <= 1e-12).sum())
    assert stats['channel_filtering_applied'] is False


def test_core_normalization_copies_mapping_and_numpy_scalar_fields():
    config = dict(length=np.int64(8), channels=np.int64(2), nodes=np.int64(3),
                  state_dim=np.int64(1), rho=np.float64(.5), noise_std=np.float64(0), seed=np.uint64(3))
    before = config.copy()
    normalized = prior.validate_prior_config(config)
    assert isinstance(normalized, prior.PriorConfig)
    assert all(type(getattr(normalized, key)) is int for key in ('length', 'channels', 'nodes', 'state_dim', 'seed'))
    assert type(normalized.rho) is type(normalized.noise_std) is float
    assert config == before
    a, _ = prior.generate(config)
    b, _ = prior.generate(normalized)
    exact_array(a, b)


def _signature(value):
    if isinstance(value, np.ndarray):
        return ('array', str(value.dtype), value.shape, value.tobytes())
    if isinstance(value, (tuple, list)):
        return (type(value).__name__, tuple(_signature(v) for v in value))
    if isinstance(value, dict):
        return tuple((k, _signature(v)) for k, v in value.items())
    return value


def test_entire_rng_call_order_shapes_and_final_state_match_oracle(monkeypatch):
    original = np.random.default_rng
    traces, streams = [], []
    class RecordingRng:
        def __init__(self, seed):
            self.inner = original(seed)
            self.calls = []
            traces.append(self.calls)
            streams.append(self.inner)
        def __getattr__(self, name):
            method = getattr(self.inner, name)
            def call(*args, **kwargs):
                self.calls.append((name, _signature(args), _signature(kwargs)))
                return method(*args, **kwargs)
            return call
    monkeypatch.setattr(np.random, 'default_rng', RecordingRng)
    cfg = prior.PriorConfig(length=13, channels=4, nodes=8, state_dim=2, seed=71)
    compare_oracle(cfg)
    assert len(traces) == 2 and traces[0] == traces[1]
    assert streams[0].bit_generator.state == streams[1].bit_generator.state
    assert [name for name, _, _ in traces[1][-cfg.channels:]] == ['normal'] * cfg.channels


@pytest.mark.parametrize('field,value', [
    ('length', 1), ('length', 2.5), ('length', True), ('length', np.nan),
    ('channels', 0), ('channels', -1), ('channels', '7'), ('channels', False),
    ('nodes', 1), ('nodes', 3.0), ('nodes', True),
    ('state_dim', 0), ('state_dim', -2), ('state_dim', 1.5), ('state_dim', np.bool_(True)),
    ('seed', -1), ('seed', 0.), ('seed', True), ('seed', np.nan), ('seed', np.inf), ('seed', None),
    ('rho', -.01), ('rho', 1.01), ('rho', np.nan), ('rho', np.inf), ('rho', -np.inf), ('rho', True), ('rho', '.25'),
    ('noise_std', -.1), ('noise_std', np.nan), ('noise_std', np.inf), ('noise_std', False), ('noise_std', '0'),
])
def test_invalid_config_is_explicit_before_any_rng(field, value, monkeypatch):
    cfg = replace(prior.PriorConfig(), **{field: value})
    def no_rng(*args, **kwargs):
        raise AssertionError('Invalid config reached RNG')
    monkeypatch.setattr(np.random, 'default_rng', no_rng)
    with pytest.raises(ValueError, match=field):
        prior.generate(cfg)


def test_invalid_channel_capacity_and_core_option_names():
    with pytest.raises(ValueError, match='nodes.*channels'):
        prior.generate(prior.PriorConfig(channels=160, nodes=80))
    with pytest.raises(ValueError, match='Unknown'):
        prior.validate_prior_config({'length': 192, 'unknown': 1})
    for config in (None, [], 'default'):
        with pytest.raises(ValueError, match='config'):
            prior.validate_prior_config(config)


@pytest.mark.parametrize('nonfinite', [np.nan, np.inf, -np.inf])
def test_nonfinite_node_fails_with_config_seed_and_node_no_retry(monkeypatch, nonfinite):
    calls = []
    def broken_activation(value, name):
        calls.append(name)
        return np.full_like(value, nonfinite)
    monkeypatch.setattr(prior, 'nonlinearity', broken_activation)
    cfg = prior.PriorConfig(length=5, channels=1, nodes=2, seed=17)
    with pytest.raises(FloatingPointError, match=r'node=0.*seed=17.*config='):
        prior.generate(cfg)
    assert len(calls) == 1


def test_nonfinite_root_and_float32_overflow_are_not_clipped(monkeypatch):
    cfg = prior.PriorConfig(length=2, channels=1, nodes=2, state_dim=1, noise_std=0., seed=0)
    original_sin = np.sin
    monkeypatch.setattr(np, 'sin', lambda value: np.full_like(value, np.nan))
    with pytest.raises(FloatingPointError, match='node=1.*stage=root.*seed=0'):
        prior.generate(cfg)
    monkeypatch.setattr(np, 'sin', original_sin)
    monkeypatch.setattr(prior, 'nonlinearity', lambda value, name: np.full_like(value, 1e100))
    with pytest.raises(FloatingPointError, match='stage=float32_output.*seed=0'):
        prior.generate(cfg)


def test_flat_output_is_reported_without_channel_reselection(monkeypatch):
    cfg = prior.PriorConfig(length=3, channels=1, nodes=2, state_dim=1, noise_std=0., seed=4)
    monkeypatch.setattr(prior, 'nonlinearity', lambda value, name: np.zeros_like(value))
    values, meta = prior.generate(cfg)
    assert values.shape == (3, 1) and not values.any()
    assert meta['selected_nodes'] == [0]
    assert meta['per_channel_variance_summary']['zero_variance_channels'] == 1
    assert meta['per_channel_variance_summary']['near_flat_channels'] == 1
