"""Explicitly budgeted shape/family matrix for the NumPy reference generator.

Long/high-C shapes use the declared no-GP proxy. Dense-GP coverage here is
deliberately small; this file makes no claim to test every long/full-GP shape.
"""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import multiprocessing

import numpy as np
import pytest

from pfn_ts.synthetic.chronos2_style import (
    generate_raw, make_episode, sample_system, validate_config,
)
from pfn_ts.synthetic.chronos2_style.config import BASES, BRANCHES, FAST_VERSION


REQUIRED_SHAPES = [(192, 7), (608, 7), (1024, 40), (1024, 160), (2048, 32), (32, 1)]


@pytest.mark.parametrize('length,channels', REQUIRED_SHAPES)
@pytest.mark.parametrize('branch', BRANCHES)
def test_required_shapes_fast_proxy_all_branches(length, channels, branch):
    config = dict(version=FAST_VERSION, length=length, channels=channels, burn_in=32,
                  base_weights=dict(ar=1, ets=1, tsi=1, kernel_synth_style=0),
                  branch_weights={branch: 1})
    system = sample_system(config, 20261204, 'train', 11)
    Z, meta = generate_raw(system)
    assert Z.shape == (length, channels)
    assert Z.dtype == np.float32 and np.isfinite(Z).all()
    assert meta['prior_version'] == FAST_VERSION
    assert all(p['family'] != 'kernel_synth_style' for p in system['bases'])
    assert meta['internal_length'] == length + 32
    assert meta['channels'] == channels
    assert meta['hidden_parameters_passed_to_model'] is False
    if channels == 1:
        assert meta['effective_branch'] == 'univariate'
    else:
        assert meta['effective_branch'] == branch
    L, H = (16, 16) if length == 32 else (96, 96)
    episode = make_episode(Z, start=length-L-H, context_length=L, prediction_length=H)
    assert episode['inputs']['z_context'].shape == (L, channels)
    assert episode['target'].shape == (H, channels)


@pytest.mark.parametrize('base_family', BASES)
@pytest.mark.parametrize('branch', BRANCHES)
def test_small_reference_all_forced_base_families_and_branches(base_family, branch):
    # M=64 and at most C=3 dense factorizations keep true GP coverage bounded.
    config = dict(length=32, channels=3, burn_in=32, latent_count=2,
                  base_weights={base_family: 1}, branch_weights={branch: 1})
    system = sample_system(config, 239, 'val', 7)
    assert all(p['family'] == base_family for p in system['bases'])
    Z, meta = generate_raw(system)
    assert Z.shape == (32, 3) and Z.dtype == np.float32
    assert np.isfinite(Z).all()
    assert meta['effective_branch'] == branch
    assert len(meta['base_diagnostics']) == system['coupling']['used_driver_count']
    if base_family == 'kernel_synth_style':
        assert all(d['backend'] == 'dense_cholesky' and d['jitter'] > 0
                   for d in meta['base_diagnostics'])


def test_pure_24_step_period_preserved_across_requested_lengths():
    # Explicit formula fixture: noise/calibration disabled, one TSI sine driver.
    config = dict(length=192, channels=1, burn_in=32, measurement_noise_std=0,
                  driver_calibration='none', base_weights={'tsi': 1})
    system = sample_system(config, 333, 'train', 0)
    system['bases'] = [dict(family='tsi', mean=0., slope=0.,
        slope_change_enabled=False, slope_change_probability=1/256,
        slope_change_std=.1, components=[dict(period=24., amplitude=.7,
        harmonics=[1], phases=[.23])], mode='additive', noise_law='gaussian', sigma=0.)]
    short, _ = generate_raw(system, length=192)
    long, _ = generate_raw(system, length=608)
    np.testing.assert_array_equal(short, long[:192])
    for Z in (short, long):
        np.testing.assert_allclose(Z[24:], Z[:-24], rtol=0, atol=1e-7)
        t = np.arange(32, 32+len(Z), dtype=np.float64)
        expected = (.7*np.sin(2*np.pi*t/24+.23)).astype(np.float32)
        np.testing.assert_array_equal(Z[:, 0], expected)


def _worker_digest(arguments):
    config, system_id = arguments
    Z, meta = generate_raw(sample_system(config, 777, 'train', system_id))
    return system_id, hashlib.sha256(Z.tobytes()).hexdigest(), meta['lineage_id']


def test_worker_count_and_execution_order_do_not_change_system_contents():
    config = dict(length=32, channels=3, burn_in=32,
                  base_weights={'ar': 1}, branch_weights={'sequential_tcm': 1})
    tasks = [(config, i) for i in (2, 0, 1)]
    expected = {row[0]: row[1:] for row in map(_worker_digest, tasks)}
    # Spawn inherits the test's one-core affinity and one-thread numerical env.
    # Two workers are scheduled on that same permitted CPU, not extra cores.
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
        actual = {row[0]: row[1:] for row in pool.map(_worker_digest, reversed(tasks))}
    assert actual == expected


def test_validation_does_not_mutate_supplied_configuration():
    config = dict(length=192, channels=7, tcm={'endogenous_l1_budget': .7},
                  base_weights={'ar': 1}, branch_weights={'sequential_tcm': 1})
    before = deepcopy(config)
    validated = validate_config(config)
    assert config == before
    assert validated['tcm']['max_exogenous'] == 4
    assert validated['tcm']['endogenous_l1_budget'] == .7
    assert set(validated['base_weights']) == set(BASES)
