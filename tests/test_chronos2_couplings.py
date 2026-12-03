"""Formula fixtures for calibrated drivers; no model, noise or GPU required."""
import copy
import json

import numpy as np
import pytest

from pfn_ts.synthetic.chronos2_style.couplings import (
    BRANCHES, _apply_tcm, _gru_step, apply_coupling, sample_coupling,
)


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    return value


@pytest.mark.parametrize('branch', BRANCHES)
@pytest.mark.parametrize('channels', [1, 2, 7, 40, 160])
def test_shapes_all_channels_and_json_roundtrip(branch, channels):
    params = sample_coupling({}, branch, channels, 8, np.random.default_rng(73))
    U = np.random.default_rng(19).normal(size=(12, params['used_driver_count']))
    Y = apply_coupling(U, params)
    assert Y.shape == (12, channels)
    assert Y.dtype == np.float64 and np.isfinite(Y).all()
    decoded = json.loads(json.dumps(_jsonable(params)))
    np.testing.assert_array_equal(apply_coupling(U, decoded), Y)
    if channels == 1:
        assert params['branch'] == 'univariate'
        np.testing.assert_array_equal(Y, U)


def test_linear_fixture_is_exact_matrix_multiplication():
    U = np.array([[1., 2.], [3., -1.], [0., 4.]])
    A = np.array([[1., 2.], [-2., 1.], [.5, 0.]])
    p = dict(branch='instantaneous_linear', channels=3, used_driver_count=2, A=A)
    np.testing.assert_array_equal(apply_coupling(U, p), U @ A.T)


def test_every_linear_subtype_and_aggregation_mapping():
    seen = set()
    for seed in range(32):
        p = sample_coupling({}, 'instantaneous_linear', 7, 8, np.random.default_rng(seed))
        seen.add(p['subtype'])
        A = p['A']
        if p['subtype'] == 'aggregation':
            assert p['used_driver_count'] == p['aggregation_driver_count'] == 6
            U = np.arange(30, dtype=np.float64).reshape(5, 6)
            Y = apply_coupling(U, p)
            np.testing.assert_array_equal(Y[:, :6], U)
            for output, indices in p['aggregate_sources'].items():
                np.testing.assert_array_equal(Y[:, int(output)], U[:, indices].sum(axis=1))
            assert np.linalg.norm(A[-1]) >= 1.
        else:
            np.testing.assert_allclose(np.linalg.norm(A, axis=1), 1., atol=1e-15)
        if p['subtype'] == 'sparse':
            assert np.all((np.count_nonzero(A, axis=1) >= 1) &
                          (np.count_nonzero(A, axis=1) <= 4))
        if p['subtype'] == 'sign':
            np.testing.assert_allclose(abs(A), 1. / np.sqrt(7), atol=1e-15)
    assert seen == {'dense', 'sparse', 'sign', 'aggregation'}


def test_two_channel_aggregation_uses_only_one_driver():
    for seed in range(32):
        p = sample_coupling({}, 'instantaneous_linear', 2, 20, np.random.default_rng(seed))
        if p['subtype'] == 'aggregation':
            assert p['used_driver_count'] == 1
            np.testing.assert_array_equal(apply_coupling(np.array([[3.], [-2.]]), p),
                                          [[3., 3.], [-2., -2.]])
            return
    pytest.fail('Fixed seed inventory did not contain aggregation')


def _tcm_fixture(lag=6, weight=1., self_weight=0.):
    return dict(branch='sequential_tcm', channels=2, used_driver_count=2,
                exogenous_indices=[0], endogenous_indices=[1],
                forcing_gain=np.zeros(2), edges=[
                    dict(source=0, target=1, lag=lag, weight=weight, kind='exogenous'),
                    dict(source=1, target=1, lag=1, weight=self_weight, kind='endogenous')])


def test_impulse_lag_is_forward_and_negative_indices_never_wrap():
    U = np.zeros((20, 2)); U[2, 0] = 1.; U[-1, 0] = 100.
    Y = apply_coupling(U, _tcm_fixture())
    expected = np.zeros(20); expected[8] = 1.
    np.testing.assert_array_equal(Y[:, 1], expected)
    np.testing.assert_array_equal(Y[:, 0], U[:, 0])


def test_exogenous_unchanged_by_endogenous_forcing_and_initial_states():
    U = np.random.default_rng(3).normal(size=(20, 2))
    p = _tcm_fixture(self_weight=.5)
    Y = apply_coupling(U, p)
    changed = U.copy(); changed[:, 1] *= 1000.
    p['forcing_gain'][1] = .7
    p['edges'][-1]['weight'] = -.4
    Z = _apply_tcm(changed, p, initial_history=np.array([[500., -30.]]))
    np.testing.assert_array_equal(Y[:, 0], Z[:, 0])
    np.testing.assert_array_equal(Z[:, 0], U[:, 0])
    assert not np.array_equal(Y[:, 1], Z[:, 1])


def test_zero_forcing_homogeneous_state_decays():
    U = np.zeros((40, 2))
    p = _tcm_fixture(weight=0., self_weight=.5)
    Y = _apply_tcm(U, p, initial_history=np.array([[0., 2.]]))
    np.testing.assert_array_equal(Y[:, 0], np.zeros(40))
    np.testing.assert_array_equal(Y[:, 1], 2. * .5 ** np.arange(1, 41))


@pytest.mark.parametrize('channels', [2, 7, 40, 160])
def test_tcm_sparse_graph_configured_budget_roles_and_gains(channels):
    config = dict(tcm=dict(max_lag=9, max_exogenous=2, endogenous_l1_budget=.43))
    p = sample_coupling(config, 'sequential_tcm', channels, 8, np.random.default_rng(8))
    E, D = p['exogenous_indices'], p['endogenous_indices']
    assert 1 <= len(E) <= min(2, channels - 1)
    assert p['used_driver_count'] == channels
    assert sorted(E + D) == list(range(channels))
    assert len(p['edges']) <= 4 * len(D)
    sums = {j: 0. for j in D}
    for edge in p['edges']:
        assert 1 <= edge['lag'] <= 9 and edge['target'] in D
        if edge['kind'] == 'endogenous':
            assert edge['source'] in D
            sums[edge['target']] += abs(edge['weight'])
        else:
            assert edge['source'] in E and abs(edge['weight']) <= 1.
        if edge['source'] == edge['target']:
            assert edge['lag'] == 1 and .1 <= edge['raw_weight'] <= .8
        else:
            assert -1 <= edge['raw_weight'] <= 1.
    assert max(sums.values()) <= .43 + 1e-14
    assert np.all((p['forcing_gain'][D] >= .3) & (p['forcing_gain'][D] <= 1.))
    assert np.all(p['forcing_gain'][E] == 0.)


@pytest.mark.parametrize('branch', BRANCHES)
def test_fixed_coupling_is_forward_causal_and_does_not_mutate_inputs(branch):
    p = sample_coupling({}, branch, 7, 4, np.random.default_rng(8))
    U = np.random.default_rng(9).normal(size=(25, p['used_driver_count']))
    original = U.copy()
    saved = json.dumps(_jsonable(p), sort_keys=True)
    Y = apply_coupling(U, p)
    changed = U.copy(); changed[13:] += 100.
    np.testing.assert_array_equal(apply_coupling(changed, p)[:13], Y[:13])
    np.testing.assert_array_equal(U, original)
    assert json.dumps(_jsonable(p), sort_keys=True) == saved


def test_mlp_parameter_variances_not_mistaken_for_standard_deviations():
    seed = 514
    p = sample_coupling({}, 'instantaneous_mlp', 7, 4, np.random.default_rng(seed))
    rng = np.random.default_rng(seed)
    depth = int(rng.integers(1, 4)); width = 4
    assert len(p['layers']) == depth + 1
    for layer in p['layers'][:-1]:
        hidden = int(rng.choice((16, 32, 64)))
        np.testing.assert_allclose(layer['weight'],
                                    rng.normal(0., np.sqrt(1. / width), size=(hidden, width)),
                                    rtol=1e-15, atol=0.)
        np.testing.assert_array_equal(layer['bias'], rng.normal(0., .1, size=hidden))
        assert layer['activation'] == rng.choice(('tanh', 'relu', 'sine'))
        width = hidden
    final = p['layers'][-1]
    np.testing.assert_allclose(final['weight'],
                               rng.normal(0., np.sqrt(1. / width), size=(7, width)),
                               rtol=1e-15, atol=0.)
    np.testing.assert_array_equal(final['bias'], rng.normal(0., .1, size=7))
    assert final['activation'] == 'identity'


def test_tanh_rnn_cell_by_cell_fixture_and_pure_rnn():
    p = dict(branch='sequential_rnn', channels=2, used_driver_count=1,
             layers=[dict(cell_type='tanh_rnn', hidden_dim=1, W=[[1.]], R=[[.5]], b=[0.])],
             W_out=[[1.], [-2.]], residual_A=[[1.], [1.]], residual_gain=0.)
    U = np.array([[1.], [2.], [0.]])
    h0 = np.tanh(1.); h1 = np.tanh(2. + .5*h0); h2 = np.tanh(.5*h1)
    np.testing.assert_allclose(apply_coupling(U, p),
                               [[h0, -2*h0], [h1, -2*h1], [h2, -2*h2]], atol=1e-15)


def test_gru_reset_precedes_candidate_recurrent_multiply():
    previous, x = np.array([.8, -.3]), np.array([.2, -.5])
    reset, update = np.array([.25, .75]), np.array([.4, .6])
    zero = np.zeros((2, 2))
    Rn = np.array([[1., 2.], [3., -1.]])
    bn = np.array([.1, -.2])
    gates = dict(r=dict(W=zero, R=zero, b=np.log(reset/(1-reset))),
                 z=dict(W=zero, R=zero, b=np.log(update/(1-update))),
                 n=dict(W=np.eye(2), R=Rn, b=bn))
    expected = (1-update)*np.tanh(x + Rn@(reset*previous) + bn) + update*previous
    actual = _gru_step(x, previous, gates)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)
    wrong = (1-update)*np.tanh(x + reset*(Rn@previous) + bn) + update*previous
    assert np.max(abs(actual-wrong)) > .01


def test_rnn_recurrent_spectral_bounds_and_residual_gain_configuration():
    seen = set()
    for seed in range(8):
        p = sample_coupling(dict(rnn=dict(residual_gain=0.)),
                            'sequential_rnn', 7, 4, np.random.default_rng(seed))
        assert p['residual_gain'] == 0.
        assert 1 <= len(p['layers']) <= 2
        for layer in p['layers']:
            seen.add(layer['cell_type'])
            gates = [layer] if layer['cell_type'] == 'tanh_rnn' else list(layer['gates'].values())
            for gate in gates:
                assert np.linalg.norm(gate['R'], 2) <= .9 + 1e-14
        np.testing.assert_allclose(np.linalg.norm(p['residual_A'], axis=1), 1., atol=1e-15)
    assert seen == {'tanh_rnn', 'gru'}


@pytest.mark.parametrize('bad', [dict(tcm=dict(max_exogenous=0)),
                                  dict(tcm=dict(max_lag=-1)),
                                  dict(tcm=dict(endogenous_l1_budget=1)),
                                  dict(tcm=dict(endogenous_l1_budget=0))])
def test_invalid_tcm_configuration_fails(bad):
    with pytest.raises(ValueError):
        sample_coupling(bad, 'sequential_tcm', 7, 4, np.random.default_rng(1))


def test_explicit_negative_lag_and_malformed_shape_fail():
    p = _tcm_fixture(lag=-1)
    with pytest.raises(ValueError, match='lag'):
        apply_coupling(np.zeros((10, 2)), p)
    with pytest.raises(ValueError, match='input'):
        apply_coupling(np.zeros((10, 1)), _tcm_fixture())


def test_sampling_reproducible_without_changing_global_numpy_rng():
    before = copy.deepcopy(np.random.get_state())
    for branch in BRANCHES:
        a = sample_coupling({}, branch, 7, 4, np.random.default_rng(91))
        b = sample_coupling({}, branch, 7, 4, np.random.default_rng(91))
        assert json.dumps(_jsonable(a), sort_keys=True) == json.dumps(_jsonable(b), sort_keys=True)
    after = np.random.get_state()
    assert before[0] == after[0] and before[2:] == after[2:]
    np.testing.assert_array_equal(before[1], after[1])
