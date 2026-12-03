"""Local Chronos-2-style base formulas, explicit RNG and exact dense GP tests."""
from copy import deepcopy
import json
import random

import numpy as np
import pytest

from pfn_ts.synthetic.chronos2_style import bases


def rng(seed=0):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))


@pytest.mark.parametrize("family", bases.BASE_FAMILIES)
@pytest.mark.parametrize("length", [1, 32, 192])
def test_raw_base_shape_float64_determinism_no_parameter_mutation(family, length):
    params = bases.sample_base(family, rng(40))
    before = deepcopy(params)
    first, diagnostics = bases.generate_base(params, length, rng(91))
    second, repeated = bases.generate_base(params, length, rng(91))
    assert first.shape == (length,) and first.dtype == np.float64
    assert np.isfinite(first).all()
    np.testing.assert_array_equal(first, second)
    assert diagnostics == repeated and params == before
    assert diagnostics["family"] == family and diagnostics["finite_check"]
    assert diagnostics["generated_length"] == length
    assert "length" not in params
    json.dumps(params, allow_nan=False)


@pytest.mark.parametrize("family", bases.BASE_FAMILIES)
def test_all_randomness_uses_explicit_generator(family):
    np_before = np.random.get_state()
    python_before = random.getstate()
    params = bases.sample_base(family, rng(1))
    bases.generate_base(params, 32, rng(2))
    np_after = np.random.get_state()
    assert np_before[0] == np_after[0] and np_before[2:] == np_after[2:]
    np.testing.assert_array_equal(np_before[1], np_after[1])
    assert random.getstate() == python_before


def test_ar_coefficients_exact_local_distribution_and_stability_bound():
    for seed in range(50):
        params = bases.sample_base("ar", rng(seed))
        raw = np.array(params["raw_coefficients"])
        assert 1 <= params["order"] <= 8
        assert raw.shape == (params["order"],)
        assert np.all(np.abs(raw) <= 1.0)
        assert 0.2 <= params["l1_gain"] <= 0.95
        np.testing.assert_array_equal(
            params["coefficients"], params["l1_gain"] * raw / (np.abs(raw).sum() + 1e-12)
        )
        assert np.abs(params["coefficients"]).sum() < 1.0
        assert -1 <= params["mean"] <= 1
        assert 0.03 <= params["sigma"] <= 0.3


def test_ar_recurrence_zero_prehistory_and_mean_outside_feedback():
    params = dict(order=2, coefficients=[0.5, -0.25], mean=10.0)
    innovations = np.array([1.0, 0.0, 2.0, -1.0, 0.0])
    # x = [1, .5, 2, -.125, -.5625], with u=mu+x.
    expected = np.array([11.0, 10.5, 12.0, 9.875, 9.4375])
    np.testing.assert_array_equal(bases.simulate_ar(params, innovations), expected)


class FixedNormal:
    def __init__(self, values):
        self.values = iter(values)
        self.draws = 0

    def normal(self, *args):
        self.draws += 1
        return next(self.values)


def test_truncated_normal_rejects_instead_of_clipping():
    source = FixedNormal([-2.0, 0.2, 3.0, -0.7])
    actual = bases._truncated_normal(source, 0.5, -1.0, 1.0, 2)
    np.testing.assert_array_equal(actual, [0.2, -0.7])
    assert source.draws == 4


def test_truncated_normal_has_finite_draw_budget():
    source = FixedNormal([2.0] * 10_000)
    with pytest.raises(RuntimeError, match="10,000"):
        bases._truncated_normal(source, 0.5, -1.0, 1.0, 1)
    assert source.draws == 10_000


def ets_params(mode="ETS(A,A,A)"):
    return dict(mode=mode, level_initial=5.0, trend_initial=0.2,
                alpha=0.3, beta=0.1, damping=1.0,
                seasonal_period=3, gamma=0.4, seasonal_initial=[2.0, -1.0, -1.0])


@pytest.mark.parametrize("mode", bases.ETS_MODES)
def test_ets_cell_by_cell_reference_initial_buffer_and_state_updates(mode):
    params = ets_params(mode)
    params["damping"] = 0.85 if mode == "ETS(A,Ad,N)" else 1.0
    innovations = np.array([0.1, -0.2, 0.3, 0.0, 0.4, -0.5, 0.2])
    level = {-1: params["level_initial"]}
    trend = {-1: params["trend_initial"] if mode != "ETS(A,N,N)" else 0.0}
    seasonals = {-3: 2.0, -2: -1.0, -1: -1.0}
    expected = []
    for t, innovation in enumerate(innovations):
        seasonal = seasonals[t - 3] if mode == "ETS(A,A,A)" else 0.0
        phi = params["damping"] if mode != "ETS(A,N,N)" else 1.0
        base = level[t - 1] + phi * trend[t - 1]
        expected.append(base + seasonal + innovation)
        level[t] = base + params["alpha"] * innovation
        trend[t] = (phi * trend[t - 1] + params["beta"] * innovation) \
            if mode != "ETS(A,N,N)" else 0.0
        if mode == "ETS(A,A,A)":
            seasonals[t] = seasonal + params["gamma"] * innovation
    actual = bases.simulate_ets(params, innovations)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)
    if mode == "ETS(A,A,A)":
        assert actual[0] == pytest.approx(7.3)  # s[-m], not s[-1].
        assert actual[3] == pytest.approx(expected[3])
        assert seasonals[0] != seasonals[-3]


def test_ets_sample_ranges_and_zero_sum_seasonal_initialization():
    modes = set()
    for seed in range(120):
        params = bases.sample_base("ets", rng(seed))
        modes.add(params["mode"])
        assert 0.05 <= params["alpha"] <= 0.5
        assert 0.02 <= params["sigma"] <= 0.15
        if params["mode"] != "ETS(A,N,N)":
            assert 0.005 <= params["beta"] <= min(0.1, params["alpha"] / 2.0)
        else:
            assert params["beta"] == params["trend_initial"] == 0.0
        if params["mode"] == "ETS(A,A,A)":
            assert params["seasonal_period"] in bases.PERIOD_BANK
            assert abs(sum(params["seasonal_initial"])) < 1e-13
            assert len(params["seasonal_initial"]) == params["seasonal_period"]
        else:
            assert params["seasonal_initial"] == [] and params["gamma"] == 0.0
    assert modes == set(bases.ETS_MODES)


def tsi_params():
    return dict(family="tsi", mean=0.0, slope=0.0, slope_change_enabled=False,
                slope_change_probability=1 / 256, slope_change_std=0.1,
                components=[dict(period=24.0, amplitude=1.0, harmonics=[1], phases=[0.0])],
                mode="additive", noise_law="gaussian", sigma=0.0)


@pytest.mark.parametrize("length", [192, 608])
def test_tsi_pure_period_in_sample_steps_unchanged_with_length(length):
    values, _ = bases.generate_base(tsi_params(), length, rng(17))
    expected = np.sin(2 * np.pi * np.arange(length) / 24)
    np.testing.assert_array_equal(values, expected)
    np.testing.assert_allclose(values[:-24], values[24:], rtol=0, atol=4e-14)


def test_tsi_harmonics_use_inverse_harmonic_amplitude():
    params = tsi_params()
    params["components"][0].update(amplitude=0.7, harmonics=[1, 2, 3], phases=[0.1, 0.2, 0.3])
    values, _ = bases.generate_base(params, 96, rng(1))
    t = np.arange(96)
    expected = sum(0.7 * np.sin(2 * np.pi * h * t / 24 + h / 10) / h for h in [1, 2, 3])
    np.testing.assert_allclose(values, expected, rtol=0, atol=1e-14)


def test_tsi_slope_changes_are_innovations_and_follow_piecewise_trend_formula():
    params = tsi_params()
    params.update(mean=0.2, slope=0.1, slope_change_enabled=True,
                  slope_change_probability=1.0, components=[])
    before = deepcopy(params)
    values, diagnostics = bases.generate_base(params, 12, rng(81))
    source = rng(81)
    time = np.arange(12)
    expected = 0.2 + 0.1 * time / 96
    changes = []
    for t in range(1, 12):
        source.random()
        delta = source.normal(0.0, 0.1)
        expected[t:] += delta * (time[t:] - t) / 96
        changes.append(dict(time=t, delta_slope=delta))
    np.testing.assert_array_equal(values, expected)
    assert diagnostics["slope_changes"] == changes
    assert params == before and "slope_changes" not in params


@pytest.mark.parametrize("law", ["gaussian", "student_t5"])
def test_tsi_additive_innovation_law_and_student_variance_correction(law):
    params = tsi_params()
    params.update(components=[], sigma=0.2, noise_law=law)
    values, _ = bases.generate_base(params, 32, rng(31))
    source = rng(31)
    raw = source.normal(0, 1, 32) if law == "gaussian" \
        else source.standard_t(5, 32) / np.sqrt(5 / 3)
    np.testing.assert_array_equal(values, 0.2 * raw)


def test_tsi_multiplicative_uses_only_gaussian_log_noise():
    params = tsi_params()
    params.update(mean=0.2, slope=0.1, mode="multiplicative", sigma=0.15)
    values, _ = bases.generate_base(params, 32, rng(88))
    time = np.arange(32)
    expected = np.exp(0.25 * (0.2 + 0.1 * time / 96)) \
        * np.exp(0.25 * np.sin(2 * np.pi * time / 24)) \
        * np.exp(0.15 * rng(88).normal(0, 1, 32))
    np.testing.assert_array_equal(values, expected)
    assert np.all(values > 0)
    params["noise_law"] = "student_t5"
    with pytest.raises(ValueError, match="Gaussian log-noise"):
        bases.generate_base(params, 32, rng(88))


def test_tsi_sampler_obeys_mode_harmonic_and_parameter_ranges():
    modes = set()
    for seed in range(100):
        params = bases.sample_base("tsi", rng(seed))
        modes.add(params["mode"])
        assert "slope_changes" not in params
        assert 0.02 <= params["sigma"] <= 0.2
        assert 1 <= len(params["components"]) <= 3
        if params["mode"] == "multiplicative":
            assert params["noise_law"] == "gaussian"
        for component in params["components"]:
            assert 0.1 <= component["amplitude"] <= 1
            assert all(component["period"] / h >= 2 for h in component["harmonics"])
    assert modes == {"additive", "multiplicative"}


def test_period_sampler_bank_log_uniform_and_integer_rules():
    source = rng(201)
    periods = [bases._sample_period(source) for _ in range(1000)]
    bank = [period for period in periods if period in bases.PERIOD_BANK]
    continuous = [period for period in periods if period not in bases.PERIOD_BANK]
    assert 400 < len(bank) < 600
    assert set(bank) == set(bases.PERIOD_BANK)
    assert all(8 <= period <= 512 for period in continuous)
    integers = [bases._sample_period(source, integer=True) for _ in range(100)]
    assert set(integers) == set(bases.PERIOD_BANK)
    assert all(isinstance(period, int) for period in integers)


@pytest.mark.parametrize("kernel", [
    dict(kind="rbf", length_scale=4.0),
    dict(kind="rational_quadratic", length_scale=4.0, alpha=0.7),
    dict(kind="periodic", period=24.0, length_scale=0.5),
    dict(kind="linear"), dict(kind="white"), dict(kind="constant"),
])
def test_gp_kernel_formulas_and_positive_semidefinite_covariance(kernel):
    time = np.arange(32, dtype=np.float64)
    difference = time[:, None] - time[None, :]
    kind = kernel["kind"]
    expected = {
        "rbf": lambda: np.exp(-difference ** 2 / (2 * 4 ** 2)),
        "rational_quadratic": lambda: (1 + difference ** 2 / (2 * 0.7 * 4 ** 2)) ** -0.7,
        "periodic": lambda: np.exp(-2 * np.sin(np.pi * difference / 24) ** 2 / 0.5 ** 2),
        "linear": lambda: 1 + np.outer(time / 96, time / 96),
        "white": lambda: np.eye(32),
        "constant": lambda: np.ones((32, 32)),
    }[kind]()
    actual = bases.kernel_component_covariance(kernel, time)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual, actual.T)
    assert np.linalg.eigvalsh(actual).min() > -1e-12


def gp_params():
    return dict(family="kernel_synth_style", kernels=[dict(kind="constant")],
                operations=[], backend="dense_cholesky")


def test_gp_composition_is_left_fold_and_symmetric():
    params = gp_params()
    params.update(kernels=[dict(kind="constant"), dict(kind="linear"), dict(kind="white")],
                  operations=["+", "*"])
    actual = bases.kernel_covariance(params, 7)
    # (constant + linear) * white, not constant + (linear * white).
    np.testing.assert_array_equal(actual, np.diag(2 + (np.arange(7) / 96) ** 2))
    np.testing.assert_array_equal(actual, actual.T)


def test_gp_exact_cholesky_and_recorded_scale_relative_jitter():
    params = gp_params()
    params.update(kernels=[dict(kind="linear")])
    covariance = bases.kernel_covariance(params, 32)
    jitter_base = max(1.0, float(np.diag(covariance).mean()))
    expected = np.linalg.cholesky(covariance + jitter_base * 1e-8 * np.eye(32)) \
        @ rng(3).normal(0, 1, 32)
    values, diagnostics = bases.generate_base(params, 32, rng(3))
    np.testing.assert_array_equal(values, expected)
    assert diagnostics["jitter_base"] == jitter_base
    assert diagnostics["jitter"] == jitter_base * 1e-8
    assert diagnostics["jitter_multiplier"] == 1e-8
    assert diagnostics["cholesky_attempts"] == 1
    assert diagnostics["cholesky_failures"] == []
    assert diagnostics["backend"] == "dense_cholesky"


def test_gp_jitter_escalation_does_not_change_kernel_or_resample(monkeypatch):
    params = gp_params()
    before = deepcopy(params)
    original = np.linalg.cholesky
    attempts = []

    def cholesky(matrix):
        attempts.append(matrix.copy())
        if len(attempts) < 3:
            raise np.linalg.LinAlgError("controlled numerical failure")
        return original(matrix)

    monkeypatch.setattr(np.linalg, "cholesky", cholesky)
    values, diagnostics = bases.generate_base(params, 5, rng(3))
    assert np.isfinite(values).all() and params == before
    assert diagnostics["cholesky_attempts"] == 3 and diagnostics["jitter"] == 1e-6
    assert len(diagnostics["cholesky_failures"]) == 2
    for matrix, jitter in zip(attempts, [1e-8, 1e-7, 1e-6]):
        np.testing.assert_array_equal(matrix, np.ones((5, 5)) + jitter * np.eye(5))


def test_gp_all_six_jitter_failures_raise_without_backend_fallback(monkeypatch):
    attempts = []

    def fail(matrix):
        attempts.append(matrix)
        raise np.linalg.LinAlgError("controlled failure")

    monkeypatch.setattr(np.linalg, "cholesky", fail)
    source = rng(33)
    state = deepcopy(source.bit_generator.state)
    with pytest.raises(np.linalg.LinAlgError, match="all six"):
        bases.generate_base(gp_params(), 5, source)
    assert len(attempts) == 6 and source.bit_generator.state == state


def test_multiplicative_overflow_fails_without_clipping():
    params = tsi_params()
    params.update(mean=1e10, mode="multiplicative")
    with pytest.raises(FloatingPointError):
        bases.generate_base(params, 4, rng(3))


@pytest.mark.parametrize("length", [0, -1, 2.5, True])
def test_invalid_length_fails(length):
    with pytest.raises(ValueError, match="positive integer"):
        bases.generate_base(bases.sample_base("ar", rng(1)), length, rng(2))


def test_unknown_family_fails_instead_of_replacing():
    with pytest.raises(ValueError, match="unknown"):
        bases.sample_base("unknown", rng(1))
    with pytest.raises(ValueError, match="unknown"):
        bases.generate_base(dict(family="unknown"), 7, rng(1))


def test_nyquist_violating_tsi_harmonic_fails():
    params = tsi_params()
    params["components"][0].update(period=3.0, harmonics=[2])
    with pytest.raises(ValueError, match="Nyquist"):
        bases.generate_base(params, 7, rng(1))
