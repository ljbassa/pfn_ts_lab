"""NumPy float64 univariate bases for our Chronos-2-style reference prior.

These are the explicitly specified *local* distributions, not Amazon's unpublished
training sampler. Parameters are sampled without a requested trajectory length;
only innovations and states are drawn during ``generate_base``. No global random
state, trajectory-wide standardization, truncation or approximate GP backend is
used here. Burn-in calibration belongs to the common generator pipeline.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np


BASE_FAMILIES = ("ar", "ets", "tsi", "kernel_synth_style")
PERIOD_BANK = (6, 12, 24, 48, 96, 168)
KERNEL_NAMES = ("rbf", "rational_quadratic", "periodic", "linear", "white", "constant")
ETS_MODES = ("ETS(A,N,N)", "ETS(A,Ad,N)", "ETS(A,A,A)")
GP_JITTER_MULTIPLIERS = (1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3)
MAX_PARAMETER_DRAWS = 10_000


def _log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def _sample_period(rng: np.random.Generator, *, integer: bool = False) -> float | int:
    """Period in sample steps; integer periods use only the fixed bank."""
    if integer or rng.random() < 0.5:
        period = PERIOD_BANK[int(rng.integers(len(PERIOD_BANK)))]
        return int(period) if integer else float(period)
    return _log_uniform(rng, 8.0, 512.0)


def _truncated_normal(
    rng: np.random.Generator,
    std: float,
    low: float,
    high: float,
    size: int,
) -> np.ndarray:
    """True rejection sampler, with a strict total 10,000-draw budget."""
    if not (np.isfinite(std) and std > 0 and np.isfinite(low)
            and np.isfinite(high) and low < high):
        raise ValueError("invalid truncated-normal parameters")
    if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 1:
        raise ValueError("truncated-normal size must be a positive integer")
    accepted: list[float] = []
    for _ in range(MAX_PARAMETER_DRAWS):
        value = float(rng.normal(0.0, std))
        if low <= value <= high:
            accepted.append(value)
            if len(accepted) == size:
                return np.asarray(accepted, dtype=np.float64)
    raise RuntimeError("truncated-normal rejection exceeded 10,000 parameter draws")


def _length(length: int) -> int:
    if isinstance(length, bool) or not isinstance(length, (int, np.integer)) or length < 1:
        raise ValueError("base length must be a positive integer")
    return int(length)


def sample_base(family: str, rng: np.random.Generator) -> dict[str, Any]:
    """Sample JSON-serializable, length-independent local reference parameters."""
    if family not in BASE_FAMILIES:
        raise ValueError(f"unknown Chronos-2-style base family: {family!r}")
    params: dict[str, Any] = {"family": family}
    if family == "ar":
        order = int(rng.integers(1, 9))
        raw = _truncated_normal(rng, 0.5, -1.0, 1.0, order)
        gain = float(rng.uniform(0.2, 0.95))
        params.update(
            order=order, raw_coefficients=raw.tolist(), l1_gain=gain,
            coefficients=(gain * raw / (np.abs(raw).sum() + 1e-12)).tolist(),
            mean=float(rng.uniform(-1.0, 1.0)), sigma=_log_uniform(rng, 0.03, 0.3),
        )
    elif family == "ets":
        mode = ETS_MODES[int(rng.integers(len(ETS_MODES)))]
        trend = mode != ETS_MODES[0]
        seasonal = mode == ETS_MODES[2]
        level_initial = float(rng.normal(0.0, 1.0))
        trend_initial = float(rng.normal(0.0, 0.005)) if trend else 0.0
        alpha = float(rng.uniform(0.05, 0.5))
        beta = float(rng.uniform(0.005, min(0.1, alpha / 2.0))) if trend else 0.0
        damping = float(rng.uniform(0.8, 0.98)) if mode == ETS_MODES[1] else 1.0
        period = int(_sample_period(rng, integer=True)) if seasonal else 0
        gamma = float(rng.uniform(0.01, min(0.3, 1.0 - alpha))) if seasonal else 0.0
        amplitude = float(rng.uniform(0.2, 1.0)) if seasonal else 0.0
        phase = float(rng.uniform(0.0, 2.0 * np.pi)) if seasonal else 0.0
        buffer = amplitude * np.sin(2.0 * np.pi * np.arange(period) / period + phase) \
            if seasonal else np.empty(0, dtype=np.float64)
        if seasonal:
            buffer -= buffer.mean()
        params.update(
            mode=mode, level_initial=level_initial, trend_initial=trend_initial,
            alpha=alpha, beta=beta, damping=damping, seasonal_period=period,
            gamma=gamma, seasonal_amplitude=amplitude, seasonal_phase=phase,
            # Entry j is s[-m+j]; t=0 reads entry zero.
            seasonal_initial=buffer.tolist(), sigma=_log_uniform(rng, 0.02, 0.15),
        )
    elif family == "tsi":
        mean = float(rng.uniform(-1.0, 1.0))
        slope = float(rng.normal(0.0, 0.1))
        slope_changes = bool(rng.random() < 0.3)
        components = []
        for _ in range(int(rng.integers(1, 4))):
            period = float(_sample_period(rng))
            max_harmonic = int(rng.integers(1, 4))
            amplitude = float(rng.uniform(0.1, 1.0))
            harmonics = [h for h in range(1, max_harmonic + 1) if period / h >= 2.0]
            phases = rng.uniform(0.0, 2.0 * np.pi, size=len(harmonics)).tolist()
            components.append(dict(period=period, amplitude=amplitude,
                                   harmonics=harmonics, phases=phases))
        # Select the combination mode before choosing the innovation law.
        mode = "additive" if rng.random() < 0.5 else "multiplicative"
        noise_law = ("gaussian" if rng.random() < 0.5 else "student_t5") \
            if mode == "additive" else "gaussian"
        params.update(
            mean=mean, slope=slope, slope_change_enabled=slope_changes,
            slope_change_probability=1.0 / 256.0, slope_change_std=0.1,
            components=components, mode=mode, noise_law=noise_law,
            sigma=_log_uniform(rng, 0.02, 0.2),
        )
    else:
        kernels = []
        for _ in range(int(rng.integers(1, 6))):
            kind = KERNEL_NAMES[int(rng.integers(len(KERNEL_NAMES)))]
            kernel: dict[str, Any] = {"kind": kind}
            if kind == "rbf":
                kernel["length_scale"] = _log_uniform(rng, 2.0, 256.0)
            elif kind == "rational_quadratic":
                kernel["alpha"] = _log_uniform(rng, 0.1, 10.0)
                kernel["length_scale"] = _log_uniform(rng, 2.0, 256.0)
            elif kind == "periodic":
                kernel["period"] = float(_sample_period(rng))
                kernel["length_scale"] = _log_uniform(rng, 0.3, 2.0)
            kernels.append(kernel)
        operations = ["+" if rng.random() < 0.5 else "*" for _ in range(len(kernels) - 1)]
        params.update(kernels=kernels, operations=operations, backend="dense_cholesky")
    return params


def simulate_ar(params: dict[str, Any], innovations: np.ndarray) -> np.ndarray:
    """AR recurrence fixture API; innovations are already scaled by sigma."""
    eps = np.asarray(innovations, dtype=np.float64)
    if eps.ndim != 1:
        raise ValueError("AR innovations must be one-dimensional")
    coefficients = np.asarray(params["coefficients"], dtype=np.float64)
    if coefficients.shape != (int(params["order"]),):
        raise ValueError("AR coefficient count differs from order")
    state = np.zeros(len(eps), dtype=np.float64)
    for t in range(len(eps)):
        total = eps[t]
        for lag, coefficient in enumerate(coefficients, start=1):
            if t >= lag:
                total += coefficient * state[t - lag]
        state[t] = total
    return state + float(params["mean"])


def simulate_ets(params: dict[str, Any], innovations: np.ndarray) -> np.ndarray:
    """Exact local innovations-form ETS, including s[-m],...,s[-1] indexing."""
    eps = np.asarray(innovations, dtype=np.float64)
    if eps.ndim != 1:
        raise ValueError("ETS innovations must be one-dimensional")
    mode = params["mode"]
    if mode not in ETS_MODES:
        raise ValueError(f"unknown ETS mode: {mode!r}")
    has_trend = mode != ETS_MODES[0]
    has_seasonal = mode == ETS_MODES[2]
    level = float(params["level_initial"])
    trend = float(params["trend_initial"]) if has_trend else 0.0
    damping = float(params["damping"]) if has_trend else 1.0
    period = int(params["seasonal_period"]) if has_seasonal else 0
    buffer = np.array(params["seasonal_initial"], dtype=np.float64, copy=True)
    if has_seasonal and (period < 1 or buffer.shape != (period,)):
        raise ValueError("ETS initial seasonal buffer differs from its period")
    result = np.empty(len(eps), dtype=np.float64)
    for t, innovation in enumerate(eps):
        seasonal = buffer[t % period] if has_seasonal else 0.0
        prior = level + damping * trend
        result[t] = prior + seasonal + innovation
        level = prior + float(params["alpha"]) * innovation
        if has_trend:
            trend = damping * trend + float(params["beta"]) * innovation
        if has_seasonal:
            buffer[t % period] = seasonal + float(params["gamma"]) * innovation
    return result


def _generate_tsi(
    params: dict[str, Any], length: int, rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any]]:
    time = np.arange(length, dtype=np.float64)
    trend = float(params["mean"]) + float(params["slope"]) * time / 96.0
    change_points = []
    if params["slope_change_enabled"]:
        for t in range(1, length):
            if rng.random() < float(params["slope_change_probability"]):
                delta = float(rng.normal(0.0, float(params["slope_change_std"])))
                trend[t:] += delta * (time[t:] - t) / 96.0
                change_points.append({"time": t, "delta_slope": delta})
    seasonal = np.zeros(length, dtype=np.float64)
    for component in params["components"]:
        period = float(component["period"])
        if not np.isfinite(period) or period < 2.0:
            raise ValueError("TSI period must be at least two sample steps")
        harmonics, phases = component["harmonics"], component["phases"]
        if len(harmonics) != len(phases):
            raise ValueError("TSI harmonic and phase counts differ")
        for harmonic, phase in zip(harmonics, phases):
            if harmonic < 1 or period / harmonic < 2.0:
                raise ValueError("TSI harmonic violates the Nyquist condition")
            seasonal += float(component["amplitude"]) * np.sin(
                2.0 * np.pi * harmonic * time / period + float(phase)
            ) / harmonic
    mode, noise_law = params["mode"], params["noise_law"]
    if mode not in ("additive", "multiplicative"):
        raise ValueError(f"unknown TSI combination mode: {mode!r}")
    if mode == "multiplicative" and noise_law != "gaussian":
        raise ValueError("multiplicative TSI requires Gaussian log-noise")
    if noise_law == "gaussian":
        noise = rng.normal(0.0, 1.0, length)
    elif noise_law == "student_t5":
        noise = rng.standard_t(5.0, length) / math.sqrt(5.0 / 3.0)
    else:
        raise ValueError(f"unknown TSI noise law: {noise_law!r}")
    irregularity = float(params["sigma"]) * noise
    if mode == "additive":
        values = trend + seasonal + irregularity
    else:
        with np.errstate(over="raise", invalid="raise"):
            values = np.exp(0.25 * trend) * np.exp(0.25 * seasonal) * np.exp(irregularity)
    return values, dict(mode=mode, noise_law=noise_law, slope_changes=change_points)


def kernel_component_covariance(kernel: dict[str, Any], time: np.ndarray) -> np.ndarray:
    """A single local kernel on sample-step coordinates, for deterministic fixtures."""
    time = np.asarray(time, dtype=np.float64)
    if time.ndim != 1 or not np.isfinite(time).all():
        raise ValueError("GP time must be a finite one-dimensional array")
    kind = kernel["kind"]
    if kind == "linear":
        return 1.0 + np.outer(time / 96.0, time / 96.0)
    if kind == "constant":
        return np.ones((len(time), len(time)), dtype=np.float64)
    difference = time[:, None] - time[None, :]
    if kind == "white":
        return (difference == 0.0).astype(np.float64)
    if kind in ("rbf", "rational_quadratic", "periodic"):
        scale = float(kernel["length_scale"])
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("GP kernel length_scale must be positive and finite")
        if kind == "rbf":
            return np.exp(-(difference ** 2) / (2.0 * scale ** 2))
        if kind == "rational_quadratic":
            alpha = float(kernel["alpha"])
            if not np.isfinite(alpha) or alpha <= 0.0:
                raise ValueError("GP rational-quadratic alpha must be positive and finite")
            return (1.0 + difference ** 2 / (2.0 * alpha * scale ** 2)) ** (-alpha)
        period = float(kernel["period"])
        if not np.isfinite(period) or period <= 0.0:
            raise ValueError("GP periodic kernel period must be positive and finite")
        return np.exp(-2.0 * np.sin(np.pi * difference / period) ** 2 / scale ** 2)
    raise ValueError(f"unknown GP kernel kind: {kind!r}")


def kernel_covariance(params: dict[str, Any], length: int) -> np.ndarray:
    """Construct the symmetric dense covariance, preserving left-fold order."""
    length = _length(length)
    kernels, operations = params["kernels"], params["operations"]
    if not kernels or len(operations) != len(kernels) - 1:
        raise ValueError("GP requires kernels and exactly one fewer fold operations")
    time = np.arange(length, dtype=np.float64)
    covariance = kernel_component_covariance(kernels[0], time)
    for operation, kernel in zip(operations, kernels[1:]):
        right = kernel_component_covariance(kernel, time)
        if operation == "+":
            covariance += right
        elif operation == "*":
            covariance *= right
        else:
            raise ValueError(f"unknown GP fold operation: {operation!r}")
    covariance = 0.5 * (covariance + covariance.T)
    if not np.isfinite(covariance).all():
        raise FloatingPointError("nonfinite KernelSynth-style covariance")
    return covariance


def _generate_gp(
    params: dict[str, Any], length: int, rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any]]:
    covariance = kernel_covariance(params, length)
    jitter_base = max(1.0, float(np.diag(covariance).mean()))
    diagonal = np.diag_indices(length)
    failures = []
    for attempt, multiplier in enumerate(GP_JITTER_MULTIPLIERS, start=1):
        jitter = jitter_base * multiplier
        candidate = covariance.copy()
        candidate[diagonal] += jitter
        try:
            cholesky = np.linalg.cholesky(candidate)
        except np.linalg.LinAlgError as error:
            failures.append(str(error))
            continue
        values = cholesky @ rng.normal(0.0, 1.0, length)
        return values, dict(
            backend="dense_cholesky", jitter_base=jitter_base, jitter=jitter,
            jitter_multiplier=multiplier, cholesky_attempts=attempt,
            cholesky_failures=failures,
        )
    raise np.linalg.LinAlgError(
        "KernelSynth-style Cholesky failed at all six explicit jitter levels; "
        f"jitter_base={jitter_base!r}, failures={failures!r}"
    )


def generate_base(
    params: dict[str, Any], length: int, rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Generate raw float64 base values; fit no scale and discard no burn-in."""
    length = _length(length)
    family = params.get("family")
    diagnostics: dict[str, Any] = {"family": family, "generated_length": length}
    with np.errstate(over="raise", invalid="raise"):
        if family == "ar":
            eps = rng.normal(0.0, float(params["sigma"]), length)
            values = simulate_ar(params, eps)
        elif family == "ets":
            eps = rng.normal(0.0, float(params["sigma"]), length)
            values = simulate_ets(params, eps)
            diagnostics["mode"] = params["mode"]
        elif family == "tsi":
            values, extra = _generate_tsi(params, length, rng)
            diagnostics.update(extra)
        elif family == "kernel_synth_style":
            values, extra = _generate_gp(params, length, rng)
            diagnostics.update(extra)
        else:
            raise ValueError(f"unknown Chronos-2-style base family: {family!r}")
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (length,) or not np.isfinite(values).all():
        raise FloatingPointError(f"invalid {family!r} base output: shape={values.shape!r}")
    diagnostics["finite_check"] = True
    return values, diagnostics
