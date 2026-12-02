"""Executable reference for dataset-specific conditional event mechanisms.

All indices are zero based; intervals are half open. Arrays are whole
trajectories, including any warmup. Crop only AFTER rendering. This module is
not a GP/LMC generator or a production parameter sampler. Numerical constants
in verify_reference() are fixtures, not proposed production defaults.

The inverse fixture establishes identifiability only for a controlled,
noiseless constant-background sentinel. It is not a proof of identifiability
under arbitrary GP backgrounds, hidden initial conditions, or observation noise.
"""

from dataclasses import dataclass
import json
import math
from numbers import Integral, Real

import numpy as np


def _real(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _delay(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError("delay must be a positive integer")
    if value <= 0:
        raise ValueError("delay must be positive")
    return int(value)


def _beta(tau):
    tau = _real(tau, "tau")
    if tau <= 0:
        raise ValueError("tau must be positive")
    beta = math.exp(-1.0 / tau)
    if not 0.0 < beta < 1.0:
        raise ValueError("tau produces an unrepresentable decay coefficient")
    return beta


def _vector(values, name):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError(f"{name} must be a nonempty finite 1D array")
    return values


@dataclass(frozen=True)
class Mechanism:
    tau: float
    delay: int
    theta_on: float
    theta_off: float

    def __post_init__(self):
        _beta(self.tau)
        _delay(self.delay)
        on = _real(self.theta_on, "theta_on")
        off = _real(self.theta_off, "theta_off")
        if not 0.0 < off < on:
            raise ValueError("Require 0 < theta_off < theta_on")

    @property
    def beta(self):
        return _beta(self.tau)


@dataclass
class SourceTrace:
    r: np.ndarray
    q: np.ndarray
    onset: np.ndarray
    release: np.ndarray
    load_impulse: np.ndarray
    w: np.ndarray
    phase: np.ndarray


ARMED, ACTIVE, WAIT_RESET = 0, 1, 2


def simulate_source(u, mechanism):
    """Full-sequence EMA plus a load-latched, independently decaying clock.

    At onset a, w[a] = r[a]. Subsequent active ticks multiply w by beta;
    later driver inputs NEVER recharge this clock. The first tick w <= off
    is already inactive. At that release tick r <= off may rearm the device,
    but no new onset is allowed on the same tick. Low r during ACTIVE is
    not remembered as a future rearming permission.

    The initial state is r[-1]=0 and ARMED. At an ordinary inactive tick w
    is zero; at a release tick w records the terminal decayed clock value.
    """
    if not isinstance(mechanism, Mechanism):
        raise ValueError("mechanism must be a Mechanism")
    u = _vector(u, "u")
    T = len(u)
    r, w, loads = (np.zeros(T, dtype=float) for _ in range(3))
    q, onset, release = (np.zeros(T, dtype=bool) for _ in range(3))
    phase = np.zeros(T, dtype=np.int8)
    rp, wp, state = 0.0, 0.0, ARMED
    beta = mechanism.beta

    for t, value in enumerate(u):
        rt = beta * rp + (1.0 - beta) * value
        wt = 0.0
        if state == ACTIVE:
            wt = beta * wp
            if wt <= mechanism.theta_off:
                release[t] = True
                state = ARMED if rt <= mechanism.theta_off else WAIT_RESET
                # This branch does not run the onset test again on this tick.
            else:
                q[t] = True
        elif state == WAIT_RESET:
            if rt <= mechanism.theta_off:
                state = ARMED
        elif state == ARMED:
            if rt >= mechanism.theta_on:
                state = ACTIVE
                q[t] = onset[t] = True
                wt = loads[t] = rt
        else:
            raise RuntimeError("Invalid source state")
        r[t], w[t], phase[t] = rt, wt, state
        rp, wp = rt, wt

    return SourceTrace(r, q, onset, release, loads, w, phase)


def delay_array(values, delay):
    """Shift the first axis right with zero prehistory; never wrap around."""
    delay = _delay(delay)
    values = np.asarray(values)
    if values.ndim == 0 or len(values) == 0:
        raise ValueError("values must have a nonempty time axis")
    shifted = np.zeros_like(values)
    if delay < len(values):
        shifted[delay:] = values[:-delay]
    return shifted


def _table(values, name):
    values = np.asarray(values, dtype=float)
    if (values.ndim != 2 or min(values.shape) == 0
            or not np.isfinite(values).all()):
        raise ValueError(f"{name} must be a nonempty finite [T,C] array")
    return values


def _channels(values, C, name):
    values = np.broadcast_to(np.asarray(values, dtype=float), (C,))
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must be finite")
    return values


def normal_carrier(base, source, mechanism, loading):
    """LMC background plus an observable, delayed small-signal response."""
    base = _table(base, "base")
    if len(base) != len(source.r):
        raise ValueError("base/source length mismatch")
    loading = _channels(loading, base.shape[1], "loading")
    delayed_r = delay_array(source.r, mechanism.delay)
    return base + delayed_r[:, None] * loading[None, :]


def render_response(normal, source, mechanism, family, affected, *,
                    loading, gain=None, gamma=None, center=None,
                    observation_noise=None):
    """Apply one response family; repeated source events are supported.

    For shock and cumulative shift, a positive gain multiplies the same signed
    loading as the normal carrier and the delayed onset load. Parameters have
    no training defaults: shock/shift require gain, and suppression requires
    gamma and center. Hold ignores these unused response parameters.
    Suppression acts on the NORMAL process around center before observation
    noise. Hold copies the previous noisy observation, so no fresh noise is
    added after holding. Unaffected channels retain normal + observation noise.
    """
    normal = _table(normal, "normal")
    T, C = normal.shape
    if len(source.q) != T:
        raise ValueError("normal/source length mismatch")
    families = {"transient_shock", "permanent_shift",
                "amplitude_suppression", "observed_hold"}
    if family not in families:
        raise ValueError("Unknown response family")
    raw_idx = np.asarray(affected)
    if raw_idx.ndim != 1:
        raise ValueError("affected must be a 1D list")
    if len(raw_idx) and raw_idx.dtype.kind not in "iu":
        raise ValueError("affected must contain integer channel indices")
    idx = raw_idx.astype(int)
    if len(np.unique(idx)) != len(idx) or np.any(idx < 0) or np.any(idx >= C):
        raise ValueError("affected must contain unique, valid channel indices")
    if not len(idx):
        raise ValueError("A response needs affected channels")

    load = delay_array(source.load_impulse, mechanism.delay)
    gate = delay_array(source.q, mechanism.delay)
    loading = _channels(loading, C, "loading")
    process = normal.copy()
    effect = np.zeros_like(process)
    if family in {"transient_shock", "permanent_shift"}:
        if gain is None:
            raise ValueError("Shock/shift requires an explicit positive gain")
        gain = _channels(gain, C, "gain")
        if np.any(gain[idx] <= 0.0):
            raise ValueError("Affected gain values must be positive")
        signed_amplitude = loading * gain

    if family == "transient_shock":
        previous = np.zeros(C)
        for t in range(T):
            previous = mechanism.beta * previous + signed_amplitude * load[t]
            effect[t, idx] = previous[idx]
        process += effect
    elif family == "permanent_shift":
        # Every event adds an offset; earlier offsets remain after later events.
        effect[:, idx] = np.cumsum(load)[:, None] * signed_amplitude[idx][None, :]
        process += effect
    elif family == "amplitude_suppression":
        if gamma is None or center is None:
            raise ValueError("Suppression requires explicit gamma and center")
        gamma = _channels(gamma, C, "gamma")
        if np.any(gamma[idx] <= 0.0) or np.any(gamma[idx] >= 1.0):
            raise ValueError("Affected gamma values must be in (0,1)")
        center = np.broadcast_to(np.asarray(center, float), (T, C))
        if not np.isfinite(center).all():
            raise ValueError("center must be finite")
        amplitude = 1.0 - gate[:, None] * (1.0 - gamma[idx][None, :])
        process[:, idx] = center[:, idx] + amplitude * (
            normal[:, idx] - center[:, idx]
        )

    noise = np.zeros_like(process) if observation_noise is None else _table(
        observation_noise, "observation_noise"
    )
    if noise.shape != process.shape:
        raise ValueError("Observation noise shape mismatch")
    observed = process + noise
    if family == "observed_hold":
        if gate[0]:
            raise ValueError("Hold requires a previous observation")
        for t in range(1, T):
            if gate[t]:
                observed[t, idx] = observed[t - 1, idx]
    return {"process": process, "observed": observed,
            "gate": gate, "load_impulse": load, "effect": effect}


def clock_duration(load, mechanism):
    """Number of active ticks for one latched load, with a numerical check."""
    load = _real(load, "load")
    if load <= 0:
        raise ValueError("load must be positive")
    if load <= mechanism.theta_off:
        return 0
    beta, off = mechanism.beta, mechanism.theta_off
    duration = max(1, math.ceil(math.log(off / load) / math.log(beta)))
    # Resolve rounding of the closed-form estimate against its defining rule.
    while load * beta ** duration > off:
        duration += 1
    while duration > 0 and load * beta ** (duration - 1) <= off:
        duration -= 1
    return duration


def _ema(u, beta):
    r = np.empty(len(u), dtype=float)
    previous = 0.0
    for t, value in enumerate(u):
        previous = beta * previous + (1.0 - beta) * value
        r[t] = previous
    return r


def fit_normal_dynamics(u_history, sentinel_history, delay_candidates,
                        tau_candidates):
    """Context-only profile fit: inputs are observed driver and sentinel.

    The controlled model is sentinel = unknown offset + unknown loading times
    a delayed EMA. Initial EMA state is declared zero. No true r, q, event
    labels, future values, or generating parameters are supplied to this fit.
    Thresholds are NOT estimated by this normal-response-only diagnostic.
    """
    u = _vector(u_history, "u_history")
    y = _vector(sentinel_history, "sentinel_history")
    if len(y) != len(u):
        raise ValueError("History lengths differ")
    candidates = []
    for tau in tau_candidates:
        beta = _beta(tau)
        r = _ema(u, beta)
        for delay in delay_candidates:
            delay = _delay(delay)
            if delay >= len(u):
                continue
            x = delay_array(r, delay)
            design = np.column_stack((np.ones(len(u)), x))
            if np.linalg.matrix_rank(design) < 2:
                continue
            offset, loading = np.linalg.lstsq(design, y, rcond=None)[0]
            residual = y - design @ np.array([offset, loading])
            candidates.append({"tau": float(tau), "delay": delay,
                               "beta": beta, "offset": float(offset),
                               "loading": float(loading),
                               "mse": float(np.mean(residual ** 2))})
    if not candidates:
        raise ValueError("No identifiable candidate in the supplied grid")
    candidates.sort(key=lambda item: item["mse"])
    return {"best": candidates[0],
            "runner_up_mse": candidates[1]["mse"] if len(candidates) > 1 else None}


def threshold_landmark_witness(beta, historical_loads, historical_durations,
                               largest_armed_near_miss, current_load):
    """A conditional forecast from historical, observed event landmarks.

    Loads are reconstructed from OBSERVED driver history using an inferred
    beta; durations come from complete observed hold/suppression intervals.
    The witness is not an event detector and does not receive true thresholds.
    Near misses must be certified ARMED samples, not ACTIVE/WAIT_RESET samples.
    The current state must also be ARMED and below all compatible on thresholds
    before the stated jump to current_load. Only those assumptions are tested.
    """
    beta = _real(beta, "beta")
    if not 0.0 < beta < 1.0:
        raise ValueError("beta must be in (0,1)")
    loads = _vector(historical_loads, "historical_loads")
    raw_duration = np.asarray(historical_durations)
    if (raw_duration.shape != loads.shape or raw_duration.dtype.kind not in "iu"
            or np.any(raw_duration <= 0) or np.any(loads <= 0)):
        raise ValueError("Expected positive loads and integer active durations")
    durations = raw_duration.astype(int)
    on_lower = _real(largest_armed_near_miss, "largest_armed_near_miss")
    on_upper = float(np.min(loads))
    off_lower = float(np.max(loads * beta ** durations))
    off_upper = float(np.min(loads * beta ** (durations - 1)))
    if not (0.0 < off_lower < off_upper <= on_lower < on_upper):
        raise ValueError("This simple witness needs nonempty separated intervals")
    current_load = _real(current_load, "current_load")
    if current_load < on_upper:
        raise ValueError("Some compatible on thresholds do not trigger")

    # Largest duration occurs at the INCLUDED lower off threshold.
    predicted = max(1, math.ceil(math.log(off_lower / current_load) / math.log(beta)))
    while current_load * beta ** predicted > off_lower:
        predicted += 1
    while predicted > 0 and current_load * beta ** (predicted - 1) <= off_lower:
        predicted -= 1
    # off_upper is EXCLUDED: equality to its bound is sufficient here.
    invariant = current_load * beta ** (predicted - 1) >= off_upper
    return {"theta_on_interval": [on_lower, on_upper],
            "theta_on_closure": "(lower, upper]",
            "theta_off_interval": [off_lower, off_upper],
            "theta_off_closure": "[lower, upper)",
            "all_compatible_on_thresholds_trigger": True,
            "all_compatible_off_thresholds_same_duration": bool(invariant),
            "predicted_duration": int(predicted) if invariant else None}


def _intervals(gate):
    edges = np.diff(np.r_[0, np.asarray(gate, dtype=int), 0])
    return list(zip(np.flatnonzero(edges == 1).tolist(),
                    np.flatnonzero(edges == -1).tolist()))


def verify_boundary_crossing():
    """The mechanism is independent of context/horizon and crosses their edges.

    Each full trajectory is rendered once, then both 96->96 and 512->96
    episodes are sliced at the same cutoff. A stored hold value may originate
    before the shorter context, and a genuine event may extend beyond or start
    after the forecast horizon. Neither the clock nor the hold is reset by crop.
    """
    T, cutoff, horizon = 1200, 700, 96
    mechanism = Mechanism(64.0, 128, 0.6, 0.2)
    assert clock_duration(2.0, mechanism) == 148
    normal = (10.0 + np.arange(T, dtype=float) / 100.0)[:, None]
    cases = [(470, (598, 746)), (650, (778, 926)), (680, (808, 956))]
    summary = []
    for source_start, (target_start, target_end) in cases:
        u = np.zeros(T)
        u[source_start] = 2.0 / (1.0 - mechanism.beta)
        source = simulate_source(u, mechanism)
        np.testing.assert_allclose(source.load_impulse[source_start], 2.0)
        assert _intervals(source.q) == [(source_start, source_start + 148)]
        rendered = render_response(normal, source, mechanism, "observed_hold",
                                   [0], loading=1.0)
        observed, gate = rendered["observed"], rendered["gate"]
        assert _intervals(gate) == [(target_start, target_end)]
        held = normal[target_start - 1, 0]
        np.testing.assert_array_equal(observed[target_start:target_end, 0],
                                      np.full(148, held))
        assert observed[target_end, 0] == normal[target_end, 0]

        episodes = {}
        for length in (96, 512):
            start = cutoff - length
            episodes[length] = (observed[start:cutoff],
                                observed[cutoff:cutoff + horizon])
            assert episodes[length][0].shape == (length, 1)
            assert episodes[length][1].shape == (horizon, 1)
        np.testing.assert_array_equal(episodes[96][1], episodes[512][1])

        if source_start == 470:
            # Short context starts at 604, six ticks after hold onset 598.
            # Its first value still comes from global tick 597, not 603/604.
            assert gate[604] and not gate[188]
            assert episodes[96][0][0, 0] == normal[597, 0]
            assert episodes[96][0][0, 0] != normal[603, 0]
            assert episodes[96][0][0, 0] != normal[604, 0]
            assert 188 <= target_start < cutoff and target_start < 604
            assert not gate[746] and observed[746, 0] == normal[746, 0]
        elif source_start == 650:
            # The horizon ends at 796, but the hold remains active until 926.
            assert gate[795] and gate[796] and gate[925] and not gate[926]
            assert observed[796, 0] == held and observed[925, 0] == held
        else:
            # A source cue is visible, but its target event starts after H.
            assert np.count_nonzero(u[604:cutoff]) == 1
            assert not gate[cutoff:cutoff + horizon].any()
            np.testing.assert_array_equal(episodes[96][1],
                                          normal[cutoff:cutoff + horizon])

        summary.append({"source_onset": source_start,
                        "target_interval": [target_start, target_end],
                        "duration": 148,
                        "active_at_short_context_start": bool(gate[604]),
                        "target_active_in_horizon": bool(gate[700:796].any())})
    return {"cutoff": cutoff, "context_lengths": [96, 512],
            "horizon": horizon, "cases": summary}


def verify_reference():
    T, cutoff = 220, 104
    u = np.zeros(T)
    u[20], u[100] = 0.1, 10.0
    fixtures = {
        "A": (Mechanism(4.0, 8, 0.6, 0.2), [(100, 110)], [(108, 118)]),
        "B": (Mechanism(12.0, 23, 0.7, 0.15), [(100, 121)], [(123, 144)]),
    }
    summary = {}
    for name, (mechanism, source_intervals, target_intervals) in fixtures.items():
        trace = simulate_source(u, mechanism)
        np.testing.assert_equal(_intervals(trace.q), source_intervals)
        np.testing.assert_equal(_intervals(delay_array(trace.q, mechanism.delay)),
                                target_intervals)
        first_load = trace.load_impulse[100]
        duration = clock_duration(first_load, mechanism)
        assert duration == source_intervals[0][1] - 100
        assert first_load * mechanism.beta ** (duration - 1) > mechanism.theta_off
        assert first_load * mechanism.beta ** duration <= mechanism.theta_off

        # Future input changes the normal EMA, but not the already latched clock.
        changed_u = u.copy()
        changed_u[105] = 100.0
        changed = simulate_source(changed_u, mechanism)
        np.testing.assert_array_equal(trace.q, changed.q)
        np.testing.assert_array_equal(trace.w, changed.w)
        np.testing.assert_array_equal(trace.r[:cutoff], changed.r[:cutoff])
        assert not np.array_equal(trace.r[105:], changed.r[105:])
        stop = source_intervals[0][1]
        assert changed.phase[stop] == WAIT_RESET
        assert not changed.onset[stop]  # No immediate retrigger at clock release.

        # A controlled, observable sentinel: both offset and loading are unknown
        # to the inverse routine. It receives only the two observed histories.
        offset, loading = (7.3, 1.7) if name == "A" else (-2.6, 0.9)
        base = np.full((T, 1), offset)
        sentinel = normal_carrier(base, trace, mechanism, loading)[:, 0]
        inferred = fit_normal_dynamics(
            u[:cutoff], sentinel[:cutoff], range(1, 31),
            [2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0],
        )
        best = inferred["best"]
        assert best["delay"] == mechanism.delay and best["tau"] == mechanism.tau
        np.testing.assert_allclose([best["offset"], best["loading"]],
                                   [offset, loading], atol=1e-10)
        assert best["mse"] < 1e-22
        assert inferred["runner_up_mse"] > best["mse"] + 1e-12

        normal = normal_carrier(base, trace, mechanism, loading)
        changed_normal = normal_carrier(base, changed, mechanism, loading)
        noise = np.linspace(-0.1, 0.1, T)[:, None]
        for family in ("transient_shock", "permanent_shift",
                       "amplitude_suppression", "observed_hold"):
            first = render_response(normal, trace, mechanism, family, [0],
                                    loading=loading, gain=2.0, gamma=0.1, center=offset,
                                    observation_noise=noise)
            second = render_response(changed_normal, changed, mechanism,
                                     family, [0], loading=loading, gain=2.0, gamma=0.1,
                                     center=offset, observation_noise=noise)
            np.testing.assert_array_equal(first["observed"][:cutoff],
                                          second["observed"][:cutoff])
            if family == "observed_hold":
                np.testing.assert_array_equal(first["process"], normal)
                for start, end in target_intervals:
                    held = normal[start - 1, 0] + noise[start - 1, 0]
                    np.testing.assert_array_equal(first["observed"][start:end, 0],
                                                  np.full(end - start, held))
                    assert first["observed"][end, 0] == normal[end, 0] + noise[end, 0]
            if family == "transient_shock":
                start = target_intervals[0][0]
                np.testing.assert_allclose(first["effect"][start:start + 3, 0],
                    2.0 * loading * first_load * mechanism.beta ** np.arange(3))

        summary[name] = {"beta": mechanism.beta,
                         "source_intervals": source_intervals,
                         "target_intervals": target_intervals,
                         "onset_load": float(first_load), "duration": duration,
                         "context_only_inverse": inferred}

    # Identical latched severity, different intrinsic recovery times.
    assert clock_duration(2.0, Mechanism(4.0, 8, 0.6, 0.2)) == 10
    assert clock_duration(2.0, Mechanism(12.0, 23, 0.6, 0.2)) == 28

    # Repeated events add permanent offsets instead of overwriting earlier ones.
    mechanism = fixtures["A"][0]
    repeated_u = np.zeros(T)
    repeated_u[[20, 80]] = 10.0
    repeated = simulate_source(repeated_u, mechanism)
    np.testing.assert_array_equal(np.flatnonzero(repeated.onset), [20, 80])
    shifted = render_response(np.zeros((T, 1)), repeated, mechanism,
                              "permanent_shift", [0], loading=1.0, gain=1.0)
    first, second = repeated.load_impulse[[20, 80]]
    assert shifted["observed"][28, 0] == first
    assert shifted["observed"][87, 0] == first
    assert shifted["observed"][88, 0] == first + second
    assert shifted["observed"][-1, 0] == first + second

    # A repeated shock adds the new impulse to the existing decayed tail.
    negative_loading, positive_gain = -1.25, 2.0
    repeated_normal = normal_carrier(np.zeros((T, 1)), repeated, mechanism,
                                     negative_loading)
    shocks = render_response(repeated_normal, repeated, mechanism,
                             "transient_shock", [0], loading=negative_loading,
                             gain=positive_gain)
    signed_gain = negative_loading * positive_gain
    np.testing.assert_allclose(shocks["effect"][87, 0],
                               signed_gain * first * mechanism.beta ** 59)
    np.testing.assert_allclose(shocks["effect"][88, 0],
        mechanism.beta * shocks["effect"][87, 0] + signed_gain * second)
    np.testing.assert_allclose(shocks["effect"][88, 0],
        signed_gain * (first * mechanism.beta ** 60 + second))

    # Suppression contracts around the explicit center; noise is added after it.
    source_a = simulate_source(u, mechanism)
    suppressed = render_response(np.full((T, 1), 14.0), source_a, mechanism,
        "amplitude_suppression", [0], loading=1.0, gamma=0.25, center=10.0,
        observation_noise=np.full((T, 1), 0.5))
    np.testing.assert_array_equal(suppressed["process"][108:118, 0],
                                  np.full(10, 11.0))
    np.testing.assert_array_equal(suppressed["observed"][[107, 108, 117, 118], 0],
                                  [14.5, 11.5, 11.5, 14.5])

    # A low driver state while ACTIVE must not authorize an immediate restart
    # after a later high input. Rearming is checked only from release onward.
    low_then_high = u.copy()
    low_then_high[102], low_then_high[105] = -50.0, 100.0
    guarded = simulate_source(low_then_high, mechanism)
    assert guarded.r[102] <= mechanism.theta_off
    assert guarded.phase[102] == ACTIVE and guarded.q[102]
    assert guarded.r[110] > mechanism.theta_off
    assert guarded.phase[110] == WAIT_RESET and not guarded.onset[110]

    # This separate witness uses historical complete-event landmarks. The A/B
    # first-cue fixture above does not itself identify either threshold.
    threshold_witness = threshold_landmark_witness(
        summary["A"]["context_only_inverse"]["best"]["beta"],
        [0.9, 1.4], [7, 8], largest_armed_near_miss=0.55, current_load=1.2,
    )
    assert threshold_witness["all_compatible_off_thresholds_same_duration"]
    assert threshold_witness["predicted_duration"] == 8

    # A late pulse cannot wrap to the beginning.
    tail = np.zeros(12, dtype=bool)
    tail[-2:] = True
    assert not delay_array(tail, 4).any()

    # Strict mechanism validation, including bool-as-integer rejection.
    for args in [(0, 8, .6, .2), (math.inf, 8, .6, .2),
                 (4, 0, .6, .2), (4, 1.5, .6, .2), (4, True, .6, .2),
                 (4, 8, .2, .2), (4, 8, .6, 0), (4, 8, math.nan, .2)]:
        try:
            Mechanism(*args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Invalid mechanism was accepted: {args}")

    boundary_crossing = verify_boundary_crossing()
    return {"status": "passed", "indexing": "zero-based, half-open",
            "forecast_cut": cutoff, "datasets": summary,
            "matched_load_2_durations": [10, 28],
            "historical_threshold_witness": threshold_witness,
            "boundary_crossing": boundary_crossing,
            "checks": ["clock timing", "context-only beta/delay inverse",
                       "prefix causality", "post-onset input invariance",
                       "rearm without active-state memory", "cumulative shift",
                       "repeated shock tail", "suppression center and noise order",
                       "exact hold with observation noise", "noncircular delay",
                       "strict parameter validation", "threshold landmark witness",
                       "boundary crossing for 96/512 contexts and a 96-step horizon"],
            "inverse_scope": "Controlled constant-background sentinel only; "
                             "a separate historical-landmark witness bounds thresholds. "
                             "General GP identifiability and landmark detection are not tested."}


if __name__ == "__main__":
    print(json.dumps(verify_reference(), ensure_ascii=False, indent=2))
