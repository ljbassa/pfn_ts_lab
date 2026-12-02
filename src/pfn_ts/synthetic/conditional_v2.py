"""Conditional v2.1 mechanics, controlled probes, and streaming production SCM.

The pure reference functions below follow section 15 of the supplied v2.1
specification; ``advance_system`` adds serializable continuation. No crop,
context length, horizon, or future statistic enters the mechanism.

All indices are zero based; intervals are half open. Arrays are whole
trajectories, including any warmup. Crop only AFTER rendering. This module
does not generate GP/LMC bases. The unmodified standalone reference is in
scripts/reference_conditional_v2.py; its verifier constants are fixtures.

The inverse fixture establishes identifiability only for a controlled,
noiseless constant-background sentinel. It is not a proof of identifiability
under arbitrary GP backgrounds, hidden initial conditions, or observation noise.
"""

from dataclasses import dataclass
from copy import deepcopy
import json
import math
from numbers import Integral, Real

import numpy as np

from .conditional_events import named_rng

RESPONSE_FAMILIES = ('transient_shock', 'permanent_shift',
                     'amplitude_suppression', 'observed_hold')
ACTIVE_MIX = dict(zip(RESPONSE_FAMILIES, (.3, .2, .3, .2)))
STRATA = dict(clean=.5, transient_shock=.15, permanent_shift=.1,
              amplitude_suppression=.15, observed_hold=.1)
GLOBAL_HOLD_FAMILY = 'global_observed_hold'


def global_hold_enabled(config):
    return bool((config or {}).get('global_hold', {}).get('enabled', False))


def active_mix(config):
    """Keep the original four-family prior byte-for-byte unless opted in."""
    if global_hold_enabled(config):
        return dict.fromkeys((*RESPONSE_FAMILIES, GLOBAL_HOLD_FAMILY), .2)
    return dict(ACTIVE_MIX)


def strata_weights(config):
    if (config or {}).get('family'):
        return {'clean': .5, config['family']: .5}
    if global_hold_enabled(config):
        return {'clean': .5, **dict.fromkeys((*RESPONSE_FAMILIES, GLOBAL_HOLD_FAMILY), .1)}
    return dict(STRATA)

DEFAULT_V2 = dict(version='conditional_v2', event_mode='conditional_v2',
    profile='window_independent_broad', seed=20261125,
    tau_range=[2., 64.], delay_range=[2, 160], theta_on_range=[.35, 1.25],
    theta_off_ratio_range=[.15, .65], gain_range=[2., 6.], gamma_range=[.08, .60],
    loading_scale_range=[.2, 1.], scale_floor=.1, calibration_steps=64,
    burnin_steps=320, minimum_systems_per_regime=256, trajectories_per_system=4,
    quota_attempts=256, sampling='stratified', normal_carrier=True,
    release_mode='committed_decay', shock_quiet_relative_tolerance=.01,
    split='auto', split_policy='checkerboard_tau_delay', family=None)


def validate_v2_config(config):
    if config is not None and not isinstance(config,dict):
        raise ValueError('conditional v2 settings must be a mapping')
    cfg = deepcopy(DEFAULT_V2)
    unknown = set(config or {}) - set(cfg) - {'global_hold'}
    if unknown:
        raise ValueError(f'Unknown conditional v2 keys: {sorted(unknown)}')
    cfg.update(deepcopy(config or {}))
    if 'global_hold' in cfg:
        from .global_hold import validate_global_hold_config
        extension = validate_global_hold_config(cfg['global_hold'])
        if extension['enabled']:
            cfg['global_hold'] = extension
        else:
            # An absent/disabled extension must not change historical system
            # tokens, observation noise, fixed manifests, or old defaults.
            del cfg['global_hold']
    if cfg['version'] != 'conditional_v2' or cfg['event_mode'] != 'conditional_v2':
        raise ValueError('v2 requires version/event_mode=conditional_v2; v1 remains separate')
    if cfg['profile'] != 'window_independent_broad' or cfg['release_mode'] != 'committed_decay':
        raise ValueError('Only the declared broad committed-decay profile is implemented')
    if cfg['split'] not in ('auto','train','holdout','familiar') or cfg['split_policy'] not in ('checkerboard_tau_delay','independent_systems'):
        raise ValueError('Unknown system split policy')
    if cfg['sampling'] not in ('natural','stratified') or type(cfg['normal_carrier']) is not bool:
        raise ValueError('Invalid sampling/normal_carrier option')
    if cfg['family'] is not None and cfg['family'] not in active_mix(cfg):
        raise ValueError('Clean is an episode stratum, not a v2 system family')
    for key in ('tau_range','theta_on_range','theta_off_ratio_range','gain_range',
                'gamma_range','loading_scale_range','delay_range'):
        values = cfg[key]
        if not isinstance(values, (list, tuple)) or len(values) != 2:
            raise ValueError(f'{key} must be a pair')
        lo, hi = [_real(x, key) for x in values]
        if not 0 < lo <= hi:
            raise ValueError(f'{key} must satisfy 0 < low <= high')
        if key in ('theta_off_ratio_range','gamma_range') and hi >= 1:
            raise ValueError(f'{key} must be below one')
    for x in cfg['delay_range']:
        _delay(x)
    for key in ('calibration_steps','minimum_systems_per_regime','trajectories_per_system','quota_attempts'):
        _delay(cfg[key])
    if type(cfg['seed']) is not int or cfg['seed'] < 0:
        raise ValueError('seed must be a nonnegative integer')
    if type(cfg['burnin_steps']) is not int or cfg['burnin_steps'] < cfg['calibration_steps']:
        raise ValueError('burnin_steps must cover calibration')
    if _real(cfg['scale_floor'], 'scale_floor') <= 0 or _real(cfg['shock_quiet_relative_tolerance'], 'quiet tolerance') <= 0:
        raise ValueError('Scale floor and quiet tolerance must be positive')
    return cfg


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
    # Multiplication and beta**D can differ by an ULP at exact thresholds.
    # Schedule using the SAME recurrence as the source, including beyond T.
    # No horizon-dependent cap; the broad prior keeps these clocks modest.
    duration = 0
    while load > off:
        load *= beta
        duration += 1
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


@dataclass(frozen=True)
class SystemMechanism:
    """One immutable draw, shared across trajectories, events and crops."""
    system_id: str
    mechanism: Mechanism
    family: str
    driver: int
    sentinel: int
    affected: tuple
    orientation: int
    driver_mean: float
    driver_scale: float
    loading: tuple
    gain: float
    gamma: float
    center: tuple
    reference_scale: tuple
    parameter_cell: tuple
    split: str

    def __post_init__(self):
        C = len(self.loading)
        global_hold = self.family == GLOBAL_HOLD_FAMILY
        if (self.family not in (*RESPONSE_FAMILIES, GLOBAL_HOLD_FAMILY) or self.driver == self.sentinel
                or not self.affected or len(set(self.affected)) != len(self.affected)
                or not all(0 <= j < C for j in (self.driver, self.sentinel, *self.affected))
                or (not global_hold and (self.driver in self.affected or self.sentinel in self.affected))
                or self.orientation not in (-1, 1)):
            raise ValueError('Invalid family/channel roles/orientation')
        if len(self.center) != C or len(self.reference_scale) != C:
            raise ValueError('System channel vectors differ in width')
        values = np.r_[self.loading, self.center, self.reference_scale,
                       self.driver_mean, self.driver_scale, self.gain, self.gamma]
        if (not np.isfinite(values).all() or min(self.reference_scale) <= 0
                or self.driver_scale <= 0 or self.gain <= 0 or not 0 < self.gamma < 1):
            raise ValueError('Invalid system scales/gains')

    def as_dict(self):
        from dataclasses import asdict
        result = asdict(self)
        result['beta'] = self.mechanism.beta
        result['parameter_scope'] = 'system; not redrawn per trajectory/event/crop'
        return result


def draw_system(config, identity, calibration, selected, split):
    """Draw parameters without seeing a forecasting window or its outcome.

    Four log-tau by four delay cells form an explicit combination holdout:
    train/familiar use even checkerboard parity; holdout uses odd parity.
    Both marginal supports remain broad. Rejection below is prior-only.
    """
    import hashlib
    cfg = validate_v2_config(config)
    selected = np.asarray(sorted(selected), dtype=int)
    if len(selected) < 3 or len(set(selected)) != len(selected):
        raise ValueError('v2 requires visible driver, sentinel and response: C>=3')
    calibration = np.asarray(calibration, dtype=float)
    if calibration.ndim != 2 or len(calibration) < cfg['calibration_steps']:
        raise ValueError('Missing system calibration prefix')
    rng = named_rng(cfg['seed'], identity, 'v2_system_parameters')
    for _ in range(10000):
        tau = float(np.exp(rng.uniform(*np.log(cfg['tau_range']))))
        delay = int(rng.integers(cfg['delay_range'][0], cfg['delay_range'][1]+1))
        tx = ((np.log(tau)-np.log(cfg['tau_range'][0])) /
              max(np.log(cfg['tau_range'][1]/cfg['tau_range'][0]), 1e-30))
        dx = (delay-cfg['delay_range'][0]) / (cfg['delay_range'][1]-cfg['delay_range'][0]+1)
        cell = (min(3, int(4*tx)), min(3, int(4*dx)))
        if cfg['split_policy'] == 'independent_systems' or (sum(cell)%2 == int(split == 'holdout')):
            break
    else:
        raise ValueError('No support in requested parameter-combination split')
    on = float(rng.uniform(*cfg['theta_on_range']))
    mechanism = Mechanism(tau, delay, on, on*float(rng.uniform(*cfg['theta_off_ratio_range'])))
    roles = rng.permutation(selected)
    driver, sentinel = map(int, roles[:2])
    count = int(rng.integers(1, len(roles)-1))
    affected = tuple(map(int, roles[2:2+count]))
    prefix = calibration[:cfg['calibration_steps']]
    # Exactly one calibration realization per system, reused for all members.
    # No per-trajectory or per-crop statistics, and no future max/std scaling.
    scale = np.maximum(prefix.std(0), cfg['scale_floor'])
    loading = np.zeros(calibration.shape[1])
    response = [sentinel, *affected]
    loading[response] = (scale[response] * rng.uniform(*cfg['loading_scale_range'], len(response))
                         * rng.choice([-1., 1.], len(response)))
    mix = active_mix(cfg)
    family = cfg['family'] or str(rng.choice(list(mix), p=list(mix.values())))
    if family == GLOBAL_HOLD_FAMILY:
        # These are measurement channels; even driver and sentinel freeze.
        # The pre-drawn normal carrier keeps its original background roles.
        affected = tuple(map(int, selected))
    # Sampling and carrier ablations must keep parameters AND observation noise
    # paired. These controls do not define a new physical mechanism.
    system_cfg = {k:v for k,v in cfg.items() if k not in
                  ('normal_carrier','sampling','quota_attempts','burnin_steps')}
    token = hashlib.sha256(json.dumps([identity, system_cfg, split], sort_keys=True).encode()).hexdigest()
    return SystemMechanism(token, mechanism, family, driver, sentinel, affected,
        int(rng.choice([-1, 1])), float(prefix[:, driver].mean()), float(scale[driver]),
        tuple(loading), float(np.exp(rng.uniform(*np.log(cfg['gain_range'])))),
        float(rng.uniform(*cfg['gamma_range'])), tuple(np.zeros(calibration.shape[1])),
        tuple(scale), cell, split)


def advance_system(base, system, observation_noise=None, state=None, *, normal_carrier=True,
                   global_hold=None, global_hold_identity=None):
    """Render supplied GP/LMC samples; carry every SCM state across chunks.

    This advances the SCM given a next base chunk. It does not regenerate or
    extrapolate a GP beyond the immutable stored bank. Noise is supplied once,
    including driver noise; suppression precedes noise and hold follows it.
    Returned state contains queues, last noisy observation, and unclipped
    event schedules, including releases/onsets beyond the stored trajectory.
    """
    z = np.asarray(base, dtype=np.float64)
    if z.ndim != 2 or not len(z) or z.shape[1] != len(system.loading) or not np.isfinite(z).all():
        raise ValueError('Base must be finite [T,C] matching system')
    noise = np.zeros_like(z) if observation_noise is None else np.asarray(observation_noise, dtype=float)
    if noise.shape != z.shape or not np.isfinite(noise).all():
        raise ValueError('Observation noise must match base')
    m, C, T = system.mechanism, z.shape[1], len(z)
    if state is None:
        st = dict(system_id=system.system_id, normal_carrier=normal_carrier, time=0,
            r=0., w=0., phase=ARMED, r_queue=[0.]*m.delay,
            q_queue=[False]*m.delay, load_queue=[0.]*m.delay,
            effect=[0.]*C, last_observation=None, events=[])
    else:
        st = deepcopy(state)
        if st.get('system_id') != system.system_id or st.get('normal_carrier') != normal_carrier:
            raise ValueError('Continuation belongs to another system/ablation')
        if any(len(st[k]) != m.delay for k in ('r_queue','q_queue','load_queue')):
            raise ValueError('Invalid continuation delay queues')
    offset = int(st['time'])
    rp, wp, phase = st['r'], st['w'], st['phase']
    loading = np.asarray(system.loading)
    idx = np.asarray(system.affected, dtype=int)
    gain = system.gain*loading[idx]
    center = np.asarray(system.center)
    effect = np.asarray(st['effect'], dtype=float)
    last = None if st['last_observation'] is None else np.asarray(st['last_observation'])
    r, w, load = (np.zeros(T) for _ in range(3))
    q, onset, release, gate = (np.zeros(T, dtype=bool) for _ in range(4))
    phases = np.zeros(T, dtype=np.int8)
    normal, process, observed, effects = (np.zeros_like(z) for _ in range(4))
    delayed_load = np.zeros(T)
    rq, qq, lq = st['r_queue'], st['q_queue'], st['load_queue']
    for t in range(T):
        u = system.orientation*(z[t, system.driver]+noise[t, system.driver]-system.driver_mean)/system.driver_scale
        rt = m.beta*rp+(1-m.beta)*u
        wt = 0.
        if phase == ACTIVE:
            wt = m.beta*wp
            if wt <= m.theta_off:
                release[t] = True
                phase = ARMED if rt <= m.theta_off else WAIT_RESET
            else:
                q[t] = True
        elif phase == WAIT_RESET:
            if rt <= m.theta_off:
                phase = ARMED
        elif rt >= m.theta_on:
            phase, wt = ACTIVE, rt
            q[t] = onset[t] = True
            load[t] = rt
            duration = clock_duration(rt, m)
            a = offset+t
            if system.family != GLOBAL_HOLD_FAMILY:
                st['events'].append(dict(source_onset=a, source_release=a+duration,
                    target_onset=a+m.delay, target_release=a+m.delay+duration,
                    onset_load=float(rt), duration=duration))
        r[t], w[t], phases[t] = rt, wt, phase
        delayed_r, gate[t], delayed_load[t] = rq.pop(0), qq.pop(0), lq.pop(0)
        rq.append(float(rt)); qq.append(bool(q[t])); lq.append(float(load[t]))
        normal[t] = z[t]+(loading*delayed_r if normal_carrier else 0.)
        process[t] = normal[t]
        if system.family == 'transient_shock':
            effect[idx] = m.beta*effect[idx]+gain*delayed_load[t]
            process[t, idx] += effect[idx]
        elif system.family == 'permanent_shift':
            effect[idx] += gain*delayed_load[t]
            process[t, idx] += effect[idx]
        elif system.family == 'amplitude_suppression' and gate[t]:
            process[t, idx] = center[idx]+system.gamma*(normal[t, idx]-center[idx])
        observed[t] = process[t]+noise[t]
        if system.family == 'observed_hold' and gate[t]:
            if last is None:
                raise ValueError('Active hold requires previous actual observation')
            observed[t, idx] = last[idx]
        effects[t] = effect if system.family in ('transient_shock','permanent_shift') else process[t]-normal[t]
        last = observed[t].copy()
        rp, wp = float(rt), float(wt)
    st.update(time=offset+T, r=rp, w=wp, phase=int(phase),
              effect=effect.tolist(), last_observation=last.tolist())
    if system.family == GLOBAL_HOLD_FAMILY:
        from .global_hold import advance_global_hold
        config = dict(global_hold or {})
        config.setdefault('enabled', True)
        if config['enabled'] is not True:
            raise ValueError('Global hold family requires the enabled extension')
        identity = {'system_id':system.system_id, 'trajectory':global_hold_identity}
        held = advance_global_hold(observed, seed=0, identity=identity,
            config=config, state=st.get('global_hold'))
        observed, gate = held['observed'], held['gate']
        st['global_hold'] = held['state']
        st['events'] = [dict(e, target_onset=e['onset'], target_release=e['release'])
                        for e in held['events']]
        st['last_observation'] = observed[-1].tolist()
        # Only the measurement layer freezes; latent process and time advance.
        effects = observed - (process+noise)
        delayed_load = np.zeros(T)
    return dict(observed=observed, process=process, normal=normal, effect=effects,
        gate=gate, delayed_load=delayed_load,
        source=SourceTrace(r,q,onset,release,load,w,phases), state=st)


def quiet_horizon(rendered, system, cut, horizon, relative_tolerance=.01):
    """Retrospective stratum classification only; never edits the trajectory."""
    end = cut+horizon
    if not 0 < cut < end <= len(rendered['gate']):
        raise ValueError('Quiet classification requires context and a complete horizon')
    events = rendered['state']['events']
    onset = any(cut <= e['target_onset'] < end for e in events)
    if system.family == 'transient_shock':
        tol = relative_tolerance*np.asarray(system.reference_scale)[list(system.affected)]
        return bool(not onset and np.all(np.abs(rendered['effect'][cut:end, system.affected]) <= tol))
    if system.family == 'permanent_shift':
        return bool(not onset and np.all(rendered['effect'][cut:end, system.affected] == rendered['effect'][cut-1, system.affected]))
    release = any(cut <= e['target_release'] < end for e in events)
    return bool(not rendered['gate'][cut:end].any() and not release)


def audit_context(rendered, system, start, length, horizon):
    """Oracle structural audit, explicitly not an identifiability certificate."""
    if system.family == GLOBAL_HOLD_FAMILY:
        return audit_global_hold_context(rendered, start, length, horizon)
    b, end = start+length, start+length+horizon
    m, events = system.mechanism, rendered['state']['events']
    past = [e for e in events if start <= e['target_onset'] < b]
    completed = [e for e in past if e['target_release'] < b and e['target_onset'] > start]
    load_values = [e['onset_load'] for e in past]
    completed_loads = [e['onset_load'] for e in completed]
    durations = [e['duration'] for e in completed]
    u = rendered['source']
    memory = int(math.ceil(m.tau*math.log(1000.)))
    carrier_enabled = rendered['state'].get('normal_carrier',True)
    excitation = carrier_enabled and float(np.std(u.r[start:b])) > 1e-6
    carrier = (np.asarray(system.loading)[system.sentinel] * delay_array(u.r, m.delay)[start:b]
               if carrier_enabled else np.zeros(length))
    bg = rendered['observed'][start:b, system.sentinel]-carrier
    snr = float(np.std(carrier)/max(float(np.std(bg)), 1e-12))
    near_miss = bool(np.any((u.phase[start:b] == ARMED) & (u.r[start:b] > .5*m.theta_on) & (u.r[start:b] < m.theta_on)))
    relevant = [e for e in events if e['target_onset'] < end and e['target_release'] >= b]
    if system.family == 'permanent_shift':
        relevant = [e for e in events if e['target_onset'] < end]
    elif system.family == 'transient_shock':
        scale = np.asarray(system.reference_scale)[list(system.affected)]
        amplitude = np.abs(system.gain*np.asarray(system.loading)[list(system.affected)])
        relevant = [e for e in events if e['target_onset'] < end and
            np.any(amplitude*e['onset_load']*m.beta**max(0,b-e['target_onset']) > .01*scale)]
    relevant += [e for e in events if e['source_onset'] < b and e['target_onset'] >= end]
    visible = [e for e in relevant if start <= e['source_onset'] < b]
    cause = ('observed_source' if relevant and len(visible) == len(relevant)
             else 'partially_observed' if visible
             else 'source_before_context' if relevant and all(e['source_onset'] < start for e in relevant)
             else 'future_driver_required')
    if system.family == 'transient_shock':
        witnesses = []
        for e in past:
            ratio = np.max(amplitude*e['onset_load']/(.01*scale))
            settle = max(1,int(math.ceil(math.log(max(1.,ratio))/(-math.log(m.beta)))))
            resolved = e['target_onset']+settle
            if (e['target_onset']>start and resolved<b and
                    not any(e['target_onset']<other['target_onset']<=resolved for other in events)):
                witnesses.append(e)
    elif system.family == 'permanent_shift':
        witnesses = [e for e in past if start<e['target_onset']<b-1]
    else:
        witnesses = completed
    tail_witness = bool(witnesses) and system.family in ('transient_shock','permanent_shift')
    ambiguous = length < memory+m.delay or not excitation or not witnesses
    result = dict(crop_start=start, forecast_cut=b, lookback=length, horizon=horizon,
        normal_excitation_visible=excitation, normal_carrier_snr=snr,
        normal_carrier_snr_scope='oracle structural decomposition, not observed-only',
        past_family_witness_count_in_context=len(witnesses), past_target_onset_count_in_context=len(past),
        completed_gate_count_in_context=len(completed) if system.family in ('observed_hold','amplitude_suppression') else 0,
        onset_load_diversity=len(set(round(x, 6) for x in load_values)),
        distinct_duration_count=len(set(durations)), duration_range=[min(durations), max(durations)] if durations else None,
        duration_witness_strong=len(completed)>=2 and len(set(round(x,6) for x in completed_loads))>=2 and system.family in ('observed_hold','amplitude_suppression'),
        armed_near_miss_visible=near_miss, family_distinguishing_tail_visible=tail_witness,
        reset_evidence_visible=bool(np.any((u.phase[start+1:b] == ARMED) & (u.phase[start:b-1] != ARMED))),
        current_source_onset_visible=bool(visible), initial_state_ambiguity=ambiguous,
        source_before_context=any(e['source_onset'] < start for e in relevant),
        target_active_at_context_start=bool(rendered['gate'][start]),
        target_active_at_forecast_cut=bool(rendered['gate'][b]),
        target_release_after_horizon=any(e['target_onset'] < end <= e['target_release'] for e in events),
        pending_event_after_horizon=any(e['source_onset'] < b and e['target_onset'] >= end for e in events),
        scheduled_target_intervals=[[e['target_onset'],e['target_release']] for e in events],
        release_observed_in_stored_trajectory=[e['target_release'] < len(rendered['gate']) for e in events],
        left_censored=bool(rendered['gate'][start]),
        right_censored=any(e['target_onset'] < end <= e['target_release'] for e in events),
        source_visible_onset=bool(visible),
        source_visible_release=any(start <= e['source_release'] < b and b <= e['target_release'] < end for e in events),
        onset_visible_for_future_clock_release=any(start <= e['source_onset'] < b and b <= e['target_release'] < end for e in events),
        mechanism_evidence='ambiguous' if ambiguous else 'structural_only',
        current_cause=cause, memory_ticks_at_1e_minus_3=memory,
        observed_only_probe='not verified for arbitrary GP backgrounds/unknown roles',
        cold_start=not bool(witnesses))
    return result


def audit_global_hold_context(rendered, start, length, horizon):
    """Random acquisition outages carry no driver-trigger evidence."""
    b, end = start+length, start+length+horizon
    events, gate = rendered['state']['events'], rendered['gate']
    past = [e for e in events if start <= e['target_onset'] < b]
    complete = [e for e in past if start < e['target_onset'] < e['target_release'] < b]
    durations = [e['duration'] for e in complete]
    right = any(e['target_onset'] < end <= e['target_release'] for e in events)
    return dict(crop_start=start, forecast_cut=b, lookback=length, horizon=horizon,
        normal_excitation_visible=False, normal_carrier_snr=0.,
        normal_carrier_snr_scope='not applicable to exogenous acquisition outage',
        past_family_witness_count_in_context=len(complete),
        past_target_onset_count_in_context=len(past), completed_gate_count_in_context=len(complete),
        onset_load_diversity=0, distinct_duration_count=len(set(durations)),
        duration_range=[min(durations),max(durations)] if durations else None,
        duration_witness_strong=False, armed_near_miss_visible=False,
        family_distinguishing_tail_visible=False, reset_evidence_visible=False,
        current_source_onset_visible=False, initial_state_ambiguity=bool(gate[start]),
        source_before_context=False, target_active_at_context_start=bool(gate[start]),
        target_active_at_forecast_cut=bool(gate[b]),
        target_release_after_horizon=right, pending_event_after_horizon=False,
        scheduled_target_intervals=[[e['target_onset'],e['target_release']] for e in events],
        release_observed_in_stored_trajectory=[e['target_release'] < len(gate) for e in events],
        left_censored=bool(gate[start]), right_censored=right,
        source_visible_onset=False, source_visible_release=False,
        onset_visible_for_future_clock_release=False,
        mechanism_evidence='exogenous_random', current_cause='exogenous_random',
        memory_ticks_at_1e_minus_3=0, observed_only_probe='not applicable: no trigger',
        cold_start=not bool(complete), trigger_required=False,
        all_observed_channels_held=True,
        duration_policy='independent discrete uniform duration per acquisition outage')
