"""Context-only harmonic ridge baseline on the model's elapsed-hour axis.

The generator coordinate linspace(0, 1, T) is mapped to row index times the
explicit corpus ``time_step_hours``; real-data timestamps are elapsed hours.
No target query values or event metadata are accepted by this module.
"""
from __future__ import annotations

import math
import torch


DEFAULT_PERIODS_HOURS = (6., 24., 168., 720.)


def fit_seasonal_baseline(observed, observed_times, future_times, config):
    """Return context and query baselines in normalized-observation units.

    A different period subset is allowed per episode. Irregular/descending
    observed timestamps are rejected; query timestamps may be arbitrary.
    Solves and basis construction are outside autocast in an explicit dtype.
    """
    if observed.ndim != 3 or observed_times.shape != observed.shape[:2]:
        raise ValueError('Expected observed [B,L,C] and observed_times [B,L]')
    if future_times.ndim != 2 or future_times.shape[0] != observed.shape[0]:
        raise ValueError('Expected future_times [B,H]')
    if observed.shape[1] < 2 or future_times.shape[1] < 1:
        raise ValueError('Seasonal baseline requires at least two observations and one query')
    if any(x.device != observed.device for x in (observed_times, future_times)):
        raise ValueError('Observed values and times must share a device')
    if not all(torch.isfinite(x).all() for x in (observed, observed_times, future_times)):
        raise ValueError('Seasonal baseline requires finite context and timestamps')
    periods = config.get('periods_hours', DEFAULT_PERIODS_HOURS)
    if not isinstance(periods, (list, tuple)) or not periods or any(
        isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or p <= 0
        for p in periods
    ):
        raise ValueError('seasonal_residual.periods_hours must be a nonempty list of finite positive hours')
    cycles = float(config.get('min_observed_cycles', 2.0))
    samples = float(config.get('min_samples_per_period', 4.0))
    ridge = float(config.get('ridge_lambda', 0.01))
    if not all(math.isfinite(x) and x > 0 for x in (cycles, samples, ridge)):
        raise ValueError('seasonal residual cycles, samples and ridge must be finite and positive')
    solver_name = config.get('solver_dtype', 'float32')
    if solver_name not in ('float32', 'float64'):
        raise ValueError('seasonal residual solver_dtype must be float32 or float64')
    dtype = {'float32': torch.float32, 'float64': torch.float64}[solver_name]
    # Subtract before casting; large absolute timestamps must not lose the spacing.
    with torch.no_grad(), torch.autocast(device_type=observed.device.type, enabled=False):
        obs_times = observed_times.to(torch.float64)
        query_times = future_times.to(torch.float64)
        values = observed.to(dtype)
        context = torch.zeros_like(values)
        query = torch.zeros((observed.shape[0], future_times.shape[1], observed.shape[2]),
                            dtype=dtype, device=observed.device)
        active = []
        for b in range(observed.shape[0]):
            diffs = obs_times[b, 1:] - obs_times[b, :-1]
            delta = diffs.median()
            if delta <= 0 or not torch.allclose(diffs, delta.expand_as(diffs), rtol=1e-6, atol=1e-8):
                raise ValueError('Seasonal residual requires uniformly spaced increasing context timestamps')
            selected = [float(p) for p in periods
                        if observed.shape[1] * float(delta) >= cycles * p
                        and p / float(delta) >= samples]
            active.append(selected)
            if not selected:
                continue
            origin = obs_times[b, -1]
            tc = (obs_times[b] - origin).to(dtype)
            tq = (query_times[b] - origin).to(dtype)
            p = torch.tensor(selected, dtype=dtype, device=observed.device)
            def basis(t):
                phase = 2 * math.pi * t[:, None] / p[None, :]
                pair = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)
                return torch.cat((torch.ones_like(t[:, None]), pair), dim=1)
            xc, xq = basis(tc), basis(tq)
            penalty = torch.eye(xc.shape[1], device=xc.device, dtype=dtype)
            penalty[0, 0] = 0
            try:
                coef = torch.linalg.solve(xc.T @ xc + ridge * observed.shape[1] * penalty,
                                          xc.T @ values[b])
            except RuntimeError as exc:
                raise RuntimeError(f'Seasonal ridge solve failed for episode {b}') from exc
            context[b] = xc @ coef
            query[b] = xq @ coef
        if not torch.isfinite(context).all() or not torch.isfinite(query).all():
            raise FloatingPointError('Seasonal ridge baseline is non-finite')
        residual = values - context
        debug = {'active_periods_hours': active, 'episodes': len(active),
                 'episodes_with_active_periods': sum(bool(a) for a in active),
                 'solve_failures': 0,
                 'constant_residual_channels': int((residual.amax(1) == residual.amin(1)).sum()),
                 'residual_channels': residual.shape[0] * residual.shape[2]}
    return context.to(observed.dtype), query.to(observed.dtype), debug
