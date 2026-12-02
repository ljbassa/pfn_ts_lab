"""Oracle-only validation for the separate witnessed permanent-shift study.

The forecast model receives ordinary ``ForecastInputs``.  Channel roles and the
future event mask are read only after prediction, from the immutable validation
manifest.  Simple baselines use the observed context and no oracle information.
"""

from copy import deepcopy
import math

import numpy as np


PREDICTORS = ('model', 'repeat_last_24', 'persistence')
SUBSETS = ('all_channels', 'affected_channels', 'event_region')


def _array(tensor):
    return tensor.detach().cpu().numpy().astype(np.float64, copy=False)


def context_baselines(context, horizon):
    """Forecast by repeating the last 24 observed steps or the final value."""
    context = np.asarray(context, dtype=np.float64)
    if context.ndim != 2 or len(context) < 24 or horizon < 1:
        raise ValueError('Narrow-shift baselines require L >= 24 and positive H')
    if not np.isfinite(context).all():
        raise ValueError('Nonfinite baseline context')
    return dict(repeat_last_24=context[-24:][np.arange(horizon) % 24].copy(),
                persistence=np.repeat(context[-1:], horizon, axis=0))


def _empty_accumulator():
    return dict(episodes=0, elements=0, normalized_episode_sum=0.,
                raw_episode_sum=0., normalized_element_sum=0., raw_element_sum=0.)


class NarrowShiftDiagnostics:
    """Separate normal, active, affected-channel, and event-region errors.

    Primary groups contain the fixed stratified panel only.  The independently
    sampled natural pool is reported separately and cannot dilute those scores.
    ``event_region_mask`` means an increment from the shift already present at
    the forecast cut, rather than every future value with a historical offset.
    """

    def __init__(self):
        self.groups = {}
        self.pool_counts = {}

    def add(self, prediction, batch, entry, eps):
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError('Context standard-deviation epsilon must be positive')
        prediction, target = _array(prediction), _array(batch.target)
        context = _array(batch.inputs.z_context)
        if (prediction.ndim != 3 or prediction.shape[0] != 1
                or target.shape != prediction.shape or context.ndim != 3
                or context.shape[0] != 1 or context.shape[2] != target.shape[2]):
            raise ValueError('Narrow-shift validation requires one aligned episode')
        prediction, target, context = prediction[0], target[0], context[0]
        if not all(np.isfinite(x).all() for x in (prediction, target, context)):
            raise FloatingPointError('Nonfinite narrow-shift validation values')
        meta = entry['event_metadata']['narrow_shift']
        family = meta['family']
        if family not in ('clean', 'permanent_shift'):
            raise ValueError('Narrow-shift diagnostics accept clean/permanent_shift only')
        if entry.get('event_family', family) != family:
            raise ValueError('Narrow-shift manifest family disagrees with its oracle')
        affected = meta['affected_channels']
        if (not isinstance(affected, list) or not affected
                or any(type(index) is not int or not 0 <= index < target.shape[1]
                       for index in affected) or len(set(affected)) != len(affected)):
            raise ValueError('Affected channels must be unique local channel indices')
        event_mask = np.asarray(meta['event_region_mask'])
        if event_mask.dtype != np.bool_ or event_mask.shape != target.shape:
            raise ValueError('Event-region mask must be boolean and match H x C')
        affected_mask = np.zeros_like(target, dtype=bool)
        affected_mask[:, affected] = True
        if np.any(event_mask & ~affected_mask) or (family == 'clean' and event_mask.any()):
            raise ValueError('Event-region mask disagrees with affected channels or clean family')
        masks = dict(all_channels=np.ones_like(target, dtype=bool),
                     affected_channels=affected_mask, event_region=event_mask)
        forecasts = dict(model=prediction, **context_baselines(context, len(target)))
        scale = np.maximum(context.std(axis=0), eps)
        pool = entry.get('evaluation_pool', 'stratified')
        if pool not in ('stratified', 'natural'):
            raise ValueError('Unknown narrow-shift validation pool')
        self.pool_counts[pool] = self.pool_counts.get(pool, 0) + 1
        for label in ('all', 'clean' if family == 'clean' else 'active'):
            group = self.groups.setdefault((pool, label), {})
            for predictor, forecast in forecasts.items():
                subsets = group.setdefault(predictor, {})
                error_sq = (forecast - target) ** 2
                normalized_sq = error_sq / scale[None, :] ** 2
                for subset, mask in masks.items():
                    stats = subsets.setdefault(subset, _empty_accumulator())
                    elements = int(mask.sum())
                    if not elements:
                        continue
                    raw_sum = float(error_sq[mask].sum())
                    normalized_sum = float(normalized_sq[mask].sum())
                    stats['episodes'] += 1
                    stats['elements'] += elements
                    stats['raw_episode_sum'] += raw_sum / elements
                    stats['normalized_episode_sum'] += normalized_sum / elements
                    stats['raw_element_sum'] += raw_sum
                    stats['normalized_element_sum'] += normalized_sum

    def result(self):
        pools = {}
        for (pool, label), group in self.groups.items():
            result = pools.setdefault(pool, {}).setdefault(label, {})
            for predictor, subsets in group.items():
                result[predictor] = {}
                for subset, stats in subsets.items():
                    n, elements = stats['episodes'], stats['elements']
                    result[predictor][subset] = dict(
                        episodes=n, elements=elements,
                        context_normalized_mse=stats['normalized_episode_sum'] / n if n else None,
                        raw_mse=stats['raw_episode_sum'] / n if n else None,
                        element_weighted_context_normalized_mse=(
                            stats['normalized_element_sum'] / elements if elements else None),
                        element_weighted_raw_mse=stats['raw_element_sum'] / elements if elements else None)
        result = dict(
            format='pfn-ts-narrow-shift-diagnostics-v1',
            description='Oracle roles and future shift increment mask are validation-only. '
                        'Primary MSE is an equal-episode mean within each subset; '
                        'element-weighted scores are reported separately. '
                        'Repeat-last-24 and persistence use context only.',
            event_region_definition='abs(effect_future - effect_at_context_end) exceeds '
                                    'the fixed calibration tolerance on affected channels',
            pool_episode_counts=dict(self.pool_counts), groups=pools.get('stratified', {}),
            natural_groups=pools.get('natural', {}))
        result['event_baseline_comparison'] = _baseline_comparison(result['groups'])
        return result


def _metric(groups, group, predictor, subset):
    return groups.get(group, {}).get(predictor, {}).get(subset, {}).get('context_normalized_mse')


def _baseline_comparison(groups):
    output = {}
    for subset in ('all_channels', 'affected_channels', 'event_region'):
        model = _metric(groups, 'active', 'model', subset)
        comparisons = {}
        for baseline in PREDICTORS[1:]:
            value = _metric(groups, 'active', baseline, subset)
            comparisons[baseline] = dict(
                baseline_context_normalized_mse=value,
                model_over_baseline=(model / value if model is not None and value else None),
                model_beats_baseline=(model < value if model is not None and value is not None else None))
        output[subset] = dict(model_context_normalized_mse=model, **comparisons)
    return output


def selection_assessment(diagnostics, reference_clean_mse, relative_tolerance=.02,
                         reference_event_region_mse=None):
    """Describe a clean-retention gate without silently changing selection.

    The caller decides how to apply this to the existing trainer.  The reference
    must be measured on this exact fixed panel using the starting checkpoint.
    Baseline wins are an expansion criterion, not a condition that prevents a
    partially improved checkpoint from being saved.  When an initial event
    reference is supplied, expansion also requires a strict improvement over
    that reference; the trainer observer always supplies it.
    """
    if (not math.isfinite(reference_clean_mse) or reference_clean_mse < 0
            or not math.isfinite(relative_tolerance) or relative_tolerance < 0):
        raise ValueError('A finite clean reference and nonnegative tolerance are required')
    if reference_event_region_mse is not None and (
            not math.isfinite(reference_event_region_mse) or reference_event_region_mse < 0):
        raise ValueError('The initial event-region reference must be finite and nonnegative')
    groups = diagnostics['groups']
    clean = _metric(groups, 'clean', 'model', 'all_channels')
    event = _metric(groups, 'active', 'model', 'event_region')
    eligible = (clean is not None and event is not None
                and clean <= reference_clean_mse * (1 + relative_tolerance))
    comparison = diagnostics['event_baseline_comparison']['event_region']
    baseline_wins = all(comparison[name]['model_beats_baseline'] is True
                        for name in PREDICTORS[1:])
    improves_initial = (event < reference_event_region_mse
                        if event is not None and reference_event_region_mse is not None else None)
    return dict(reference_clean_context_normalized_mse=reference_clean_mse,
                clean_relative_tolerance=relative_tolerance,
                clean_limit=reference_clean_mse * (1 + relative_tolerance),
                clean_context_normalized_mse=clean, event_region_context_normalized_mse=event,
                eligible_on_clean=bool(eligible),
                candidate_selection_metric=event if eligible else None,
                passes_event_baselines=baseline_wins,
                initial_event_region_mse=reference_event_region_mse,
                improves_initial_event_mse=improves_initial,
                ready_for_expansion=bool(eligible and baseline_wins and
                                         (improves_initial if improves_initial is not None else True)))


def observe_narrow_selection(control, metrics, update, relative_tolerance=.02):
    """Apply the normal selection controller with a clean-retention constraint.

    Validation counts and raw event-region metrics remain ordinary trainer
    records.  A checkpoint outside the clean gate cannot replace best or reset
    early-stop patience.  Reference clean error is saved in controller state so
    a resumed run uses the same starting checkpoint, rather than resetting it.
    """
    diagnostics = metrics['synthetic']['narrow_shift_diagnostics']
    clean = _metric(diagnostics['groups'], 'clean', 'model', 'all_channels')
    event = _metric(diagnostics['groups'], 'active', 'model', 'event_region')
    if (clean is None or event is None or not math.isfinite(clean)
            or not math.isfinite(event)):
        raise FloatingPointError('Narrow selection requires finite clean and event-region scores')
    reference_key = 'narrow_shift_reference_clean_mse'
    event_reference_key = 'narrow_shift_reference_event_region_mse'
    reference = control.state.get(reference_key, clean)
    event_reference = control.state.get(event_reference_key, event)
    assessment = selection_assessment(diagnostics, reference, relative_tolerance,
                                      reference_event_region_mse=event_reference)
    previous = deepcopy(control.state)
    metrics['selection_metric'] = event
    metrics['selection_metric_name'] = 'clean_constrained_event_region_context_normalized_mse'
    metrics['narrow_shift_selection'] = assessment
    improved, stopped = control.observe(event, update)
    control.state.setdefault(reference_key, reference)
    control.state.setdefault(event_reference_key, event_reference)
    control.state['narrow_shift_clean_relative_tolerance'] = relative_tolerance
    if not assessment['eligible_on_clean']:
        for key in ('best_metric', 'best_update', 'best_phase', 'early_stopping_anchor'):
            control.state[key] = previous[key]
        control.state['early_stopping_bad_count'] = previous['early_stopping_bad_count'] + 1
        improved = False
        stopped = bool(control.early['enabled'] and
                       control.state['early_stopping_bad_count'] >=
                       control.early['patience_validations'])
    return improved, stopped
