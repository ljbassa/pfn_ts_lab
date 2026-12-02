from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pfn_ts.synthetic.narrow_shift_validation import (
    NarrowShiftDiagnostics, context_baselines, selection_assessment,
    observe_narrow_selection)
from pfn_ts.synthetic.validation import SelectionController


def episode(error=2., family='permanent_shift', duration=4, pool='stratified'):
    context = np.tile(np.arange(24, dtype=float), (4, 1)).reshape(96, 1)
    context = np.repeat(context, 3, axis=1)
    target = context[-24:][np.arange(8) % 24].copy()
    target[:duration, 2] += 4
    mask = np.zeros_like(target, dtype=bool)
    if family != 'clean':
        mask[:duration, 2] = True
    else:
        target[:, 2] -= np.r_[np.full(duration, 4.), np.zeros(8-duration)]
    prediction = target.copy()
    prediction[:, 2] += error
    batch = SimpleNamespace(target=torch.tensor(target[None]),
                            inputs=SimpleNamespace(z_context=torch.tensor(context[None])))
    entry = dict(event_family=family, evaluation_pool=pool,
                 event_metadata=dict(narrow_shift=dict(family=family,
                     affected_channels=[2], event_region_mask=mask.tolist())))
    return torch.tensor(prediction[None]), batch, entry


def test_baselines_use_context_only_and_repeat_correctly():
    context = np.arange(96 * 3).reshape(96, 3)
    result = context_baselines(context, 53)
    np.testing.assert_array_equal(result['repeat_last_24'][:24], context[-24:])
    np.testing.assert_array_equal(result['repeat_last_24'][24:48], context[-24:])
    np.testing.assert_array_equal(result['repeat_last_24'][48:], context[-24:-19])
    np.testing.assert_array_equal(result['persistence'], np.repeat(context[-1:], 53, 0))


def test_full_affected_and_event_metrics_have_distinct_denominators():
    diagnostic = NarrowShiftDiagnostics()
    diagnostic.add(*episode(), eps=1e-3)
    result = diagnostic.result()
    group = result['groups']['active']['model']
    variance = np.arange(24).var()
    assert group['all_channels']['raw_mse'] == pytest.approx(4 / 3)
    assert group['affected_channels']['raw_mse'] == pytest.approx(4)
    assert group['event_region']['raw_mse'] == pytest.approx(4)
    assert group['event_region']['context_normalized_mse'] == pytest.approx(4 / variance)
    assert group['all_channels']['elements'] == 24
    assert group['affected_channels']['elements'] == 8
    assert group['event_region']['elements'] == 4


def test_clean_has_no_event_region_and_natural_pool_cannot_dilute_primary_scores():
    diagnostic = NarrowShiftDiagnostics()
    diagnostic.add(*episode(error=2), eps=1e-3)
    diagnostic.add(*episode(error=0, family='clean'), eps=1e-3)
    diagnostic.add(*episode(error=100, pool='natural'), eps=1e-3)
    result = diagnostic.result()
    assert result['pool_episode_counts'] == {'stratified': 2, 'natural': 1}
    assert result['groups']['all']['model']['all_channels']['raw_mse'] == pytest.approx(2 / 3)
    assert result['groups']['clean']['model']['event_region']['episodes'] == 0
    assert result['groups']['clean']['model']['event_region']['raw_mse'] is None
    assert result['natural_groups']['active']['model']['event_region']['raw_mse'] == 10000


def test_event_macro_mean_does_not_let_long_event_dominate():
    diagnostic = NarrowShiftDiagnostics()
    diagnostic.add(*episode(error=1, duration=1), eps=1e-3)
    diagnostic.add(*episode(error=3, duration=8), eps=1e-3)
    group = diagnostic.result()['groups']['active']['model']['event_region']
    assert group['raw_mse'] == 5
    assert group['element_weighted_raw_mse'] == pytest.approx(73 / 9)


def test_context_scale_is_population_std_clamped_with_epsilon():
    prediction, batch, entry = episode(error=1)
    batch.inputs.z_context[:] = 0
    diagnostic = NarrowShiftDiagnostics()
    diagnostic.add(prediction, batch, entry, eps=.5)
    assert diagnostic.result()['groups']['active']['model']['event_region']['context_normalized_mse'] == 4


def test_selection_preserves_clean_and_reports_expansion_separately():
    diagnostic = NarrowShiftDiagnostics()
    diagnostic.add(*episode(error=.5), eps=1e-3)
    diagnostic.add(*episode(error=1, family='clean'), eps=1e-3)
    result = diagnostic.result()
    clean = result['groups']['clean']['model']['all_channels']['context_normalized_mse']
    assessment = selection_assessment(result, clean)
    assert assessment['eligible_on_clean']
    assert assessment['passes_event_baselines']
    assert assessment['ready_for_expansion']
    assert assessment['candidate_selection_metric'] == result['groups']['active']['model']['event_region']['context_normalized_mse']
    rejected = selection_assessment(result, clean / 1.03)
    assert not rejected['eligible_on_clean']
    assert rejected['candidate_selection_metric'] is None
    assert not rejected['ready_for_expansion']


def selection_metrics(clean_error=1., event_error=2.):
    diagnostic = NarrowShiftDiagnostics()
    diagnostic.add(*episode(error=event_error), eps=1e-3)
    diagnostic.add(*episode(error=clean_error, family='clean'), eps=1e-3)
    return dict(synthetic=dict(narrow_shift_diagnostics=diagnostic.result()),
                selection_metric=12345.)


def controller(state=None):
    return SelectionController(dict(enabled=True, min_delta=0., patience_validations=2),
                               state=state)


def test_observer_selects_improvement_and_retains_clean_reference_on_resume():
    control = controller()
    initial = selection_metrics()
    assert observe_narrow_selection(control, initial, 0) == (True, False)
    reference = control.state['narrow_shift_reference_clean_mse']
    event_reference = control.state['narrow_shift_reference_event_region_mse']
    assert initial['narrow_shift_selection']['passes_event_baselines']
    assert not initial['narrow_shift_selection']['improves_initial_event_mse']
    assert not initial['narrow_shift_selection']['ready_for_expansion']
    assert initial['selection_metric_name'] == 'clean_constrained_event_region_context_normalized_mse'
    assert initial['selection_metric'] == initial['narrow_shift_selection']['event_region_context_normalized_mse']
    resumed = controller(state=control.state)
    improved = selection_metrics(clean_error=.9, event_error=1.)
    assert observe_narrow_selection(resumed, improved, 100) == (True, False)
    assert resumed.state['best_update'] == 100
    assert resumed.state['narrow_shift_reference_clean_mse'] == reference
    assert resumed.state['narrow_shift_reference_event_region_mse'] == event_reference
    assert improved['narrow_shift_selection']['reference_clean_context_normalized_mse'] == reference
    assert improved['narrow_shift_selection']['initial_event_region_mse'] == event_reference
    assert improved['narrow_shift_selection']['improves_initial_event_mse']
    assert improved['narrow_shift_selection']['ready_for_expansion']


def test_observer_ineligible_improvement_cannot_replace_best_or_reset_patience():
    control = controller()
    observe_narrow_selection(control, selection_metrics(), 0)
    original_best = control.state['best_metric']
    original_anchor = control.state['early_stopping_anchor']
    for update, stopped in ((100, False), (200, True)):
        metrics = selection_metrics(clean_error=1.1, event_error=.1)
        assert observe_narrow_selection(control, metrics, update) == (False, stopped)
        assert metrics['selection_metric'] < original_best
        assert not metrics['narrow_shift_selection']['eligible_on_clean']
        assert control.state['best_metric'] == original_best
        assert control.state['best_update'] == 0
        assert control.state['best_phase'] == 'initial'
        assert control.state['early_stopping_anchor'] == original_anchor
    assert control.state['validation_count'] == 3
    assert control.state['last_validation_update'] == 200
    assert control.state['early_stopping_bad_count'] == 2


def test_observer_missing_event_region_is_fatal_and_does_not_advance_controller():
    metrics = selection_metrics()
    metrics['synthetic']['narrow_shift_diagnostics']['groups']['active']['model']['event_region']['context_normalized_mse'] = None
    control = controller()
    with pytest.raises(FloatingPointError):
        observe_narrow_selection(control, metrics, 0)
    assert control.state['validation_count'] == 0


@pytest.mark.parametrize('mutation', ['wrong_shape', 'unaffected', 'clean_increment', 'non_boolean', 'bad_index'])
def test_invalid_oracle_metadata_fails_before_misleading_scores(mutation):
    prediction, batch, entry = episode()
    meta = entry['event_metadata']['narrow_shift']
    if mutation == 'wrong_shape':
        meta['event_region_mask'] = [[False]]
    elif mutation == 'unaffected':
        meta['event_region_mask'][0][0] = True
    elif mutation == 'clean_increment':
        meta['family'] = entry['event_family'] = 'clean'
    elif mutation == 'non_boolean':
        meta['event_region_mask'] = np.asarray(meta['event_region_mask'], dtype=int).tolist()
    else:
        meta['affected_channels'] = [3]
    with pytest.raises(ValueError):
        NarrowShiftDiagnostics().add(prediction, batch, entry, 1e-3)
