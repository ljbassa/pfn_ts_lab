"""Common model selection and flat-outcome diagnostics for loss comparisons."""
import math

import pytest
import torch

from pfn_ts.data.episodes import EpisodeBatch, ForecastInputs
from pfn_ts.synthetic.event_validation import WEIGHTS
from pfn_ts.synthetic.validation import evaluate_validation, synthetic_metrics


class Predictor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cfg = {'module': {'context_std_eps': 1e-3}}

    def forward(self, inputs):
        return inputs.z_context[:, -1:, :].expand(-1, 2, -1)


class EventPanel:
    digest = 'fixed-panel'

    def __init__(self):
        self.manifest = {'episodes': [], 'channel_mix': [], 'length_pairs': []}
        # Unequal counts check family weighting is not sample-count weighting.
        for i, name in enumerate(WEIGHTS):
            self.manifest['episodes'].extend([{'family': 'correlated', 'event_family': name}] * (i + 1))

    def batches(self, batch_size=1):
        for item in self.manifest['episodes']:
            # First channel: flat context and future release. Second: flat and
            # persistent. Third: non-flat.  Same observable origin in all families.
            ctx = torch.tensor([[[10., 2., 0.], [10., 2., 2.]]])
            future = torch.tensor([[[11., 2., 3.], [11., 2., 3.]]])
            inputs = ForecastInputs(ctx, torch.tensor([[0., 1.]]), torch.tensor([[2., 3.]]))
            yield EpisodeBatch(inputs, future, torch.tensor([2]))


def test_flat_outcomes_and_common_metric_are_counted_without_affecting_legacy():
    result = synthetic_metrics(Predictor(), EventPanel(), 'cpu')
    d = result['loss_study_diagnostics']
    all_cases = d['all_families']
    assert all_cases['flat_release']['channel_episodes'] == 15
    assert all_cases['flat_persistent']['channel_episodes'] == 15
    assert all_cases['not_flat']['channel_episodes'] == 15
    assert all_cases['flat_release']['raw_mse'] == pytest.approx(1.)
    assert all_cases['flat_release']['context_normalized_mse'] == pytest.approx(1e6, rel=1e-6)
    assert all_cases['flat_release']['asinh_mse'] == pytest.approx(math.asinh(1000.) ** 2, rel=1e-6)
    assert all_cases['flat_release']['asinh_pinball_0_5'] == pytest.approx(0.5 * math.asinh(1000.), rel=1e-6)
    assert all_cases['flat_persistent']['raw_mse'] == 0
    assert result['overall'] == pytest.approx((1e6 + 0 + 1) / 3, rel=1e-6)
    expected = (math.asinh(1000.) ** 2 + 0 + (math.asinh(1.) - math.asinh(2.)) ** 2) / 3
    assert d['selection_asinh_mse'] == pytest.approx(expected, rel=1e-6)
    assert set(d['selection_asinh_mse_event_families']) == set(WEIGHTS)


def test_common_asinh_selection_is_optional_and_does_not_overwrite_legacy_score():
    cfg = {'run': {'device': 'cpu'}, 'strict_synthetic': True,
           'validation': {'mode': 'synthetic', 'selection_source': 'synthetic'}}
    legacy = evaluate_validation(Predictor(), cfg, EventPanel())
    assert legacy['selection_metric'] == legacy['synthetic']['overall']
    cfg['validation']['metric'] = 'asinh_mse'
    selected = evaluate_validation(Predictor(), cfg, EventPanel())
    assert selected['selection_metric'] == selected['synthetic']['loss_study_diagnostics']['selection_asinh_mse']
    assert selected['synthetic']['overall'] == legacy['synthetic']['overall']
    assert selected['selection_metric_name'] == 'asinh_mse'
    cfg['validation']['mode'] = 'none'
    with pytest.raises(ValueError, match='validation.metric'):
        evaluate_validation(Predictor(), cfg, EventPanel())
