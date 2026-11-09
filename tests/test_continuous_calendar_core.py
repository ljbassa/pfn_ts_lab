"""Continuous calendar boundaries, bounded episode coordinates, and frontend."""
from copy import deepcopy
import math

import pandas as pd
import pytest
import torch

from pfn_ts import model as model_module
from pfn_ts.backbones.debug_ridge import DebugRidgeBackbone
from pfn_ts.data.continuous_calendar import (
    CONTINUOUS_CALENDAR_FEATURE_NAMES, assemble14, calendar_phases,
    continuous_calendar_features, normalize_running_features, pseudo_timestamps,
)
from pfn_ts.data.episodes import ForecastInputs
from pfn_ts.modules.temporal import TemporalFeatureGenerator, TimeOnlyFeatureGenerator
from pfn_ts.modules.time import ContinuousCalendarTimeFeatures, time_feature_dim, time_feature_names


def assert_pair(values, row, component, phase):
    index = ('minute', 'hour', 'day', 'week', 'month', 'year').index(component)*2
    torch.testing.assert_close(values[row, index:index+2], torch.tensor([
        math.sin(2*math.pi*phase), math.cos(2*math.pi*phase)]), atol=1e-6, rtol=1e-6)


def test_regular_running_coordinates_are_both_minus_one_to_one():
    actual = normalize_running_features(torch.arange(4), torch.arange(4, 6))
    expected = torch.tensor([-1., -.6, -.2, .2, .6, 1.])
    torch.testing.assert_close(actual, expected[:, None].expand(-1, 2), atol=1e-7, rtol=0)


def test_irregular_duplicate_and_unsorted_context_uses_positive_context_gaps():
    duplicate = normalize_running_features([0., 0., 2., 4.], [8.])
    torch.testing.assert_close(duplicate[:, 0], torch.linspace(-1, 1, 5))
    torch.testing.assert_close(duplicate[:, 1], torch.tensor([-1., -1., -.5, 0., 1.]))
    unsorted = normalize_running_features([4., 0., 2.], [8., 6.])
    torch.testing.assert_close(unsorted[:, 1], torch.tensor([0., -1., -.5, 1., .5]))
    assert torch.equal(unsorted[:, 0], duplicate[:, 0])


def test_running_normalization_is_per_episode_shift_invariant_and_not_stale():
    context = torch.tensor([[0., 1., 3.], [100., 102., 106.]], dtype=torch.float64)
    query = torch.tensor([[4., 8.], [108., 116.]], dtype=torch.float64)
    result = normalize_running_features(context, query)
    torch.testing.assert_close(result[0], result[1])
    torch.testing.assert_close(result, normalize_running_features(context+1e9, query+1e9))
    shorter = normalize_running_features(context, query[:, :1])
    assert not torch.equal(result[:, :3], shorter[:, :3])
    assert torch.equal(shorter[:, -1], torch.ones(2, 2))


def test_zero_denominator_and_singleton_are_zero_without_future_reference():
    identical = normalize_running_features([7., 7.], [7., 7.])
    assert torch.equal(identical[:, 1], torch.zeros(4))
    torch.testing.assert_close(identical[:, 0], torch.linspace(-1, 1, 4))
    assert torch.equal(normalize_running_features([7.], []), torch.zeros(1, 2))
    assert torch.equal(normalize_running_features([7.], [7.])[:, 1], torch.zeros(2))
    for context, query in (([7.], [8.]), ([7., 7.], [8.]), ([2., 1.], [3.])):
        with pytest.raises(ValueError, match='positive context'):
            normalize_running_features(context, query)


@pytest.mark.parametrize('context,query', [([], []), ([0., float('nan')], [2.]),
                                         ([0., 1.], [float('inf')])])
def test_invalid_numeric_timelines_fail_clearly(context, query):
    with pytest.raises(ValueError):
        normalize_running_features(context, query)


def test_continuous_components_include_subminute_and_real_month_year_lengths():
    dates = pd.DatetimeIndex(['2024-02-29 12:30:15', '2023-03-01 00:00:00',
                              '2024-03-01 00:00:00'])
    result = calendar_phases(dates)
    fractional_day = (12*3600+30*60+15)/86400
    assert_pair(result, 0, 'minute', 15/60)
    assert_pair(result, 0, 'hour', (30*60+15)/3600)
    assert_pair(result, 0, 'day', fractional_day)
    assert_pair(result, 0, 'week', (3+fractional_day)/7)  # Thursday, Monday=0.
    assert_pair(result, 0, 'month', (28+fractional_day)/29)
    assert_pair(result, 0, 'year', (59+fractional_day)/366)
    assert_pair(result, 1, 'year', 59/365)
    assert_pair(result, 2, 'year', 60/366)
    assert_pair(result, 2, 'month', 0)


def test_hourly_samples_retain_minute_and_hour_constant_columns():
    result = calendar_phases(pd.date_range('2024-01-01', periods=48, freq='h'))
    torch.testing.assert_close(result[:, :4], torch.tensor([0., 1., 0., 1.]).expand(48, -1))
    assert not torch.equal(result[0, 4:], result[1, 4:])
    assert torch.isfinite(result).all() and result.abs().max() <= 1


def test_nanosecond_phase_does_not_round_to_floating_unix_seconds():
    result = calendar_phases(pd.DatetimeIndex(['2024-01-01 00:00:00.000000001']))
    assert result[0, 0] > 0
    assert result[0, 0] == pytest.approx(2*math.pi*1e-9/60, rel=1e-6)


@pytest.mark.parametrize('as_list', [False, True])
def test_spring_dst_uses_local_boundaries_and_actual_elapsed_time(as_list):
    dates = pd.date_range('2024-03-10 01:30', periods=3, freq='h', tz='America/New_York')
    result = calendar_phases(list(dates) if as_list else dates)
    assert_pair(result, 0, 'hour', .5)
    assert_pair(result, 1, 'hour', .5)
    assert_pair(result, 0, 'day', 1.5/23)
    assert_pair(result, 1, 'day', 2.5/23)
    features = continuous_calendar_features(list(dates[:2]) if as_list else dates[:2], dates[2:])
    torch.testing.assert_close(features[:, 0], features[:, 1])


@pytest.mark.parametrize('as_list', [False, True])
def test_fall_dst_distinguishes_actual_day_progress_and_preserves_hour_fold(as_list):
    dates = pd.date_range('2024-11-03 00:30', periods=4, freq='h', tz='America/New_York')
    result = calendar_phases(list(dates) if as_list else dates)
    assert_pair(result, 1, 'hour', .5)
    assert_pair(result, 2, 'hour', .5)
    assert_pair(result, 1, 'day', 1.5/25)
    assert_pair(result, 2, 'day', 2.5/25)


def test_nonexistent_midnight_and_half_hour_dst_have_real_boundaries():
    santiago = pd.date_range('2024-09-08 04:30', periods=1, tz='UTC').tz_convert('America/Santiago')
    assert_pair(calendar_phases(santiago), 0, 'day', .5/23)
    lord_howe = pd.date_range('2024-04-07 00:45', periods=4, freq='30min', tz='Australia/Lord_Howe')
    result = calendar_phases(lord_howe)
    assert_pair(result, 2, 'hour', 45/90)
    assert_pair(result, 3, 'hour', 75/90)


def test_invalid_or_mixed_timezone_timestamps_are_rejected():
    for dates in (['2024-01-01', None],
                  ['2024-01-01', '2024-01-02T00:00:00+09:00'],
                  ['2024-11-03T01:30:00-04:00', '2024-11-03T01:30:00-05:00']):
        with pytest.raises(ValueError, match='timezone|missing|Invalid'):
            calendar_phases(dates)


def test_calendar_offset_pseudo_dates_use_real_months_years_and_wide_datetime_units():
    monthly = pseudo_timestamps(torch.arange(5), calendar_start='2024-01-01', freq='MS')
    features = continuous_calendar_features(monthly[:3], monthly[3:])
    assert list(monthly.day) == [1]*5
    assert not torch.equal(features[:, 0], features[:, 1])  # 31/29/31/30-day intervals.
    years = pseudo_timestamps(torch.arange(1024), calendar_start='2000-01-01', freq='YS')
    assert years[-1].year == 3023
    assert calendar_phases(years[-2:]).shape == (2, 12)
    assert continuous_calendar_features(years[:2], years[2:]).shape == (1024, 14)
    hourly = pseudo_timestamps(torch.tensor([0., .5, 2.]), calendar_start='2024-01-01')
    assert (hourly[-1]-hourly[0]).total_seconds() == 7200
    precise = pseudo_timestamps([0., 1.], calendar_start='2024-01-01 00:00:00.123456789', freq='YS')
    assert precise[0].microsecond == 123456 and precise[0].nanosecond == 789


def test_time_class_recomputes_short_horizon_running_and_keeps_calendar_columns():
    dates = pd.date_range('2024-01-01', periods=8, freq='h')
    metadata = continuous_calendar_features(dates[:4], dates[4:])[None]
    times = torch.arange(8, dtype=torch.float64)[None]
    time = ContinuousCalendarTimeFeatures()
    full = time(times[:, :4], times[:, 4:], metadata)
    short = time(times[:, :4], times[:, 4:6], metadata[:, :6])
    torch.testing.assert_close(short[..., :2], normalize_running_features(times[:, :4], times[:, 4:6]))
    assert not torch.equal(short[:, :4, :2], full[:, :4, :2])
    assert torch.equal(short[..., 2:], metadata[:, :6, 2:])
    assert torch.equal(time(times[:, :4], times[:, 4:6], short), short)


def test_frontend_uses_direct_bounded14_inputs_no_raw_layernorm_and_backward(cfg):
    cfg['module']['time_feature_mode'] = 'continuous_calendar14'
    lookback, horizon = cfg['data']['lookback'], cfg['data']['horizon']
    dates = pd.date_range('2024-02-28', periods=lookback+horizon, freq='h')
    metadata = continuous_calendar_features(dates[:lookback], dates[lookback:])[None]
    times = torch.arange(lookback+horizon, dtype=torch.float64)[None]
    inputs = ForecastInputs(torch.randn(1, lookback, 3), times[:, :lookback], times[:, lookback:],
                            metadata[:, :lookback], metadata[:, lookback:])
    model = model_module.TemporalPFN(cfg).train()
    seen = []
    handle = model.feature_generator.cross_attention.q.register_forward_pre_hook(
        lambda module, arguments: seen.append(arguments[0].detach().clone()))
    features, _, _ = model.make_features(inputs)
    handle.remove()
    assert model.feature_generator.time_embedding.in_features == 14
    assert model.feature_generator.cross_attention.q.in_features == 14
    assert torch.equal(seen[0], metadata)
    assert torch.equal(features.x_context[..., :14], metadata[:, :lookback])
    assert torch.equal(features.x_query[..., :14], metadata[:, lookback:])
    model(inputs).square().mean().backward()
    gradients = [p.grad for p in model.feature_generator.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in gradients)
    assert any(torch.count_nonzero(g) > 0 for g in gradients)
    assert model.feature_generator.cross_attention.q.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.backbone.parameters())
    time_only = TimeOnlyFeatureGenerator(cfg['module'])(inputs.z_context, inputs.t_context,
        inputs.t_query, time_features_context=inputs.time_features_context,
        time_features_query=inputs.time_features_query)
    assert torch.equal(time_only.x_context, metadata[:, :lookback])
    assert torch.equal(time_only.x_query, metadata[:, lookback:])


def test_dimension_names_and_native_fixed_metadata_count14(cfg, monkeypatch):
    cfg['module']['time_feature_mode'] = 'continuous_calendar14'
    cfg['backbone']['name'] = 'limix'
    before = deepcopy(cfg)
    received = []
    monkeypatch.setattr(model_module, 'build_backbone',
                        lambda value: (received.append(dict(value)) or DebugRidgeBackbone()))
    model_module.TemporalPFN(cfg)
    assert received[0]['fixed_input_features'] == 14
    assert cfg == before
    assert time_feature_dim(cfg['module']) == 14
    assert time_feature_names(cfg['module']) == CONTINUOUS_CALENDAR_FEATURE_NAMES
    assert len(CONTINUOUS_CALENDAR_FEATURE_NAMES) == 14
