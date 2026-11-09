"""Calendar boundaries, series-global coordinates, and end-to-end propagation."""
from copy import deepcopy
import math
from pathlib import Path

import pandas as pd
import pytest
import torch

from pfn_ts.data.calendar import (
    RUNNING_CALENDAR_FEATURE_NAMES, running_calendar_features, synthetic_time_features,
)
from pfn_ts.data.episodes import ForecastInputs, SeriesTable, EpisodeDataset, collate_episodes
from pfn_ts.engine.repro import state_digest
from pfn_ts.model import TemporalPFN
from pfn_ts.modules.temporal import TimeOnlyFeatureGenerator
from pfn_ts.modules.time import TimeFeatures, time_feature_dim
from pfn_ts.synthetic import checkpoints, runner
from pfn_ts.synthetic.config import load_config
from test_fresh_runner import fresh_case


ROOT = Path(__file__).parents[1]


def _column(name):
    return RUNNING_CALENDAR_FEATURE_NAMES.index(name)


def _assert_pair(features, row, component, phase):
    assert features[row, _column(component + '_sin')].item() == pytest.approx(
        math.sin(2 * math.pi * phase), abs=1e-6)
    assert features[row, _column(component + '_cos')].item() == pytest.approx(
        math.cos(2 * math.pi * phase), abs=1e-6)


def test_actual_calendar_values_and_independent_running_coordinates():
    dates = ['2024-02-28 23:59:15', '2024-02-29 00:30:15', '2024-03-01 03:30:15']
    features = running_calendar_features(dates)
    assert features.shape == (3, 19)
    assert RUNNING_CALENDAR_FEATURE_NAMES[:2] == ('t_index', 't_elapsed')
    torch.testing.assert_close(features[:, 0], torch.tensor([0., 1., 2.]))
    torch.testing.assert_close(features[:, 1], torch.tensor([0., 31/60, 27+31/60]))
    assert torch.equal(features[:, _column('year')], torch.full((3,), 2024.))
    _assert_pair(features, 1, 'second', 15/60)
    _assert_pair(features, 1, 'minute', 30/60)
    _assert_pair(features, 1, 'hour', 0)
    _assert_pair(features, 1, 'weekday', 3/7)  # Thursday, Monday=0.
    _assert_pair(features, 1, 'day_of_month', 28/29)
    _assert_pair(features, 1, 'day_of_year', 59/366)
    _assert_pair(features, 1, 'iso_week', 8/52)
    _assert_pair(features, 1, 'month', 1/12)
    _assert_pair(features, 2, 'day_of_month', 0)


def test_leap_year_and_iso_week_use_their_actual_calendar_lengths():
    features = running_calendar_features([
        '2020-12-28', '2021-01-01', '2021-01-04', '2023-03-01', '2024-03-01'])
    _assert_pair(features, 0, 'iso_week', 52/53)
    _assert_pair(features, 1, 'iso_week', 52/53)  # ISO year 2020, calendar year 2021.
    _assert_pair(features, 2, 'iso_week', 0)
    _assert_pair(features, 3, 'day_of_year', 59/365)
    _assert_pair(features, 4, 'day_of_year', 60/366)
    assert features[1, _column('year')] == 2021


def test_hourly_data_retains_constant_second_and_minute_columns():
    features = running_calendar_features(pd.date_range('2026-07-01', periods=25, freq='h'))
    for component in ('second', 'minute'):
        assert torch.equal(features[:, _column(component+'_sin')], torch.zeros(25))
        assert torch.equal(features[:, _column(component+'_cos')], torch.ones(25))
    assert torch.equal(features[:, _column('year')], torch.full((25,), 2026.))
    assert features[0, _column('hour_sin')] != features[6, _column('hour_sin')]


def test_calendar_uses_provided_local_clock_and_elapsed_uses_actual_duration():
    features = running_calendar_features([
        '2026-07-01 15:30:15+09:00', '2026-07-01 16:30:15+09:00'])
    _assert_pair(features, 0, 'hour', 15/24)
    torch.testing.assert_close(features[:, 1], torch.tensor([0., 1.]))


def test_explicit_crop_coordinates_and_quarter_hour_synthetic_timeline():
    full = synthetic_time_features(torch.arange(12, dtype=torch.float64)/4,
                                   calendar_start='2024-02-28 23:30:00')
    assert torch.equal(full[:, 0], torch.arange(12).float())
    torch.testing.assert_close(full[:, 1], torch.arange(12).float()/4)
    cropped = running_calendar_features(
        pd.date_range('2024-02-29 00:45:00', periods=3, freq='15min'),
        observation_indices=[5,6,7], elapsed_hours=[1.25,1.5,1.75])
    torch.testing.assert_close(cropped, full[5:8])
    _assert_pair(full, 5, 'day_of_month', 28/29)


@pytest.mark.parametrize('kwargs', [
    {'observation_indices': [0]}, {'observation_indices': [0, 1.5]},
    {'observation_indices': [-1, 0]}, {'elapsed_hours': [0, float('nan')]},
])
def test_invalid_running_coordinates_are_rejected(kwargs):
    with pytest.raises(ValueError):
        running_calendar_features(['2026-01-01', '2026-01-02'], **kwargs)


def test_real_csv_metadata_keeps_global_origin_and_survives_collation(cfg):
    table = SeriesTable.read(cfg['data'], time_feature_mode='running_calendar')
    dataset = EpisodeDataset(table, 'val')
    batch = collate_episodes([dataset[0], dataset[2]]).to('cpu')
    for i, offset in enumerate((0, 2)):
        origin = dataset.origins[offset]
        assert torch.equal(batch.inputs.time_features_context[i,:,0],
                           torch.arange(origin-dataset.L, origin).float())
        assert torch.equal(batch.inputs.time_features_query[i,:,0],
                           torch.arange(origin, origin+dataset.H).float())
        torch.testing.assert_close(batch.inputs.time_features_context[i,:,1],
                                   batch.inputs.t_context[i].float())
    assert torch.equal(batch.inputs.time_features_query[:,:,18],
                       torch.full((2, dataset.H), 2000.))


def test_calendar_frontend_uses_19_inputs_and_preserves_query_prefix_and_order(cfg):
    cfg['module']['time_feature_mode'] = 'running_calendar'
    table = SeriesTable.read(cfg['data'], time_feature_mode='running_calendar')
    inputs = collate_episodes([EpisodeDataset(table, 'train')[3]]).inputs
    model = TemporalPFN(cfg).eval()
    assert model.feature_generator.time_embedding.in_features == 19
    assert model.feature_generator.cross_attention.q.in_features == 19
    features, _, _ = model.make_features(inputs)
    assert features.x_context.shape[-1] == 19 + 3 * cfg['module']['features_per_variable']
    torch.testing.assert_close(features.x_context[:,:,:19], inputs.time_features_context)
    torch.testing.assert_close(features.x_query[:,:,:19], inputs.time_features_query)
    full = model(inputs)
    short = ForecastInputs(inputs.z_context, inputs.t_context, inputs.t_query[:,:2],
                           inputs.time_features_context, inputs.time_features_query[:,:2])
    torch.testing.assert_close(model(short), full[:,:2], atol=1e-4, rtol=1e-4)
    permutation = torch.tensor([5,0,3,1,4,2])
    shuffled = ForecastInputs(inputs.z_context, inputs.t_context, inputs.t_query[:,permutation],
                              inputs.time_features_context, inputs.time_features_query[:,permutation])
    torch.testing.assert_close(model(shuffled), full[:,permutation], atol=1e-4, rtol=1e-4)
    model.train()
    model(inputs).square().mean().backward()
    gradients = [p.grad for p in model.feature_generator.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)
    assert sum(float(gradient.abs().sum()) for gradient in gradients) > 0
    assert all(parameter.grad is None for parameter in model.backbone.parameters())


def test_future_values_never_determine_calendar_inputs_or_predictions(cfg):
    cfg['module']['time_feature_mode'] = 'running_calendar'
    table = SeriesTable.read(cfg['data'], time_feature_mode='running_calendar')
    dataset = EpisodeDataset(table, 'val')
    first = collate_episodes([dataset[0]])
    frame = pd.read_csv(cfg['data']['csv_path'])
    frame.loc[dataset.origins[0]:, cfg['data']['columns']] += 9999
    frame.to_csv(cfg['data']['csv_path'], index=False)
    second = collate_episodes([EpisodeDataset(SeriesTable.read(
        cfg['data'], time_feature_mode='running_calendar'), 'val')[0]])
    assert not torch.equal(first.target, second.target)
    assert torch.equal(first.inputs.time_features_context, second.inputs.time_features_context)
    assert torch.equal(first.inputs.time_features_query, second.inputs.time_features_query)
    model = TemporalPFN(cfg).eval()
    torch.testing.assert_close(model(first.inputs), model(second.inputs), atol=0, rtol=0)


@pytest.mark.parametrize('seed', [0,1,2,3])
def test_large_running_coordinates_keep_attention_and_gradients_finite(cfg, seed):
    cfg['module']['time_feature_mode'] = 'running_calendar'
    lookback, horizon = cfg['data']['lookback'], cfg['data']['horizon']
    offset = 15000
    timeline = torch.arange(offset+lookback+horizon, dtype=torch.float64)
    raw_features = synthetic_time_features(timeline)[offset:][None]
    times = timeline[offset:][None]
    torch.manual_seed(seed)
    values = torch.randn(1, lookback, 3)
    inputs = ForecastInputs(values, times[:,:lookback], times[:,lookback:],
                           raw_features[:,:lookback], raw_features[:,lookback:])
    model = TemporalPFN(cfg).train()
    query_inputs = []
    hook = model.feature_generator.cross_attention.q.register_forward_pre_hook(
        lambda module, arguments: query_inputs.append(arguments[0].detach().clone()))
    features, _, _ = model.make_features(inputs)
    hook.remove()
    # Only the learned path is normalized; all requested raw PFN columns survive.
    torch.testing.assert_close(features.x_context[:,:,:19], raw_features[:,:lookback],
                               atol=0, rtol=0)
    torch.testing.assert_close(features.x_query[:,:,:19], raw_features[:,lookback:],
                               atol=0, rtol=0)
    assert query_inputs[0].abs().max() <= math.sqrt(19) + 1e-3
    model(inputs).square().mean().backward()
    gradients = [parameter.grad for parameter in model.feature_generator.parameters()
                 if parameter.grad is not None]
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
    assert sum(float(gradient.abs().sum()) for gradient in gradients) > 0
    assert model.feature_generator.cross_attention.q.weight.grad.abs().sum() > 0


def test_calendar_mode_requires_metadata_and_time_only_retains_raw_columns(cfg):
    cfg['module']['time_feature_mode'] = 'running_calendar'
    batch = collate_episodes([EpisodeDataset(SeriesTable.read(
        cfg['data'], time_feature_mode='running_calendar'), 'train')[0]])
    generator = TimeOnlyFeatureGenerator(cfg['module'])
    result = generator(batch.inputs.z_context, batch.inputs.t_context, batch.inputs.t_query,
                       time_features_context=batch.inputs.time_features_context,
                       time_features_query=batch.inputs.time_features_query)
    torch.testing.assert_close(result.x_query, batch.inputs.time_features_query, atol=0, rtol=0)
    with pytest.raises(ValueError, match='align|features|metadata'):
        TemporalPFN(cfg)(ForecastInputs(batch.inputs.z_context,
                                       batch.inputs.t_context, batch.inputs.t_query))


def test_old_unversioned_module_still_has_original_parameters_and_outputs(cfg):
    cfg['module'].pop('time_feature_mode', None)
    torch.manual_seed(18)
    original = TemporalPFN(cfg).eval()
    explicit = deepcopy(cfg)
    explicit['module']['time_feature_mode'] = 'relative'
    torch.manual_seed(18)
    restored = TemporalPFN(explicit).eval()
    assert isinstance(original.feature_generator.time, TimeFeatures)
    assert original.state_dict().keys() == restored.state_dict().keys()
    assert state_digest(original) == state_digest(restored)
    batch = collate_episodes([EpisodeDataset(SeriesTable.read(cfg['data']), 'train')[0]])
    torch.testing.assert_close(original(batch.inputs), restored(batch.inputs), atol=0, rtol=0)


def test_production_profiles_default_to_14_and_support_explicit_legacy_overrides():
    config = load_config(ROOT/'configs/experiment/synthetic_full40_channel_96.yaml')
    assert config['module']['time_feature_mode'] == 'continuous_calendar14'
    assert time_feature_dim(config['module']) == 14
    assert 14 + 4 * config['data']['channels'] == 174
    calendar19 = load_config(ROOT/'configs/experiment/synthetic_full40_channel_96.yaml',
                            ['module.time_feature_mode=running_calendar'])
    assert time_feature_dim(calendar19['module']) == 19
    legacy = load_config(ROOT/'configs/experiment/synthetic_full40_channel_96.yaml',
                         ['module.time_feature_mode=relative'])
    assert time_feature_dim(legacy['module']) == 9


def _same_state(actual, expected):
    if isinstance(expected, torch.Tensor):
        assert torch.equal(actual, expected)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _same_state(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected):
            _same_state(left, right)
    else:
        assert actual == expected


def test_calendar_synthetic_resume_is_exact_and_rejects_changed_mapping(fresh_case):
    cfg, run = fresh_case
    cfg['module']['time_feature_mode'] = 'running_calendar'
    cfg['data']['calendar_start'] = '2024-02-28 00:00:00'
    cfg['training'].update(max_updates=1, val_every=1)
    runner.train(cfg, run)
    cfg['training']['max_updates'] = 2
    runner.train(cfg, run, resume=run/'last.pt')
    resumed = checkpoints.read(run/'last.pt')
    continuous_run = run.parent/'continuous_calendar'
    runner.train(cfg, continuous_run)
    continuous = checkpoints.read(continuous_run/'last.pt')
    for key in ('feature_state','optimizer','sampler_state','rng','selection'):
        _same_state(resumed[key], continuous[key])
    assert resumed['training_schema']['time_feature_count'] == 19
    assert resumed['training_schema']['calendar_start'] == cfg['data']['calendar_start']
    changed = deepcopy(cfg)
    changed['training']['max_updates'] = 3
    changed['data']['calendar_start'] = '2024-03-01 00:00:00'
    with pytest.raises(ValueError, match='config|protocol|identity|mapping|changed'):
        runner.train(changed, run, resume=run/'last.pt')
