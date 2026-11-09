"""14D data integration: actual dates, crop-local running ranges and old modes."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from pfn_ts.data.calendar import running_calendar_features, synthetic_time_features
from pfn_ts.data.continuous_calendar import calendar_phases, assemble14
from pfn_ts.data.episodes import SeriesTable, EpisodeDataset, collate_episodes
from pfn_ts.modules.time import time_feature_dim
from pfn_ts.synthetic.config import load_config
from pfn_ts.synthetic.corpus import CorpusBank
from pfn_ts.synthetic.legacy.bank import SyntheticBank, BANK_FORMAT
from test_fresh_corpus import fixture_bank
from test_fresh_runner import fresh_case


ROOT = Path(__file__).parents[1]


def _irregular_table(tmp_path):
    offsets = [0, .25, 1, 2, 4, 5, 7, 8, 9, 11, 12, 15, 16, 18, 22, 24]
    dates = pd.Timestamp('2024-02-28 23:15:30+09:00') + pd.to_timedelta(offsets, unit='h')
    frame = pd.DataFrame({'date': dates, 'v': np.arange(len(dates), dtype=np.float32)})
    csv = tmp_path/'irregular.csv'
    frame.to_csv(csv, index=False)
    cfg = dict(csv_path=str(csv), columns=['v'], train_end=8, val_end=12,
               test_end=16, lookback=4, horizon=3, require_hourly=False,
               allow_context_before_split=True)
    return SeriesTable.read(cfg), dates, cfg


def test_real_dates_and_irregular_query_times_are_preserved(tmp_path):
    table, dates, _ = _irregular_table(tmp_path)
    episode = EpisodeDataset(table, 'val')[0]
    inputs = episode.inputs
    assert table.time_feature_mode == 'continuous_calendar14'
    assert table.time_features.shape == (16, 12)
    assert inputs.time_features_context.shape == (4, 14)
    assert inputs.time_features_query.shape == (3, 14)
    expected_hours = torch.tensor([4., 5., 7., 8., 9., 11., 12.], dtype=torch.float64)
    assert torch.equal(torch.cat([inputs.t_context, inputs.t_query]), expected_hours)
    metadata = torch.cat([inputs.time_features_context, inputs.time_features_query])
    torch.testing.assert_close(metadata[:,2:], calendar_phases(dates[4:11]), rtol=0, atol=0)
    assert metadata[0,0].item() == metadata[0,1].item() == -1
    assert metadata[-1,0].item() == metadata[-1,1].item() == 1
    # Uneven sampling produces a different position and elapsed coordinate.
    assert not torch.equal(metadata[:,0], metadata[:,1])
    batched = collate_episodes([episode, episode]).to('cpu')
    assert batched.inputs.time_features_query.shape == (2,3,14)


def test_calendar_metadata_does_not_depend_on_future_values(tmp_path):
    table, _, cfg = _irregular_table(tmp_path)
    first = EpisodeDataset(table, 'val')[0]
    frame = pd.read_csv(cfg['csv_path'])
    frame.loc[8:, 'v'] += 10000
    frame.to_csv(cfg['csv_path'], index=False)
    second = EpisodeDataset(SeriesTable.read(cfg), 'val')[0]
    assert not torch.equal(first.target, second.target)
    assert torch.equal(first.inputs.time_features_context, second.inputs.time_features_context)
    assert torch.equal(first.inputs.time_features_query, second.inputs.time_features_query)


def test_dst_csv_requires_named_zone_and_preserves_actual_hourly_elapsed(tmp_path):
    dates = pd.date_range('2024-11-02 20:15:30', periods=16, freq='h', tz='America/New_York')
    path = tmp_path/'dst.csv'
    pd.DataFrame({'date':dates,'v':np.arange(16)}).to_csv(path,index=False)
    cfg = dict(csv_path=str(path),columns=['v'],train_end=8,val_end=12,test_end=16,
               lookback=4,horizon=3,require_hourly=True,allow_context_before_split=True)
    with pytest.raises(ValueError,match='calendar_timezone'):
        SeriesTable.read(cfg)
    cfg['calendar_timezone'] = 'America/New_York'
    table = SeriesTable.read(cfg)
    assert torch.equal(table.hours,torch.arange(16,dtype=torch.float64))
    torch.testing.assert_close(table.time_features,calendar_phases(dates),rtol=0,atol=0)
    assert '-04:00' in table.timestamps[0] and '-05:00' in table.timestamps[-1]


@pytest.mark.parametrize('source_timezone,calendar_timezone', [
    (None, None), (None, 'America/New_York'), ('UTC', 'Asia/Seoul'),
])
def test_yearly_csv_keeps_real_dates_across_nanosecond_boundary(
        tmp_path, source_timezone, calendar_timezone):
    from pfn_ts.modules.time import ContinuousCalendarTimeFeatures

    dates = pd.date_range('2000-01-01 06:30:15', periods=1024, freq='YS',
                          unit='s', tz=source_timezone)
    path = tmp_path/'yearly.csv'
    pd.DataFrame({'date': dates, 'v': np.arange(1024)}).to_csv(path, index=False)
    cfg = dict(csv_path=str(path), columns=['v'], train_end=262, val_end=268,
               test_end=1024, lookback=4, horizon=3, require_hourly=False,
               allow_context_before_split=True, calendar_timezone=calendar_timezone)
    expected_dates = dates
    if calendar_timezone is not None:
        expected_dates = (dates.tz_localize(calendar_timezone) if dates.tz is None
                          else dates.tz_convert(calendar_timezone))
    table = SeriesTable.read(cfg)
    assert pd.Timestamp(table.timestamps[-1]).year == 3023
    assert pd.Timestamp(table.timestamps[262]).year == 2262
    expected_hours = torch.tensor(
        (expected_dates-expected_dates[0]).total_seconds().to_numpy()/3600,
        dtype=torch.float64)
    assert torch.equal(table.hours, expected_hours)
    torch.testing.assert_close(table.time_features, calendar_phases(expected_dates), rtol=0, atol=0)
    # The source clock's seconds/minutes and its timezone survive CSV parsing;
    # no synthetic midnight clock replaces any supplied future dates.
    assert table.time_features[0, 0].item() == 1.0
    for episode in (EpisodeDataset(table, 'val')[0], EpisodeDataset(table, 'test')[-1]):
        inputs, origin = episode.inputs, episode.origins.item()
        combined = torch.cat([inputs.time_features_context, inputs.time_features_query])
        actual_dates = expected_dates[origin-4:origin+3]
        torch.testing.assert_close(combined[:, 2:], calendar_phases(actual_dates), rtol=0, atol=0)
        assert torch.equal(inputs.t_query, expected_hours[origin:origin+3])
        features = ContinuousCalendarTimeFeatures()(
            inputs.t_context[None], inputs.t_query[None], combined[None])
        torch.testing.assert_close(features[0], combined, rtol=0, atol=0)
        assert combined[0, 0].item() == combined[0, 1].item() == -1
        assert combined[-1, 0].item() == combined[-1, 1].item() == 1


def test_wide_year_parser_preserves_index_and_timezone_policies():
    from pfn_ts.data.episodes import _calendar_timestamps

    values = pd.Series(['2263-01-01 00:00:00', '2264-01-01 00:00:00'],
                       index=[5, 9], name='date')
    parsed = _calendar_timestamps(values)
    assert parsed.index.equals(values.index) and parsed.name == values.name
    assert parsed.dt.year.tolist() == [2263, 2264]
    offsets = pd.Series(['2263-01-01 00:00:00-05:00', '2263-07-01 00:00:00-04:00'])
    with pytest.raises(ValueError, match='calendar_timezone'):
        _calendar_timestamps(offsets)
    parsed = _calendar_timestamps(offsets, 'America/New_York')
    assert str(parsed.dt.tz) == 'America/New_York'
    assert parsed.dt.hour.tolist() == [0, 0]
    naive = _calendar_timestamps(offsets.str.slice(0, 19), 'America/New_York')
    assert parsed.equals(naive)
    with pytest.raises(ValueError, match='naive'):
        _calendar_timestamps(pd.Series([values[5], offsets[1]]), 'America/New_York')


def test_real_explicit19_retains_full_series_running_coordinates(tmp_path):
    _, dates, cfg = _irregular_table(tmp_path)
    table = SeriesTable.read(cfg, time_feature_mode='running_calendar')
    expected = running_calendar_features(dates, elapsed_hours=table.hours)
    assert torch.equal(table.time_features, expected)
    item = EpisodeDataset(table, 'val')[0]
    assert torch.equal(item.inputs.time_features_context, expected[4:8])
    assert item.inputs.time_features_query[:,0].tolist() == [8,9,10]
    # Reading a mode never modifies the persisted data configuration.
    assert 'time_feature_mode' not in cfg


def test_corpus_crops_assemble_running_ranges_per_requested_window(tmp_path):
    bank = fixture_bank(tmp_path, 'continuous', length=40, channels=20, independent_count=61)
    assert bank.time_feature_mode == 'continuous_calendar14'
    assert bank.time_features.shape == (40,12)
    ref = dict(family='correlated', trajectory=0, start=7)
    first, longer = bank.episode(ref,8,4), bank.episode(ref,8,8)
    a = torch.cat([first.inputs.time_features_context, first.inputs.time_features_query])
    b = torch.cat([longer.inputs.time_features_context, longer.inputs.time_features_query])
    torch.testing.assert_close(a[:,2:], bank.time_features[7:19], rtol=0, atol=0)
    torch.testing.assert_close(a[:,2:], b[:12,2:], rtol=0, atol=0)
    assert not torch.equal(a[:,0], b[:12,0])
    assert a[0,0] == -1 and a[-1,0] == 1
    assert b[0,0] == -1 and b[-1,0] == 1
    assert first.inputs.t_context.tolist() == list(range(7,15))
    legacy = CorpusBank(bank.root, allow_smoke=True, time_feature_mode='running_calendar')
    legacy_item = legacy.episode(ref,8,4)
    assert legacy_item.inputs.time_features_context.shape == (8,19)
    assert legacy_item.inputs.time_features_context[:,0].tolist() == list(range(7,15))
    assert torch.equal(first.inputs.z_context, legacy_item.inputs.z_context)
    assert torch.equal(first.target, legacy_item.target)


def test_legacy_bank_keeps_fractional_elapsed_and_respects_mode(tmp_path):
    files = {}
    for split in ('train','val'):
        path = tmp_path/f'{split}.npy'
        array = np.zeros((2,24,3), dtype=np.float32)
        np.save(path,array)
        files[split] = dict(path=path.name, shape=list(array.shape),
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (tmp_path/'manifest.json').write_text(json.dumps(
        dict(format=BANK_FORMAT, files=files, prior=dict(step_hours=.25))))
    bank = SyntheticBank(tmp_path,calendar_start='2024-02-29 00:00:00')
    item = bank.batch('train',8,4,seed=4).inputs
    assert item.time_features_context.shape == (1,8,14)
    assert torch.equal(item.t_context[:,1:]-item.t_context[:,:-1],torch.full((1,7),.25,dtype=torch.float64))
    old = SyntheticBank(tmp_path,time_feature_mode='running_calendar')
    expected = synthetic_time_features(torch.arange(24,dtype=torch.float64)*.25)
    assert torch.equal(old.time_features,expected)


def test_new14_default_and_explicit_old19_preset_are_distinct():
    new = load_config(ROOT/'configs/experiment/synthetic_full40_continuous_calendar14_lr1e5.yaml')
    assert new['module']['time_feature_mode'] == 'continuous_calendar14'
    assert time_feature_dim(new['module']) == 14
    assert 14 + 4*new['data']['channels'] == 174
    assert new['training']['lr'] == 1e-5
    assert new['validation']['num_episodes'] == 256
    old = load_config(ROOT/'configs/experiment/synthetic_full40_running_calendar_100h_lr1e5.yaml')
    assert old['module']['time_feature_mode'] == 'running_calendar'
    assert time_feature_dim(old['module']) == 19


@pytest.mark.parametrize('timezone', ['not/a/timezone', 4, False])
def test_invalid_timezone_configuration_is_rejected(timezone):
    from pfn_ts.synthetic.config import validate_config
    cfg = load_config(ROOT/'configs/experiment/synthetic_full40_continuous_calendar14_lr1e5.yaml')
    cfg['data']['calendar_timezone'] = timezone
    with pytest.raises(ValueError,match='calendar_timezone'):
        validate_config(cfg)


def test_fresh14_resume_and_validation_manifest_preserve_protocol(fresh_case):
    from pfn_ts.synthetic import runner, checkpoints
    cfg, run = fresh_case
    cfg['module']['time_feature_mode'] = 'continuous_calendar14'
    cfg['training'].update(max_updates=1,val_every=1)
    runner.train(cfg,run)
    before = checkpoints.read(run/'last.pt')
    manifest = (run/'validation_episodes.json').read_bytes()
    cfg['training']['max_updates'] = 2
    runner.train(cfg,run,resume=run/'last.pt')
    after = checkpoints.read(run/'last.pt')
    assert after['global_update'] == 2
    assert after['training_schema']['time_feature_count'] == 14
    assert after['training_schema']['time_feature_mode'] == 'continuous_calendar14'
    assert after['backbone_current_digest'] == before['backbone_current_digest']
    assert (run/'validation_episodes.json').read_bytes() == manifest
    changed = deepcopy(cfg)
    changed['module']['time_feature_mode'] = 'running_calendar'
    changed['training']['max_updates'] = 3
    with pytest.raises(ValueError,match='config|protocol'):
        runner.train(changed,run,resume=run/'last.pt')
