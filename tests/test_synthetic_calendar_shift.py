"""Calendar relabelling preserves stored prior values, clocks and exact cursors."""
from copy import deepcopy
import random

import numpy as np
import pandas as pd
import pytest
import torch

from pfn_ts.data.continuous_calendar import calendar_phases, assemble14
from pfn_ts.synthetic.calendar_shift import (
    CalendarShift, DEFAULT_CALENDAR_SHIFT, validate_calendar_shift,
)
from pfn_ts.synthetic.corpus import CorpusBank, ExhaustiveSampler, FixedValidation
from test_fresh_corpus import fixture_bank


SHIFT = dict(enabled=True, seed=714, start_year=2000, end_year=2035, timezone=None)


@pytest.fixture
def bank(tmp_path):
    return fixture_bank(tmp_path, 'calendar_train', length=48, channels=20,
                        correlated_count=3, independent_count=61)


def shifted(bank, **changes):
    return CorpusBank(bank.root, allow_smoke=True, calendar_shift={**SHIFT, **changes})


def metadata(batch):
    return torch.cat([batch.inputs.time_features_context, batch.inputs.time_features_query], dim=-2)


def same_values(a, b):
    for key in ('z_context', 't_context', 't_query'):
        assert torch.equal(getattr(a.inputs, key), getattr(b.inputs, key))
    assert torch.equal(a.target, b.target)
    assert torch.equal(a.origins, b.origins)
    assert torch.equal(metadata(a)[..., :2], metadata(b)[..., :2])


def same_tree(a, b):
    if isinstance(b, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(b, dict):
        assert a.keys() == b.keys()
        for key in b:
            same_tree(a[key], b[key])
    elif isinstance(b, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            same_tree(x, y)
    else:
        assert a == b


def test_defaults_disabled_and_config_is_independent():
    a = validate_calendar_shift(None)
    assert a == DEFAULT_CALENDAR_SHIFT
    a['seed'] = 12
    assert validate_calendar_shift({})['seed'] == 0
    assert DEFAULT_CALENDAR_SHIFT['seed'] == 0


@pytest.mark.parametrize('config', [
    True, [], {'enabled': 1}, {'seed': True}, {'seed': -1}, {'seed': 2**63},
    {'start_year': True}, {'start_year': 2036, 'end_year': 2035},
    {'start_year': 0}, {'end_year': 9999}, {'timezone': ''}, {'timezone': 4},
    {'timezone': 'Not/A_Real_Zone'}, {'frequency': 'D'},
])
def test_invalid_calendar_configuration_fails_explicitly(config):
    with pytest.raises(ValueError):
        validate_calendar_shift(config)


def test_hash_starts_cover_years_months_and_hours_without_global_rng():
    helper = CalendarShift(SHIFT, 'train-digest')
    before_np = np.random.get_state()
    before_torch = torch.random.get_rng_state().clone()
    before_python = random.getstate()
    keys = [dict(family='correlated', trajectory=i, noise_seed=31+i) for i in range(96)]
    starts = [helper.sample_start(key) for key in keys]
    assert starts == [helper.sample_start(key) for key in keys]
    assert all(pd.Timestamp('2000-01-01') <= t < pd.Timestamp('2036-01-01') for t in starts)
    assert all(t.minute == t.second == t.microsecond == 0 for t in starts)
    assert len({t.year for t in starts}) > 20
    assert len({t.month for t in starts}) >= 10
    assert len({t.hour for t in starts}) >= 20
    assert helper.sample_start(keys[0]) != CalendarShift(SHIFT, 'validation-digest').sample_start(keys[0])
    assert helper.sample_start(keys[0]) != CalendarShift({**SHIFT, 'seed': 715}, 'train-digest').sample_start(keys[0])
    np.testing.assert_array_equal(before_np[1], np.random.get_state()[1])
    assert before_np[2:] == np.random.get_state()[2:]
    assert torch.equal(before_torch, torch.random.get_rng_state())
    assert before_python == random.getstate()


@pytest.mark.parametrize('timezone,start,expected_hours', [
    ('America/New_York', '2024-03-10 00:00:00', [0, 1, 3, 4]),
    ('America/New_York', '2024-11-03 00:00:00', [0, 1, 1, 2]),
    ('Australia/Lord_Howe', '2024-10-06 00:00:00', None),
])
def test_timezone_dst_translation_preserves_real_hour_grid(monkeypatch, timezone, start, expected_hours):
    helper = CalendarShift({**SHIFT, 'timezone': timezone}, 'digest')
    anchor = pd.Timestamp(start, tz=timezone)
    monkeypatch.setattr(helper, 'sample_start', lambda key: anchor)
    times = torch.arange(100, 108, dtype=torch.float64)
    dates = helper.timestamps(times, {'nonce': 3})
    np.testing.assert_array_equal((dates-dates[0]).total_seconds(), np.arange(8)*3600)
    if expected_hours is not None:
        assert dates.hour[:4].tolist() == expected_hours
    features = assemble14(calendar_phases(dates), times[:4], times[4:])
    assert features.shape == (8, 14) and torch.isfinite(features).all()
    assert torch.equal(features[:, 0], features[:, 1])


def test_irregular_numeric_intervals_are_translated_without_resampling():
    helper = CalendarShift({**SHIFT, 'timezone': 'Asia/Kathmandu'}, 'digest')
    hours = torch.tensor([10., 10.25, 11., 14.5, 38.], dtype=torch.float64)
    dates = helper.timestamps(hours, {'fixed': 2})
    np.testing.assert_array_equal((dates-dates[0]).total_seconds(), (hours-hours[0]).numpy()*3600)
    assert str(dates.tz) == 'Asia/Kathmandu'
    with pytest.raises(ValueError, match='nonempty finite 1D'):
        helper.timestamps([], {})


def test_disabled_path_and_legacy_modes_keep_exact_previous_metadata(bank):
    disabled = shifted(bank, enabled=False, seed=999)
    ref = dict(family='correlated', trajectory=0, start=5, noise_seed=85)
    a, b = bank.episode(ref, 12, 8, noise=.2), disabled.episode(ref, 12, 8, noise=.2)
    same_values(a, b)
    assert torch.equal(metadata(a), metadata(b))
    assert bank.schema == disabled.schema
    assert bank.calendar_shift_identity is disabled.calendar_shift_identity is None
    state = ExhaustiveSampler(disabled, 12, 8).state_dict()
    assert 'calendar_shift' not in state
    ExhaustiveSampler(bank, 12, 8).load_state_dict(state)
    for mode in ('relative', 'running_calendar'):
        with pytest.raises(ValueError, match='continuous_calendar14'):
            CorpusBank(bank.root, allow_smoke=True, time_feature_mode=mode, calendar_shift=SHIFT)


def test_dates_change_only_calendar_columns_not_crop_noise_targets_or_rng(bank):
    augmented = shifted(bank)
    plain = ExhaustiveSampler(bank, 12, 8, stride=1, seed=18, independent_first_updates=0)
    other = ExhaustiveSampler(augmented, 12, 8, stride=1, seed=18, independent_first_updates=0)
    before_np = np.random.get_state()
    before_torch = torch.random.get_rng_state().clone()
    for update in range(9):
        a, b = plain.batch(2, update, noise=.2), other.batch(2, update, noise=.2)
        assert plain.last_refs == other.last_refs
        same_values(a, b)
        assert metadata(b).shape == (2, 20, 14)
        assert not torch.equal(metadata(a)[..., 2:], metadata(b)[..., 2:])
    other_state = other.state_dict()
    assert other_state.pop('calendar_shift') == augmented.calendar_shift_identity
    same_tree(plain.state_dict(), other_state)
    assert bank.digest == augmented.digest
    assert bank.episode(plain.last_refs[0], 12, 8).target.shape == (8, 20)
    np.testing.assert_array_equal(before_np[1], np.random.get_state()[1])
    assert before_np[2:] == np.random.get_state()[2:]
    assert torch.equal(before_torch, torch.random.get_rng_state())


def test_noise_nonce_and_explicit_override_are_deterministic_calendar_keys(bank):
    augmented = shifted(bank)
    ref = dict(family='correlated', trajectory=0, start=5, noise_seed=90)
    first = augmented.episode(ref, 12, 8, noise=0)
    again = augmented.episode(ref, 12, 8, noise=0)
    changed = augmented.episode({**ref, 'noise_seed': 91}, 12, 8, noise=0)
    override = augmented.episode({**ref, 'noise_seed': 91}, 12, 8, noise=0, noise_seed=90)
    same_values(first, changed)
    assert torch.equal(metadata(first), metadata(again))
    assert torch.equal(metadata(first), metadata(override))
    assert not torch.equal(metadata(first)[:, 2:], metadata(changed)[:, 2:])


def test_saved_sampler_recreates_dates_and_values_exactly_and_rejects_changed_policy(bank, tmp_path):
    augmented = shifted(bank)
    sampler = ExhaustiveSampler(augmented, 12, 8, seed=37, independent_first_updates=0)
    for step in range(3):
        sampler.batch(2, step, noise=.2)
    path = tmp_path/'calendar_cursor.pt'
    torch.save(sampler.state_dict(), path)
    state = torch.load(path, weights_only=True)
    resumed = ExhaustiveSampler(shifted(bank), 12, 8, seed=999, independent_first_updates=0)
    resumed.load_state_dict(state)
    for step in range(3, 12):
        a, b = sampler.batch(2, step, noise=.2), resumed.batch(2, step, noise=.2)
        same_values(a, b)
        assert torch.equal(metadata(a), metadata(b))
        assert sampler.last_refs == resumed.last_refs
    same_tree(sampler.state_dict(), resumed.state_dict())
    for changed in (bank, shifted(bank, seed=4), shifted(bank, timezone='UTC')):
        with pytest.raises(ValueError, match='calendar_shift'):
            ExhaustiveSampler(changed, 12, 8, independent_first_updates=0).load_state_dict(state)


def test_fixed_validation_dates_reproduce_independently_from_training_activity(tmp_path):
    bank = fixture_bank(tmp_path, 'calendar_val', purpose='validation', length=40,
                        channels=20, correlated_count=3, independent_count=61)
    augmented = shifted(bank)
    args = dict(num_episodes=6, seed=89, stride=1, noise=.2)
    baseline = FixedValidation.create(bank, tmp_path/'base.json', 12, 8, **args)
    fixed = FixedValidation.create(augmented, tmp_path/'shifted.json', 12, 8, **args)
    assert baseline.refs == fixed.refs
    assert fixed.manifest['calendar_shift'] == augmented.calendar_shift_identity
    assert 'calendar_shift' not in baseline.manifest
    first = list(fixed.batches(2))
    for a, b in zip(baseline.batches(2), first):
        same_values(a, b)
    augmented.episode(dict(family='correlated', trajectory=0, start=2, noise_seed=999), 12, 8, noise=.2)
    reload = FixedValidation(shifted(bank), fixed.path)
    for a, b in zip(first, reload.batches(2)):
        same_values(a, b)
        assert torch.equal(metadata(a), metadata(b))
    assert FixedValidation.create(augmented, fixed.path, 12, 8, **args).digest == fixed.digest
    with pytest.raises(ValueError, match='calendar_shift'):
        FixedValidation(shifted(bank, seed=90), fixed.path)
    with pytest.raises(ValueError, match='Immutable'):
        FixedValidation.create(shifted(bank, seed=90), fixed.path, 12, 8, **args)
