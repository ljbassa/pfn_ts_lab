import numpy as np
import pandas as pd
import pytest

from pfn_ts.benchmarks.predictor import (PFNForecaster, _calendar_metadata,
                                         _prepare_history, _time_coordinates, _time_data)
from pfn_ts.data.calendar import running_calendar_features
from pfn_ts.data.continuous_calendar import continuous_calendar_features
import torch


def test_missing_values_only_use_observed_context():
    history = np.array([[100], [np.nan], [2], [np.nan], [4]], dtype=np.float32)
    np.testing.assert_array_equal(_prepare_history(history, 4).ravel(), [2, 2, 2, 4])
    with pytest.raises(ValueError, match='no observed'):
        _prepare_history([[np.nan], [np.nan]], 2)
    filled = _prepare_history([[np.nan, 2], [np.nan, np.nan]], 2, all_missing='zero')
    np.testing.assert_array_equal(filled, [[0, 2], [0, 2]])


def test_real_calendar_and_context_truncation():
    tc, tq = _time_coordinates(5, 3, 2, 'D', pd.Period('2024-01-01', freq='D'), None)
    np.testing.assert_array_equal(tc, [0, 24, 48])
    np.testing.assert_array_equal(tq, [72, 96])
    tc, tq = _time_coordinates(3, 3, 1, 'M', pd.Period('2024-01', freq='M'), None)
    np.testing.assert_array_equal(tc, [0, 31*24, 60*24])
    np.testing.assert_array_equal(tq, [91*24])


def test_explicit_timestamp_alignment():
    times = pd.date_range('2024-01-01', periods=8, freq='15min')
    tc, tq = _time_coordinates(6, 3, 2, None, None, times)
    np.testing.assert_array_equal(tc, [0, .25, .5])
    np.testing.assert_array_equal(tq, [.75, 1])
    with pytest.raises(ValueError, match='timestamps must include'):
        _time_coordinates(6, 3, 2, None, None, times[:-1])


@pytest.mark.parametrize('mode', ['running_calendar', 'continuous_calendar14'])
def test_calendar_features_use_observed_dates_and_context_origin(mode):
    times = pd.date_range('2024-02-27', periods=7, freq='D')
    _, _, selected, elapsed = _time_data(5, 3, 2, None, None, times)
    context, query = _calendar_metadata(mode, selected, 5, 3, elapsed)
    if mode == 'continuous_calendar14':
        expected = continuous_calendar_features(times[2:5], times[5:])
    else:
        expected = running_calendar_features(times[2:], observation_indices=np.arange(2, 7),
                                             elapsed_hours=np.arange(2, 7) * 24)
    torch.testing.assert_close(torch.cat([context[0], query[0]]), expected)


def test_calendar_prediction_refuses_invented_start():
    forecaster = PFNForecaster.__new__(PFNForecaster)
    forecaster.time_feature_mode = 'continuous_calendar14'
    with pytest.raises(ValueError, match='actual timestamps'):
        forecaster.predict(np.arange(10), 2, freq='D')
