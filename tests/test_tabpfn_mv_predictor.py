import numpy as np
import pandas as pd
import pytest

from pfn_ts.benchmarks.tabpfn_mv_predictor import TabPFNMVForecaster
from pfn_ts.benchmarks.tabpfn_calendar_features import build_ts_features


@pytest.fixture
def local_forecast(monkeypatch):
    import os
    import sys
    if not os.environ.get('PFN_TS_TABPFN_SOURCE'):
        pytest.skip('set PFN_TS_TABPFN_SOURCE to test external implementation')
    monkeypatch.syspath_prepend(os.environ['PFN_TS_TABPFN_SOURCE'])
    import pfn_bench.forecast as forecast
    monkeypatch.setattr(forecast, 'build_ts_features', build_ts_features)
    return forecast


class CaptureBackend:
    def predict(self, x_train, y_train, x_future, categorical_indices=()):
        self.x_train = x_train
        self.y_train = y_train
        self.x_future = x_future
        self.categorical_indices = categorical_indices
        return np.zeros(len(x_future))


def test_mv_uses_recent_context_channels_and_monthly_calendar(local_forecast):
    model = TabPFNMVForecaster.__new__(TabPFNMVForecaster)
    model.context_length = 96
    model.all_missing = 'reject'
    model.backend = CaptureBackend()
    model.forecast_config = local_forecast.ForecastConfig
    model.forecast_window = local_forecast.forecast_window
    model.calls = 0
    model.initial_model_digest = "fake"
    history = np.column_stack([np.arange(100), np.arange(100) * 10.0])
    history[4, 0] = np.nan  # first selected observation is filled from observed context only
    dates = pd.date_range('2000-01-01', periods=103, freq='MS')
    pred = model.predict(history, 3, timestamps=dates)
    selected = history[-96:].copy()
    selected = pd.DataFrame(selected).ffill().bfill().to_numpy()
    np.testing.assert_allclose(pred, np.broadcast_to(selected.mean(axis=0), (3, 2)))
    assert model.backend.x_train.shape[0] == 96 * 2
    assert model.backend.x_future.shape[0] == 3 * 2
    assert model.backend.categorical_indices == [model.backend.x_train.shape[1] - 1]
    assert set(model.backend.x_train[:, -1]) == {0, 1}


def test_mv_rejects_entirely_missing_selected_channel():
    model = TabPFNMVForecaster.__new__(TabPFNMVForecaster)
    model.context_length = 3
    model.all_missing = 'reject'
    model.backend = CaptureBackend()
    model.calls = 0
    model.initial_model_digest = "fake"
    history = np.array([[1., 2.], [3., np.nan], [4., np.nan], [5., np.nan]])
    with pytest.raises(ValueError, match='no observed values'):
        model.predict(history, 2, timestamps=pd.date_range('2020-01-01', periods=6, freq='h'))
