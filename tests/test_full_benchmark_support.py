import json
import numpy as np
import pandas as pd
import pytest

from pfn_ts.benchmarks.cache import CachedForecaster


class LastValue:
    def __init__(self, identity='model-a'):
        self.metadata = {'identity': identity}
        self.calls = 0

    def predict(self, history, prediction_length, freq=None, *, timestamps=None, start=None):
        self.calls += 1
        return np.repeat(np.asarray(history)[-1:, :], prediction_length, axis=0)

    def verify_unchanged(self):
        return None


def test_cache_reuses_exact_results_after_restart_and_checks_identity(tmp_path):
    path = tmp_path / 'forecasts.sqlite'
    timestamps = pd.date_range('2020-01-01', periods=5, freq='D')
    first = LastValue()
    cache = CachedForecaster(first, path)
    pred = cache.predict(np.arange(3.)[:, None], 2, freq='D', timestamps=timestamps)
    assert first.calls == 1
    cache.close()
    second = LastValue()
    cache = CachedForecaster(second, path)
    np.testing.assert_array_equal(cache.predict(np.arange(3.)[:, None], 2, freq='D', timestamps=timestamps), pred)
    assert second.calls == 0
    cache.predict(np.arange(3.)[:, None] + 1, 2, freq='D', timestamps=timestamps)
    assert second.calls == 1
    cache.close()
    with pytest.raises(ValueError, match='metadata differs'):
        CachedForecaster(LastValue('other-model'), path)


def test_fev_dirac_uses_official_sql_and_original_cutoff(tmp_path, monkeypatch):
    pytest.importorskip('fev')
    from pfn_ts.benchmarks import fev_dirac
    path = tmp_path / 'series.parquet'
    pd.DataFrame({'id': ['a']*10, 'timestamp': pd.date_range('2020-01-01', periods=10, freq='D'),
                  'target': np.arange(10, dtype=float)}).to_parquet(path)
    config = {'dataset_path': str(path), 'dataset_config': 'fixture', 'horizon': 2,
              'num_windows': 2, 'seasonality': 1, 'target': 'target',
              'eval_metric': 'SQL', 'extra_metrics': ['MASE'], 'quantile_levels': [0.1, 0.5, 0.9]}
    # A direct parquet path uses no HF dataset config; adapt task construction
    # while preserving the official prediction/evaluation methods.
    import fev
    real_task = fev.Task
    monkeypatch.setattr(fev_dirac, '_load_tasks', lambda: [config])
    monkeypatch.setattr(fev, 'Task', lambda **kwargs: real_task(**{**kwargs, 'dataset_config': None}))
    result = fev_dirac.run_fev_dirac(LastValue(), output_dir=tmp_path/'out', datasets=['fixture'], model_name='last')
    assert result['status'] == 'completed'
    assert result['results'][0]['SQL'] == pytest.approx(1.5)
    assert result['results'][0]['MASE'] == pytest.approx(1.5)
    assert result['results'][0]['evaluated_num_windows'] == 2
    assert json.loads((tmp_path/'out'/'protocol.json').read_text())['forecast_distribution'] == 'degenerate_point_forecast'
