"""TIME native tasks and origin-preserving subsets."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from pfn_ts.benchmarks import time_bench


def test_resolve_tasks_from_official_config():
    config = {"datasets": {"Global_Influenza/W": {"short": {"prediction_length": 13}},
                           "other/H": {"short": {"prediction_length": 2},
                                       "long": {"prediction_length": 8}}}}
    assert time_bench.resolve_tasks(config) == [("Global_Influenza/W", "short")]
    assert len(time_bench.resolve_tasks(config, full=True)) == 3
    with pytest.raises(ValueError, match="Unknown"):
        time_bench.resolve_tasks(config, ["etth1"])
    with pytest.raises(ValueError, match="no TIME tasks"):
        time_bench.resolve_tasks(config, ["Global_Influenza/W"], ["long"])


def test_partial_run_passes_only_observed_history_and_uses_official_metrics(tmp_path, monkeypatch):
    calls = []
    input_rows = [{"target": np.array([[1., 2., 3.], [4., 5., 6.]]), "start": 10},
                  {"target": np.array([[1., 2., 3., 7.], [4., 5., 6., 8.]]), "start": 10}]
    labels = [{"target": np.array([[20., 21.], [30., 31.]])}] * 2

    class TestData:
        input = input_rows
        def __len__(self): return 2
        def __iter__(self): return iter(zip(input_rows, labels))

    data = TestData()
    config = {"datasets": {"Global_Influenza/W": {"short": {"prediction_length": 2}}}}
    def dataset(**kwargs):
        assert kwargs["to_univariate"] is False
        assert kwargs["prediction_length"] == 2
        return SimpleNamespace(test_data=data, prediction_length=2, freq="W", windows=2)

    def metrics(prediction, truth, context, **kwargs):
        assert prediction.shape == (1, 1, 9, 2, 2)
        np.testing.assert_array_equal(truth[0, 0], labels[0]["target"])
        np.testing.assert_array_equal(context[0, 0], input_rows[0]["target"])
        assert kwargs["seasonality"] == 1
        return {"MAE": np.array([[[2., 4.]]])}

    deps = SimpleNamespace(load_dataset_config=lambda: config, Dataset=dataset,
                           get_dataset_settings=lambda *a: {"prediction_length": 2, "test_length": 4, "val_length": 0},
                           seasonality=lambda freq: 1, metrics=metrics)
    monkeypatch.setattr(time_bench, "_dependencies", lambda: deps)

    class Model:
        metadata = {"name": "example"}
        def predict(self, context, horizon, *, freq, start):
            calls.append((context.copy(), horizon, freq, start))
            return np.repeat(context[-1:], horizon, axis=0)
        def verify_unchanged(self): self.verified = True

    model = Model()
    result = time_bench.run_time_bench(model, output_dir=tmp_path, max_items=1)
    np.testing.assert_array_equal(calls[0][0], input_rows[0]["target"].T)
    assert calls[0][1:] == (2, "W", 10)
    assert result["results"][0]["metrics"]["MAE"] == 3
    assert result["results"][0]["official_forecast_instances"] == 2
    assert result["results"][0]["evaluated_forecast_instances"] == 1
    assert result["scope"] == "subset" and result["model_unchanged"]
    assert not result["leaderboard_submission_ready"]
    assert json.loads((tmp_path / "protocol.json").read_text()) == result
    assert (tmp_path / "pfn_ts_lab/Global_Influenza/W/short/subset_metrics.npz").exists()


def test_invalid_forecast_and_failed_import_are_recorded(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="finite"):
        time_bench._forecast(SimpleNamespace(predict=lambda *a, **k: np.array([[np.nan]])),
                             {"target": [1.]}, 1, "D")
    def missing(): raise RuntimeError("install official TIME")
    monkeypatch.setattr(time_bench, "_dependencies", missing)
    with pytest.raises(RuntimeError, match="official TIME"):
        time_bench.run_time_bench(object(), output_dir=tmp_path)
    assert json.loads((tmp_path / "protocol.json").read_text())["status"] == "failed"


def test_existing_result_is_not_overwritten(tmp_path):
    saved = tmp_path / "protocol.json"
    saved.write_text('{"status": "old"}')
    with pytest.raises(FileExistsError, match="already exists"):
        time_bench.run_time_bench(object(), output_dir=tmp_path)
    assert saved.read_text() == '{"status": "old"}'
