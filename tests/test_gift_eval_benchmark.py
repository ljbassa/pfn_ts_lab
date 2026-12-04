"""Contract checks for GIFT's official evaluator and prefix-only smoke runs."""
import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

from pfn_ts.benchmarks import gift_eval


def test_official_task_selection_and_names():
    tasks = gift_eval.resolve_tasks(full=True)
    assert len(tasks) == len({task.key for task in tasks}) == 97
    assert sum(task.term == "short" for task in tasks) == 55
    by_key = {task.key: task for task in tasks}
    assert by_key["loop_seattle/5T/long"].name == "LOOP_SEATTLE/5T"
    assert by_key["kdd_cup_2018/H/medium"].name == "kdd_cup_2018_with_missing/H"
    assert by_key["bizitobs_application/10S/long"].properties == ("Web/CloudOps", "10S", 2)
    assert gift_eval.resolve_tasks()[0].key == "m4_weekly/W/short"
    with pytest.raises(ValueError, match="Unknown"):
        gift_eval.resolve_tasks(["ETTh1"])
    with pytest.raises(ValueError, match="no official tasks"):
        gift_eval.resolve_tasks(["m4_weekly"], ["long"])
    with pytest.raises(ValueError, match="cannot be combined"):
        gift_eval.resolve_tasks(["m4_weekly"], full=True)


class PointForecaster:
    def __init__(self):
        self.calls = []

    def predict(self, history, prediction_length, *, freq, start=None):
        self.calls.append((history.copy(), prediction_length, freq))
        return np.repeat(history[-1:], prediction_length, axis=0)


def test_gluonts_wrapper_receives_only_past_and_reports_degenerate_distribution():
    deps = SimpleNamespace(QuantileForecast=lambda **kw: SimpleNamespace(**kw),
                           forecast_start=lambda entry: entry["start"] + len(entry["target"]))
    forecaster = PointForecaster()
    predictor = gift_eval.GiftPFNPredictor(forecaster, 2, "W", deps)
    forecast, = predictor.predict([{"target": np.array([1., 2., 3.]), "start": 10, "item_id": "x"}])
    np.testing.assert_array_equal(forecaster.calls[0][0], np.array([[1.], [2.], [3.]]))
    assert forecast.start_date == 13
    assert forecast.forecast_keys == list(gift_eval.FORECAST_KEYS)
    assert {"0.025", "0.975", "mean", "0.5"} <= set(forecast.forecast_keys)
    np.testing.assert_array_equal(forecast.forecast_arrays, np.full((12, 2), 3.))
    assert predictor.predicted_items == 1


def test_nonfinite_prediction_is_rejected():
    model = SimpleNamespace(predict=lambda *args, **kw: np.array([[np.nan], [1.]]))
    predictor = gift_eval.GiftPFNPredictor(model, 2, "W", SimpleNamespace())
    with pytest.raises(ValueError, match="finite"):
        list(predictor.predict([{"target": [1., 2.]}]))


@pytest.mark.parametrize("target_dim", [1, 2])
def test_subset_preserves_official_origins_and_records_evaluator_contract(tmp_path, monkeypatch, target_dim):
    root = tmp_path / "data"
    (root / "m4_weekly").mkdir(parents=True)
    (root / "m4_weekly" / "state.json").write_text("{}")
    inputs = [{"target": np.arange(4 + i, dtype=float), "start": 0, "item_id": str(i)} for i in range(4)]
    labels = [{"target": np.array([100., 101.])} for _ in inputs]

    class TestData:
        input, label = inputs, labels

        def __len__(self):
            return len(inputs)

    official = TestData()
    dataset_calls, evaluator_calls = [], []

    def dataset(**kwargs):
        dataset_calls.append(kwargs)
        return SimpleNamespace(test_data=official, prediction_length=2, freq="W-SUN", windows=2, target_dim=target_dim)

    def evaluate(predictor, **kwargs):
        evaluator_calls.append(kwargs)
        forecast = list(predictor.predict(kwargs["test_data"].input))
        assert len(forecast) == len(list(kwargs["test_data"].label)) == 1
        return {name: np.array([1.]) for name in gift_eval.METRIC_NAMES}

    deps = SimpleNamespace(Dataset=dataset, evaluate_model=evaluate,
                           QuantileForecast=lambda **kw: SimpleNamespace(**kw),
                           forecast_start=lambda entry: len(entry["target"]),
                           get_seasonality=lambda freq: 1, metrics=["official metrics"])
    monkeypatch.setattr(gift_eval, "_dependencies", lambda: deps)
    model = PointForecaster()
    result = gift_eval.run_gift_eval(model, output_dir=tmp_path / "out", dataset_root=root, max_items=1)
    expected_call = {"name": "m4_weekly", "term": "short", "to_univariate": False,
                     "storage_env_var": "PFN_TS_GIFT_EVAL_ROOT"}
    assert dataset_calls == ([expected_call] if target_dim == 1 else
                             [expected_call, {**expected_call, "to_univariate": True}])
    assert evaluator_calls[0]["axis"] is None
    assert evaluator_calls[0]["mask_invalid_label"] is True
    assert evaluator_calls[0]["allow_nan_forecast"] is False
    assert evaluator_calls[0]["metrics"] == ["official metrics"]
    assert result["scope"] == "subset" and result["status"] == "completed"
    assert not result["complete_benchmark"] and not result["leaderboard_submission_ready"]
    assert result["forecast_distribution"] == "degenerate_point_forecast"
    assert result["dataset_revision"] is None
    assert result["results"][0]["official_forecast_instances"] == 4
    assert result["results"][0]["evaluated_forecast_instances"] == 1
    assert result["results"][0]["official_windows"] == 2
    assert len(official) == 4 and len(model.calls[0][0]) == 4
    with (tmp_path / "out" / "all_results.csv").open() as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == list(gift_eval.CSV_COLUMNS)
        assert len(list(reader)) == 1
    saved = json.loads((tmp_path / "out" / "protocol.json").read_text())
    assert saved == result


def test_failed_optional_import_creates_actionable_attempt_artifact(tmp_path, monkeypatch):
    def unavailable():
        raise RuntimeError("install official GIFT dependencies")
    monkeypatch.setattr(gift_eval, "_dependencies", unavailable)
    with pytest.raises(RuntimeError, match="install official"):
        gift_eval.run_gift_eval(PointForecaster(), output_dir=tmp_path)
    status = json.loads((tmp_path / "protocol.json").read_text())
    assert status["status"] == "failed"
    assert status["error"]["type"] == "RuntimeError"
    assert status["results"] == []
