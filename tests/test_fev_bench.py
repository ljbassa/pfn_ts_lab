import json

import numpy as np
import pandas as pd
import pytest

fev = pytest.importorskip("fev")

from pfn_ts.benchmarks import fev_bench


class LastValue:
    metadata = {"type": "test"}

    def __init__(self):
        self.histories = []
        self.verified = False

    def predict(self, history, prediction_length, freq=None, *, timestamps=None):
        self.histories.append((history.copy(), np.asarray(timestamps).copy(), freq))
        return np.repeat(history[-1:, :], prediction_length, axis=0)

    def verify_unchanged(self):
        self.verified = True


def test_official_split_and_point_metrics(tmp_path, monkeypatch):
    # Two channels exercise fev's multivariate format and aggregation. The
    # held-out future has values unseen by the model and the first of two
    # original windows is retained when max_windows=1.
    path = tmp_path / "series.parquet"
    pd.DataFrame({"id": ["a"] * 10, "timestamp": pd.date_range("2020-01-01", periods=10, freq="D"),
                  "a": np.arange(10, dtype=float), "b": np.arange(10, dtype=float) * 2,
                  "known": np.arange(10, dtype=float) + 100}).to_parquet(path)
    config = {"dataset_path": str(path), "horizon": 2, "num_windows": 2,
              "seasonality": 1, "target": ["a", "b"], "known_dynamic_columns": ["known"],
              "eval_metric": "SQL", "extra_metrics": ["MASE", {"name": "WAPE", "epsilon": 1.0}],
              "quantile_levels": [0.1, 0.5, 0.9]}
    monkeypatch.setattr(fev_bench, "_load_tasks", lambda: [config])
    predictor = LastValue()
    result = fev_bench.run_fev_bench(predictor, output_dir=tmp_path / "results", full=True, max_windows=1)
    score = result["results"][0]
    assert predictor.verified
    assert predictor.histories[0][0].shape == (6, 2)
    assert predictor.histories[0][0][-1].tolist() == [5.0, 10.0]
    assert len(predictor.histories[0][1]) == 8
    assert pd.Timestamp(predictor.histories[0][1][-1]) == pd.Timestamp("2020-01-08")
    assert score["MASE"] == pytest.approx(1.5)
    assert score["WAPE"] == pytest.approx(3 / 13)
    assert score["official_num_windows"] == 2
    assert score["evaluated_num_windows"] == 1
    assert score["initial_cutoff"] == -4
    assert not result["complete_benchmark"]
    assert not result["leaderboard_submission_ready"]
    assert score["trained_on_this_dataset"] is None
    assert "SQL" not in score
    assert json.loads((tmp_path / "results" / "protocol.json").read_text())["status"] == "completed"


def test_invalid_limits_and_output_reuse(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="positive integer"):
        fev_bench.run_fev_bench(LastValue(), output_dir=tmp_path, max_windows=0)
    (tmp_path / "protocol.json").write_text("{}")
    with pytest.raises(FileExistsError):
        fev_bench.run_fev_bench(LastValue(), output_dir=tmp_path)
