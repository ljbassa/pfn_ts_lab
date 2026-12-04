"""Run PFN point forecasts on the official fev-bench task splits.

fev-bench's primary SQL requires probabilistic forecasts. This adapter evaluates
only its official point metrics with fev itself, and never emits a leaderboard
score. Limited task/window selections are explicitly marked as subsets.
"""
from __future__ import annotations

import csv
import hashlib
from importlib import metadata
import json
from pathlib import Path
import time
from typing import Any, Iterable
from urllib.request import urlopen

import numpy as np
import yaml

PROTOCOL_REVISION = "89912b028f2aa051382a8b8e5068cfbff380696d"
PROTOCOL_URL = f"https://raw.githubusercontent.com/autogluon/fev/{PROTOCOL_REVISION}/benchmarks/fev_bench/tasks.yaml"
PROTOCOL_SHA256 = "c7160f61a5e1ded66a3954ef1c514d55d13be18534b34fca817356312a6520a9"


def _load_tasks() -> list[dict]:
    # Pin both the commit and the downloaded bytes: no silent protocol drift.
    with urlopen(PROTOCOL_URL, timeout=60) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != PROTOCOL_SHA256:
        raise ValueError("Downloaded fev-bench task definition has an unexpected SHA256")
    return yaml.safe_load(content)["tasks"]


def _deps():
    try:
        import fev
    except ImportError as exc:
        raise RuntimeError("fev-bench requires fev>=0.10,<0.11; install pfn-ts-lab[benchmarks]") from exc
    return fev


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(_json_safe(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _point_task(fev: Any, official_config: dict, max_windows: int | None):
    """Copy task, preserving the official first cutoff before limiting windows."""
    original = fev.Task(**official_config)
    config = original.to_dict()
    if max_windows is not None:
        config["num_windows"] = min(max_windows, original.num_windows)
    config["eval_metric"] = "MASE"
    config["extra_metrics"] = [{"name": "WAPE", "epsilon": 1.0}]
    config["quantile_levels"] = []
    return original, fev.Task(**config)


def _predict_window(forecaster: Any, task: Any, window: Any) -> dict[str, list[dict]]:
    past, future = window.get_input_data()
    columns = list(window.target_columns)
    forecasts = {column: [] for column in columns}
    for entry, future_entry in zip(past, future, strict=True):
        if entry[window.id_column] != future_entry[window.id_column]:
            raise ValueError("fev past and future item order differs")
        history = np.column_stack([np.asarray(entry[column], dtype=np.float32) for column in columns])
        past_timestamps = np.asarray(entry[window.timestamp_column])
        future_timestamps = np.asarray(future_entry[window.timestamp_column])
        if len(history) != len(past_timestamps) or len(future_timestamps) != task.horizon:
            raise ValueError("fev target and timestamp history lengths differ")
        timestamps = np.concatenate([past_timestamps, future_timestamps])
        point = np.asarray(forecaster.predict(history, task.horizon, freq=task.freq, timestamps=timestamps))
        expected = (task.horizon, len(columns))
        if point.shape != expected or not np.isfinite(point).all():
            raise ValueError(f"PFN forecast must be finite and have shape {expected}, got {point.shape}")
        for idx, column in enumerate(columns):
            forecasts[column].append({"predictions": point[:, idx].tolist()})
    return forecasts


def run_fev_bench(forecaster: Any, *, output_dir: str | Path,
                  datasets: Iterable[str] | None = None, full: bool = False,
                  max_windows: int | None = None, model_name: str = "pfn_ts_lab") -> dict:
    """Evaluate selected official tasks and windows, returning protocol metadata.

    By default, run only the first window of epf_np as a small smoke evaluation.
    With explicit dataset names, all their official windows run by default;
    ``full=True`` selects all tasks and all windows. ``max_windows`` selects a
    prefix of the original windows without moving their cutoffs. The selected
    windows always evaluate every eligible item and every target channel.
    """
    if full and datasets is not None:
        raise ValueError("full cannot be combined with a dataset subset")
    if max_windows is not None and (isinstance(max_windows, bool) or not isinstance(max_windows, int) or max_windows < 1):
        raise ValueError("max_windows must be a positive integer")
    if not full and datasets is None:
        datasets, max_windows = ("epf_np",), max_windows or 1
    names = tuple(datasets) if datasets is not None else None
    if names is not None and (not names or len(names) != len(set(names))):
        raise ValueError("Select at least one unique fev-bench dataset_config")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "protocol.json").exists() or (out / "results.csv").exists():
        raise FileExistsError(f"fev-bench output already exists: {out}; choose another output directory")
    versions = {}
    for name in ("fev", "datasets", "numpy", "pandas"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    protocol = {
        "benchmark": "fev-bench", "status": "running", "complete_benchmark": False,
        "complete_task_coverage": False,
        "leaderboard_submission_ready": False, "protocol_url": PROTOCOL_URL,
        "protocol_revision": PROTOCOL_REVISION, "protocol_sha256": PROTOCOL_SHA256,
        "dataset_provenance": "Hugging Face autogluon/fev_datasets as loaded by fev; dataset revision is not pinned",
        "requested_datasets": names, "max_windows": max_windows,
        "model": model_name, "forecaster": getattr(forecaster, "metadata", {}), "versions": versions,
        "split": "official fev-bench task windows, optionally limited to a prefix",
        "point_metrics": ["MASE", "WAPE(epsilon=1.0)"],
        "primary_metric": "SQL unavailable: PFN supplies point predictions only",
        "uncertainty_note": "No quantiles or probabilistic metrics are manufactured.",
        "covariates_note": "Known, past, and static covariates are ignored; target history and timestamps only.",
        "comparability_note": "Subset-window scores are not full task scores. All runs omit SQL and covariates; they are not official leaderboard submissions.",
        "results": [],
    }
    _write_json(out / "protocol.json", protocol)
    try:
        fev = _deps()
        configs = _load_tasks()
        protocol["official_task_count"] = len(configs)
        if names is not None:
            available = {config.get("dataset_config") for config in configs}
            missing = set(names) - available
            if missing:
                raise ValueError(f"Unknown fev-bench dataset_config: {sorted(missing)}")
            selected = [config for config in configs if config.get("dataset_config") in names]
        else:
            selected = configs
        protocol["selected_task_count"] = len(selected)
        for config in selected:
            original, task = _point_task(fev, config, max_windows)
            started = time.monotonic()
            predictions = [_predict_window(forecaster, task, window) for window in task.iter_windows()]
            elapsed = time.monotonic() - started
            # fev handles schema validation, item aggregation, scaling and windows.
            summary = task.evaluation_summary(predictions, model_name=model_name,
                                              inference_time_s=elapsed)
            # fev defaults this field to False. The backbone's pretraining
            # corpus has not been independently audited, so overlap is unknown.
            summary["trained_on_this_dataset"] = None
            summary["official_eval_metric"] = original.eval_metric
            summary["official_num_windows"] = original.num_windows
            summary["evaluated_num_windows"] = task.num_windows
            summary["complete_task_windows"] = task.num_windows == original.num_windows
            summary["target_covariates_used"] = False
            protocol["results"].append(summary)
            forecaster.verify_unchanged()
            _write_json(out / "protocol.json", protocol)
        # Keep CSV convenient for analysis; JSON also preserves nested task data.
        keys = sorted({key for row in protocol["results"] for key in row})
        with (out / "results.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=keys)
            writer.writeheader()
            for row in protocol["results"]:
                writer.writerow({key: json.dumps(value) if isinstance(value, (dict, list)) else value
                                 for key, value in _json_safe(row).items()})
        protocol["status"] = "completed"
        protocol["complete_task_coverage"] = (len(selected) == len(configs) and
                                               all(row["complete_task_windows"] for row in protocol["results"]))
        _write_json(out / "protocol.json", protocol)
        return protocol
    except Exception as exc:
        protocol["status"] = "failed"
        protocol["error"] = {"type": type(exc).__name__, "message": str(exc)}
        _write_json(out / "protocol.json", protocol)
        raise
