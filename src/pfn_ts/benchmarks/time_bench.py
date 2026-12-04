"""Adapter to the official TIME task definitions, windows and metrics.

The model produces point forecasts, so all quantiles are identical. Limited
runs preserve official forecast origins and are explicitly marked as subsets.
"""
from __future__ import annotations

import json
from importlib import metadata
from itertools import islice
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

import numpy as np

PROTOCOL_URL = "https://github.com/zqiao11/TIME"
PROTOCOL_REVISION = "8a7dd6927b5c9e661f4bb9923b0275975301922a"
DATASET_URL = "https://huggingface.co/datasets/Real-TSF/TIME"
DATASET_REVISION = "83e3d0b3be28d11c7182bffcc1892d19b36c4da1"
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
TERMS = ("short", "medium", "long")
DEFAULT_DATASET = "Global_Influenza/W"


def _dependencies() -> SimpleNamespace:
    try:
        from timebench.evaluation.data import Dataset, load_dataset_config, get_dataset_settings
        from timebench.evaluation.metrics import compute_per_window_metrics_from_quantiles
        from timebench.evaluation.saver import save_window_predictions
        from gluonts.time_feature import get_seasonality
    except ImportError as exc:
        raise RuntimeError(
            "TIME requires the official timebench package and its runtime dependencies. "
            "Install datasets, gluonts, python-dotenv, huggingface-hub and pyarrow; "
            "then run python -m pip install --no-deps "
            f"'timebench @ git+{PROTOCOL_URL}.git@{PROTOCOL_REVISION}'. "
            f"Missing import: {exc.name}"
        ) from exc
    return SimpleNamespace(Dataset=Dataset, load_dataset_config=load_dataset_config,
                           get_dataset_settings=get_dataset_settings,
                           metrics=compute_per_window_metrics_from_quantiles,
                           saver=save_window_predictions, seasonality=get_seasonality)


def resolve_tasks(config: dict, datasets: Iterable[str] | None = None,
                  terms: Iterable[str] | None = None, *, full: bool = False) -> list[tuple[str, str]]:
    available = config.get("datasets", {})
    if not available:
        raise ValueError("Official TIME dataset configuration is empty or missing")
    if full and datasets is not None:
        raise ValueError("full cannot be combined with a dataset subset")
    names = list(available) if full else list(datasets) if datasets is not None else [DEFAULT_DATASET]
    requested = list(TERMS if terms is None else terms)
    if not names or len(names) != len(set(names)):
        raise ValueError("Select one or more TIME datasets without duplicates")
    if set(names) - set(available):
        raise ValueError(f"Unknown TIME dataset names: {sorted(set(names) - set(available))}")
    if not requested or len(requested) != len(set(requested)) or set(requested) - set(TERMS):
        raise ValueError("TIME terms must be short, medium, or long without duplicates")
    tasks = [(name, term) for name in names for term in requested
             if available[name].get(term, {}).get("prediction_length") is not None]
    if not tasks:
        raise ValueError("The selected datasets have no TIME tasks for those terms")
    return tasks


def _forecast(forecaster: Any, entry: dict, horizon: int, freq: str) -> np.ndarray:
    target = np.asarray(entry["target"], dtype=np.float32)
    if target.ndim == 1:
        target = target[None, :]
    if target.ndim != 2 or target.shape[-1] == 0:
        raise ValueError("TIME context must have shape [channel, time] and be nonempty")
    point = np.asarray(forecaster.predict(target.T, horizon, freq=freq,
                                          start=entry.get("start")), dtype=np.float32)
    if point.shape != (horizon, target.shape[0]) or not np.isfinite(point).all():
        raise ValueError("PFN forecast must be finite with shape [horizon, channel]")
    # TIME saver expects [quantile, channel, horizon].
    return np.repeat(point.T[None, :, :], len(QUANTILES), axis=0)


def _subset_metrics(deps: SimpleNamespace, data: Any, forecasts: np.ndarray,
                    seasonality: int) -> dict[str, np.ndarray]:
    """Use the upstream metric function on each original instance independently."""
    collected: dict[str, list] = {}
    for (inp, label), forecast in zip(islice(data, len(forecasts)), forecasts, strict=True):
        context = np.asarray(inp["target"], dtype=float)
        truth = np.asarray(label["target"], dtype=float)
        if context.ndim == 1:
            context = context[None, :]
        if truth.ndim == 1:
            truth = truth[None, :]
        values = deps.metrics(forecast[None, None], truth[None, None],
                              context[None, None], seasonality=seasonality,
                              quantile_levels=QUANTILES)
        for key, value in values.items():
            collected.setdefault(key, []).append(np.asarray(value)[0, 0])
    return {key: np.stack(values) for key, values in collected.items()}


def _package_versions() -> dict[str, str | None]:
    versions = {}
    for name in ("timebench", "gluonts", "datasets", "numpy", "pandas", "huggingface-hub", "torch"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def run_time_bench(forecaster: Any, *, output_dir: str | Path,
                   dataset_root: str | Path | None = None,
                   datasets: Iterable[str] | None = None,
                   terms: Iterable[str] | None = None, full: bool = False,
                   max_items: int | None = None, download: bool = False,
                   revision: str = DATASET_REVISION,
                   model_name: str = "pfn_ts_lab") -> dict:
    """Evaluate official TIME instances; a limit counts forecasting instances.

    Downloaded data are pinned by default. Local datasets have unknown revision.
    Full task outputs use the native TIME saver; truncated outputs use the same
    native metric function and are marked as non-submission partial artifacts.
    """
    if max_items is not None and (isinstance(max_items, bool) or not isinstance(max_items, int) or max_items < 1):
        raise ValueError("max_items must be a positive integer")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "protocol.json").exists():
        raise FileExistsError(f"TIME result already exists: {out / 'protocol.json'}")
    root = Path(dataset_root) if dataset_root is not None else out / "data"
    record = {"benchmark": "TIME", "status": "running", "protocol_url": PROTOCOL_URL,
              "protocol_revision": PROTOCOL_REVISION, "dataset_url": DATASET_URL,
              "dataset_revision": revision if download else None,
              "dataset_root": str(root), "forecast_distribution": "degenerate_point_forecast",
              "quantile_levels": QUANTILES, "max_items": max_items,
              "leaderboard_submission_ready": False, "complete_benchmark": False,
              "model_metadata": getattr(forecaster, "metadata", None),
              "package_versions": _package_versions(),
              "model_unchanged": None, "scope": "subset", "results": []}
    _write(out / "protocol.json", record)
    try:
        deps = _dependencies()
        config = deps.load_dataset_config()
        tasks = resolve_tasks(config, datasets, terms, full=full)
        if download:
            from huggingface_hub import snapshot_download
            patterns = [f"{name}/*" for name in dict.fromkeys(name for name, _ in tasks)]
            snapshot_download(repo_id="Real-TSF/TIME", repo_type="dataset", revision=revision,
                              local_dir=str(root), allow_patterns=patterns)
        for name, term in tasks:
            settings = deps.get_dataset_settings(name, term, config)
            dataset = deps.Dataset(name=name, term=term, to_univariate=False,
                                   storage_path=root, **settings)
            data = dataset.test_data
            count = len(data)
            if count <= 0:
                raise ValueError(f"TIME task {name}/{term} has no forecast instances")
            n = min(count, max_items) if max_items is not None else count
            forecast = np.stack([_forecast(forecaster, entry, dataset.prediction_length, dataset.freq)
                                 for entry in islice(data.input, n)])
            if len(forecast) != n:
                raise ValueError("TIME input iterator ended before the advertised instance count")
            seasonality = deps.seasonality(dataset.freq)
            task_dir = out / model_name / name / term
            if n == count:
                deps.saver(dataset=dataset, fc_quantiles=forecast, ds_config=f"{name}/{term}",
                           output_base_dir=str(out / model_name), seasonality=seasonality,
                           model_hyperparams={"model": model_name,
                                              "forecast_distribution": "degenerate_point_forecast"},
                           quantile_levels=QUANTILES)
                with np.load(task_dir / "metrics.npz") as m:
                    metrics = {key: m[key] for key in m.files}
            else:
                metrics = _subset_metrics(deps, data, forecast, seasonality)
                task_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(task_dir / "subset_predictions.npz", forecasts=forecast,
                                    quantile_levels=np.asarray(QUANTILES))
                np.savez_compressed(task_dir / "subset_metrics.npz", **metrics)
            summary = {key: float(np.mean(v[np.isfinite(v)])) if np.isfinite(v).any() else None
                       for key, v in metrics.items()}
            record["results"].append({"dataset": name, "term": term,
                                      "prediction_length": dataset.prediction_length,
                                      "frequency": dataset.freq, "official_windows": dataset.windows,
                                      "official_forecast_instances": count,
                                      "evaluated_forecast_instances": n,
                                      "scope": "complete_task" if n == count else "subset",
                                      "seasonality": seasonality, "metrics": summary,
                                      "output_dir": str(task_dir)})
            _write(out / "protocol.json", record)
        record["complete_benchmark"] = bool(full and terms is None and all(
            x["scope"] == "complete_task" for x in record["results"]))
        record["scope"] = "complete_benchmark" if record["complete_benchmark"] else "subset"
        if hasattr(forecaster, "verify_unchanged"):
            forecaster.verify_unchanged()
            record["model_unchanged"] = True
        # Full task saver files exist, but point forecasts do not model uncertainty.
        record["status"] = "completed"
    except Exception as exc:
        record["status"] = "failed"
        record["error"] = {"type": type(exc).__name__, "message": str(exc)}
        _write(out / "protocol.json", record)
        raise
    _write(out / "protocol.json", record)
    return record
