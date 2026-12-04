"""Evaluate PFN forecasts with the official GIFT-Eval splits and GluonTS metrics.

The manifest follows SalesforceAIResearch/gift-eval at ``PROTOCOL_REVISION``.
Optional imports are deliberately lazy so the base ETTh workflow needs no GIFT
dependencies. A limited run retains the official forecast origins, but is never
reported as a complete benchmark or a leaderboard submission.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from importlib import metadata
from itertools import islice
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

import numpy as np


PROTOCOL_URL = "https://github.com/SalesforceAIResearch/gift-eval"
PROTOCOL_REVISION = "40124b11a577684c4dc9293cc00dbd5265d9d0a1"
DATASET_REVISION = "30841734ac5cfddbd0c3bad6d09d2b6b32becbb0"

SHORT_DATASETS = tuple("""
m4_yearly m4_quarterly m4_monthly m4_weekly m4_daily m4_hourly
electricity/15T electricity/H electricity/D electricity/W
solar/10T solar/H solar/D solar/W hospital covid_deaths
us_births/D us_births/M us_births/W saugeenday/D saugeenday/M saugeenday/W
temperature_rain_with_missing kdd_cup_2018_with_missing/H
kdd_cup_2018_with_missing/D car_parts_with_missing restaurant
hierarchical_sales/D hierarchical_sales/W LOOP_SEATTLE/5T LOOP_SEATTLE/H
LOOP_SEATTLE/D SZ_TAXI/15T SZ_TAXI/H M_DENSE/H M_DENSE/D
ett1/15T ett1/H ett1/D ett1/W ett2/15T ett2/H ett2/D ett2/W
jena_weather/10T jena_weather/H jena_weather/D
bitbrains_fast_storage/5T bitbrains_fast_storage/H bitbrains_rnd/5T
bitbrains_rnd/H bizitobs_application bizitobs_service bizitobs_l2c/5T bizitobs_l2c/H
""".split())
MEDIUM_LONG_DATASETS = frozenset("""
electricity/15T electricity/H solar/10T solar/H kdd_cup_2018_with_missing/H
LOOP_SEATTLE/5T LOOP_SEATTLE/H SZ_TAXI/15T M_DENSE/H
ett1/15T ett1/H ett2/15T ett2/H jena_weather/10T jena_weather/H
bitbrains_fast_storage/5T bitbrains_rnd/5T bizitobs_application
bizitobs_service bizitobs_l2c/5T bizitobs_l2c/H
""".split())

# domain, default frequency, original number of variates; these are the official
# notebooks/dataset_properties.json values, before channel-independent expansion.
DATASET_PROPERTIES = {
    "m4_yearly": ("Econ/Fin", "A", 1),
    "m4_quarterly": ("Econ/Fin", "Q", 1),
    "m4_monthly": ("Econ/Fin", "M", 1),
    "m4_weekly": ("Econ/Fin", "W", 1),
    "m4_daily": ("Econ/Fin", "D", 1),
    "m4_hourly": ("Econ/Fin", "H", 1),
    "electricity": ("Energy", "W", 1),
    "ett1": ("Energy", "W", 7), "ett2": ("Energy", "W", 7),
    "solar": ("Energy", "W", 1), "hospital": ("Healthcare", "M", 1),
    "covid_deaths": ("Healthcare", "D", 1),
    "us_births": ("Healthcare", "M", 1),
    "saugeen": ("Nature", "M", 1),
    "temperature_rain": ("Nature", "D", 1),
    "kdd_cup_2018": ("Nature", "D", 1),
    "jena_weather": ("Nature", "D", 21),
    "car_parts": ("Sales", "M", 1), "restaurant": ("Sales", "D", 1),
    "hierarchical_sales": ("Sales", "W-WED", 1),
    "loop_seattle": ("Transport", "D", 1),
    "sz_taxi": ("Transport", "H", 1), "m_dense": ("Transport", "D", 1),
    "bitbrains_fast_storage": ("Web/CloudOps", "H", 2),
    "bitbrains_rnd": ("Web/CloudOps", "H", 2),
    "bizitobs_application": ("Web/CloudOps", "10S", 2),
    "bizitobs_service": ("Web/CloudOps", "10S", 2),
    "bizitobs_l2c": ("Web/CloudOps", "H", 7),
}
PRETTY_NAMES = {
    "saugeenday": "saugeen",
    "temperature_rain_with_missing": "temperature_rain",
    "kdd_cup_2018_with_missing": "kdd_cup_2018",
    "car_parts_with_missing": "car_parts",
}
METRIC_NAMES = (
    "MSE[mean]", "MSE[0.5]", "MAE[0.5]", "MASE[0.5]", "MAPE[0.5]",
    "sMAPE[0.5]", "MSIS", "RMSE[mean]", "NRMSE[mean]", "ND[0.5]",
    "mean_weighted_sum_quantile_loss",
)
CSV_COLUMNS = ("dataset", "model", *(f"eval_metrics/{m}" for m in METRIC_NAMES),
               "domain", "num_variates")
QUANTILE_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
# MSIS(alpha=.05) additionally requests the endpoints of the 95% interval.
FORECAST_KEYS = ("mean", "0.025", *(str(q) for q in QUANTILE_LEVELS), "0.975")


@dataclass(frozen=True)
class GiftTask:
    name: str
    term: str

    @property
    def key(self) -> str:
        base, _, freq = self.name.partition("/")
        base = PRETTY_NAMES.get(base.lower(), base.lower())
        return f"{base}/{freq or DATASET_PROPERTIES[base][1]}/{self.term}"

    @property
    def properties(self) -> tuple[str, str, int]:
        base = self.name.split("/")[0].lower()
        return DATASET_PROPERTIES[PRETTY_NAMES.get(base, base)]


def resolve_tasks(datasets: Iterable[str] | None = None,
                  terms: Iterable[str] = ("short",), *, full: bool = False) -> list[GiftTask]:
    """Resolve official dataset identifiers without inventing unsupported tasks."""
    if full:
        if datasets:
            raise ValueError("--full cannot be combined with a dataset subset")
        names, selected_terms = SHORT_DATASETS, ("short", "medium", "long")
    else:
        names = tuple(datasets) if datasets is not None else ("m4_weekly",)
        selected_terms = tuple(terms)
    if not names or len(set(names)) != len(names):
        raise ValueError("Choose at least one GIFT-Eval dataset, without duplicates")
    unknown = set(names) - set(SHORT_DATASETS)
    if unknown:
        raise ValueError(f"Unknown GIFT-Eval dataset names: {sorted(unknown)}")
    if (not selected_terms or len(set(selected_terms)) != len(selected_terms)
            or set(selected_terms) - {"short", "medium", "long"}):
        raise ValueError("GIFT-Eval terms must be short, medium and/or long without duplicates")
    tasks = [GiftTask(name, term) for name in names for term in selected_terms
             if term == "short" or name in MEDIUM_LONG_DATASETS]
    if not tasks:
        raise ValueError("The selected datasets have no official tasks for those terms")
    return tasks


def _dependencies() -> SimpleNamespace:
    try:
        from gift_eval.data import Dataset
        from gluonts import ev
        from gluonts.dataset.util import forecast_start
        from gluonts.model import evaluate_model
        from gluonts.model.forecast import QuantileForecast
        from gluonts.time_feature import get_seasonality
    except ImportError as exc:
        raise RuntimeError(
            "GIFT-Eval requires its official package and GluonTS. In the benchmark "
            "environment install pfn-ts-lab[benchmarks], then install the official "
            "package without its legacy NumPy pins: python -m pip install --no-deps "
            f"'salesforce-gift-eval @ git+{PROTOCOL_URL}.git@{PROTOCOL_REVISION}'. "
            f"Missing import: {exc.name}"
        ) from exc
    metric_module = ev.metrics
    metrics = [metric_module.MSE(forecast_type="mean"),
               metric_module.MSE(forecast_type=0.5)]
    metrics.extend(getattr(metric_module, name)() for name in
                   ("MAE", "MASE", "MAPE", "SMAPE", "MSIS", "RMSE", "NRMSE", "ND"))
    metrics.append(metric_module.MeanWeightedSumQuantileLoss(quantile_levels=QUANTILE_LEVELS))
    return SimpleNamespace(Dataset=Dataset, evaluate_model=evaluate_model,
                           QuantileForecast=QuantileForecast, forecast_start=forecast_start,
                           get_seasonality=get_seasonality, metrics=metrics)


class _LimitedTestData:
    """Reiterable prefix of official instances, preserving input/label alignment."""
    def __init__(self, test_data: Any, limit: int):
        self.test_data, self.limit = test_data, limit

    @property
    def input(self):
        return _Prefix(self.test_data.input, self.limit)

    @property
    def label(self):
        return _Prefix(self.test_data.label, self.limit)

    def __len__(self):
        return min(self.limit, len(self.test_data))


class _Prefix:
    def __init__(self, source: Iterable, limit: int):
        self.source, self.limit = source, limit

    def __iter__(self):
        return islice(self.source, self.limit)

    def __len__(self):
        return min(self.limit, len(self.source))


class GiftPFNPredictor:
    """A GluonTS predictor exposing the PFN point forecast as a Dirac distribution.

    There is no fitted uncertainty model. Every reported quantile equals the
    point forecast, including the MSIS interval endpoints. This keeps the official
    scoring functions applicable without estimating uncertainty on test labels.
    """
    def __init__(self, forecaster: Any, prediction_length: int, freq: str,
                 dependencies: SimpleNamespace | None = None):
        self.forecaster = forecaster
        self.prediction_length = prediction_length
        self.freq = freq
        self.dependencies = dependencies or _dependencies()
        self.predicted_items = 0

    def predict(self, dataset, **kwargs):
        for entry in dataset:
            history = np.asarray(entry["target"], dtype=np.float32)
            if history.ndim != 1:
                raise ValueError("GIFT adapter requires the official to_univariate=True transform")
            point = np.asarray(self.forecaster.predict(
                history[:, None], self.prediction_length, freq=self.freq,
                start=entry.get("start"),
            ), dtype=np.float32)
            if point.shape == (self.prediction_length, 1):
                point = point[:, 0]
            if point.shape != (self.prediction_length,) or not np.isfinite(point).all():
                raise ValueError("PFN forecast must be finite and match the official prediction length")
            self.predicted_items += 1
            yield self.dependencies.QuantileForecast(
                forecast_arrays=np.repeat(point[None, :], len(FORECAST_KEYS), axis=0),
                forecast_keys=list(FORECAST_KEYS),
                start_date=self.dependencies.forecast_start(entry),
                item_id=entry.get("item_id"),
            )


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _package_versions() -> dict[str, str | None]:
    result = {}
    for name in ("salesforce-gift-eval", "gluonts", "datasets", "numpy", "pandas"):
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result[name] = None
    return result


def run_gift_eval(forecaster: Any, *, output_dir: str | Path,
                  dataset_root: str | Path | None = None,
                  datasets: Iterable[str] | None = None,
                  terms: Iterable[str] = ("short",), full: bool = False,
                  max_items: int | None = None, batch_size: int = 32,
                  download: bool = False, revision: str = DATASET_REVISION,
                  model_name: str = "pfn_ts_lab") -> dict:
    """Run official evaluation, writing CSV plus an explicit protocol/status file.

    ``max_items`` limits *forecast instances* after the official split, including
    channel expansion and rolling windows. It never changes the test boundary.
    ``full=True`` selects all 97 tasks; a limit still makes that run partial.
    """
    tasks = resolve_tasks(datasets, terms, full=full)
    for label, value in (("batch_size", batch_size), ("max_items", max_items)):
        if ((label == "batch_size" or value is not None)
                and (isinstance(value, bool) or not isinstance(value, int) or value < 1)):
            raise ValueError(f"{label} must be a positive integer")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "all_results.csv").exists() or (out / "protocol.json").exists():
        raise FileExistsError(f"GIFT-Eval output already exists: {out}; choose another output directory")
    root = Path(dataset_root or os.environ.get("GIFT_EVAL", "assets/benchmarks/gift-eval")).resolve()
    complete_requested = len(tasks) == 97 and max_items is None
    protocol = {
        "benchmark": "GIFT-Eval", "status": "running",
        "scope": "full" if complete_requested else "subset",
        "complete_benchmark": False, "leaderboard_submission_ready": False,
        "protocol_url": PROTOCOL_URL, "protocol_revision": PROTOCOL_REVISION,
        "dataset_repository": "Salesforce/GiftEval",
        "dataset_revision": revision if download else None,
        "requested_dataset_revision": revision,
        "dataset_provenance": "huggingface_revision_download" if download else "local_data_unverified_revision",
        "dataset_root": str(root), "requested_tasks": [task.key for task in tasks],
        "official_task_count": 97, "max_forecast_instances_per_task": max_items,
        "split": "official gift_eval.data.Dataset.test_data rolling windows",
        "to_univariate": "only when target_dim > 1", "axis": None, "mask_invalid_label": True,
        "allow_nan_forecast": False, "metrics": list(METRIC_NAMES),
        "forecast_distribution": "degenerate_point_forecast",
        "uncertainty_note": "All quantiles equal the PFN point forecast; no calibrated uncertainty model.",
        "quantile_levels": list(QUANTILE_LEVELS), "msis_alpha": 0.05,
        "model": model_name, "versions": _package_versions(), "results": [],
        "forecaster": getattr(forecaster, "metadata", {}),
    }
    _write_json(out / "protocol.json", protocol)
    try:
        deps = _dependencies()
        if download:
            try:
                from huggingface_hub import snapshot_download
            except ImportError as exc:
                raise RuntimeError("GIFT-Eval download requires huggingface-hub; install pfn-ts-lab[benchmarks]") from exc
            snapshot_download(
                repo_id="Salesforce/GiftEval", repo_type="dataset", revision=revision,
                local_dir=str(root), allow_patterns=[f"{name}/**" for name in dict.fromkeys(t.name for t in tasks)],
            )
        missing = [task.name for task in tasks if not (root / task.name / "state.json").is_file()]
        if missing:
            raise FileNotFoundError(
                f"GIFT-Eval datasets missing under {root}: {sorted(set(missing))}. "
                "Use --download or download Salesforce/GiftEval to --dataset-root."
            )
        env_key = "PFN_TS_GIFT_EVAL_ROOT"
        old_root = os.environ.get(env_key)
        os.environ[env_key] = str(root)
        try:
            with (out / "all_results.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
                writer.writeheader()
                for task in tasks:
                    # The upstream transform iterates the leading target axis and
                    # must only be used on multivariate series. Applying it to a
                    # univariate dataset turns each timestep into a separate item.
                    dataset = deps.Dataset(name=task.name, term=task.term, to_univariate=False,
                                           storage_env_var=env_key)
                    if dataset.target_dim > 1:
                        dataset = deps.Dataset(name=task.name, term=task.term, to_univariate=True,
                                               storage_env_var=env_key)
                    test_data = dataset.test_data
                    official_instances = len(test_data)
                    if max_items is not None:
                        test_data = _LimitedTestData(test_data, max_items)
                    predictor = GiftPFNPredictor(forecaster, dataset.prediction_length, dataset.freq, deps)
                    seasonality = deps.get_seasonality(dataset.freq)
                    result = deps.evaluate_model(
                        predictor, test_data=test_data, metrics=deps.metrics,
                        batch_size=batch_size, axis=None, mask_invalid_label=True,
                        allow_nan_forecast=False, seasonality=seasonality,
                    )
                    metric_values = {name: float(np.asarray(result[name]).reshape(-1)[0]) for name in METRIC_NAMES}
                    domain, _, num_variates = task.properties
                    row = {"dataset": task.key, "model": model_name,
                           **{f"eval_metrics/{key}": value for key, value in metric_values.items()},
                           "domain": domain, "num_variates": num_variates}
                    writer.writerow(row)
                    handle.flush()
                    protocol["results"].append({
                        "dataset": task.key, "prediction_length": dataset.prediction_length,
                        "frequency": dataset.freq, "seasonality": seasonality,
                        "official_windows": dataset.windows,
                        "official_forecast_instances": official_instances,
                        "evaluated_forecast_instances": predictor.predicted_items,
                        "complete_task": predictor.predicted_items == official_instances,
                        "metrics": {key: value if np.isfinite(value) else None for key, value in metric_values.items()},
                        "nonfinite_metrics": [key for key, value in metric_values.items() if not np.isfinite(value)],
                    })
                    _write_json(out / "protocol.json", protocol)
        finally:
            if old_root is None:
                os.environ.pop(env_key, None)
            else:
                os.environ[env_key] = old_root
        protocol["status"] = "completed"
        protocol["complete_benchmark"] = complete_requested and all(row["complete_task"] for row in protocol["results"])
        # No unsupported declaration about training leakage or model provenance is
        # inferred; publishing still needs the official submission config/review.
        _write_json(out / "protocol.json", protocol)
        return protocol
    except Exception as exc:
        protocol["status"] = "failed"
        protocol["error"] = {"type": type(exc).__name__, "message": str(exc)}
        _write_json(out / "protocol.json", protocol)
        raise
