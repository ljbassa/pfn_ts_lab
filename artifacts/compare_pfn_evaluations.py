#!/usr/bin/env python3
"""Compare completed ETTh1/2 B2 test evaluations without changing their files.

--out is a new directory; an existing directory is never overwritten.
Positive reduction percentages mean the --after result improved on --before.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


DATASETS = ("ETTh1", "ETTh2")
PROTOCOL_KEYS = (
    "lookback", "horizon", "eval_lookback", "eval_horizon", "split", "stride",
    "batch_size", "task_chunk_size", "eval_channels", "source_hashes",
)
METRIC_KEYS = (
    "lookback", "horizon", "eval_lookback", "eval_horizon", "split", "stride",
    "batch_size", "task_chunk_size", "n_origins", "n_variables", "metric_scale",
    "target_file_sha256", "model_input_normalization", "direct_forecast",
    "autoregressive_rollout", "rolling_origin", "future_truth_used_during_forecast",
)
ARRAY_KEYS = ("target", "origins", "columns", "train_mean", "train_std")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def read_protocol(directory: Path) -> dict:
    # The evaluator writes this final file only after all datasets have finished
    # and the before/after parameter digests have passed.
    protocol = read_json(directory / "evaluation_protocol.json")
    require(protocol.get("model_state_unchanged") is True,
            f"{directory}: missing successful final model-state check")
    require(set(protocol.get("datasets", [])) == set(DATASETS),
            f"{directory}: final protocol must cover ETTh1 and ETTh2")
    require("B2" in protocol.get("variants", []) and protocol.get("split") == "test",
            f"{directory}: completed B2 test protocol required")
    require(protocol.get("target_train_statistics_used_for_metrics_only") is True,
            f"{directory}: unsupported metric normalization protocol")
    require(protocol.get("test_results_used_for_training_or_checkpoint_selection") is False,
            f"{directory}: test results were used for training or selection")
    for key in (*PROTOCOL_KEYS, "checkpoint", "checkpoint_sha256"):
        require(key in protocol, f"{directory}: protocol is missing {key}")
    return protocol


def read_result(directory: Path, dataset: str, protocol: dict) -> tuple[dict, dict]:
    location = directory / dataset / "B2_test"
    metrics = read_json(location / "metrics.json")
    require(metrics.get("dataset") == dataset and metrics.get("variant") == "B2",
            f"{location}: dataset or variant mismatch")
    for key in (*METRIC_KEYS, "mse", "mae", "checkpoint", "checkpoint_sha256",
                "phase", "selected_step"):
        require(key in metrics, f"{location}: metrics are missing {key}")
    for key in ("lookback", "horizon", "eval_lookback", "eval_horizon", "split",
                "stride", "batch_size", "task_chunk_size", "checkpoint", "checkpoint_sha256"):
        require(metrics[key] == protocol[key], f"{location}: protocol disagrees on {key}")
    require(metrics["target_file_sha256"] == protocol["source_hashes"].get(dataset),
            f"{location}: input data checksum disagrees with protocol")
    require(metrics.get("module_parameter_update_during_evaluation") is False,
            f"{location}: model parameters were updated during evaluation")
    with np.load(location / "predictions.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in (*ARRAY_KEYS, "pred")}
    expected_shape = (metrics["n_origins"], metrics["horizon"], metrics["n_variables"])
    require(all(value > 0 for value in expected_shape), f"{location}: empty evaluation")
    for key in ("pred", "target"):
        require(arrays[key].shape == expected_shape, f"{location}: invalid {key} shape")
        require(bool(np.isfinite(arrays[key]).all()), f"{location}: nonfinite {key}")
    require(arrays["origins"].shape == expected_shape[:1], f"{location}: invalid origins")
    for key in ("columns", "train_mean", "train_std"):
        require(arrays[key].shape == expected_shape[-1:], f"{location}: invalid {key}")
    require(bool(np.isfinite(arrays["train_mean"]).all()), f"{location}: nonfinite train mean")
    require(bool(np.isfinite(arrays["train_std"]).all() and (arrays["train_std"] > 0).all()),
            f"{location}: invalid train standard deviation")
    # Match engine.metrics.calculate: subtract stored float32 values first,
    # then promote the error and standard deviation to float64.
    error = (arrays["pred"] - arrays["target"]).astype(np.float64)
    error /= arrays["train_std"].astype(np.float64)[None, None, :]
    recalculated = {"mse": float(np.mean(error ** 2)), "mae": float(np.mean(np.abs(error)))}
    for key, value in recalculated.items():
        require(math.isclose(metrics[key], value, rel_tol=1e-10, abs_tol=1e-12),
                f"{location}: saved {key} does not match predictions")
    return metrics, arrays


def compare(before: Path, after: Path) -> dict:
    protocols = [read_protocol(directory) for directory in (before, after)]
    for key in PROTOCOL_KEYS:
        require(protocols[0][key] == protocols[1][key], f"Evaluation protocol differs: {key}")
    rows = []
    for dataset in DATASETS:
        results = [read_result(directory, dataset, protocol)
                   for directory, protocol in zip((before, after), protocols)]
        before_metrics, before_arrays = results[0]
        after_metrics, after_arrays = results[1]
        for key in METRIC_KEYS:
            require(before_metrics[key] == after_metrics[key], f"{dataset}: metadata differs: {key}")
        for key in ARRAY_KEYS:
            require(np.array_equal(before_arrays[key], after_arrays[key]),
                    f"{dataset}: {key} differs between evaluations")
        row = {"dataset": dataset, "context_length": before_metrics["lookback"],
               "horizon": before_metrics["horizon"], "n_origins": before_metrics["n_origins"]}
        for label, metrics in (("before", before_metrics), ("after", after_metrics)):
            for key in ("checkpoint", "checkpoint_sha256", "phase", "selected_step", "mse", "mae"):
                row[f"{label}_{key}"] = metrics[key]
        for metric in ("mse", "mae"):
            old, new = before_metrics[metric], after_metrics[metric]
            row[f"{metric}_reduction_percent"] = 100 * (old - new) / old if old else None
        rows.append(row)
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "before_directory": str(before.resolve()), "after_directory": str(after.resolve()),
        "reduction_percent_definition": "100 * (before - after) / before; positive means improvement; null if before is zero",
        "checks": {"both_final_protocols_present": True, "model_state_unchanged": True,
                   "matching_evaluation_protocol": True, "matching_targets_origins_columns_train_statistics": True,
                   "metrics_verified_from_predictions": True},
        "results": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New output directory; must not exist")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {args.out}")
    report = compare(args.before, args.after)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "comparison.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report["results"][0]))
        writer.writeheader()
        writer.writerows(report["results"])
    with (args.out / "comparison.json").open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
