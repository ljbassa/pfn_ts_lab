#!/usr/bin/env python3
"""Evaluate the official pretrained TimePFN on ETTh1/ETTh2, 96 -> 96.

From the repository root:
    CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 .venv-timepfn-eval/bin/python \
        scripts/evaluate_pretrained_timepfn.py --device cuda:0

Uses the vendored model and ETT loader without training or vendor modifications.
MAE/MSE cover all seven variables and all 2,785 stride-1 test windows. Values are
in the official train-standardized scale, not the original physical units.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
DATASETS = ("ETTh1", "ETTh2")
MODEL_CONFIG = dict(
    seq_len=96,
    label_len=48,
    pred_len=96,
    e_layers=8,
    enc_in=160,
    dec_in=160,
    c_out=160,
    d_model=1024,
    d_ff=512,
    patch_size=16,
    embed_dim=256,
    n_heads=8,
    output_attention=False,
    use_norm=True,
    class_strategy="projection",
    factor=1,
    dropout=0.1,
    activation="gelu",
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_identity(vendor):
    paths = [vendor / "run.py", vendor / "pfn_scripts/test/testPFN_models.sh"]
    for directory in ("model", "layers", "data_provider", "utils"):
        paths.extend(sorted((vendor / directory).rglob("*.py")))
    hashes = {str(path.relative_to(vendor)): sha256(path) for path in paths}
    try:
        revision = subprocess.check_output(
            ["git", "-C", str(vendor), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL, timeout=10,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        revision = None
    return {
        "directory": str(vendor),
        "git_revision": revision,
        "files_sha256": hashes,
        "combined_sha256": hashlib.sha256(
            json.dumps(hashes, sort_keys=True).encode()
        ).hexdigest(),
    }


def environment(torch, device):
    packages = {}
    for package in (
        "torch", "numpy", "pandas", "scikit-learn", "pyarrow",
        "einops", "reformer-pytorch", "positional-encodings",
    ):
        try:
            packages[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            packages[package] = None
    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": packages,
        "device": str(device),
        "cuda_runtime": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "precision": "float32",
        "autocast": False,
        "tf32": False,
        "seed": 2021,
    }


def evaluate_dataset(name, model, dataset_class, args, torch, np, device):
    data_path = args.data_dir / f"{name}.csv"
    with data_path.open(newline="") as stream:
        if next(csv.reader(stream)) != ["date", *COLUMNS]:
            raise ValueError(f"{data_path}: expected date and the seven ETT variables")
    data_hash = sha256(data_path)
    dataset = dataset_class(
        root_path=str(args.data_dir),
        data_path=data_path.name,
        flag="test",
        size=[96, 48, 96],
        features="M",
        target="OT",
        scale=True,
        timeenc=1,
        freq="h",
    )
    if len(dataset) != 2785 or dataset.data_x.shape != (2976, 7):
        raise ValueError(f"{name}: unexpected test split/window count: {len(dataset)}")
    if not np.isfinite(dataset.data_x).all():
        raise ValueError(f"{name}: nonfinite standardized input data")
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, drop_last=False,
        num_workers=0,
    )
    print(
        f"{name}: evaluating {len(dataset):,} windows, {len(loader)} batches "
        f"on {device} (96 -> 96, seven variables)",
        flush=True,
    )
    started = time.perf_counter()
    absolute_sum = squared_sum = 0.0
    n_values = n_windows = 0
    with torch.no_grad():
        for batch_index, (x, y, x_mark, y_mark) in enumerate(loader, start=1):
            x = x.to(device=device, dtype=torch.float32)
            x_mark = x_mark.to(device=device, dtype=torch.float32)
            y_mark = y_mark.to(device=device, dtype=torch.float32)
            # Only the observed final 48 points and zeros enter the decoder.
            # The future truth stays on the CPU and is used only for metrics.
            decoder = torch.cat(
                [x[:, -48:, :], torch.zeros_like(x[:, :96, :])], dim=1,
            )
            prediction = model(x, x_mark, decoder, y_mark)
            target = y[:, -96:, :].to(dtype=torch.float32)
            if prediction.shape != target.shape:
                raise RuntimeError(f"{name}: invalid prediction shape {prediction.shape}")
            prediction = prediction.detach().cpu()
            if not torch.isfinite(prediction).all():
                raise RuntimeError(f"{name}: nonfinite model predictions")
            error = prediction.double() - target.double()
            absolute_sum += error.abs().sum().item()
            squared_sum += error.square().sum().item()
            n_values += error.numel()
            n_windows += error.shape[0]
            if batch_index == 1 or batch_index % 20 == 0 or batch_index == len(loader):
                print(
                    f"  {name} batch {batch_index}/{len(loader)}: "
                    f"{n_windows:,}/{len(dataset):,} windows, "
                    f"{time.perf_counter() - started:.1f}s",
                    flush=True,
                )
    if n_windows != len(dataset) or n_values != 2785 * 96 * 7:
        raise RuntimeError(f"{name}: evaluation did not cover every test window")
    result = {
        "dataset": name,
        "mae": absolute_sum / n_values,
        "mse": squared_sum / n_values,
        "n_windows": n_windows,
        "n_values": n_values,
        "elapsed_seconds": time.perf_counter() - started,
        "data_path": str(data_path),
        "data_sha256": data_hash,
        "train_scaler_mean": dataset.scaler.mean_.tolist(),
        "train_scaler_scale": dataset.scaler.scale_.tolist(),
    }
    print(f"{name}: MAE={result['mae']:.8f}  MSE={result['mse']:.8f}", flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vendor-dir", type=Path, default=ROOT / "vendor/timepfn_pinned")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "assets/data")
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "artifacts/timepfn_pretrained_96_96",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", help="Default: cuda:0 if available, otherwise cpu")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    args.vendor_dir = args.vendor_dir.expanduser().resolve()
    args.data_dir = args.data_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    args.checkpoint = (
        args.checkpoint or args.vendor_dir / "checkpoints/TimePFN/checkpoint.pth"
    ).expanduser().resolve()
    for path in (
        args.checkpoint, args.vendor_dir / "model/TimePFN.py",
        *(args.data_dir / f"{name}.csv" for name in DATASETS),
    ):
        if not path.is_file():
            parser.error(f"Required file is missing: {path}")

    import numpy as np
    import torch

    sys.path.insert(0, str(args.vendor_dir))
    from model.TimePFN import Model
    from data_provider.data_loader import Dataset_ETT_hour

    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    random.seed(2021)
    np.random.seed(2021)
    torch.manual_seed(2021)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print(f"Loading official TimePFN checkpoint: {args.checkpoint}", flush=True)
    model = Model(SimpleNamespace(**MODEL_CONFIG)).float()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    del state
    model.to(device).eval()
    model.requires_grad_(False)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": "official pretrained TimePFN",
        "checkpoint": {
            "path": str(args.checkpoint),
            "sha256": sha256(args.checkpoint),
            "strict_load": True,
            "weights_only": True,
        },
        "source": source_identity(args.vendor_dir),
        "evaluator": {"path": str(Path(__file__).resolve()), "sha256": sha256(__file__)},
        "environment": environment(torch, device),
        "model_config": MODEL_CONFIG,
        "protocol": {
            "datasets": list(DATASETS),
            "split": "test",
            "lookback": 96,
            "horizon": 96,
            "label_len": 48,
            "features": "M",
            "columns": COLUMNS,
            "timeenc": 1,
            "freq": "h",
            "stride": 1,
            "batch_size": args.batch_size,
            "drop_last": False,
            "shuffle": False,
            "train_rows": [0, 8640],
            "validation_rows": [8640, 11520],
            "test_target_rows": [11520, 14400],
            "row_intervals": "zero-based, half-open",
            "first_forecast_origin": 11520,
            "last_forecast_origin": 14304,
            "metric_scale": "StandardScaler fitted on each dataset's train rows",
            "metric_reduction": "float64 mean over every window, horizon and variable",
            "inverse_transform": False,
            "parameter_updates": False,
            "future_truth_used_for_prediction": False,
        },
        "results": [],
    }
    for name in DATASETS:
        report["results"].append(
            evaluate_dataset(name, model, Dataset_ETT_hour, args, torch, np, device)
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    fields = ["dataset", "mae", "mse", "n_windows", "n_values", "elapsed_seconds"]
    with (args.output_dir / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report["results"])
    print(f"Saved metrics.json and metrics.csv to {args.output_dir}", flush=True)
    return report


if __name__ == "__main__":
    main()
