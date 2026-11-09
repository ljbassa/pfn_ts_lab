#!/usr/bin/env python3
"""Audit exact synthetic training equivalence and measure target parallelism.

Run from the repository root, with the normal LimiX training environment::

    python scripts/benchmark_target_parallel.py --devices cuda:4 cuda:6 \
        --steps 3 --warmup 1 --out artifacts/target_parallel_gpu4_gpu6.json

The default retains the fixed full160 audit. For an existing length-mixture run,
select its configuration with --config; its length/channel sampler and cosine
schedule are preserved.

--devices accepts one or more explicit CUDA devices. One device audits ordinary
single-device placement; multiple devices also require measured acceleration.

Every pair starts from identical feature-generator, AdamW and RNG snapshots and
uses the same frozen, actual-corpus episodes. The single-GPU result supplies the
next pair's starting state, so this checks a multi-update training trajectory.
No training run or checkpoint is modified. Exact equality is always required;
the speed gate applies to configurations with more than one device. Failures are
written to JSON and produce a nonzero exit status.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback
from zoneinfo import ZoneInfo

# Every process uses the same explicit CPU-thread budget. Set these before torch
# is imported, so spawned target workers inherit the benchmark's settings.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pfn_ts.engine.checkpoints import capture_rng, cpu_state, restore_rng
from pfn_ts.data.calendar import DEFAULT_CALENDAR_START
from pfn_ts.engine.repro import (
    atomic_json, environment_info, python_source_digest, seed_all, sha256_file,
    state_digest,
)
from pfn_ts.model import TemporalPFN
from pfn_ts.synthetic.config import load_config
from pfn_ts.synthetic.corpus import CorpusBank, ExhaustiveSampler
from pfn_ts.synthetic.lengths import LengthMixtureSampler, resolve_length_pairs
from pfn_ts.synthetic.mixed import MixedChannelSampler
from pfn_ts.synthetic.optimization import full_target_backward
from pfn_ts.synthetic.schedules import restore_scheduler


def _cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_copy(item) for item in value)
    return deepcopy(value)


def _tensor_digest(tensors):
    digest = hashlib.sha256()
    for name, tensor in tensors.items():
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _compare(reference, actual):
    """Compare all state leaves exactly; tolerances never decide acceptance."""
    differences = []
    counts = {"tensor_leaves": 0, "scalar_leaves": 0, "unequal_leaves": 0}
    maxima = {"max_absolute_difference": 0.0,
              "max_symmetric_relative_difference": 0.0}

    def mismatch(path, detail):
        counts["unequal_leaves"] += 1
        if len(differences) < 20:
            differences.append({"path": path, **detail})

    def visit(left, right, path):
        if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
            counts["tensor_leaves"] += 1
            if left.dtype != right.dtype or left.shape != right.shape:
                mismatch(path, {"reference_shape": list(left.shape),
                                "actual_shape": list(right.shape),
                                "reference_dtype": str(left.dtype),
                                "actual_dtype": str(right.dtype)})
            elif not torch.equal(left, right):
                error = (left.double() - right.double()).abs()
                magnitude = torch.maximum(left.double().abs(), right.double().abs())
                absolute = float(error.max()) if error.numel() else 0.0
                relative = float((error / magnitude.clamp_min(
                    torch.finfo(torch.float64).tiny)).max()) if error.numel() else 0.0
                maxima["max_absolute_difference"] = max(
                    maxima["max_absolute_difference"], absolute)
                maxima["max_symmetric_relative_difference"] = max(
                    maxima["max_symmetric_relative_difference"], relative)
                mismatch(path, {"max_absolute_difference": absolute,
                                "max_symmetric_relative_difference": relative,
                                "unequal_elements": int((left != right).sum())})
        elif isinstance(left, dict) and isinstance(right, dict):
            if left.keys() != right.keys():
                mismatch(path, {"reason": "dictionary keys differ"})
            for key in left.keys() & right.keys():
                visit(left[key], right[key], f"{path}.{key}")
        elif isinstance(left, (tuple, list)) and isinstance(right, type(left)):
            if len(left) != len(right):
                mismatch(path, {"reason": "sequence lengths differ"})
            for index, (a, b) in enumerate(zip(left, right)):
                visit(a, b, f"{path}[{index}]")
        else:
            counts["scalar_leaves"] += 1
            if type(left) is not type(right) or left != right:
                detail = {"reference": str(left), "actual": str(right)}
                if isinstance(left, (int, float)) and isinstance(right, (int, float)):
                    absolute = abs(float(left) - float(right))
                    maxima["max_absolute_difference"] = max(
                        maxima["max_absolute_difference"], absolute)
                    detail["absolute_difference"] = absolute
                mismatch(path, detail)

    visit(reference, actual, "state")
    return {"exact": counts["unequal_leaves"] == 0, **counts, **maxima,
            "first_differences": differences}


def _training_rng(state, primary):
    # Auxiliary-device RNG does not affect the single-GPU reference trajectory.
    # CPU/Python/NumPy and the generator's CUDA device must all match exactly.
    return {key: state[key] for key in ("torch", "python", "numpy")} | {
        "primary_cuda": state["cuda"][primary.index]}


def _synchronize(devices):
    for device in devices:
        torch.cuda.synchronize(device)


def _process_gpu_memory():
    """Read driver accounting, including allocations in the spawned worker."""
    try:
        rows = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_gpu_memory",
             "--format=csv,noheader,nounits"], text=True, timeout=10)
        return [{"pid": int(pid.strip()), "gpu_uuid": uuid.strip(),
                 "used_gpu_memory_mib": int(memory.strip())}
                for line in rows.splitlines()
                if len(parts := line.split(",")) == 3
                for pid, uuid, memory in [parts]]
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _snapshot(model, optimizer, scheduler=None):
    return {"feature_state": cpu_state(model.feature_generator),
            "optimizer": _cpu_copy(optimizer.state_dict()),
            "scheduler": deepcopy(scheduler.state_dict()) if scheduler else None,
            "rng": capture_rng()}


def _restore(model, optimizer, snapshot, scheduler=None):
    model.feature_generator.load_state_dict(snapshot["feature_state"], strict=True)
    optimizer.load_state_dict(deepcopy(snapshot["optimizer"]))
    if scheduler:
        scheduler.load_state_dict(deepcopy(snapshot["scheduler"]))
    optimizer.zero_grad(set_to_none=True)
    restore_rng(snapshot["rng"])


def _update(model, optimizer, batches, backward, cfg, devices, *, scheduler=None, update=0):
    training = cfg["training"]
    optimizer.zero_grad(set_to_none=True)
    for device in devices:
        torch.cuda.reset_peak_memory_stats(device)
    _synchronize(devices)
    start = time.perf_counter()
    used_lrs = [group["lr"] for group in optimizer.param_groups]
    losses, reports = [], []
    for batch in batches:
        loss, report = backward(batch, target_chunk_size=training["target_chunk_size"],
                                loss_divisor=training["grad_accum_steps"])
        losses.append(loss)
        reports.append(report)
    raw_gradients = {name: parameter.grad.detach().clone()
                     for name, parameter in model.feature_generator.named_parameters()
                     if parameter.requires_grad and parameter.grad is not None}
    expected_names = {name for name, parameter in model.feature_generator.named_parameters()
                      if parameter.requires_grad}
    if set(raw_gradients) != expected_names:
        raise RuntimeError("Missing feature-generator gradients")
    grad_norm = float(torch.nn.utils.clip_grad_norm_(
        model.feature_generator.parameters(), training["clip_grad_norm"],
        error_if_nonfinite=True))
    clipped_gradients = {name: parameter.grad.detach().clone()
                         for name, parameter in model.feature_generator.named_parameters()
                         if parameter.requires_grad}
    optimizer.step()
    if scheduler:
        scheduler.step(update + 1)
    _synchronize(devices)
    seconds = time.perf_counter() - start
    memory = {str(device): {"scope": "benchmark process allocator; excludes spawned worker",
                            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}
              for device in devices}
    return {"seconds": seconds, "losses": losses, "grad_norm": grad_norm,
            "used_lrs": used_lrs, "next_lrs": [group["lr"] for group in optimizer.param_groups],
            "raw_gradients": _cpu_copy(raw_gradients),
            "clipped_gradients": _cpu_copy(clipped_gradients),
            "snapshot": _snapshot(model, optimizer, scheduler), "reports": reports,
            "memory": memory, "driver_process_memory_after_update": _process_gpu_memory()}


def _source_identity():
    files = ["scripts/benchmark_target_parallel.py", "src/pfn_ts/synthetic/parallel.py",
             "src/pfn_ts/synthetic/optimization.py", "src/pfn_ts/synthetic/runner.py",
             "src/pfn_ts/synthetic/config.py", "src/pfn_ts/synthetic/lengths.py",
             "src/pfn_ts/synthetic/mixed.py", "src/pfn_ts/synthetic/schedules.py",
             "src/pfn_ts/backbones/base.py", "src/pfn_ts/backbones/limix.py",
             "src/pfn_ts/model.py", "src/pfn_ts/modules/temporal.py",
             "src/pfn_ts/modules/normalization.py", "configs/experiment/synthetic_full160.yaml"]
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                         text=True, timeout=10).strip()
        status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT,
                                         text=True, timeout=10).splitlines()
    except (OSError, subprocess.SubprocessError):
        commit, status = None, []
    return {"git_commit": commit, "worktree_status": status,
            "python_source_sha256": python_source_digest(ROOT / "src" / "pfn_ts"),
            "files_sha256": {name: sha256_file(ROOT / name)
                             for name in files if (ROOT / name).is_file()}}


def _acceptance(*, device_count, speedup, minimum_speedup, frozen_unchanged, measured_pairs):
    """Apply the speed requirement after every exact-equivalence check passed."""
    acceleration_required = device_count > 1
    faster = speedup > minimum_speedup
    speed_gate_passed = not acceleration_required or faster
    return {"exact_training": True, "frozen_backbone_unchanged": frozen_unchanged,
            "acceleration_required": acceleration_required,
            "minimum_speedup_exclusive": minimum_speedup if acceleration_required else None,
            "speed_gate_passed": speed_gate_passed, "faster": faster,
            "ready_to_apply": speed_gate_passed and frozen_unchanged,
            "measured_pairs": measured_pairs}


def benchmark(args, report):
    from pfn_ts.synthetic.parallel import TargetParallelExecutor

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    devices = [torch.device(item) for item in args.devices]
    if not devices or any(device.type != "cuda" or device.index is None for device in devices):
        raise ValueError("Supply one or more explicit CUDA devices, for example cuda:4 or cuda:4 cuda:6 cuda:7")
    if len(set(devices)) != len(devices):
        raise ValueError("CUDA devices must be distinct")
    if args.steps < 3 or args.warmup < 1:
        raise ValueError("Require at least three measured pairs and one warmup pair")
    if not torch.cuda.is_available():
        raise RuntimeError("Actual CUDA devices are required; a CPU fixture cannot pass this audit")
    primary = devices[0]
    acceleration_required = len(devices) > 1
    cfg = load_config(args.config, args.overrides)
    cfg["run"]["device"] = str(primary)
    if cfg["backbone"]["name"] != "limix" or cfg["training"]["precision"] != "fp32":
        raise ValueError("Benchmark requires the actual pinned LimiX backbone and FP32 training")
    if cfg["policy"]["mode"] != "frozen" or cfg["policy"].get("feature_mode", "trainable") != "trainable":
        raise ValueError("Target-parallel audit requires a frozen PFN and trainable feature generator")
    if not cfg["run"]["deterministic"]:
        raise ValueError("Exact-equivalence audit requires deterministic training")
    torch.cuda.set_device(primary)
    seed_all(cfg["run"]["seed"], cfg["run"]["deterministic"])
    report.update(configuration=cfg, source=_source_identity(), environment=environment_info(),
                  device_count=len(devices), worker_count=max(0, len(devices) - 1),
                  execution_mode="target_parallel" if acceleration_required else "single_device_placement",
                  acceleration_required=acceleration_required,
                  configuration_file={"path": str(args.config.resolve()),
                                      "sha256": sha256_file(args.config),
                                      "overrides": args.overrides},
                  cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                  gpus=[{"device": str(device), "name": torch.cuda.get_device_name(device),
                         "uuid": str(getattr(torch.cuda.get_device_properties(device), "uuid", "")),
                         "total_memory_bytes": torch.cuda.get_device_properties(device).total_memory}
                        for device in devices],
                  training_precision={"parameters": "float32", "inputs": "float32", "amp": False,
                                      "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
                                      "cudnn_tf32": torch.backends.cudnn.allow_tf32},
                  cpu_threads={"OMP_NUM_THREADS": os.environ["OMP_NUM_THREADS"],
                               "MKL_NUM_THREADS": os.environ["MKL_NUM_THREADS"],
                               "torch_intraop": torch.get_num_threads(),
                               "torch_interop": torch.get_num_interop_threads()},
                  benchmark_scope="full backward, raw-gradient clone, clipping, clipped-gradient clone, optimizer.step, scheduler.step, device synchronization; excludes corpus/model initialization, batch transfers, snapshots and comparison")
    atomic_json(args.out, report)
    startup = time.perf_counter()
    data, training = cfg["data"], cfg["training"]
    pairs = resolve_length_pairs(data)
    bank = CorpusBank(data["train_corpus"], strict=True, allow_smoke=False,
                      calendar_start=data.get("calendar_start", DEFAULT_CALENDAR_START),
                      time_feature_mode=cfg['module'].get('time_feature_mode','relative'))
    if bank.manifest["purpose"] != "train" or bank.manifest["usage_profile"] != "full":
        raise ValueError("Benchmark requires the actual full training corpus")
    if bank.channels != data["channels"] or bank.length < max(L + H for L, H in pairs):
        raise ValueError("Training corpus schema does not match the configured channels and active lengths")
    if bank.schema["step_hours"] != data["time_step_hours"]:
        raise ValueError("Corpus and training time mappings differ")
    mixture = {"channel_mix": data["channel_mix"]} if data.get("channel_mix") else {}
    if data["length_mode"] != "fixed":
        sampler = LengthMixtureSampler(bank, pairs, data["crop_stride"], cfg["run"]["seed"],
                                      data.get("independent_first_updates"), **mixture)
    else:
        sampler_type = MixedChannelSampler if mixture else ExhaustiveSampler
        sampler = sampler_type(bank, data["lookback"], data["horizon"], data["crop_stride"],
                               cfg["run"]["seed"], data.get("independent_first_updates"), **mixture)
    report["sampling"] = {"sampler": type(sampler).__name__, "length_mode": data["length_mode"],
                          "active_length_pairs": [list(pair) for pair in pairs],
                          "channel_mix": data.get("channel_mix", []),
                          "loss_weighting": "each microbatch mean over B*H*C; equal microbatch accumulation weights",
                          "target_chunk_size": training["target_chunk_size"]}
    frozen_batches, batch_identities = [], []
    for update in range(args.warmup + args.steps):
        microbatches, identities = [], []
        for _ in range(training["grad_accum_steps"]):
            batch = sampler.batch(training["batch_size"], update, noise=data["noise"])
            microbatches.append(batch)
            identities.append({"refs": deepcopy(sampler.last_refs),
                               "context_shape": list(batch.inputs.z_context.shape),
                               "target_shape": list(batch.target.shape),
                               "sha256": _tensor_digest({
                                   "z_context": batch.inputs.z_context,
                                   "t_context": batch.inputs.t_context,
                                   "t_query": batch.inputs.t_query,
                                   "target": batch.target, "origins": batch.origins})})
        frozen_batches.append(microbatches)
        batch_identities.append(identities)
    report.update(corpus={"digest": bank.digest, "manifest": bank.manifest,
                          "frozen_batches": batch_identities,
                          "sampler_seed": cfg["run"]["seed"],
                          "noise": data["noise"], "exposure": sampler.exposure_report()})
    model = TemporalPFN(cfg).to(primary)
    model.train()
    if model.backbone.debug_only or any(parameter.requires_grad for parameter in model.backbone.parameters()):
        raise ValueError("Requires frozen actual pretrained PFN")
    if any(parameter.dtype != torch.float32 for parameter in model.parameters()):
        raise ValueError("Model parameters must remain FP32")
    optimizer = torch.optim.AdamW(model.optimizer_groups(), weight_decay=training["weight_decay"])
    scheduler = restore_scheduler(optimizer, training, 0, starting=True)
    report["pretrained_pfn_identity"] = model.backbone.identity()
    report["frozen_backbone_digest_before"] = state_digest(model.backbone)
    report["corpus_and_model_startup_seconds"] = time.perf_counter() - startup
    boundary = _snapshot(model, optimizer, scheduler)
    executor_start = time.perf_counter()
    with TargetParallelExecutor(model, devices) as executor:
        _synchronize(devices)
        report["parallel_executor_startup_seconds"] = time.perf_counter() - executor_start
        report["requested_executor_startup_seconds"] = report["parallel_executor_startup_seconds"]
        report["pairs"] = []
        for index, cpu_batches in enumerate(frozen_batches):
            phase = "warmup" if index < args.warmup else "measurement"
            pair_number = index + 1
            # Alternate order to reduce a persistent first/second-run timing bias.
            order = ("single", "requested") if index % 2 == 0 else ("requested", "single")
            outcomes = {}
            batches = [batch.to(primary) for batch in cpu_batches]
            for mode in order:
                _restore(model, optimizer, boundary, scheduler)
                backward = (lambda batch, **kwargs: full_target_backward(model, batch, **kwargs)) if mode == "single" else executor.backward
                print(json.dumps({"event": "update_started", "phase": phase,
                                  "pair": pair_number, "mode": mode}), flush=True)
                outcomes[mode] = _update(model, optimizer, batches, backward, cfg, devices,
                                         scheduler=scheduler, update=index)
                print(json.dumps({"event": "update_completed", "phase": phase,
                                  "pair": pair_number, "mode": mode,
                                  "seconds": outcomes[mode]["seconds"],
                                  "losses": outcomes[mode]["losses"]}), flush=True)
            single, requested = outcomes["single"], outcomes["requested"]
            checks = {name: _compare(single[name], requested[name])
                      for name in ("losses", "grad_norm", "raw_gradients", "clipped_gradients", "used_lrs", "next_lrs")}
            for name in ("feature_state", "optimizer", "scheduler"):
                checks[name] = _compare(single["snapshot"][name], requested["snapshot"][name])
            checks["training_rng"] = _compare(
                _training_rng(single["snapshot"]["rng"], primary),
                _training_rng(requested["snapshot"]["rng"], primary))
            # All-device RNG is disclosed separately: helper-device state need
            # not equal a reference that only trains on the primary device.
            auxiliary_rng = _compare(single["snapshot"]["rng"]["cuda"],
                                     requested["snapshot"]["rng"]["cuda"])
            pair = {"phase": phase, "pair": pair_number, "order": list(order),
                    "single_seconds": single["seconds"],
                    "requested_seconds": requested["seconds"],
                    "parallel_seconds": requested["seconds"],
                    "requested_device_count": len(devices),
                    "speedup": single["seconds"] / requested["seconds"],
                    "losses": {mode: result["losses"] for mode, result in outcomes.items()},
                    "grad_norm": {mode: result["grad_norm"] for mode, result in outcomes.items()},
                    "used_lrs": {mode: result["used_lrs"] for mode, result in outcomes.items()},
                    "next_lrs": {mode: result["next_lrs"] for mode, result in outcomes.items()},
                    "microbatch_shapes": batch_identities[index],
                    "exact": all(check["exact"] for check in checks.values()),
                    "checks": checks, "all_cuda_rng_comparison": auxiliary_rng,
                    "memory": {mode: result["memory"] for mode, result in outcomes.items()},
                    "driver_process_memory_after_update": {
                        mode: result["driver_process_memory_after_update"]
                        for mode, result in outcomes.items()},
                    "backward_reports": {mode: result["reports"] for mode, result in outcomes.items()}}
            report["pairs"].append(pair)
            atomic_json(args.out, report)
            print(json.dumps({"event": "pair_verified", "phase": phase,
                              "pair": pair_number, "exact": pair["exact"],
                              "speedup": pair["speedup"]}), flush=True)
            if not pair["exact"]:
                report["status"] = "failed_exact_equivalence"
                report["acceptance"] = {"exact_training": False, "ready_to_apply": False}
                atomic_json(args.out, report)
                raise RuntimeError(f"Exact training equivalence failed at pair {pair_number}; see {args.out}")
            boundary = single["snapshot"]
            del outcomes, single, requested, batches
    report["frozen_backbone_digest_after"] = state_digest(model.backbone)
    report["frozen_backbone_unchanged"] = (
        report["frozen_backbone_digest_before"] == report["frozen_backbone_digest_after"])
    measurements = [pair for pair in report["pairs"] if pair["phase"] == "measurement"]
    single_times = [pair["single_seconds"] for pair in measurements]
    requested_times = [pair["requested_seconds"] for pair in measurements]
    median_single, median_requested = statistics.median(single_times), statistics.median(requested_times)
    speedup = median_single / median_requested
    report.update(single_seconds=single_times, requested_seconds=requested_times,
                  parallel_seconds=requested_times,
                  median_single_seconds=median_single, median_requested_seconds=median_requested,
                  median_parallel_seconds=median_requested,
                  median_speedup=speedup,
                  paired_median_speedup=statistics.median(pair["speedup"] for pair in measurements),
                  steady_state_seconds_saved_per_update=median_single - median_requested,
                  executor_startup_break_even_updates=(
                      report["parallel_executor_startup_seconds"] / (median_single - median_requested)
                      if acceleration_required and median_single > median_requested else None))
    report["acceptance"] = _acceptance(
        device_count=len(devices), speedup=speedup, minimum_speedup=args.minimum_speedup,
        frozen_unchanged=report["frozen_backbone_unchanged"], measured_pairs=len(measurements))
    ready = report["acceptance"]["ready_to_apply"]
    report["status"] = "passed" if ready else "failed_speed_or_frozen_state_gate"
    atomic_json(args.out, report)
    if not ready:
        raise RuntimeError(f"Benchmark acceptance gate failed; see {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiment/synthetic_full160.yaml")
    parser.add_argument("--devices", nargs="+", default=["cuda:4", "cuda:6"],
                        help="One or more explicit CUDA devices; one device checks placement, multiple devices also require acceleration")
    parser.add_argument("--steps", type=int, default=3, help="Measured paired optimizer updates (minimum 3)")
    parser.add_argument("--warmup", type=int, default=1, help="Untimed-for-summary warmup pairs (minimum 1)")
    parser.add_argument("--minimum-speedup", type=float, default=1.0,
                        help="Exclusive speed gate for two or more requested devices")
    parser.add_argument("--set", action="append", default=[], dest="overrides", metavar="KEY=VALUE")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/target_parallel_gpu4_gpu6.json")
    args = parser.parse_args()
    report = {"status": "running", "started_at_kst": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
              "devices": args.devices, "measured_pairs_requested": args.steps,
              "warmup_pairs_requested": args.warmup,
              "equivalence_policy": "torch.equal for every raw/clipped gradient, parameter and AdamW state tensor; exact loss, gradient norm and primary training RNG equality; no tolerance acceptance",
              "full_training_run": False, "existing_runs_modified": False}
    atomic_json(args.out, report)
    started = time.perf_counter()
    try:
        benchmark(args, report)
    except BaseException as error:
        if report["status"] == "running":
            report["status"] = "failed"
        report.update(error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        raise
    finally:
        report["total_wall_seconds"] = time.perf_counter() - started
        report["finished_at_kst"] = datetime.now(ZoneInfo("Asia/Seoul")).isoformat()
        atomic_json(args.out, report)
    print(json.dumps({"status": report["status"], "median_speedup": report["median_speedup"],
                      "out": str(args.out)}), flush=True)


if __name__ == "__main__":
    main()
