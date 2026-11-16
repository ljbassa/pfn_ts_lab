#!/usr/bin/env python3
"""Launch one mixed-shape synthetic continuation with an absolute KST deadline.

CPU affinity is explicit for the trainer and inherited by its PFN workers.
The trainer stops on a complete optimizer boundary, then validates and saves.
A separate supervisor enforces the deadline if validation runs unusually long.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import hashlib
import json
import os
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
from pathlib import Path
import signal
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
KST = ZoneInfo("Asia/Seoul")
TRAIN_BOOTSTRAP = (
    "import runpy,signal,sys;"
    "signal.signal(signal.SIGINT,signal.default_int_handler);"
    "entry=sys.argv[1];sys.argv=sys.argv[1:];"
    "runpy.run_path(entry,run_name='__main__')"
)


def now():
    return datetime.now(KST)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def signal_group(child, sig):
    try:
        os.killpg(child.pid, sig)
    except ProcessLookupError:
        pass


def cleanup(child, deadline):
    """Keep workers bounded even if the supervisor itself is interrupted."""
    if child.poll() is None:
        child.send_signal(signal.SIGINT)
        try:
            child.wait(timeout=min(20, max(0, (deadline-now()).total_seconds())))
        except subprocess.TimeoutExpired:
            signal_group(child, signal.SIGTERM)
            try:
                child.wait(timeout=min(5, max(0, (deadline-now()).total_seconds())))
            except subprocess.TimeoutExpired:
                signal_group(child, signal.SIGKILL)
                child.wait(timeout=5)
    # A failed parent can leave PFN children after its own exit.
    signal_group(child, signal.SIGTERM)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--resume", action="store_true", help="Restore this run's last.pt, including optimizer and sampler")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--deadline", default="2026-11-16T15:00:00+09:00")
    p.add_argument("--validation-reserve-minutes", type=float, default=60)
    p.add_argument("--gpus", default="0,1,2,3")
    p.add_argument("--cpu-cores", default="4-7")
    p.add_argument("--preflight", type=Path)
    p.add_argument("--benchmark", type=Path, help="GPU scaling measurement associated with this resume")
    args = p.parse_args()
    run = args.run.resolve()
    deadline = datetime.fromisoformat(args.deadline)
    if deadline.tzinfo is None:
        p.error("deadline requires an explicit timezone")
    deadline = deadline.astimezone(KST)
    soft_end = deadline - timedelta(minutes=args.validation_reserve_minutes)
    interrupt_at = deadline - timedelta(minutes=5)
    terminate_at = deadline - timedelta(minutes=1)
    kill_at = deadline - timedelta(seconds=10)
    if not 10 <= args.validation_reserve_minutes <= 180 or soft_end <= now():
        p.error("Insufficient remaining time or invalid validation reserve")
    sys.path.insert(0, str(ROOT / "src"))
    from pfn_ts.synthetic.config import load_config, normalize_config
    gpu_ids = args.gpus.split(",")
    if not gpu_ids or any(not g.isdigit() for g in gpu_ids) or len(set(gpu_ids)) != len(gpu_ids):
        p.error("GPU IDs must be distinct comma-separated nonnegative integers")
    devices = [f"cuda:{i}" for i in range(len(gpu_ids))]
    if args.resume:
        if any(x is not None for x in (args.config, args.source, args.preflight)):
            p.error("Resume inherits config/optimizer/sampler from last.pt; omit config/source/preflight")
        source, config = run / "last.pt", run / "config.json"
        if not source.is_file() or not config.is_file():
            p.error("Resume requires the same run's last.pt and config.json")
        resolved = normalize_config(json.loads(config.read_text()))
        resolved["run"].update(device=devices[0], target_devices=devices)
    else:
        if run.exists() and any(run.iterdir()):
            p.error(f"New run must be empty: {run}")
        if any(x is None for x in (args.config, args.source, args.preflight)):
            p.error("A new run requires config, source and preflight")
        config, source = args.config.resolve(), args.source.resolve()
        if not config.is_file() or not source.is_file():
            p.error("Missing config or initialization checkpoint")
        preflight = json.loads(args.preflight.read_text())
        if preflight.get("status") != "passed" or preflight.get("config_sha256") != sha256(config):
            p.error("A passed preflight for this exact config is required")
        if preflight.get("source_sha256") != sha256(source):
            p.error("Preflight initialization checkpoint differs")
        resolved = load_config(config)
        if resolved["run"]["target_devices"] != devices:
            p.error("Visible GPU count differs from preflight target devices")
    resolved_hash = hashlib.sha256(json.dumps(resolved, sort_keys=True).encode()).hexdigest()
    if not args.resume and preflight.get("resolved_config_sha256") != resolved_hash:
        p.error("Resolved config / included YAMLs differ from preflight")
    env = os.environ.copy()
    env.update(PYTHONNOUSERSITE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
               CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=args.gpus)
    run.parent.mkdir(parents=True, exist_ok=True)
    log_path = Path(str(run) + ".log")
    metadata_path = Path(str(run) + ".launcher.json")
    if args.resume and metadata_path.exists():
        previous = json.loads(metadata_path.read_text())
        if previous.get("status") in ("running", "starting"):
            p.error("Previous supervisor must finish before this run resumes")
        archive = run / "execution_transitions" / now().strftime("%Y%m%d_%H%M%S_launcher.json")
        archive.parent.mkdir(parents=True, exist_ok=True)
        write_json(archive, previous)
    hours = (soft_end - now()).total_seconds()/3600
    command = ["taskset", "-c", args.cpu_cores, sys.executable, "-u", "-c", TRAIN_BOOTSTRAP,
               str(ROOT / "scripts/synthetic_experiments.py"), "train", "--run", str(run)]
    if args.resume:
        command += ["--resume", str(source), "--target-devices", *devices]
    else:
        command += ["--config", str(config), "--init-from", str(source), "--load-parts", "both"]
    command += ["--max-runtime-hours", f"{hours:.9f}"]
    metadata = dict(status="starting", created_at=now().isoformat(),
                    run=str(run), source=str(source), source_sha256=sha256(source),
                    config=str(config), config_sha256=sha256(config),
                    resolved_config_sha256=resolved_hash,
                    preflight=str(args.preflight.resolve()) if args.preflight else None,
                    resume=args.resume, benchmark=str(args.benchmark.resolve()) if args.benchmark else None,
                    deadline=deadline.isoformat(), normal_training_stop=soft_end.isoformat(),
                    interrupt_at=interrupt_at.isoformat(), terminate_at=terminate_at.isoformat(),
                    kill_at=kill_at.isoformat(),
                    max_runtime_hours=hours, gpu_ids=args.gpus, cpu_cores=args.cpu_cores,
                    numerical_threads=1, command=command, log=str(log_path),
                    changes="Training policy from the recorded resolved config; unchanged stored synthetic values",
                    calendar_value_coupling=False, optimizer_and_sampler=(
                        "restored from this run's last.pt" if args.resume else
                        "new optimizer/sampler; weights initialized from the recorded source checkpoint"))
    write_json(metadata_path, metadata)
    print(json.dumps(metadata, ensure_ascii=False), flush=True)
    with log_path.open("a", buffering=1) as log:
        child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        metadata.update(status="running", trainer_pid=child.pid, supervisor_pid=os.getpid())
        write_json(metadata_path, metadata)
        interrupted = terminated = killed = False
        try:
            while child.poll() is None:
                current = now()
                if current >= kill_at:
                    signal_group(child, signal.SIGKILL)
                    killed = True
                    break
                if current >= terminate_at and not terminated:
                    signal_group(child, signal.SIGTERM)
                    terminated = True
                elif current >= interrupt_at and not interrupted:
                    # Worker SIGINT would close pipes before the parent can save.
                    child.send_signal(signal.SIGINT)
                    interrupted = True
                time.sleep(2)
        except BaseException:
            cleanup(child, deadline)
            metadata.update(status="supervisor_interrupted", ended_at=now().isoformat(), return_code=child.returncode)
            write_json(metadata_path, metadata)
            raise
        return_code = child.wait()
        cleanup(child, deadline)
    metadata.update(status="completed" if return_code == 0 else "stopped",
                    ended_at=now().isoformat(), return_code=return_code,
                    deadline_interrupt_sent=interrupted, deadline_terminate_sent=terminated,
                    deadline_kill_sent=killed)
    write_json(metadata_path, metadata)
    print(json.dumps(metadata, ensure_ascii=False), flush=True)
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
