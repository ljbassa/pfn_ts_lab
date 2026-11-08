#!/usr/bin/env python
"""Select GPUs with free memory and supervise one C40 channel-attention run.

This launcher uses only the standard library. It selects physical nvidia-smi
indices before the training interpreter imports torch, and confines that child
and its PFN workers to the selected GPU UUIDs. GPU utilization does not affect
selection. Free memory is a launch-time check, not a reservation or a per-worker
CUDA allocator cap.
Training stdout and stderr are displayed live and also saved to the run log.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import threading
import time
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
SEOUL = ZoneInfo('Asia/Seoul')
BOOTSTRAP = (
    'import runpy,signal,sys; '
    'signal.signal(signal.SIGINT,signal.default_int_handler); '
    'sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name="__main__")'
)


def now():
    return datetime.now(SEOUL)


def query_gpus():
    result = subprocess.run(
        ['nvidia-smi', '--query-gpu=index,uuid,name,memory.total,memory.free',
         '--format=csv,noheader,nounits'],
        check=True, text=True, capture_output=True, timeout=15,
    )
    gpus = []
    for row in csv.reader(io.StringIO(result.stdout), skipinitialspace=True):
        if len(row) != 5:
            raise RuntimeError(f'Unexpected nvidia-smi GPU row: {row!r}')
        index, uuid, name, total, free = (item.strip() for item in row)
        gpu = dict(index=int(index), uuid=uuid, name=name)
        for key, value in [('total_mib', total), ('free_mib', free)]:
            try:
                number = float(value)
                gpu[key] = number if math.isfinite(number) else None
            except ValueError:
                gpu[key] = None
        gpus.append(gpu)
    return dict(observed_at=now().isoformat(), gpus=gpus)


def sample_gpus(samples, interval):
    snapshots = []
    for index in range(samples):
        if index:
            time.sleep(interval)
        snapshots.append(query_gpus())
    return snapshots


def select_gpus(candidates, snapshots, min_free_gib):
    """Require memory headroom in every sample, regardless of utilization."""
    decisions = []
    for index in candidates:
        observed = [next((gpu for gpu in snap['gpus'] if gpu['index'] == index), None)
                    for snap in snapshots]
        decision = dict(physical_index=index, selected=False)
        if not snapshots or any(gpu is None for gpu in observed):
            decision['reason'] = 'missing from one or more nvidia-smi samples'
        elif len({(gpu['uuid'], gpu['name']) for gpu in observed}) != 1:
            decision['reason'] = 'GPU identity changed between samples'
        elif any(gpu.get(key) is None for gpu in observed
                 for key in ('free_mib', 'total_mib')):
            decision['reason'] = 'memory measurement unavailable'
        else:
            free_gib = min(gpu['free_mib'] for gpu in observed) / 1024
            decision.update(uuid=observed[0]['uuid'], name=observed[0]['name'],
                            min_free_gib=free_gib)
            reasons = []
            if free_gib < min_free_gib:
                reasons.append(f'free {free_gib:.2f} GiB < {min_free_gib:g} GiB')
            decision.update(selected=not reasons, reason='; '.join(reasons) or 'eligible')
        decisions.append(decision)
    eligible = sorted((item for item in decisions if item['selected']),
                      key=lambda item: (-item['min_free_gib'], candidates.index(item['physical_index'])))
    if eligible:
        hardware = eligible[0]['name']
        for item in eligible:
            if item['name'] != hardware:
                item.update(selected=False, reason=f'hardware differs from primary ({hardware})')
    selected = [item.copy() for item in eligible if item['selected']]
    for logical_index, item in enumerate(selected):
        item['logical_device'] = f'cuda:{logical_index}'
    return selected, decisions


def output_paths(run):
    return Path(str(run) + '.log'), Path(str(run) + '.launch.json')


def check_new_run(run):
    if run.exists() and (not run.is_dir() or any(run.iterdir())):
        raise FileExistsError(f'Use a new or empty run directory: {run}')
    for path in output_paths(run):
        if path.exists():
            raise FileExistsError(f'Refusing to overwrite launch output: {path}')


def runtime_budget(max_hours, smoke=False):
    hard = min(max_hours, 0.25) * 3600 if smoke else max_hours * 3600
    # Long runs leave more room for the fixed 256-episode final validation.
    # Preserve the historical short-run and 15-minute smoke budgets.
    training_reserve = 1800.0 if max_hours > 20 else 600.0
    return dict(hard_seconds=hard,
                training_seconds=hard - min(training_reserve, hard * 0.10),
                interrupt_seconds=hard - min(120.0, hard * 0.05))


def build_command(config, run, selected, budget, smoke=False):
    command = [sys.executable, '-u', '-c', BOOTSTRAP,
               str(ROOT / 'scripts/synthetic_experiments.py'), 'train',
               '--config', str(config), '--run', str(run),
               '--target-devices', *(gpu['logical_device'] for gpu in selected),
               '--length-mode', 'fixed', '--set', 'data.lookback=96',
               '--set', 'data.horizon=96',
               '--max-runtime-hours', str(budget['training_seconds'] / 3600)]
    if smoke:
        command += ['--max-updates', '1', '--grad-accum-steps', '1',
                    '--val-every', '1', '--save-last-every', '1',
                    '--set', 'validation.num_episodes=2']
    return command


def kill_group(pid, signum=signal.SIGKILL):
    try:
        os.killpg(pid, signum)
    except ProcessLookupError:
        pass


def supervise(process, budget, started, *, record=lambda event: None,
              monotonic=time.monotonic, sleep=time.sleep, terminate_group=kill_group):
    """Interrupt only the training parent; kill its whole group at the deadline."""
    interrupted = False
    while process.poll() is None:
        elapsed = monotonic() - started
        if elapsed >= budget['hard_seconds']:
            record('hard_deadline_kill')
            terminate_group(process.pid, signal.SIGKILL)
            return process.wait(timeout=10), 'hard_deadline_kill'
        if not interrupted and elapsed >= budget['interrupt_seconds']:
            record('budget_sigint')
            process.send_signal(signal.SIGINT)
            interrupted = True
        next_boundary = budget['hard_seconds'] if interrupted else budget['interrupt_seconds']
        sleep(max(0.001, min(1.0, next_boundary - elapsed)))
    return process.returncode, ('budget_interrupted' if interrupted else
                                'completed' if process.returncode == 0 else 'failed')


def write_record(path, record):
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(record, indent=2) + '\n')
    os.replace(temporary, path)


def mirror_output(source, log, console, errors):
    """Drain child output independently of the deadline watcher."""
    try:
        for line in source:
            log.write(line)
            log.flush()
            if console is not None:
                try:
                    console.write(line)
                    console.flush()
                except (OSError, ValueError):
                    # A closed terminal/pipe must not prevent file logging.
                    console = None
    except Exception as exc:
        errors.append(exc)


def execute(plan):
    run = Path(plan['run'])
    check_new_run(run)
    log_path, record_path = output_paths(run)
    run.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents two launchers from reusing the same output.
    with record_path.open('x') as stream:
        json.dump(plan, stream, indent=2)
        stream.write('\n')
    process = None
    started = None

    def record(event):
        plan.setdefault('events', []).append(dict(event=event, at=now().isoformat()))
        write_record(record_path, plan)

    try:
        with log_path.open('x', encoding='utf-8') as log:
            reader = None
            output_errors = []
            try:
                env = os.environ.copy()
                env.update(plan['environment_overrides'])
                wall_started = now()
                started = time.monotonic()
                plan.update(started_at=wall_started.isoformat(),
                            deadlines={key: (wall_started + timedelta(seconds=value)).isoformat()
                                       for key, value in plan['budget'].items()})
                process = subprocess.Popen(plan['command'], cwd=ROOT, env=env,
                                           stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                           stderr=subprocess.STDOUT, start_new_session=True,
                                           text=True, encoding='utf-8', errors='replace', bufsize=1)
                plan.update(pid=process.pid, status='running')
                write_record(record_path, plan)
                print(f'Training PID {process.pid}; live output below; log: {log_path}', flush=True)
                reader = threading.Thread(target=mirror_output,
                    args=(process.stdout, log, sys.stdout, output_errors), daemon=True)
                reader.start()
                try:
                    returncode, status = supervise(process, plan['budget'], started, record=record)
                except KeyboardInterrupt:
                    record('launcher_interrupted')
                    process.send_signal(signal.SIGINT)
                    remaining = max(0, plan['budget']['hard_seconds'] - (time.monotonic() - started))
                    try:
                        returncode = process.wait(timeout=min(30, remaining))
                    except (subprocess.TimeoutExpired, KeyboardInterrupt):
                        kill_group(process.pid)
                        returncode = process.wait(timeout=10)
                    status = 'launcher_interrupted'
                plan.update(returncode=returncode, status=status)
            finally:
                if process is not None:
                    # Workers can retain the output pipe after their parent exits.
                    # Stop the whole group before draining output and closing the log.
                    kill_group(process.pid)
                    if process.poll() is None:
                        process.wait(timeout=10)
                    plan['returncode'] = process.returncode
                if reader is not None:
                    reader.join()
                if process is not None and process.stdout is not None:
                    process.stdout.close()
            if output_errors:
                raise RuntimeError('Failed to relay training output') from output_errors[0]
    except BaseException as exc:
        plan.update(status='launcher_error', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        plan['finished_at'] = now().isoformat()
        if started is not None:
            plan['elapsed_seconds'] = time.monotonic() - started
        write_record(record_path, plan)
    print(f"Run status: {plan['status']}; launch record: {record_path}", flush=True)
    if plan['status'] == 'hard_deadline_kill':
        return 124
    if plan['status'] in ('budget_interrupted', 'launcher_interrupted'):
        return 130
    code = plan['returncode']
    return code if code >= 0 else 128 - code


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--config', default='configs/experiment/synthetic_full40_channel_96.yaml')
    result.add_argument('--gpus', nargs='+', type=int, default=[1, 2, 3, 7],
                        help='Physical nvidia-smi GPU indices; only these may be selected')
    result.add_argument('--require-all-gpus', action='store_true',
                        help='Require every requested physical GPU to pass selection; never reduce the GPU set')
    result.add_argument('--min-free-gib', type=float, default=32.0)
    result.add_argument('--samples', type=int, default=3)
    result.add_argument('--sample-interval', type=float, default=1.0)
    result.add_argument('--max-hours', type=float, default=20.0,
                        help='Hard elapsed-time limit, including training startup (maximum 100; default 20)')
    result.add_argument('--run', help='New run directory; default includes a Seoul timestamp')
    result.add_argument('--dry-run', action='store_true', help='Inspect GPUs and print plan without starting training')
    result.add_argument('--smoke', action='store_true', help='One update and two validation episodes; at most 15 minutes')
    return result


def main(argv=None):
    arguments = parser()
    args = arguments.parse_args(argv)
    if not args.gpus or len(args.gpus) != len(set(args.gpus)) or min(args.gpus) < 0:
        arguments.error('--gpus must contain distinct nonnegative physical indices')
    for name in ('min_free_gib', 'sample_interval', 'max_hours'):
        if not math.isfinite(getattr(args, name)):
            arguments.error(f'--{name.replace("_", "-")} must be finite')
    if args.min_free_gib <= 0:
        arguments.error('Require --min-free-gib > 0')
    if args.samples < 1 or args.sample_interval < 0 or not 0 < args.max_hours <= 100:
        arguments.error('Require samples >= 1, interval >= 0, and 0 < max-hours <= 100')
    suffix = 'smoke' if args.smoke else f'{args.max_hours:g}h'
    default_run = ROOT / 'runs/synthetic' / f'c40_channel_96x96_{suffix}_{now():%Y%m%d_%H%M%S}'
    run = Path(args.run) if args.run else default_run
    run = (ROOT / run).resolve()
    config = (ROOT / args.config).resolve()
    if not config.is_file():
        arguments.error(f'Configuration does not exist: {config}')
    check_new_run(run)
    snapshots = sample_gpus(args.samples, args.sample_interval)
    selected, decisions = select_gpus(args.gpus, snapshots, args.min_free_gib)
    for item in decisions:
        result = 'SELECT' if item['selected'] else 'SKIP'
        metrics = (f"free >= {item['min_free_gib']:.2f} GiB"
                   if 'min_free_gib' in item else '')
        print(f"GPU {item['physical_index']}: {result}; {item['reason']}; {metrics}", flush=True)
    if args.require_all_gpus:
        requested = set(args.gpus)
        actual = {gpu['physical_index'] for gpu in selected}
        if actual != requested:
            missing = sorted(requested - actual)
            raise RuntimeError(f'All requested GPUs are required; unavailable physical GPUs: {missing}')
    if not selected:
        raise RuntimeError('No requested GPU meets the memory and hardware checks')
    budget = runtime_budget(args.max_hours, args.smoke)
    command = build_command(config, run, selected, budget, args.smoke)
    plan = dict(status='planned', prepared_at=now().isoformat(), run=str(run), cwd=str(ROOT),
                smoke=args.smoke, requested_gpus=args.gpus, require_all_gpus=args.require_all_gpus,
                gpu_snapshots=snapshots,
                gpu_decisions=decisions, selected_gpus=selected,
                selection_thresholds=dict(min_free_gib=args.min_free_gib),
                budget=budget, command=command,
                environment_overrides=dict(CUDA_VISIBLE_DEVICES=','.join(gpu['uuid'] for gpu in selected),
                                           OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                                           OPENBLAS_NUM_THREADS='1', PYTHONUNBUFFERED='1'),
                temporal_source_sha256=hashlib.sha256(
                    (ROOT / 'src/pfn_ts/modules/temporal.py').read_bytes()).hexdigest())
    print('GPU mapping: ' + ', '.join(f"{gpu['physical_index']} -> {gpu['logical_device']}"
                                    for gpu in selected), flush=True)
    print('Command: ' + shlex.join(command), flush=True)
    print(f"Budget: train {budget['training_seconds']/3600:g} h; "
          f"SIGINT {budget['interrupt_seconds']/3600:g} h; hard limit {budget['hard_seconds']/3600:g} h",
          flush=True)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    return execute(plan)


if __name__ == '__main__':
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, lambda *_: signal.default_int_handler(signal.SIGTERM, None))
    raise SystemExit(main())
