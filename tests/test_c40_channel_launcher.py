"""GPU selection and hard deadlines, without creating any CUDA contexts."""
import importlib.util
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest


SPEC = importlib.util.spec_from_file_location(
    'c40_channel_launcher', Path(__file__).resolve().parents[1] / 'scripts/train_c40_channel.py')
launcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launcher)


def gpu(index, free=40, utilization=0, name='NVIDIA RTX A6000', uuid=None):
    return dict(index=index, uuid=uuid or f'GPU-{index}', name=name,
                free_mib=free * 1024, total_mib=48 * 1024, utilization=utilization)


def snapshot(*gpus):
    return dict(observed_at='2026-11-04T12:00:00+09:00', gpus=list(gpus))


@pytest.mark.parametrize('utilization', [100, None])
def test_select_ignores_utilization_but_excludes_low_memory_and_missing_candidates(utilization):
    snapshots = [snapshot(gpu(1, utilization=utilization), gpu(2, free=44), gpu(3, free=20)),
                 snapshot(gpu(1), gpu(2, free=42), gpu(3, free=40))]
    selected, decisions = launcher.select_gpus([1, 2, 3, 7], snapshots, 32)
    assert [item['physical_index'] for item in selected] == [2, 1]
    assert selected[0]['logical_device'] == 'cuda:0'
    assert decisions[0]['selected']
    assert decisions[1]['min_free_gib'] == 42
    assert 'free' in decisions[2]['reason']
    assert 'missing' in decisions[3]['reason']


def test_selection_preserves_requested_pool_and_maps_uuids_in_free_memory_order():
    selected, _ = launcher.select_gpus(
        [1, 2, 3, 7], [snapshot(gpu(0, free=48), gpu(1, free=32), gpu(2, free=45),
                                gpu(3, free=45), gpu(7, free=34))], 32)
    assert [item['physical_index'] for item in selected] == [2, 3, 7, 1]
    assert [item['logical_device'] for item in selected] == ['cuda:0', 'cuda:1', 'cuda:2', 'cuda:3']
    assert [item['uuid'] for item in selected] == ['GPU-2', 'GPU-3', 'GPU-7', 'GPU-1']


@pytest.mark.parametrize('missing_measurement', ['free_mib', 'total_mib'])
def test_selection_excludes_heterogeneous_and_unavailable_memory(missing_measurement):
    unknown = gpu(3)
    unknown[missing_measurement] = None
    selected, decisions = launcher.select_gpus(
        [1, 2, 3], [snapshot(gpu(1, free=45), gpu(2, name='NVIDIA H200'), unknown)], 32)
    assert [item['physical_index'] for item in selected] == [1]
    assert 'hardware differs' in decisions[1]['reason']
    assert 'unavailable' in decisions[2]['reason']


def test_selection_rejects_gpu_identity_changes():
    selected, decisions = launcher.select_gpus(
        [1], [snapshot(gpu(1)), snapshot(gpu(1, uuid='GPU-replaced'))], 32)
    assert selected == []
    assert 'identity changed' in decisions[0]['reason']


def test_query_gpus_parses_unknown_values_without_cuda_import(monkeypatch):
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0,
            '1, GPU-one, NVIDIA RTX A6000, 49140, 45000\n'
            '2, GPU-two, NVIDIA RTX A6000, 49140, [N/A]\n')

    monkeypatch.setattr(launcher.subprocess, 'run', run)
    observed = launcher.query_gpus()['gpus']
    assert observed[0]['free_mib'] == 45000
    assert observed[1]['free_mib'] is None
    assert all('utilization' not in item for item in observed)
    assert calls[0][0][0] == 'nvidia-smi'
    assert '--query-gpu=index,uuid,name,memory.total,memory.free' in calls[0][0]
    assert calls[0][1]['timeout'] == 15


@pytest.mark.parametrize('obstacle', ['run', 'log', 'record'])
def test_existing_output_is_never_reused(tmp_path, obstacle):
    run = tmp_path / 'experiment'
    if obstacle == 'run':
        run.mkdir()
        (run / 'last.pt').touch()
    else:
        launcher.output_paths(run)[0 if obstacle == 'log' else 1].touch()
    with pytest.raises(FileExistsError):
        launcher.check_new_run(run)


def test_empty_output_directory_is_allowed(tmp_path):
    run = tmp_path / 'empty'
    run.mkdir()
    launcher.check_new_run(run)


def test_command_enforces_96_to_96_and_smoke_limits(tmp_path):
    selected = [dict(logical_device='cuda:0'), dict(logical_device='cuda:1')]
    config = launcher.ROOT / 'configs/experiment/synthetic_full40_channel_96.yaml'
    budget = launcher.runtime_budget(20, smoke=True)
    command = launcher.build_command(config, tmp_path / 'run', selected, budget, smoke=True)
    assert command[command.index('--config') + 1] == str(config)
    assert 'data.lookback=96' in command and 'data.horizon=96' in command
    assert command[command.index('--length-mode') + 1] == 'fixed'
    assert command[command.index('--max-updates') + 1] == '1'
    assert command[command.index('--grad-accum-steps') + 1] == '1'
    assert 'validation.num_episodes=2' in command
    assert budget == dict(hard_seconds=900, training_seconds=810, interrupt_seconds=855)
    assert launcher.runtime_budget(20) == dict(hard_seconds=72000, training_seconds=71400,
                                              interrupt_seconds=71880)


def test_dry_run_maps_physical_uuids_and_writes_nothing(tmp_path, monkeypatch, capsys):
    config = tmp_path / 'config.yaml'
    config.write_text('{}\n')
    run = tmp_path / 'run'
    monkeypatch.setattr(launcher, 'sample_gpus', lambda *_:
                        [snapshot(gpu(1, utilization=90), gpu(2, free=40), gpu(3, free=44))])
    monkeypatch.setattr(launcher, 'execute', lambda *_: pytest.fail('dry run launched training'))
    assert launcher.main(['--config', str(config), '--run', str(run), '--dry-run']) == 0
    output = capsys.readouterr().out
    plan = json.loads(output[output.index('{\n'):])
    assert plan['environment_overrides']['CUDA_VISIBLE_DEVICES'] == 'GPU-3,GPU-1,GPU-2'
    assert plan['environment_overrides']['OMP_NUM_THREADS'] == '1'
    assert plan['selection_thresholds'] == dict(min_free_gib=32.0)
    assert all('max_utilization' not in item for item in plan['gpu_decisions'])
    assert plan['selected_gpus'][0]['physical_index'] == 3
    assert plan['selected_gpus'][0]['logical_device'] == 'cuda:0'
    assert len(plan['temporal_source_sha256']) == 64
    assert not run.exists()
    assert not any(path.exists() for path in launcher.output_paths(run))


@pytest.mark.parametrize('args', [['--max-hours', '101'], ['--max-hours', 'nan'],
                                  ['--gpus', '1', '1'], ['--samples', '0']])
def test_invalid_arguments_fail_before_gpu_inspection(args, monkeypatch):
    monkeypatch.setattr(launcher, 'sample_gpus', lambda *_: pytest.fail('unexpected GPU inspection'))
    with pytest.raises(SystemExit) as failure:
        launcher.main(args)
    assert failure.value.code == 2


def test_long_run_budget_reserves_final_validation_and_preserves_default():
    assert launcher.parser().parse_args([]).max_hours == 20.0
    assert launcher.runtime_budget(20) == dict(
        hard_seconds=72000, training_seconds=71400, interrupt_seconds=71880)
    assert launcher.runtime_budget(100) == dict(
        hard_seconds=360000, training_seconds=358200, interrupt_seconds=359880)
    assert launcher.runtime_budget(100, smoke=True) == dict(
        hard_seconds=900, training_seconds=810, interrupt_seconds=855)


@pytest.mark.parametrize('obstacle', ['missing', 'low_memory', 'hardware', 'none_eligible'])
def test_require_all_gpus_fails_before_execution_or_output(tmp_path, monkeypatch, obstacle):
    config = tmp_path / 'config.yaml'
    config.write_text('{}\n')
    run = tmp_path / 'new_run'
    observed = [gpu(0), gpu(1), gpu(2), gpu(3)]
    if obstacle == 'missing':
        observed.pop()
    elif obstacle == 'low_memory':
        observed[-1] = gpu(3, free=20)
    elif obstacle == 'hardware':
        observed[-1] = gpu(3, name='NVIDIA H200')
    else:
        observed = [gpu(index, free=20) for index in range(4)]
    monkeypatch.setattr(launcher, 'sample_gpus', lambda *_: [snapshot(*observed)])
    monkeypatch.setattr(launcher, 'execute', lambda *_: pytest.fail('Incomplete GPU set launched training'))
    with pytest.raises(RuntimeError, match='All requested GPUs are required'):
        launcher.main(['--config', str(config), '--run', str(run), '--max-hours', '100',
                       '--gpus', '0', '1', '2', '3', '--require-all-gpus'])
    assert not run.exists()
    assert not any(path.exists() for path in launcher.output_paths(run))


def test_calendar_100h_config_is_fresh_conservative_and_keeps_full_c40_profile():
    from pfn_ts.modules.time import time_feature_dim
    from pfn_ts.synthetic.config import load_config

    config = load_config(launcher.ROOT / 'configs/experiment/synthetic_full40_running_calendar_100h_lr1e5.yaml')
    assert config['module']['time_feature_mode'] == 'running_calendar'
    assert time_feature_dim(config['module']) == 19
    assert config['data']['calendar_start'] == '2000-01-01 00:00:00'
    assert (config['data']['channels'], config['data']['lookback'], config['data']['horizon']) == (40, 96, 96)
    assert config['data']['channel_mix'] == []
    assert config['module']['features_per_variable'] == 4
    assert config['policy']['mode'] == 'frozen'
    assert config['training']['lr'] == 1e-5
    assert config['training']['scheduler']['name'] == 'none'
    assert config['training']['max_updates'] == 1000000
    assert config['training']['early_stopping']['enabled'] is False
    assert (config['training']['batch_size'], config['training']['grad_accum_steps'],
            config['training']['target_chunk_size'], config['backbone']['task_chunk_size']) == (1, 4, 4, 4)
    assert config['validation']['num_episodes'] == 256
    assert config['strict_synthetic'] is True
    for path in [config['data']['train_corpus'], config['data']['validation_corpus'],
                 config['backbone']['manifest']]:
        assert not Path(path).is_absolute()


def test_exact_four_gpu_100h_dry_run_preserves_uuid_mapping_and_writes_nothing(
        tmp_path, monkeypatch, capsys):
    config = launcher.ROOT / 'configs/experiment/synthetic_full40_running_calendar_100h_lr1e5.yaml'
    run = tmp_path / 'calendar_100h'
    monkeypatch.setattr(launcher, 'sample_gpus', lambda *_: [snapshot(
        gpu(0, free=36), gpu(1, free=44), gpu(2, free=40), gpu(3, free=42),
        gpu(7, free=48))])
    monkeypatch.setattr(launcher, 'execute', lambda *_: pytest.fail('Dry run launched training'))
    assert launcher.main(['--config', str(config), '--run', str(run), '--max-hours', '100',
                          '--gpus', '0', '1', '2', '3', '--require-all-gpus', '--dry-run']) == 0
    output = capsys.readouterr().out
    plan = json.loads(output[output.index('{\n'):])
    assert plan['requested_gpus'] == [0, 1, 2, 3]
    assert plan['require_all_gpus'] is True
    assert [gpu['physical_index'] for gpu in plan['selected_gpus']] == [1, 3, 2, 0]
    assert [gpu['logical_device'] for gpu in plan['selected_gpus']] == [
        'cuda:0', 'cuda:1', 'cuda:2', 'cuda:3']
    assert plan['environment_overrides']['CUDA_VISIBLE_DEVICES'] == 'GPU-1,GPU-3,GPU-2,GPU-0'
    assert plan['budget'] == dict(
        hard_seconds=360000, training_seconds=358200, interrupt_seconds=359880)
    command = plan['command']
    assert float(command[command.index('--max-runtime-hours') + 1]) == 99.5
    assert command[command.index('--target-devices') + 1:command.index('--length-mode')] == [
        'cuda:0', 'cuda:1', 'cuda:2', 'cuda:3']
    assert not run.exists()
    assert not any(path.exists() for path in launcher.output_paths(run))


class Clock:
    value = 0.0

    def monotonic(self):
        return self.value

    def sleep(self, seconds):
        self.value += seconds


class Process:
    pid = 987654
    returncode = None

    def __init__(self, clock, stop_on_interrupt):
        self.clock = clock
        self.stop_on_interrupt = stop_on_interrupt
        self.signals = []

    def poll(self):
        return self.returncode

    def send_signal(self, signum):
        self.signals.append((self.clock.value, signum))
        if self.stop_on_interrupt:
            self.returncode = 130

    def wait(self, timeout):
        assert self.returncode is not None
        return self.returncode


@pytest.mark.parametrize('cooperative', [True, False])
def test_watchdog_interrupts_parent_before_hard_group_deadline(cooperative):
    clock = Clock()
    process = Process(clock, cooperative)
    killed, events = [], []

    def kill(pid, signum):
        killed.append((clock.value, pid, signum))
        process.returncode = -9

    budget = dict(hard_seconds=20, interrupt_seconds=18)
    code, status = launcher.supervise(process, budget, 0, record=events.append,
                                      monotonic=clock.monotonic, sleep=clock.sleep,
                                      terminate_group=kill)
    assert process.signals == [(18, signal.SIGINT)]
    if cooperative:
        assert (code, status) == (130, 'budget_interrupted')
        assert killed == []
        assert events == ['budget_sigint']
    else:
        assert (code, status) == (-9, 'hard_deadline_kill')
        assert killed == [(20, process.pid, signal.SIGKILL)]
        assert events == ['budget_sigint', 'hard_deadline_kill']


def test_bootstrap_preserves_multiprocessing_spawn(tmp_path):
    script = tmp_path / 'spawn_check.py'
    script.write_text(
        'import multiprocessing, signal\n'
        'def worker():\n'
        '    print("worker-ok", flush=True)\n'
        'if __name__ == "__main__":\n'
        '    assert signal.getsignal(signal.SIGINT) == signal.default_int_handler\n'
        '    process = multiprocessing.get_context("spawn").Process(target=worker)\n'
        '    process.start()\n'
        '    process.join(timeout=10)\n'
        '    assert process.exitcode == 0\n'
    )
    result = subprocess.run([sys.executable, '-c', launcher.BOOTSTRAP, str(script)],
                            check=True, text=True, capture_output=True, timeout=20)
    assert 'worker-ok' in result.stdout


def subprocess_plan(tmp_path, code, *arguments, hard_seconds=8, interrupt_seconds=7):
    return dict(run=str(tmp_path / 'run'),
                command=[sys.executable, '-u', '-c', code, *map(str, arguments)],
                environment_overrides={},
                budget=dict(hard_seconds=hard_seconds, training_seconds=hard_seconds / 2,
                            interrupt_seconds=interrupt_seconds))


def test_execute_streams_stdout_and_stderr_before_child_exits(tmp_path, monkeypatch):
    acknowledgement = tmp_path / 'console_received_both'
    markers = ('LIVE-TRAIN-STDOUT', 'LIVE-TRAIN-STDERR')

    class AcknowledgingConsole(io.StringIO):
        def write(self, message):
            written = super().write(message)
            if all(marker in self.getvalue() for marker in markers):
                acknowledgement.touch()
            return written

    console = AcknowledgingConsole()
    monkeypatch.setattr(launcher.sys, 'stdout', console)
    code = (
        'from pathlib import Path\n'
        'import sys, time\n'
        f'print({markers[0]!r}, flush=True)\n'
        f'print({markers[1]!r}, file=sys.stderr, flush=True)\n'
        'acknowledgement = Path(sys.argv[1])\n'
        'deadline = time.monotonic() + 3\n'
        'while not acknowledgement.exists() and time.monotonic() < deadline:\n'
        '    time.sleep(0.01)\n'
        'sys.exit(0 if acknowledgement.exists() else 23)\n'
    )
    plan = subprocess_plan(tmp_path, code, acknowledgement)
    assert launcher.execute(plan) == 0
    assert acknowledgement.exists(), 'Console must receive both streams while the child is running'
    log_path, record_path = launcher.output_paths(Path(plan['run']))
    for marker in markers:
        assert marker in console.getvalue()
        assert marker in log_path.read_text()
    saved = json.loads(record_path.read_text())
    assert saved['status'] == 'completed'
    assert saved['returncode'] == 0


def test_execute_silent_child_cannot_block_hard_deadline(tmp_path):
    code = 'import signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN); time.sleep(30)'
    plan = subprocess_plan(tmp_path, code, hard_seconds=3, interrupt_seconds=1)
    started = time.monotonic()
    assert launcher.execute(plan) == 124
    assert time.monotonic() - started < 5
    log_path, record_path = launcher.output_paths(Path(plan['run']))
    assert log_path.read_text() == ''
    saved = json.loads(record_path.read_text())
    assert saved['status'] == 'hard_deadline_kill'
    assert saved['returncode'] == -signal.SIGKILL
    assert [item['event'] for item in saved['events']] == ['budget_sigint', 'hard_deadline_kill']


def test_execute_reaps_worker_holding_output_pipe_before_reader_join(tmp_path, monkeypatch):
    console = io.StringIO()
    monkeypatch.setattr(launcher.sys, 'stdout', console)
    worker_pid_path = tmp_path / 'worker.pid'
    code = (
        'from pathlib import Path\n'
        'import subprocess, sys\n'
        'worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])\n'
        'Path(sys.argv[1]).write_text(str(worker.pid))\n'
        'print("FINAL-PARENT-LINE", flush=True)\n'
    )
    plan = subprocess_plan(tmp_path, code, worker_pid_path)
    started = time.monotonic()
    try:
        assert launcher.execute(plan) == 0
        assert time.monotonic() - started < 5
        log_path, record_path = launcher.output_paths(Path(plan['run']))
        assert 'FINAL-PARENT-LINE' in console.getvalue()
        assert 'FINAL-PARENT-LINE' in log_path.read_text()
        assert json.loads(record_path.read_text())['status'] == 'completed'
        worker_pid = int(worker_pid_path.read_text())
        # SIGKILL delivery is asynchronous; on one CPU the parent may observe
        # a runnable child before the kernel schedules its exit. Yield briefly
        # before checking that cleanup took effect. A zombie awaits host reaping.
        proc_stat = Path(f'/proc/{worker_pid}/stat')
        deadline = time.monotonic() + 1
        while True:
            try:
                state = proc_stat.read_text().rsplit(')', 1)[1].split()[0]
            except FileNotFoundError:
                state = None
            if state in (None, 'Z') or time.monotonic() >= deadline:
                break
            time.sleep(0.01)
        assert state in (None, 'Z')
    finally:
        if worker_pid_path.exists():
            try:
                os.kill(int(worker_pid_path.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass
