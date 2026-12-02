"""Persistent CPU debug workers; these are not real LimiX GPU benchmarks."""
from __future__ import annotations

from copy import deepcopy
import csv
import multiprocessing
from pathlib import Path

import numpy as np
import pytest
import torch

from pfn_ts.data.episodes import EpisodeBatch, ForecastInputs
from pfn_ts.engine.repro import state_digest
from pfn_ts.model import TemporalPFN
from pfn_ts.synthetic.optimization import full_target_backward
from pfn_ts.synthetic.parallel import TargetParallelExecutor


def debug_model(*, dropout=0.0):
    cfg = {
        'run': {'variant': 'B2', 'device': 'cpu'},
        'module': {'d_model': 8, 'n_heads': 2, 'n_layers': 1,
                   'dropout': dropout, 'features_per_variable': 2,
                   'periods_hours': [6., 24.], 'time_scale_hours': 96.,
                   'context_std_eps': 1e-3},
        'backbone': {'name': 'debug_ridge', 'task_chunk_size': 3,
                     'checkpoint_tasks': False},
        'policy': {'mode': 'frozen', 'last_n_blocks': 1},
        'training': {'lr': 1e-3},
    }
    return TemporalPFN(cfg).train()


def batch(*, channels=7, batch_size=2, seed=724, lookback=8, horizon=5):
    rng = torch.Generator().manual_seed(seed)
    context = torch.randn(batch_size, lookback, channels, generator=rng)
    target = torch.randn(batch_size, horizon, channels, generator=rng)
    times = torch.arange(lookback + horizon, dtype=torch.float64).expand(batch_size, -1)
    return EpisodeBatch(ForecastInputs(context, times[:, :lookback], times[:, lookback:]),
                        target, torch.arange(batch_size))


def slice_batch(value, start, stop):
    return EpisodeBatch(ForecastInputs(value.inputs.z_context[start:stop],
                                       value.inputs.t_context[start:stop],
                                       value.inputs.t_query[start:stop]),
                        value.target[start:stop], value.origins[start:stop])


def assert_exact_state(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for name in expected:
            assert_exact_state(actual[name], expected[name])
    elif isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            assert_exact_state(a, b)
    else:
        assert actual == expected


def assert_exact_gradients(actual, expected):
    expected_parameters = dict(expected.feature_generator.named_parameters())
    for name, parameter in actual.feature_generator.named_parameters():
        reference = expected_parameters[name]
        assert parameter.grad is not None and reference.grad is not None, name
        torch.testing.assert_close(parameter.grad, reference.grad, rtol=0, atol=0,
                                   msg=lambda message: f'{name}: {message}')
    assert all(parameter.grad is None for parameter in actual.backbone.parameters())


def active_pids():
    return {process.pid for process in multiprocessing.active_children()}


@pytest.mark.parametrize('dropout', [0.0, 0.2])
@pytest.mark.parametrize('device_count', [1, 2, 3, 4])
def test_persistent_workers_preserve_three_adamw_updates_and_rng(dropout, device_count):
    torch.manual_seed(817)
    reference = debug_model(dropout=dropout)
    # A worker must receive the actual frozen snapshot, not a fresh default PFN.
    with torch.no_grad():
        reference.backbone.log_alpha.fill_(-1.3)
    parallel = deepcopy(reference)
    frozen = state_digest(reference.backbone)
    optimizer_a = torch.optim.AdamW(reference.optimizer_groups(), weight_decay=1e-4)
    optimizer_b = torch.optim.AdamW(parallel.optimizer_groups(), weight_decay=1e-4)
    initial_pids = active_pids()
    rng_before_start = torch.random.get_rng_state()
    with TargetParallelExecutor(parallel, ['cpu'] * device_count) as executor:
        assert torch.equal(torch.random.get_rng_state(), rng_before_start)
        worker_pids = active_pids() - initial_pids
        assert len(worker_pids) == device_count - 1
        for update in range(3):
            value = batch(seed=724 + update)
            optimizer_a.zero_grad(set_to_none=True)
            optimizer_b.zero_grad(set_to_none=True)
            before = torch.random.get_rng_state()
            expected, expected_report = full_target_backward(reference, value, target_chunk_size=3)
            after_reference = torch.random.get_rng_state()
            torch.random.set_rng_state(before)
            actual, report = executor.backward(value, target_chunk_size=3)
            assert actual == expected
            assert torch.equal(torch.random.get_rng_state(), after_reference)
            assert_exact_gradients(parallel, reference)
            # Fourteen targets form five chunks; a chunk crosses episode 0 -> 1.
            for key in ('target_tasks', 'target_elements', 'target_chunks',
                        'target_coverage', 'feature_count', 'loss_divisor',
                        'target_chunking_applied', 'output_mode', 'scalar_task_core',
                        'backbone_gradients'):
                assert report[key] == expected_report[key]
            assert report['target_chunks'] == 5
            assert report['ordered_chunk_accumulation'] is True
            assert report['devices'] == ['cpu'] * device_count
            assert len(report['chunks_per_device']) == device_count
            assert sum(report['chunks_per_device']) == 5
            assert len(report['active_devices']) == device_count
            assert report['debug_only'] is True
            norm_a = torch.nn.utils.clip_grad_norm_(reference.feature_generator.parameters(), 1.0)
            norm_b = torch.nn.utils.clip_grad_norm_(parallel.feature_generator.parameters(), 1.0)
            assert torch.equal(norm_a, norm_b)
            optimizer_a.step()
            optimizer_b.step()
            assert_exact_state(parallel.feature_generator.state_dict(), reference.feature_generator.state_dict())
            assert_exact_state(optimizer_b.state_dict(), optimizer_a.state_dict())
            assert active_pids() - initial_pids == worker_pids
    assert active_pids() == initial_pids
    assert state_digest(parallel.backbone) == state_digest(reference.backbone) == frozen


@pytest.mark.parametrize('device_count', [1, 2, 3, 4])
def test_unequal_microbatch_accumulation_and_partial_last_chunk_are_exact(device_count):
    torch.manual_seed(123)
    reference = debug_model()
    parallel = deepcopy(reference)
    value = batch(batch_size=3)
    with TargetParallelExecutor(parallel, ['cpu'] * device_count) as executor:
        for first, last in ((0, 2), (2, 3)):
            microbatch = slice_batch(value, first, last)
            divisor = 3 / (last - first)
            expected, _ = full_target_backward(reference, microbatch, target_chunk_size=4,
                                               loss_divisor=divisor)
            actual, report = executor.backward(microbatch, target_chunk_size=4,
                                               loss_divisor=divisor)
            assert actual == expected
            assert report['loss_divisor'] == divisor
            assert report['target_tasks'] == (last - first) * 7
            assert_exact_gradients(parallel, reference)


def test_single_chunk_fallback_matches_reference_and_preserves_rng():
    torch.manual_seed(19)
    reference = debug_model()
    parallel = deepcopy(reference)
    value = batch(batch_size=1, channels=3)
    before = torch.random.get_rng_state()
    expected, _ = full_target_backward(reference, value, target_chunk_size=16)
    with TargetParallelExecutor(parallel, ['cpu', 'cpu']) as executor:
        actual, report = executor.backward(value, target_chunk_size=16)
    assert actual == expected and report['target_chunks'] == 1
    assert_exact_gradients(parallel, reference)
    assert torch.equal(torch.random.get_rng_state(), before)


@pytest.mark.parametrize('feature_mode', ['trainable', 'frozen'])
def test_single_device_executor_preserves_trainable_multi_output_backend(feature_mode):
    torch.manual_seed(419)
    cfg = deepcopy(debug_model(dropout=0.2).cfg)
    cfg['data'] = {'lookback': 8}
    cfg['backbone'].update(name='mlp', mlp_hidden_dims=[8], mlp_dropout=0.2)
    cfg['policy'].update(mode='full', feature_mode=feature_mode, pfn_lr=1e-3)
    reference = TemporalPFN(cfg).train()
    parallel = deepcopy(reference)
    value = batch()
    before = torch.random.get_rng_state()
    expected, expected_report = full_target_backward(reference, value, target_chunk_size=3)
    after_reference = torch.random.get_rng_state()
    torch.random.set_rng_state(before)
    initial_pids = active_pids()
    with TargetParallelExecutor(parallel, ['cpu']) as executor:
        assert active_pids() == initial_pids
        actual, report = executor.backward(value, target_chunk_size=3)
    assert actual == expected
    assert torch.equal(torch.random.get_rng_state(), after_reference)
    assert report['scalar_task_core'] is False
    assert report['target_chunking_applied'] is False
    assert_exact_state(report['backbone_gradients'], expected_report['backbone_gradients'])
    assert_exact_state({name: parameter.grad for name, parameter in parallel.named_parameters()},
                       {name: parameter.grad for name, parameter in reference.named_parameters()})
    for model in (reference, parallel):
        torch.optim.AdamW(model.optimizer_groups(), weight_decay=1e-4).step()
    assert_exact_state(parallel.state_dict(), reference.state_dict())
    assert active_pids() == initial_pids


def test_nonfinite_input_failure_propagates_and_closes_child():
    model = debug_model()
    value = batch(batch_size=2, channels=3)
    # The backend validates complete inputs before partitioning scalar tasks.
    value.inputs.z_context[1].fill_(float('nan'))
    initial_pids = active_pids()
    with pytest.raises((ValueError, RuntimeError), match='NaN|Inf|finite|worker'):
        with TargetParallelExecutor(model, ['cpu', 'cpu']) as executor:
            executor.backward(value, target_chunk_size=1)
    assert active_pids() == initial_pids


def test_context_exception_closes_persistent_child():
    initial_pids = active_pids()
    with pytest.raises(LookupError, match='caller failed'):
        with TargetParallelExecutor(debug_model(), ['cpu', 'cpu']):
            assert len(active_pids() - initial_pids) == 1
            raise LookupError('caller failed')
    assert active_pids() == initial_pids


def test_worker_exit_is_reported_instead_of_waiting_forever():
    initial_pids = active_pids()
    with TargetParallelExecutor(debug_model(), ['cpu', 'cpu']) as executor:
        worker, = [child for child in multiprocessing.active_children()
                   if child.pid not in initial_pids]
        worker.terminate()
        worker.join(timeout=5)
        assert not worker.is_alive()
        with pytest.raises(RuntimeError, match='worker|Worker|exited|exit|pipe|closed'):
            executor.backward(batch(), target_chunk_size=3)
    assert active_pids() == initial_pids


def test_idle_workers_rejoin_after_fewer_chunks_than_requested_devices():
    torch.manual_seed(912)
    reference = debug_model(dropout=0.2)
    parallel = deepcopy(reference)
    initial_pids = active_pids()
    with TargetParallelExecutor(parallel, ['cpu'] * 4) as executor:
        worker_pids = active_pids() - initial_pids
        assert len(worker_pids) == 3
        # Two chunks, one chunk, four chunks, three chunks: idle children must
        # remain usable, and no delayed result may leak into the next batch.
        for channels in (3, 1, 7, 5):
            value = batch(channels=channels, batch_size=1)
            reference.zero_grad(set_to_none=True)
            parallel.zero_grad(set_to_none=True)
            before = torch.random.get_rng_state()
            expected, expected_report = full_target_backward(reference, value, target_chunk_size=2)
            after_reference = torch.random.get_rng_state()
            torch.random.set_rng_state(before)
            actual, report = executor.backward(value, target_chunk_size=2)
            assert actual == expected
            assert report['target_tasks'] == channels
            assert report['target_chunks'] == expected_report['target_chunks']
            assert report['target_elements'] == value.target.numel()
            assert report['target_coverage'] == f'{channels}/{channels}'
            assert len(report['chunks_per_device']) == 4
            assert sum(report['chunks_per_device']) == expected_report['target_chunks']
            assert sum(count > 0 for count in report['chunks_per_device']) == min(
                4, expected_report['target_chunks'])
            assert_exact_gradients(parallel, reference)
            assert torch.equal(torch.random.get_rng_state(), after_reference)
            assert active_pids() - initial_pids == worker_pids
    assert active_pids() == initial_pids


def test_one_failed_worker_closes_all_other_workers():
    initial_pids = active_pids()
    with TargetParallelExecutor(debug_model(), ['cpu'] * 4) as executor:
        workers = sorted((child for child in multiprocessing.active_children()
                          if child.pid not in initial_pids), key=lambda child: child.pid)
        assert len(workers) == 3
        # Earlier workers may already receive work before the final send fails.
        workers[-1].terminate()
        workers[-1].join(timeout=5)
        assert not workers[-1].is_alive()
        with pytest.raises(RuntimeError, match='worker|Worker|exited|exit|pipe|closed'):
            executor.backward(batch(), target_chunk_size=2)
        assert active_pids() == initial_pids
        assert all(not child.is_alive() for child in workers)
    assert active_pids() == initial_pids


@pytest.mark.parametrize('devices, primary', [
    ('cuda:4,cuda:6', 'cuda:4'),
    (['cuda:4', 'cuda:4'], 'cuda:4'),
    (['cuda:4', 'cuda:6', 'cuda:6'], 'cuda:4'),
    (['cuda:4', 'cpu'], 'cuda:4'),
    (['cuda', 'cuda:6'], 'cuda'),
    (['cuda:4', 'cuda:6'], 'cuda:0'),
    (['cpu', 'cpu'], 'cpu'),
])
def test_config_rejects_invalid_or_nondebug_cpu_device_assignments(devices, primary):
    from pfn_ts.synthetic.config import load_config, validate_config

    cfg = load_config(Path(__file__).parents[1] / 'configs/experiment/synthetic_full160.yaml')
    cfg['run'].update(device=primary, target_devices=devices)
    with pytest.raises(ValueError, match='device|CUDA'):
        validate_config(cfg)


@pytest.mark.parametrize('devices', [
    ['cuda:4'], ['cuda:4', 'cuda:6'], ['cuda:4', 'cuda:6', 'cuda:7'],
    ['cuda:4', 'cuda:5', 'cuda:6', 'cuda:7'],
])
def test_cli_selects_primary_gpu_without_changing_training_objective(devices):
    from pfn_ts.synthetic.cli import _config_from_args, build_parser

    parser = build_parser()
    default = _config_from_args(parser.parse_args(['check-config']))
    parallel = _config_from_args(parser.parse_args(['check-config', '--target-devices', *devices]))
    assert parallel['run']['device'] == 'cuda:4'
    assert parallel['run']['target_devices'] == devices
    assert parallel['training'] == default['training']
    assert parallel['data'] == default['data']
    assert parallel['module'] == default['module']


@pytest.mark.parametrize('filename, feature_mode', [
    ('synthetic_full160.yaml', 'frozen'), ('synthetic_full40_mlp.yaml', 'trainable'),
])
def test_single_device_config_allows_existing_backbone_adaptation(filename, feature_mode):
    from pfn_ts.synthetic.config import load_config, validate_config

    cfg = load_config(Path(__file__).parents[1] / 'configs/experiment' / filename)
    cfg['run'].update(device='cpu', target_devices=['cpu'])
    cfg['policy'].update(mode='full', feature_mode=feature_mode)
    validate_config(cfg)


def test_cli_remaps_existing_device_pair_before_config_validation(tmp_path):
    import yaml
    from pfn_ts.synthetic.cli import _config_from_args, build_parser
    from pfn_ts.synthetic.config import load_config

    cfg = load_config(Path(__file__).parents[1] / 'configs/experiment/synthetic_full160.yaml')
    cfg['run'].update(device='cuda:4', target_devices=['cuda:4', 'cuda:6'])
    path = tmp_path / 'existing_pair.yaml'
    path.write_text(yaml.safe_dump(cfg))
    args = build_parser().parse_args([
        'check-config', '--config', str(path), '--device', 'cuda:0',
        '--target-devices', 'cuda:0', 'cuda:1'])
    actual = _config_from_args(args)
    assert actual['run']['device'] == 'cuda:0'
    assert actual['run']['target_devices'] == ['cuda:0', 'cuda:1']
    assert actual['training'] == cfg['training']


def test_legacy_update_alias_override_survives_device_defaults(tmp_path):
    import yaml
    from pfn_ts.synthetic.config import load_config

    legacy = load_config(Path(__file__).parents[1] / 'configs/experiment/synthetic_full160.yaml')
    legacy['training']['updates'] = legacy['training'].pop('max_updates')
    legacy['run'].pop('target_devices')
    path = tmp_path / 'legacy.yaml'
    path.write_text(yaml.safe_dump(legacy))
    actual = load_config(path, ['training.updates=17', 'run.device=cuda:4',
                                'run.target_devices=[cuda:4,cuda:6]'])
    assert actual['training']['max_updates'] == 17
    assert 'updates' not in actual['training']
    assert actual['run']['target_devices'] == ['cuda:4', 'cuda:6']


@pytest.fixture
def corpus_config(tmp_path):
    pa = pytest.importorskip('pyarrow')
    from pyarrow import ipc
    from pfn_ts.synthetic.config import load_config
    from pfn_ts.synthetic.corpus import import_arrow

    rng = np.random.default_rng(837)
    sources = []
    for family, rows, size in (('correlated', 1, 8 * 160), ('independent', 161, 8)):
        source = tmp_path / f'{family}.arrow'
        table = pa.table({'target': [rng.normal(size=size).astype(np.float32).tolist()
                                    for _ in range(rows)]})
        with pa.OSFile(str(source), 'wb') as sink:
            with ipc.new_file(sink, table.schema) as writer:
                writer.write_table(table)
        sources.append(source)
    corpus = tmp_path / 'corpus'
    import_arrow([sources[0]], [sources[1]], corpus, origin='test_fixture',
                 namespace='parallel-resume', purpose='train', recipe={'fixture': True},
                 length=8, smoke=True)
    cfg = load_config(Path(__file__).parents[1] / 'configs/experiment/synthetic_full160.yaml')
    cfg.update(profile_name='debug_smoke', debug_smoke=True)
    cfg['run'].update(device='cpu', target_devices=[], seed=42)
    cfg['data'].update(train_corpus=str(corpus), lookback=4, horizon=3,
                       crop_stride=1, independent_first_updates=0)
    cfg['module'].update(d_model=4, n_heads=1, n_layers=1, dropout=0.2,
                         features_per_variable=1, periods_hours=[6.], time_feature_mode='relative')
    cfg['backbone'].update(name='debug_ridge', checkpoint_tasks=False, task_chunk_size=31)
    cfg['training'].update(max_updates=3, target_chunk_size=31, log_every=1,
                           save_last_every=1, allow_debug_backbone=True)
    cfg['validation'].update(mode='none', selection_source=None)
    return cfg


def test_runner_resume_single_parallel_single_is_exact(tmp_path, corpus_config):
    from pfn_ts.synthetic import checkpoints, runner

    cfg = corpus_config
    uninterrupted = tmp_path / 'uninterrupted'
    runner.train(cfg, uninterrupted)
    expected = checkpoints.read(uninterrupted / 'last.pt')

    resumed = tmp_path / 'resumed'
    cfg['training']['max_updates'] = 1
    runner.train(cfg, resumed)
    cfg['training']['max_updates'] = 2
    cfg['run']['target_devices'] = ['cpu', 'cpu']
    runner.train(cfg, resumed, resume=resumed / 'last.pt')
    cfg['training']['max_updates'] = 3
    cfg['run']['target_devices'] = []
    runner.train(cfg, resumed, resume=resumed / 'last.pt')
    actual = checkpoints.read(resumed / 'last.pt')
    assert actual['global_update'] == expected['global_update'] == 3
    for key in ('feature_state', 'optimizer', 'sampler_state', 'rng', 'selection'):
        assert_exact_state(actual[key], expected[key])
    assert actual['backbone_current_digest'] == expected['backbone_current_digest']
    for key in ('optimizer_updates', 'microbatches', 'episodes', 'target_tasks', 'forecast_values'):
        assert actual['throughput'][key] == expected['throughput'][key]


def test_worker_startup_failure_keeps_history_and_exact_single_device_resume(
        tmp_path, corpus_config, monkeypatch):
    from pfn_ts.synthetic import checkpoints, parallel, runner

    cfg = corpus_config
    cfg['training']['max_updates'] = 2
    uninterrupted = tmp_path / 'uninterrupted'
    runner.train(cfg, uninterrupted)
    expected = checkpoints.read(uninterrupted / 'last.pt')

    failed = tmp_path / 'failed'
    cfg['run']['target_devices'] = ['cpu', 'cpu']

    def fail_startup(*args, **kwargs):
        # Even failure-side RNG use must disappear when last.pt is restored.
        torch.rand(3)
        raise RuntimeError('fixture worker startup failed')

    with monkeypatch.context() as patch:
        patch.setattr(parallel, 'TargetParallelExecutor', fail_startup)
        with pytest.raises(RuntimeError, match='fixture worker startup failed'):
            runner.train(cfg, failed)
    initial = checkpoints.read(failed / 'initial.pt')
    last = checkpoints.read(failed / 'last.pt')
    assert initial['global_update'] == last['global_update'] == 0
    for key in ('feature_state', 'optimizer', 'sampler_state', 'rng'):
        assert_exact_state(last[key], initial[key])
    with (failed / 'history.csv').open(newline='') as stream:
        history = csv.DictReader(stream)
        assert history.fieldnames and history.fieldnames[0] == 'global_update'
        assert 'loss' in history.fieldnames and 'feature_width' in history.fieldnames
        assert list(history) == []

    cfg['run']['target_devices'] = []
    runner.train(cfg, failed, resume=failed / 'last.pt')
    actual = checkpoints.read(failed / 'last.pt')
    assert actual['global_update'] == expected['global_update'] == 2
    for key in ('feature_state', 'optimizer', 'sampler_state', 'rng', 'selection'):
        assert_exact_state(actual[key], expected[key])
    with (failed / 'history.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert [row['global_update'] for row in rows] == ['1', '2']


def test_profile_rejects_target_parallel_before_model_rng_or_cuda_work(tmp_path, monkeypatch):
    from pfn_ts.synthetic import runner
    from pfn_ts.synthetic.config import load_config

    cfg = load_config(Path(__file__).parents[1] / 'configs/experiment/synthetic_full160.yaml')
    cfg['run'].update(device='cuda:4', target_devices=['cuda:4', 'cuda:6'])

    def forbidden(*args, **kwargs):
        pytest.fail('Unsupported parallel profile reached model, RNG, or CUDA work')

    monkeypatch.setattr(runner, 'TemporalPFN', forbidden)
    monkeypatch.setattr(runner, 'seed_all', forbidden)
    monkeypatch.setattr(runner, 'profile_full_update', forbidden)
    monkeypatch.setattr(torch.cuda, 'is_available', forbidden)
    monkeypatch.setattr(torch.cuda, 'set_device', forbidden)
    output = tmp_path / 'profile.json'
    with pytest.raises(ValueError, match='benchmark_target_parallel'):
        runner.profile(cfg, output)
    assert not output.exists()


def test_seasonal_residual_parallel_matches_single_device():
    torch.manual_seed(711)
    reference = debug_model()
    reference.cfg['seasonal_residual'] = {'enabled': True, 'periods_hours': [6., 24.]}
    parallel = deepcopy(reference)
    value = batch(batch_size=2, channels=7, lookback=32, horizon=5)
    expected, reference_report = full_target_backward(reference, value, target_chunk_size=3)
    with TargetParallelExecutor(parallel, ['cpu', 'cpu']) as executor:
        actual, report = executor.backward(value, target_chunk_size=3)
    assert actual == expected
    assert report['target_coverage'] == reference_report['target_coverage'] == '7/7'
    assert_exact_gradients(parallel, reference)
