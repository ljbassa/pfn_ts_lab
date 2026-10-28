"""Changing-shape CPU equivalence, optimizer scheduling and exact resume."""
from copy import deepcopy
import csv
import math
from pathlib import Path

import pytest
import torch

from pfn_ts.engine.repro import state_digest
from pfn_ts.synthetic import checkpoints, runner
from pfn_ts.synthetic.config import load_config
from pfn_ts.synthetic.optimization import full_target_backward
from pfn_ts.synthetic.parallel import TargetParallelExecutor
from pfn_ts.synthetic.schedules import restore_scheduler
from test_fresh_corpus import fixture_bank
from test_target_parallel import (
    active_pids, assert_exact_gradients, assert_exact_state, batch, debug_model,
)


ROOT = Path(__file__).parents[1]
PAIRS = [[4, 3], [7, 2], [4, 5]]


@pytest.mark.parametrize('device_count', [2, 3, 4])
def test_varying_lengths_channels_and_equal_microbatch_weighting_are_exact(device_count):
    torch.manual_seed(813)
    reference = debug_model(dropout=0.2)
    parallel = deepcopy(reference)
    optimizers = [torch.optim.AdamW(model.optimizer_groups(), weight_decay=1e-4)
                  for model in (reference, parallel)]
    training = dict(lr=1e-3, scheduler=dict(name='cosine', start_update=0,
                                         end_update=3, min_lr=1e-5))
    schedulers = [restore_scheduler(optimizer, training, 0, starting=True)
                  for optimizer in optimizers]
    frozen = state_digest(reference.backbone)
    lengths = [(4, 9, 3), (9, 2, 7), (7, 4, 5)]
    unequal_weighting_observed = False
    with TargetParallelExecutor(parallel, ['cpu'] * device_count) as executor:
        for update in range(3):
            # Unequal H and C must still contribute one equally weighted mean
            # per microbatch, rather than weighting the long forecast more.
            values = [batch(lookback=l, horizon=h, channels=c, batch_size=2,
                            seed=1100 + update * 2 + offset)
                      for offset, (l, h, c) in enumerate(
                          (lengths[update], lengths[(update + 1) % len(lengths)]))]
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            before = torch.random.get_rng_state()
            expected = [full_target_backward(reference, value, target_chunk_size=4,
                                              loss_divisor=2) for value in values]
            after_reference = torch.random.get_rng_state()
            torch.random.set_rng_state(before)
            actual = [executor.backward(value, target_chunk_size=4, loss_divisor=2)
                      for value in values]
            assert torch.equal(torch.random.get_rng_state(), after_reference)
            for value, (actual_loss, report), (expected_loss, expected_report) in zip(
                    values, actual, expected):
                b, l, c = value.inputs.z_context.shape
                h = value.target.shape[1]
                assert actual_loss == expected_loss
                assert report['loss_divisor'] == 2
                assert report['target_elements'] == b * h * c
                assert report['target_tasks'] == b * c
                assert report['target_chunks'] == math.ceil(b * c / 4)
                for key in ('horizon', 'channels', 'feature_count', 'input_grad_norm',
                            'target_chunking_applied', 'output_mode', 'scalar_task_core',
                            'backbone_gradients'):
                    assert_exact_state(report[key], expected_report[key])
            losses = [item[0] for item in actual]
            counts = [value.target.numel() for value in values]
            equal_mean = sum(losses) / len(losses)
            element_mean = sum(loss * count for loss, count in zip(losses, counts)) / sum(counts)
            unequal_weighting_observed |= not math.isclose(equal_mean, element_mean, rel_tol=1e-5)
            assert_exact_gradients(parallel, reference)
            norms = [torch.nn.utils.clip_grad_norm_(model.feature_generator.parameters(), 1.0)
                     for model in (reference, parallel)]
            assert torch.equal(*norms)
            assert_exact_gradients(parallel, reference)
            for optimizer, scheduler in zip(optimizers, schedulers):
                optimizer.step()
                scheduler.step(update + 1)
            assert_exact_state(parallel.feature_generator.state_dict(), reference.feature_generator.state_dict())
            assert_exact_state(optimizers[1].state_dict(), optimizers[0].state_dict())
            assert_exact_state(schedulers[1].state_dict(), schedulers[0].state_dict())
    assert unequal_weighting_observed
    assert state_digest(parallel.backbone) == state_digest(reference.backbone) == frozen


@pytest.fixture
def length_parallel_config(tmp_path):
    roots = {purpose: fixture_bank(
        tmp_path, purpose, purpose=purpose, seed=seed, length=16, channels=20,
        correlated_count=2, independent_count=41).root
        for purpose, seed in [('train', 193), ('validation', 817)]}
    cfg = load_config(ROOT / 'configs/experiment/synthetic_full160.yaml')
    cfg.update(profile_name='debug_smoke', debug_smoke=True)
    cfg['run'].update(device='cpu', target_devices=[], seed=42)
    cfg['data'].update(train_corpus=str(roots['train']), validation_corpus=str(roots['validation']),
                       channels=20, lookback=4, horizon=3, length_mode='custom',
                       length_pairs=deepcopy(PAIRS), crop_stride=1, independent_first_updates=0)
    cfg['module'].update(d_model=4, n_heads=1, n_layers=1, features_per_variable=1,
                         periods_hours=[6., 24.], dropout=0.2)
    cfg['backbone'].update(name='debug_ridge', checkpoint_tasks=False, task_chunk_size=7)
    cfg['training'].update(max_updates=4, batch_size=2, grad_accum_steps=2,
                           target_chunk_size=7, val_every=1, save_last_every=1,
                           allow_debug_backbone=True, log_every=1,
                           scheduler=dict(name='cosine', start_update=0, end_update=4, min_lr=1e-6))
    cfg['validation'].update(num_episodes=2, channels=20, batch_size=1)
    return cfg


def _assert_same_training(actual, expected):
    for key in ('global_update', 'feature_state', 'backbone_state', 'optimizer',
                'scheduler', 'sampler_state', 'rng', 'selection', 'training_schema'):
        assert_exact_state(actual[key], expected[key])
    for key in ('optimizer_updates', 'microbatches', 'episodes', 'target_tasks',
                'forecast_values', 'corpus_exposure'):
        assert_exact_state(actual['throughput'][key], expected['throughput'][key])
    assert actual['backbone_current_digest'] == expected['backbone_current_digest']


def _history(path):
    with path.open(newline='') as stream:
        return [{key: value for key, value in row.items() if key != 'seconds'}
                for row in csv.DictReader(stream)]


@pytest.mark.parametrize('channel_mix', [[], [10, 20]])
def test_length_schedule_resume_single_parallel_single_is_exact(
        tmp_path, length_parallel_config, channel_mix):
    cfg = length_parallel_config
    cfg['data']['channel_mix'] = channel_mix
    reference_dir = tmp_path / 'continuous'
    runner.train(cfg, reference_dir)
    expected = checkpoints.read(reference_dir / 'last.pt')
    initial_pids = active_pids()
    resumed_dir = tmp_path / 'resumed'
    cfg['training']['max_updates'] = 1
    runner.train(cfg, resumed_dir)
    cfg['training']['max_updates'] = 3
    cfg['run']['target_devices'] = ['cpu', 'cpu']
    runner.train(cfg, resumed_dir, resume=resumed_dir / 'last.pt')
    cfg['training']['max_updates'] = 4
    cfg['run']['target_devices'] = []
    runner.train(cfg, resumed_dir, resume=resumed_dir / 'last.pt')
    actual = checkpoints.read(resumed_dir / 'last.pt')
    _assert_same_training(actual, expected)
    assert actual['scheduler']['last_update'] == 4
    assert actual['scheduler']['end_update'] == 4
    assert active_pids() == initial_pids
    assert _history(resumed_dir / 'history.csv') == _history(reference_dir / 'history.csv')
    assert actual['throughput']['microbatches'] == 8
    assert actual['throughput']['corpus_exposure']['microbatches_per_length_pair'].keys() == {
        f'{l}-{h}' for l, h in PAIRS}


@pytest.mark.parametrize('device_count', [3, 4])
def test_length_schedule_resume_n_single_n_is_exact(
        tmp_path, length_parallel_config, device_count):
    cfg = length_parallel_config
    cfg['data']['channel_mix'] = [10, 20]
    reference_dir = tmp_path / 'continuous'
    runner.train(cfg, reference_dir)
    expected = checkpoints.read(reference_dir / 'last.pt')
    initial_pids = active_pids()
    resumed_dir = tmp_path / 'resumed'
    for max_updates, devices in ((1, ['cpu'] * device_count),
                                  (3, ['cpu']), (4, ['cpu'] * device_count)):
        cfg['training']['max_updates'] = max_updates
        cfg['run']['target_devices'] = devices
        runner.train(cfg, resumed_dir,
                     resume=None if max_updates == 1 else resumed_dir / 'last.pt')
        assert active_pids() == initial_pids
    actual = checkpoints.read(resumed_dir / 'last.pt')
    _assert_same_training(actual, expected)
    assert actual['scheduler']['last_update'] == actual['scheduler']['end_update'] == 4
    assert _history(resumed_dir / 'history.csv') == _history(reference_dir / 'history.csv')
    assert actual['throughput']['microbatches'] == 8
    assert actual['throughput']['corpus_exposure']['microbatches_per_length_pair'].keys() == {
        f'{l}-{h}' for l, h in PAIRS}


def test_interrupted_parallel_length_accumulation_rolls_back_stream_and_scheduler(
        tmp_path, length_parallel_config, monkeypatch):
    cfg = length_parallel_config
    cfg['data']['channel_mix'] = [10, 20]
    reference_dir = tmp_path / 'continuous'
    runner.train(cfg, reference_dir)
    expected = checkpoints.read(reference_dir / 'last.pt')
    failed_dir = tmp_path / 'interrupted'
    cfg['run']['target_devices'] = ['cpu', 'cpu']
    original = TargetParallelExecutor.backward
    calls = 0

    def interrupt_after_backward(executor, *args, **kwargs):
        nonlocal calls
        calls += 1
        result = original(executor, *args, **kwargs)
        if calls == 4:
            raise KeyboardInterrupt('fixture interrupt in mixed-length parallel accumulation')
        return result

    initial_pids = active_pids()
    with monkeypatch.context() as patch:
        patch.setattr(TargetParallelExecutor, 'backward', interrupt_after_backward)
        with pytest.raises(KeyboardInterrupt, match='mixed-length parallel'):
            runner.train(cfg, failed_dir)
    interrupted = checkpoints.read(failed_dir / 'last.pt')
    assert interrupted['global_update'] == interrupted['scheduler']['last_update'] == 1
    assert interrupted['throughput']['microbatches'] == 2
    assert active_pids() == initial_pids
    cfg['run']['target_devices'] = []
    runner.train(cfg, failed_dir, resume=failed_dir / 'last.pt')
    actual = checkpoints.read(failed_dir / 'last.pt')
    _assert_same_training(actual, expected)
    assert _history(failed_dir / 'history.csv') == _history(reference_dir / 'history.csv')
