"""Cosine continuation preserves the existing synthetic experiment and resume state."""
from copy import deepcopy
from pathlib import Path
import csv
import hashlib

import pytest
import torch

from pfn_ts.synthetic import checkpoints, cli, runner
from pfn_ts.synthetic.config import validate_config
from pfn_ts.synthetic.schedules import UpdateCosineScheduler
from test_fresh_runner import fresh_case, scripted_validation


def assert_tree_equal(left, right):
    """Compare optimizer/RNG/checkpoint containers without tensor truth coercion."""
    if isinstance(left, torch.Tensor):
        assert isinstance(right, torch.Tensor) and torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_tree_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert type(left) is type(right) and len(left) == len(right)
        for a, b in zip(left, right):
            assert_tree_equal(a, b)
    else:
        assert left == right


def history_rows(run):
    with (run / 'history.csv').open(newline='') as stream:
        return list(csv.DictReader(stream))


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_cosine_uses_completed_updates_persisted_endpoints_and_minimum():
    parameter = torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.AdamW([parameter], lr=1e-3)
    scheduler = UpdateCosineScheduler(
        optimizer, base_lrs=[1e-3], start_update=2, end_update=6, min_lr=1e-4)
    assert optimizer.param_groups[0]['lr'] == pytest.approx(1e-3)
    for update in (1, 2):
        scheduler.step(update)
        assert optimizer.param_groups[0]['lr'] == pytest.approx(1e-3)
    scheduler.step(4)
    assert optimizer.param_groups[0]['lr'] == pytest.approx(5.5e-4)
    state = deepcopy(scheduler.state_dict())
    assert state['last_update'] == 4

    restored_optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], lr=1e-3)
    restored = UpdateCosineScheduler(
        restored_optimizer, base_lrs=[1e-3], start_update=2, end_update=6, min_lr=1e-4)
    restored.load_state_dict(state)
    assert_tree_equal(restored.state_dict(), state)
    assert restored_optimizer.param_groups[0]['lr'] == pytest.approx(5.5e-4)
    for update in (5, 6, 7, 12):
        scheduler.step(update)
        restored.step(update)
        assert restored_optimizer.param_groups[0]['lr'] == optimizer.param_groups[0]['lr']
        if update >= 6:
            assert optimizer.param_groups[0]['lr'] == pytest.approx(1e-4)


@pytest.mark.parametrize('schedule', [
    {'name': 'unknown'},
    {'name': 'cosine', 'start_update': -1, 'end_update': 6, 'min_lr': 1e-5},
    {'name': 'cosine', 'start_update': 2, 'end_update': 2, 'min_lr': 1e-5},
    {'name': 'cosine', 'start_update': 3, 'end_update': 2, 'min_lr': 1e-5},
    {'name': 'cosine', 'start_update': 0, 'end_update': 6, 'min_lr': -1e-5},
    {'name': 'cosine', 'start_update': 0, 'end_update': 6, 'min_lr': float('nan')},
    {'name': 'cosine', 'start_update': 0, 'end_update': 6, 'min_lr': float('inf')},
    {'name': 'cosine', 'start_update': 0, 'end_update': 6, 'min_lr': 1e-2},
])
def test_invalid_cosine_configuration_is_rejected(fresh_case, schedule):
    cfg, _ = fresh_case
    cfg['training'].update(max_updates=6, scheduler=schedule)
    with pytest.raises(ValueError):
        validate_config(cfg)


@pytest.mark.parametrize('continuation_lr', [1e-4, 5e-5])
def test_activation_preserves_training_state_best_and_migrates_legacy_history(
        fresh_case, monkeypatch, continuation_lr):
    cfg, run = fresh_case
    cfg['training'].update(max_updates=2, grad_accum_steps=2)
    scripted_validation(monkeypatch, [1.0, 0.8])
    runner.train(cfg, run)
    before = checkpoints.read(run / 'last.pt')
    initial_digest = file_digest(run / 'initial.pt')
    best_digest = file_digest(run / 'best.pt')

    # Recreate the pre-scheduler checkpoint and ten-column history schema.
    before['config']['training']['scheduler'] = {'name': 'none'}
    torch.save(before, run / 'last.pt')
    old_rows = history_rows(run)
    old_fields = [key for key in old_rows[0] if key not in ('lr', 'next_lr')]
    with (run / 'history.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=old_fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(old_rows)
    archived_digests = {name: file_digest(run / name)
                        for name in ('last.pt', 'best.pt', 'config.json', 'history.csv')}

    seen = {'optimizer': False, 'feature': False}
    original_step = torch.optim.AdamW.step
    original_backward = runner.full_target_backward

    def inspect_step(self, *args, **kwargs):
        if not seen['optimizer']:
            assert_tree_equal(self.state_dict()['state'], before['optimizer']['state'])
            assert self.param_groups[0]['lr'] == pytest.approx(cfg['training']['lr'])
            seen['optimizer'] = True
        return original_step(self, *args, **kwargs)

    def inspect_backward(model, *args, **kwargs):
        if not seen['feature']:
            assert_tree_equal(model.feature_generator.state_dict(), before['feature_state'])
            seen['feature'] = True
        return original_backward(model, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, 'step', inspect_step)
    monkeypatch.setattr(runner, 'full_target_backward', inspect_backward)
    scripted_validation(monkeypatch, [0.9])
    cfg['training'].update(max_updates=4, lr=continuation_lr)
    runner.train(cfg, run, resume=run / 'last.pt',
                 start_cosine_decay=True, cosine_min_lr=1e-5)

    last = checkpoints.read(run / 'last.pt')
    assert all(seen.values())
    assert last['global_update'] == last['scheduler']['last_update'] == 4
    assert last['config']['training']['scheduler'] == {
        'name': 'cosine', 'start_update': 2, 'end_update': 4, 'min_lr': 1e-5}
    assert last['optimizer']['param_groups'][0]['lr'] == pytest.approx(1e-5)
    assert last['throughput']['microbatches'] == 8
    assert last['selection']['best_update'] == before['selection']['best_update'] == 2
    assert last['selection']['validation_count'] == before['selection']['validation_count'] + 1
    assert file_digest(run / 'initial.pt') == initial_digest
    assert file_digest(run / 'best.pt') == best_digest
    archive = run / 'schedule_transitions' / 'update_0000002'
    for name, digest in archived_digests.items():
        assert file_digest(archive / name) == digest
    archived_last = checkpoints.read(archive / 'last.pt')
    assert archived_last['global_update'] == 2
    assert archived_last['scheduler'] is None
    assert len(last['provenance']['lr_schedule_transitions']) == 1

    rows = history_rows(run)
    assert [int(row['global_update']) for row in rows] == [1, 2, 3, 4]
    assert all(None not in row for row in rows)
    for before_row, after_row in zip(old_rows, rows):
        assert {key: after_row[key] for key in old_fields} == {
            key: before_row[key] for key in old_fields}
        assert after_row['lr'] == after_row['next_lr'] == ''
    assert float(rows[2]['lr']) == pytest.approx(continuation_lr)
    midpoint_lr = (continuation_lr + 1e-5) / 2
    assert float(rows[2]['next_lr']) == pytest.approx(midpoint_lr)
    assert float(rows[3]['lr']) == pytest.approx(midpoint_lr)
    assert float(rows[3]['next_lr']) == pytest.approx(1e-5)


def test_scheduler_mutation_interrupt_rolls_back_and_resumes_exactly(fresh_case, monkeypatch):
    cfg, interrupted_run = fresh_case
    cfg['module']['dropout'] = 0.2
    cfg['training'].update(max_updates=2, grad_accum_steps=2)
    reference_run = interrupted_run.parent / 'cosine_continuous'
    runner.train(cfg, reference_run)
    runner.train(cfg, interrupted_run)
    cfg['training']['max_updates'] = 6
    runner.train(cfg, reference_run, resume=reference_run / 'last.pt',
                 start_cosine_decay=True, cosine_min_lr=1e-5)
    reference = checkpoints.read(reference_run / 'last.pt')

    original_step = UpdateCosineScheduler.step

    def interrupted_step(self, global_update):
        original_step(self, global_update)
        if global_update == 4:
            raise KeyboardInterrupt('fixture interrupt after scheduler mutation')

    with monkeypatch.context() as patch:
        patch.setattr(UpdateCosineScheduler, 'step', interrupted_step)
        with pytest.raises(KeyboardInterrupt, match='scheduler mutation'):
            runner.train(cfg, interrupted_run, resume=interrupted_run / 'last.pt',
                         start_cosine_decay=True, cosine_min_lr=1e-5)
    stopped = checkpoints.read(interrupted_run / 'last.pt')
    assert stopped['global_update'] == stopped['scheduler']['last_update'] == 3
    assert stopped['stop_reason'] == 'interrupted'
    assert stopped['throughput']['microbatches'] == 6
    assert [int(row['global_update']) for row in history_rows(interrupted_run)] == [1, 2, 3]

    runner.train(stopped['config'], interrupted_run, resume=interrupted_run / 'last.pt')
    resumed = checkpoints.read(interrupted_run / 'last.pt')
    assert resumed['global_update'] == reference['global_update'] == 6
    for key in ['feature_state', 'optimizer', 'scheduler', 'sampler_state', 'rng', 'selection']:
        assert_tree_equal(resumed[key], reference[key])
    assert resumed['throughput']['microbatches'] == reference['throughput']['microbatches']
    assert [(r['global_update'], r['lr'], r['next_lr']) for r in history_rows(interrupted_run)] == [
        (r['global_update'], r['lr'], r['next_lr']) for r in history_rows(reference_run)]


def test_fresh_cosine_resume_matches_continuous_training(fresh_case):
    cfg, run = fresh_case
    cfg['module']['dropout'] = 0.2
    cfg['training'].update(max_updates=2, grad_accum_steps=2, scheduler={
        'name': 'cosine', 'start_update': 0, 'end_update': 4, 'min_lr': 1e-5})
    runner.train(cfg, run)
    paused = checkpoints.read(run / 'last.pt')
    assert paused['scheduler']['last_update'] == 2
    assert paused['optimizer']['param_groups'][0]['lr'] == pytest.approx(5.5e-5)
    cfg['training']['max_updates'] = 4
    runner.train(cfg, run, resume=run / 'last.pt')
    reference_run = run.parent / 'fresh_cosine_continuous'
    runner.train(cfg, reference_run)
    resumed = checkpoints.read(run / 'last.pt')
    reference = checkpoints.read(reference_run / 'last.pt')
    for key in ['feature_state', 'optimizer', 'scheduler', 'sampler_state', 'rng', 'selection']:
        assert_tree_equal(resumed[key], reference[key])
    assert [(r['lr'], r['next_lr']) for r in history_rows(run)] == [
        (r['lr'], r['next_lr']) for r in history_rows(reference_run)]


def test_corrupt_cosine_checkpoint_rejected_without_rewriting_run_artifacts(fresh_case):
    cfg, run = fresh_case
    cfg['training'].update(max_updates=2, scheduler={
        'name': 'cosine', 'start_update': 0, 'end_update': 4, 'min_lr': 1e-5})
    runner.train(cfg, run)
    saved = checkpoints.read(run / 'last.pt')
    artifacts = {name: file_digest(run / name)
                 for name in ('config.json', 'history.csv', 'best.pt', 'training_summary.json')}
    cfg['training']['max_updates'] = 4
    for corruption in ('missing_state', 'wrong_update', 'wrong_optimizer_lr'):
        altered = deepcopy(saved)
        if corruption == 'missing_state':
            altered['scheduler'] = None
        elif corruption == 'wrong_update':
            altered['scheduler']['last_update'] += 1
        else:
            altered['optimizer']['param_groups'][0]['lr'] *= 2
        torch.save(altered, run / 'last.pt')
        with pytest.raises(ValueError):
            runner.train(cfg, run, resume=run / 'last.pt')
        assert {name: file_digest(run / name) for name in artifacts} == artifacts


def test_resume_guards_reject_schedule_reset_and_protocol_changes_before_loaders(fresh_case, monkeypatch):
    cfg, run = fresh_case
    cfg['training']['max_updates'] = 2
    runner.train(cfg, run)
    cfg['training']['max_updates'] = 4
    checkpoint_digest = file_digest(run / 'last.pt')
    config_digest = file_digest(run / 'config.json')

    with monkeypatch.context() as patch:
        patch.setattr(runner, '_banks', lambda *a, **k: pytest.fail('Invalid resume opened a corpus'))
        altered = deepcopy(cfg)
        altered['data']['noise'] = 0.2
        with pytest.raises(ValueError):
            runner.train(altered, run, resume=run / 'last.pt', start_cosine_decay=True)
        altered = deepcopy(cfg)
        altered['training']['scheduler'] = {
            'name': 'cosine', 'start_update': 2, 'end_update': 4, 'min_lr': 1e-5}
        with pytest.raises(ValueError):
            runner.train(altered, run, resume=run / 'last.pt')
        with pytest.raises(ValueError):
            runner.train(cfg, run, resume=run / 'last.pt', cosine_min_lr=1e-5)
        with pytest.raises(ValueError):
            runner.train(cfg, run.parent / 'fresh_cannot_activate', start_cosine_decay=True)
    assert file_digest(run / 'last.pt') == checkpoint_digest
    assert file_digest(run / 'config.json') == config_digest

    runner.train(cfg, run, resume=run / 'last.pt', start_cosine_decay=True)
    cosine_cfg = checkpoints.read(run / 'last.pt')['config']
    cosine_cfg['training']['max_updates'] = 6
    checkpoint_digest = file_digest(run / 'last.pt')
    with monkeypatch.context() as patch:
        patch.setattr(runner, '_banks', lambda *a, **k: pytest.fail('Invalid reset opened a corpus'))
        with pytest.raises(ValueError):
            runner.train(cosine_cfg, run, resume=run / 'last.pt', start_cosine_decay=True)
        changed_end = deepcopy(cosine_cfg)
        changed_end['training']['scheduler']['end_update'] = 6
        with pytest.raises(ValueError):
            runner.train(changed_end, run, resume=run / 'last.pt')
    assert file_digest(run / 'last.pt') == checkpoint_digest

    # A larger total budget may continue at the floor, but never stretch the stage.
    runner.train(cosine_cfg, run, resume=run / 'last.pt')
    final = checkpoints.read(run / 'last.pt')
    assert final['config']['training']['scheduler']['end_update'] == 4
    assert final['optimizer']['param_groups'][0]['lr'] == pytest.approx(1e-5)


def test_cli_omitted_config_uses_checkpoint_and_forwards_cosine_activation(fresh_case, monkeypatch):
    cfg, run = fresh_case
    cfg['training']['max_updates'] = 2
    runner.train(cfg, run)
    calls = []

    def record(config, run, **execution):
        calls.append((deepcopy(config), Path(run), execution))
        return Path(run)

    monkeypatch.setattr(runner, 'train', record)
    cli.main(['train', '--run', str(run), '--resume', str(run / 'last.pt'),
              '--max-updates', '6', '--start-cosine-decay', '--cosine-min-lr', '0.00001'])
    selected, selected_run, execution = calls.pop()
    saved = checkpoints.read(run / 'last.pt')
    assert selected['data'] == saved['config']['data']
    assert selected['module'] == saved['config']['module']
    assert selected['training']['max_updates'] == 6
    assert selected_run == run
    assert execution['start_cosine_decay'] is True
    assert execution['cosine_min_lr'] == 1e-5
    assert execution['resume'] == str(run / 'last.pt')

    # Ordinary resume must not implicitly request a fresh decay stage.
    cli.main(['train', '--run', str(run), '--resume', str(run / 'last.pt'),
              '--max-updates', '6'])
    _, _, execution = calls.pop()
    assert not execution.get('start_cosine_decay', False)
    assert execution.get('cosine_min_lr') is None
