"""Opt-in prior conversion keeps training state and commits baseline selection."""
from copy import deepcopy
import json
from pathlib import Path
import shutil

import pytest
import torch

from pfn_ts.synthetic import checkpoints, runner
from pfn_ts.synthetic.conditional_v2 import validate_v2_config
from pfn_ts.synthetic.global_hold import DEFAULT_GLOBAL_HOLD
from pfn_ts.synthetic.prior_stage import (
    prepare_global_hold_stage, pending_prior_stage_validation)
from test_conditional_training import fixture_config


def _same_tree(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            _same_tree(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b)
        for first, second in zip(a, b):
            _same_tree(first, second)
    else:
        # numpy RNG state contains arrays.
        import numpy as np
        if isinstance(a, np.ndarray):
            np.testing.assert_array_equal(a, b)
        else:
            assert a == b


@pytest.fixture
def stage_case(tmp_path, monkeypatch):
    cfg = fixture_config(tmp_path)
    cfg['data'].update(channel_mix=[], lookback=72, horizon=16)
    cfg['conditional_events'] = validate_v2_config(dict(
        seed=91, burnin_steps=64, quota_attempts=2048))
    cfg['validation'].update(num_episodes=2)
    cfg['training'].update(max_updates=1, val_every=250)
    # Real generation, model and optimizer; deterministic cheap selection lets
    # the tests focus on the optimizer/validation transaction boundaries.
    monkeypatch.setattr(runner, 'evaluate_validation',
                        lambda *args: {'selection_metric': 1.25})
    run = tmp_path / 'run'
    runner.train(cfg, run)
    parent = checkpoints.read(run / 'last.pt')
    new_cfg = deepcopy(parent['config'])
    new_cfg['training']['max_updates'] = 2
    new_cfg['conditional_events']['global_hold'] = {
        **deepcopy(DEFAULT_GLOBAL_HOLD), 'enabled': True}
    panel_dir = tmp_path / 'new_panel'
    panel_dir.mkdir()
    _, _, _, identity = runner._banks(new_cfg, panel_dir)
    converted = prepare_global_hold_stage(
        parent, new_cfg, identity, 'a' * 64, tmp_path / 'transition.json')
    return dict(run=run, parent=parent, new_cfg=new_cfg, identity=identity,
                converted=converted, panel_dir=panel_dir)


def _publish(case):
    run = case['run']
    torch.save(case['converted'], run / 'last.pt')
    (run / 'best.pt').unlink()
    for name in ('validation_episodes.base.json', 'validation_episodes.json'):
        shutil.copy2(case['panel_dir'] / name, run / name)


def test_conversion_preserves_optimizer_sampler_rng_and_weights(stage_case):
    old, new = stage_case['parent'], stage_case['converted']
    for key in ('feature_state', 'backbone_state', 'backbone_identity',
                'backbone_current_digest', 'optimizer', 'scheduler', 'rng',
                'sampler_state', 'global_update', 'step', 'runtime_seconds'):
        _same_tree(old[key], new[key])
    for key in old['throughput']:
        if key != 'event_statistics':
            _same_tree(old['throughput'][key], new['throughput'][key])
    assert old['throughput']['event_statistics']['episodes'] > 0
    assert new['throughput']['event_statistics'] == dict(
        episodes=0, families={}, counts={}, full_flat_channels=0, channels=0)
    assert old['selection']['best_metric'] == 1.25
    assert new['selection']['best_metric'] is None
    assert pending_prior_stage_validation(new, stage_case['new_cfg'],
                                          stage_case['identity'])


@pytest.mark.parametrize('change', ['module', 'noise', 'loss', 'corpus',
                                    'duration', 'seed', 'same_panel', 'bad_parent_sha'])
def test_conversion_rejects_unrelated_or_malformed_changes(stage_case, change):
    cfg, identity = deepcopy(stage_case['new_cfg']), deepcopy(stage_case['identity'])
    sha = 'a' * 64
    if change == 'module':
        cfg['module']['d_model'] += 4
    elif change == 'noise':
        cfg['data']['noise'] += .1
    elif change == 'loss':
        cfg['training']['loss_name'] = 'asinh_mse'
    elif change == 'corpus':
        identity['train_corpus_sha256'] = 'b' * 64
    elif change == 'duration':
        cfg['conditional_events']['global_hold']['duration_range'] = [1, 256]
    elif change == 'seed':
        cfg['conditional_events']['seed'] += 1
    elif change == 'same_panel':
        identity['fixed_validation_sha256'] = stage_case['parent']['fixed_validation_sha256']
    elif change == 'bad_parent_sha':
        sha = 'not-a-digest'
    with pytest.raises(ValueError):
        prepare_global_hold_stage(stage_case['parent'], cfg, identity, sha,
                                  stage_case['run'] / 'transition.json')


def test_matching_panel_override_transitions_and_mismatched_override_rejected(stage_case):
    parent, cfg = deepcopy(stage_case['parent']), deepcopy(stage_case['new_cfg'])
    parent['config']['validation']['conditional_v2_panel'] = deepcopy(
        parent['config']['conditional_events'])
    cfg['validation']['conditional_v2_panel'] = deepcopy(cfg['conditional_events'])
    converted = prepare_global_hold_stage(parent, cfg, stage_case['identity'],
                                         'a' * 64, stage_case['run'] / 'transition.json')
    assert pending_prior_stage_validation(converted)
    cfg['validation']['conditional_v2_panel']['seed'] += 1
    with pytest.raises(ValueError, match='panel matching'):
        prepare_global_hold_stage(parent, cfg, stage_case['identity'],
                                  'a' * 64, stage_case['run'] / 'transition.json')


def test_nonperiodic_resume_validates_before_first_backward(stage_case, monkeypatch):
    _publish(stage_case)
    initial_bytes = (stage_case['run'] / 'initial.pt').read_bytes()
    events = []
    original = runner.full_target_backward
    def validate(*args):
        events.append('validation')
        return {'selection_metric': 1.125}
    def backward(*args, **kwargs):
        assert events and events[0] == 'validation'
        persisted = checkpoints.read(stage_case['run'] / 'last.pt')
        assert not pending_prior_stage_validation(persisted)
        assert persisted['selection']['last_validation_update'] == 1
        events.append('backward')
        return original(*args, **kwargs)
    monkeypatch.setattr(runner, 'evaluate_validation', validate)
    monkeypatch.setattr(runner, 'full_target_backward', backward)
    runner.train(stage_case['new_cfg'], stage_case['run'],
                 resume=stage_case['run'] / 'last.pt')
    saved = checkpoints.read(stage_case['run'] / 'last.pt')
    assert saved['global_update'] == 2
    assert events[0] == 'validation' and 'backward' in events
    assert saved['selection']['validation_count'] == 2
    assert (stage_case['run'] / 'initial.pt').read_bytes() == initial_bytes


def test_best_save_interruption_retains_pending_and_revalidates(stage_case, monkeypatch):
    _publish(stage_case)
    save = runner.checkpoints.save
    def interrupt_best(path, *args, **kwargs):
        if Path(path).name == 'best.pt':
            raise KeyboardInterrupt('controlled new-stage best save interruption')
        return save(path, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(runner.checkpoints, 'save', interrupt_best)
        patch.setattr(runner, 'full_target_backward',
                      lambda *a, **k: pytest.fail('optimizer work preceded baseline commit'))
        with pytest.raises(KeyboardInterrupt, match='controlled new-stage'):
            runner.train(stage_case['new_cfg'], stage_case['run'],
                         resume=stage_case['run'] / 'last.pt')
    saved = checkpoints.read(stage_case['run'] / 'last.pt')
    assert saved['global_update'] == 1
    assert pending_prior_stage_validation(saved)
    assert saved['selection']['best_metric'] is None
    assert saved['selection']['validation_count'] == 0
    assert not (stage_case['run'] / 'best.pt').exists()
    runner.train(stage_case['new_cfg'], stage_case['run'],
                 resume=stage_case['run'] / 'last.pt')
    assert not pending_prior_stage_validation(checkpoints.read(stage_case['run'] / 'last.pt'))


@pytest.mark.parametrize('change', ['update', 'panel', 'prior', 'selection', 'flag'])
def test_pending_marker_cannot_authorize_unrelated_state(stage_case, change):
    saved = deepcopy(stage_case['converted'])
    if change == 'update':
        saved['global_update'] += 1
    elif change == 'panel':
        saved['fixed_validation_sha256'] = 'b' * 64
    elif change == 'prior':
        saved['config']['conditional_events']['seed'] += 1
    elif change == 'selection':
        saved['selection']['best_metric'] = 1.0
    elif change == 'flag':
        del saved['provenance']['execution_transitions'][-1]['requires_validation_before_training']
    with pytest.raises(ValueError):
        pending_prior_stage_validation(saved)
