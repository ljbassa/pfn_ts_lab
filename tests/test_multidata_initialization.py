"""Real-data adaptation from a synthetic frontend, using actual CPU ridge models.

The tiny Arrow banks and ETT-shaped CSVs are test fixtures, not PFN results.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import pytest
import torch

from pfn_ts.engine.repro import state_digest
from pfn_ts.model import TemporalPFN
from pfn_ts.multidata import checkpoints, cli, runner
from pfn_ts.synthetic import checkpoints as synthetic_checkpoints
from pfn_ts.synthetic import runner as synthetic_runner
from pfn_ts.synthetic.config import load_config
from test_ett_extension import ett_case
from test_fresh_corpus import fixture_bank


ROOT = Path(__file__).parents[1]


@pytest.fixture
def pretrained_case(ett_case, tmp_path):
    """One actual synthetic optimizer update creates nonempty Adam moments."""
    cfg, options, data_root = ett_case
    cfg['module']['time_feature_mode'] = 'continuous_calendar14'
    cfg['run']['deterministic'] = True
    cfg['training'].update(lr=3e-6, min_delta=1000.)
    options.update(updates=2, val_every=1, val_origins=3)

    train_bank = fixture_bank(tmp_path, 'initialization_train', length=12,
                              channels=40, independent_count=61)
    val_bank = fixture_bank(tmp_path, 'initialization_validation', length=12,
                            channels=40, independent_count=61,
                            purpose='validation', seed=821)
    source = load_config(ROOT/'configs/experiment/synthetic_full40_continuous_calendar14_lr1e5.yaml')
    source.update(profile_name='debug_smoke', debug_smoke=True)
    source['module'] = deepcopy(cfg['module'])
    source['backbone'] = deepcopy(cfg['backbone'])
    source['data'].update(train_corpus=str(train_bank.root),
                          validation_corpus=str(val_bank.root),
                          lookback=4, horizon=3, crop_stride=1)
    source['run'].update(device='cpu', target_devices=[], seed=14)
    source['training'].update(max_updates=1, val_every=1, save_last_every=1,
                              batch_size=1, grad_accum_steps=1,
                              target_chunk_size=8, lr=1e-3,
                              allow_debug_backbone=True, log_every=1)
    source['validation'].update(num_episodes=2, batch_size=1)
    source_run = tmp_path/'synthetic_parent'
    synthetic_runner.train(source, source_run)
    parent_path = source_run/'last.pt'
    parent = synthetic_checkpoints.read(parent_path)
    assert parent['global_update'] == 1
    assert parent['optimizer']['state']
    return cfg, options, data_root, parent_path, parent


def assert_feature_state_equal(actual, expected):
    assert actual.keys() == expected.keys()
    for name, value in actual.items():
        assert torch.equal(value, expected[name]), name


def test_loaded_before_initial_validation_fresh_optimizer_and_resume(
        pretrained_case, monkeypatch):
    cfg, options, _, parent_path, parent = pretrained_case
    parent_sha = hashlib.sha256(parent_path.read_bytes()).hexdigest()
    original_evaluate = runner.evaluate
    original_forward = TemporalPFN.forward
    validation_calls = []
    train_query_ends = []

    def guarded_evaluate(model, table, name, current_cfg, **kwargs):
        assert kwargs.get('split', 'val') == 'val'
        assert name == 'ETTh1'
        if not validation_calls:
            # Also checks C40/L4/H3 -> C7/L8/H6 transfer before source-val IO.
            assert_feature_state_equal(model.feature_generator.state_dict(),
                                       parent['feature_state'])
        validation_calls.append(name)
        return original_evaluate(model, table, name, current_cfg, **kwargs)

    def guarded_forward(model, inputs):
        if model.training:
            query_end = float(inputs.t_query.max())
            train_query_ends.append(query_end)
            assert query_end < cfg['data']['train_end']
        return original_forward(model, inputs)

    monkeypatch.setattr(runner, 'evaluate', guarded_evaluate)
    monkeypatch.setattr(TemporalPFN, 'forward', guarded_forward)
    run = runner.train(cfg, options, init_from=parent_path)
    initial = checkpoints.read(run/'initial.pt')
    last = checkpoints.read(run/'last.pt')
    best = checkpoints.read(run/'best.pt')
    assert initial['step'] == 0 and initial['phase'] == 'initial'
    assert initial['optimizer']['state'] == {}
    assert initial['optimizer']['param_groups'][0]['lr'] == pytest.approx(3e-6)
    assert initial['coverage'] == {'ETTh1': []}
    assert_feature_state_equal(initial['feature_state'], parent['feature_state'])
    assert not torch.equal(initial['rng']['torch'], parent['rng']['torch'])
    for saved in (initial, last, best):
        metadata = saved['initialization']
        assert metadata['kind'] == 'synthetic_weights_only'
        assert Path(metadata['source_path']) == parent_path.resolve()
        assert metadata['source_sha256'] == parent_sha
        assert metadata['source_step'] == 1
        assert metadata['source_phase'] == 'trained'
        assert metadata['source_backbone_digest'] == parent['backbone_current_digest']
        assert metadata['source_provenance'] == parent['provenance']
        assert metadata['source_ancestry'] == parent.get('ancestry', [])
        assert metadata['optimizer_state_imported'] is False
        assert metadata['rng_state_imported'] is False
        assert saved['backbone_current_digest'] == parent['backbone_current_digest']
        assert saved['backbone_state'] is None
    assert last['step'] == 2 and last['optimizer']['state']
    assert all(int(state['step']) == 2 for state in last['optimizer']['state'].values())
    # Actual validation and finite min_delta keep the transferred step-zero
    # model as a selectable best without scripting a validation curve.
    assert initial['best_metric'] < cfg['training']['min_delta']
    assert best['phase'] == 'initial' and best['step'] == 0
    assert train_query_ends and len(validation_calls) == 3
    assert json.loads((run/'protocol.json').read_text())['initialization'] == initial['initialization']
    assert not json.loads((run/'training_summary.json').read_text())['test_evaluated']

    more = deepcopy(options)
    more['updates'] = 3
    runner.train(cfg, more, resume=run/'last.pt')
    resumed = checkpoints.read(run/'last.pt')
    assert resumed['step'] == 3
    assert resumed['initialization'] == initial['initialization']
    assert json.loads((run/'protocol.json').read_text())['initialization'] == initial['initialization']
    assert resumed['backbone_current_digest'] == parent['backbone_current_digest']
    assert hashlib.sha256(parent_path.read_bytes()).hexdigest() == parent_sha


@pytest.mark.parametrize('mutation', ['time_schema', 'module', 'backbone_identity'])
def test_incompatible_initialization_is_rejected(pretrained_case, tmp_path, mutation):
    cfg, _, _, _, parent = pretrained_case
    changed = deepcopy(parent)
    if mutation == 'time_schema':
        changed['config']['module']['time_feature_mode'] = 'relative'
    elif mutation == 'module':
        changed['config']['module']['d_model'] *= 2
    else:
        changed['backbone_identity']['adapter'] = 'DifferentBackbone'
    path = tmp_path/(mutation+'.pt')
    torch.save(changed, path)
    model = TemporalPFN(cfg)
    with pytest.raises((ValueError, RuntimeError), match='schema|configuration|identity'):
        checkpoints.initialize_from_synthetic(model, path)


@pytest.mark.parametrize('location,key', [
    ('provenance', 'real_gradient_exposure'),
    ('provenance', 'real_selection_exposure'),
    ('provenance', 'real_monitoring_exposure'),
    ('config', 'real_gradient_exposure'),
    ('config', 'real_selection_exposure'),
    ('config', 'real_monitoring_exposure'),
])
def test_real_exposure_in_parent_is_rejected(pretrained_case, tmp_path, location, key):
    cfg, _, _, _, parent = pretrained_case
    changed = deepcopy(parent)
    changed[location][key] = ['ETTh2']
    path = tmp_path/'exposed.pt'
    torch.save(changed, path)
    with pytest.raises(ValueError, match='real|exposure'):
        checkpoints.initialize_from_synthetic(TemporalPFN(cfg), path)


def test_resume_and_initialization_cannot_be_combined(pretrained_case, tmp_path):
    cfg, options, _, parent_path, _ = pretrained_case
    with pytest.raises(ValueError, match='mutually|resume|init'):
        runner.train(cfg, options, resume=tmp_path/'missing-last.pt', init_from=parent_path)
    assert not Path(cfg['run']['output_dir']).exists()


def test_cli_rejects_resume_with_init_before_model_or_data_io(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, 'argv', ['ett_experiments.py', 'train', '--sources', 'ETTh1',
        '--run', str(tmp_path/'run'), '--resume', 'last.pt', '--init-from', 'parent.pt'])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert not (tmp_path/'run').exists()


def test_actual_real_trained_parent_is_not_synthetic_initialization(pretrained_case):
    cfg, options, _, parent_path, _ = pretrained_case
    run = runner.train(cfg, options, init_from=parent_path)
    with pytest.raises(ValueError, match='synthetic|fresh'):
        checkpoints.initialize_from_synthetic(TemporalPFN(cfg), run/'last.pt')
