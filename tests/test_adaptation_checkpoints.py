"""Selective transfer, frozen state preservation, and exact adapted-run resume."""
from copy import deepcopy
import hashlib

import pytest
import torch

from test_fresh_runner import fresh_case
from pfn_ts.synthetic import checkpoints, runner
from pfn_ts.data.episodes import ForecastInputs


def assert_state_equal(a, b):
    assert a.keys() == b.keys()
    for key in a:
        assert torch.equal(a[key], b[key]), key


@pytest.mark.parametrize('feature_mode', ['trainable', 'frozen'])
def test_finetuned_resume_matches_continuous(fresh_case, feature_mode):
    cfg, run = fresh_case
    cfg['policy'].update(mode='full', feature_mode=feature_mode)
    cfg['training']['max_updates'] = 2
    cfg['training']['scheduler'] = dict(name='cosine', start_update=0, end_update=4, min_lr=1e-6)
    runner.train(cfg, run)
    cfg['training']['max_updates'] = 4
    runner.train(cfg, run, resume=run/'last.pt')
    resumed = checkpoints.read(run/'last.pt')
    runner.train(cfg, run.parent/'continuous')
    continuous = checkpoints.read(run.parent/'continuous'/'last.pt')
    assert_state_equal(resumed['feature_state'], continuous['feature_state'])
    assert_state_equal(resumed['backbone_state'], continuous['backbone_state'])
    assert resumed['scheduler']['base_lrs'] == (
        [cfg['training']['lr'], cfg['policy']['pfn_lr']] if feature_mode == 'trainable'
        else [cfg['policy']['pfn_lr']])
    initial = checkpoints.read(run/'initial.pt')
    assert not torch.equal(initial['backbone_state']['scale'], resumed['backbone_state']['scale'])
    if feature_mode == 'frozen':
        assert_state_equal(initial['feature_state'], resumed['feature_state'])


def test_transfer_old_frozen_checkpoint_then_refreeze_tuned_backend(fresh_case):
    cfg, run = fresh_case
    cfg['training']['max_updates'] = 1
    runner.train(cfg, run)
    original = checkpoints.read(run/'last.pt')
    assert original['backbone_state'] is None  # Original compact frozen format.
    tuned_cfg = deepcopy(cfg)
    tuned_cfg['policy'].update(mode='full', feature_mode='frozen')
    tuned_run = run.parent/'tuned'
    runner.train(tuned_cfg, tuned_run, init_from=run/'last.pt')
    tuned = checkpoints.read(tuned_run/'last.pt')
    assert tuned['global_update'] == 1
    assert_state_equal(original['feature_state'], tuned['feature_state'])
    assert tuned['backbone_current_digest'] != original['backbone_current_digest']
    assert tuned['provenance']['initialization']['load_parts'] == 'both'
    assert not tuned['provenance']['fresh_random_feature_initialization']
    refrozen_run = run.parent/'refrozen'
    runner.train(cfg, refrozen_run, init_from=tuned_run/'last.pt')
    refrozen = checkpoints.read(refrozen_run/'last.pt')
    assert_state_equal(tuned['backbone_state'], refrozen['backbone_state'])
    loaded, _, _ = checkpoints.load_model(refrozen_run/'last.pt', 'cpu')
    assert not any(p.requires_grad for p in loaded.backbone.parameters())


def test_replace_backend_with_mlp_and_restore_predictions(fresh_case, monkeypatch):
    cfg, run = fresh_case
    cfg['training']['max_updates'] = 1
    runner.train(cfg, run)
    parent = checkpoints.read(run/'last.pt')
    from pfn_ts import model as model_module
    from pfn_ts.backbones.registry import build_backbone
    monkeypatch.setattr(model_module, 'build_backbone', build_backbone)
    cfg['backbone'].update(name='mlp', mlp_hidden_dims=[], mlp_dropout=0.0)
    cfg['policy'].update(mode='full', feature_mode='frozen')
    destination = run.parent/'mlp'
    runner.train(cfg, destination, init_from=run/'last.pt', load_parts='features')
    saved = checkpoints.read(destination/'last.pt')
    assert_state_equal(parent['feature_state'], saved['feature_state'])
    initial = checkpoints.read(destination/'initial.pt')
    assert any(not torch.equal(v, saved['backbone_state'][k]) for k, v in initial['backbone_state'].items())
    a, _, _ = checkpoints.load_model(destination/'last.pt', 'cpu')
    torch.manual_seed(999)
    b, _, _ = checkpoints.load_model(destination/'last.pt', 'cpu')
    x = ForecastInputs(torch.randn(1, 4, 7), torch.arange(4)[None], torch.arange(4, 7)[None])
    with torch.no_grad():
        assert torch.equal(a(x), b(x))
    assert a(x).shape == (1, 3, 7)
    cfg['training']['max_updates'] = 2
    runner.train(cfg, destination, resume=destination/'last.pt')


def test_backbone_only_transfer_keeps_new_features(fresh_case):
    cfg, run = fresh_case
    cfg['training']['max_updates'] = 1
    cfg['policy']['mode'] = 'full'
    runner.train(cfg, run)
    parent = checkpoints.read(run/'last.pt')
    cfg['run']['seed'] += 1
    cfg['policy']['mode'] = 'frozen'
    destination = run.parent/'new_features'
    runner.train(cfg, destination, init_from=run/'last.pt', load_parts='backbone')
    initial = checkpoints.read(destination/'initial.pt')
    assert_state_equal(parent['backbone_state'], initial['backbone_state'])
    assert any(not torch.equal(v, initial['feature_state'][k]) for k, v in parent['feature_state'].items())
    assert initial['provenance']['fresh_random_feature_initialization']


def test_interrupted_finetuning_restores_backend_and_optimizer(fresh_case, monkeypatch):
    cfg, run = fresh_case
    cfg['policy']['mode'] = 'full'
    original = torch.optim.AdamW.step
    def interrupted(self, *args, **kwargs):
        original(self, *args, **kwargs)
        raise KeyboardInterrupt('after mutation')
    monkeypatch.setattr(torch.optim.AdamW, 'step', interrupted)
    with pytest.raises(KeyboardInterrupt):
        runner.train(cfg, run)
    initial, last = (checkpoints.read(run/name) for name in ('initial.pt', 'last.pt'))
    assert last['global_update'] == 0
    assert_state_equal(initial['feature_state'], last['feature_state'])
    assert_state_equal(initial['backbone_state'], last['backbone_state'])
    assert last['optimizer']['state'] == {}


def test_initialization_hash_matches_loaded_file_during_atomic_replacement(tmp_path, monkeypatch):
    path = tmp_path/'last.pt'
    old = dict(format_version=1, config={}, feature_state={'value': torch.tensor(1)},
               backbone_identity={}, backbone_current_digest='fixture')
    torch.save(old, path)
    expected_digest = hashlib.sha256(path.read_bytes()).hexdigest()
    replacement = tmp_path/'next.pt'
    torch.save({**old, 'feature_state': {'value': torch.tensor(2)}}, replacement)
    original_load = torch.load
    def replace_then_load(stream, *args, **kwargs):
        replacement.replace(path)
        return original_load(stream, *args, **kwargs)
    monkeypatch.setattr(torch, 'load', replace_then_load)
    loaded = checkpoints.read_initialization(path)
    assert loaded['feature_state']['value'].item() == 1
    assert loaded['_initialization_sha256'] == expected_digest


def test_legacy_weight_transfer_preserves_real_exposure(fresh_case):
    cfg, run = fresh_case
    cfg['training']['max_updates'] = 1
    runner.train(cfg, run)
    source = checkpoints.read(run/'last.pt')
    source['format_version'] = 1
    source.pop('fresh_suite')
    source['config']['data'] = {'csv_path': 'absent/ETTh1.csv'}
    source['config']['training']['epochs'] = 1
    source.pop('provenance')
    legacy_path = run.parent/'legacy.pt'
    torch.save(source, legacy_path)
    destination = run.parent/'from_legacy'
    with pytest.raises(ValueError, match='Strict synthetic initialization'):
        runner.train(cfg, destination, init_from=legacy_path)
    assert not destination.exists()
    cfg['strict_synthetic'] = False
    cfg['policy'].update(feature_mode='frozen', mode='full')
    runner.train(cfg, destination, init_from=legacy_path)
    saved = checkpoints.read(destination/'last.pt')
    assert saved['provenance']['real_gradient_exposure'] == ['legacy_real_checkpoint']
    assert_state_equal(source['feature_state'], saved['feature_state'])
