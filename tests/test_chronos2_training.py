"""Meaningful shared-trainer CPU smoke, all-target loss and exact resume."""
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from pfn_ts.synthetic import runner, checkpoints
from pfn_ts.synthetic.config import load_config, normalize_config, validate_config


ROOT = Path(__file__).resolve().parents[1]


def fixture_config():
    cfg = load_config(ROOT/'configs/experiment/synthetic_continuous14_shape_calendar.yaml')
    cfg.update(profile_name='debug_smoke', debug_smoke=True)
    cfg['prior'] = dict(name='chronos2_style', length=64, channels=4, burn_in=32,
        master_seed=91, train_num_series=8, validation_num_series=8,
        base_weights=dict(ar=1, ets=0, tsi=0, kernel_synth_style=0),
        branch_weights=dict(instantaneous_linear=1, instantaneous_mlp=0,
                            sequential_tcm=0, sequential_rnn=0),
        tcm=dict(max_lag=4, endogenous_l1_budget=.9, max_exogenous=4))
    cfg['data'].update(train_corpus='chronos2_style/train', validation_corpus='chronos2_style/val',
        channels=4, lookback=8, horizon=4, channel_mix=[], shape_schedule='independent',
        independent_first_updates=0, length_pairs=[[8, 4], [16, 4], [24, 4], [32, 4]], crop_stride=1)
    cfg['module'].update(d_model=8, n_heads=2, n_layers=1, dropout=0.)
    cfg['run'].update(device='cpu', target_devices=['cpu'], seed=39)
    cfg['backbone'].update(name='debug_ridge', task_chunk_size=2, checkpoint_tasks=False)
    cfg['training'].update(max_updates=2, val_every=2, save_last_every=1,
        target_chunk_size=2, allow_debug_backbone=True)
    cfg['validation'].update(channels=4, num_episodes=2)
    cfg = normalize_config(cfg)
    validate_config(cfg)
    return cfg


def _equal(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    return a == b


def test_frozen_backbone_gradient_all_targets_and_future_boundary(tmp_path, monkeypatch):
    import pandas as pd
    monkeypatch.setattr(pd, 'read_csv', lambda *a, **k: pytest.fail('Synthetic trainer opened real data'))
    cfg = fixture_config()
    run = runner.train(cfg, tmp_path/'trained')
    initial, saved = checkpoints.read(run/'initial.pt'), checkpoints.read(run/'last.pt')
    assert saved['global_update'] == 2
    assert initial['backbone_current_digest'] == saved['backbone_current_digest']
    assert any(not torch.equal(value, saved['feature_state'][key])
               for key, value in initial['feature_state'].items())
    assert saved['provenance']['timepfn_prior_used'] is False
    assert saved['provenance']['target_mode'] == 'all_channels'
    assert saved['provenance']['generator_metadata_given_to_model'] is False
    assert saved['provenance']['real_gradient_exposure'] == saved['provenance']['real_selection_exposure'] == []
    assert saved['throughput']['corpus_exposure']['total_target_tasks'] == 32
    model, _, _ = checkpoints.load_model(run/'last.pt', device='cpu')
    train, _, _, _ = runner._banks(cfg, run)
    batch = train.batch([dict(family='chronos2_style', trajectory=1, start=0, noise_seed=4)], 8, 4, .1)
    feats, norm, stats = model.make_features(batch.inputs)
    with torch.no_grad():
        prediction = model(batch.inputs)
    assert prediction.shape == batch.target.shape == (1, 4, 4)
    # Every target has a differentiable MSE contribution, including last C.
    from pfn_ts.synthetic.validation import context_normalized_mse
    differentiable = prediction.detach().requires_grad_()
    context_normalized_mse(differentiable, batch, 1e-3).backward()
    assert torch.all(differentiable.grad.square().sum((0, 1)) > 0)
    batch.target.add_(123.)
    again, norm2, stats2 = model.make_features(batch.inputs)
    with torch.no_grad():
        assert torch.equal(prediction, model(batch.inputs))
    assert torch.equal(feats.x_context, again.x_context)
    assert torch.equal(feats.x_query, again.x_query)
    assert torch.equal(norm, norm2)
    assert torch.equal(stats.mean, stats2.mean)
    assert torch.equal(stats.std, stats2.std)
    assert all(p.grad is None for p in model.backbone.parameters())


def test_interrupted_resume_matches_all_training_state(tmp_path):
    cfg = fixture_config()
    cfg['training']['val_every'] = 1
    uninterrupted = runner.train(deepcopy(cfg), tmp_path/'whole')
    first = deepcopy(cfg)
    first['training']['max_updates'] = 1
    split = runner.train(first, tmp_path/'split')
    runner.train(cfg, split, resume=split/'last.pt')
    a, b = checkpoints.read(uninterrupted/'last.pt'), checkpoints.read(split/'last.pt')
    for field in ('feature_state', 'backbone_current_digest', 'optimizer', 'scheduler',
                  'sampler_state', 'rng', 'selection'):
        assert _equal(a[field], b[field]), field
    assert a['throughput']['corpus_exposure'] == b['throughput']['corpus_exposure']


@pytest.mark.parametrize('where,key,value', [('data', 'channel_mix', [4]),
    ('data', 'channels', 3), ('prior', 'length', 20), ('data', 'shape_schedule', 'balanced_cartesian'),
    ('training', 'loss_name', 'asinh_mse'), ('data', 'crop_stride', 8)])
def test_invalid_integration(where, key, value):
    cfg = fixture_config()
    cfg[where][key] = value
    with pytest.raises(ValueError):
        validate_config(cfg)


def test_legacy_and_apollo_configs_still_load():
    legacy = load_config(ROOT/'configs/experiment/synthetic_continuous14_shape_calendar.yaml')
    apollo = load_config(ROOT/'configs/experiment/synthetic_apollopfn_like_shape_calendar.yaml')
    assert 'prior' not in legacy
    assert apollo['prior']['name'] == 'apollopfn_like'
    assert apollo['data']['channel_mix'] == [7, 16, 24, 40]


@pytest.mark.parametrize('value', [None, [], 'chronos2_style'])
def test_invalid_prior_still_raises_value_error(value):
    cfg = fixture_config()
    cfg['prior'] = value
    with pytest.raises(ValueError, match='mapping'):
        normalize_config(cfg)
