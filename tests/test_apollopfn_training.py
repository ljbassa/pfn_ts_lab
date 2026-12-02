"""Real shared trainer on a small CPU debug backbone, never a PFN GPU run."""
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from pfn_ts.synthetic import runner, checkpoints
from pfn_ts.synthetic.config import load_config, normalize_config, validate_config

ROOT = Path(__file__).resolve().parents[1]


def fixture_config():
    cfg = load_config(ROOT/'configs/experiment/synthetic_apollopfn_like_shape_calendar.yaml')
    cfg.update(profile_name='debug_smoke', debug_smoke=True)
    cfg['prior'].update(length=64, channels=4, nodes=12, train_num_series=8, validation_num_series=8)
    cfg['data'].update(channels=4, lookback=8, horizon=4, channel_mix=[1, 2, 3, 4],
        length_pairs=[[8, 4], [16, 4], [24, 4], [32, 4]], crop_stride=8)
    cfg['module'].update(d_model=8, n_heads=2, n_layers=1, dropout=0.)
    cfg['run'].update(device='cpu', target_devices=['cpu'], seed=39)
    cfg['backbone'].update(name='debug_ridge', task_chunk_size=2, checkpoint_tasks=False)
    cfg['training'].update(max_updates=2, val_every=2, save_last_every=1,
        target_chunk_size=2, allow_debug_backbone=True)
    cfg['validation'].update(channels=4, num_episodes=2)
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


def test_defaults_legacy_and_best6000_shape_contract():
    old = load_config(ROOT/'configs/experiment/synthetic_continuous14_shape_calendar.yaml')
    assert 'prior' not in old and 'prior' not in normalize_config(old)
    new = load_config(ROOT/'configs/experiment/synthetic_apollopfn_like_shape_calendar.yaml')
    assert new['data']['length_pairs'] == old['data']['length_pairs']
    assert new['data']['channel_mix'] == old['data']['channel_mix']
    assert new['data']['calendar_shift'] == old['data']['calendar_shift']
    assert new['module'] == old['module']
    assert new['policy']['mode'] == 'frozen' and new['training']['lr'] == 3e-6
    assert new['training']['grad_accum_steps'] == 4 and new['training']['max_updates'] == 50000
    assert new['run']['target_devices'] == ['cuda:0', 'cuda:1', 'cuda:2']
    assert new['prior']['nodes'] == 80 and new['prior']['length'] == 1024


def test_real_cpu_debug_training_gradient_frozen_and_future_mutation(tmp_path, monkeypatch):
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
    assert saved['provenance']['fresh_random_feature_initialization'] is True
    assert saved['provenance']['real_gradient_exposure'] == saved['provenance']['real_selection_exposure'] == []
    assert saved['throughput']['corpus_exposure']['total_target_tasks'] == 20
    model, _, _ = checkpoints.load_model(run/'last.pt', device='cpu')
    train, _, _, _ = runner._banks(cfg, run)
    batch = train.batch([dict(family='apollopfn_like', trajectory=1, start=0, noise_seed=4)], 8, 4, .1)
    feats, norm, stats = model.make_features(batch.inputs)
    with torch.no_grad():
        prediction = model(batch.inputs)
    batch.target.add_(123.)
    again, norm2, stats2 = model.make_features(batch.inputs)
    with torch.no_grad():
        assert torch.equal(prediction, model(batch.inputs))
    assert torch.equal(feats.x_context, again.x_context)
    assert torch.equal(feats.x_query, again.x_query)
    assert torch.equal(norm, norm2)
    assert all(p.grad is None for p in model.backbone.parameters())


def test_interrupted_resume_matches_uninterrupted_all_state(tmp_path):
    cfg = fixture_config()
    # Match validation boundaries; a completed short invocation performs its
    # final validation even when it is outside an ordinary periodic boundary.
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


@pytest.mark.parametrize('key,value', [('channels', 3), ('length', 20), ('profile', 'official')])
def test_bad_prior_integration(key, value):
    cfg = fixture_config()
    cfg['prior'][key] = value
    with pytest.raises(ValueError):
        validate_config(cfg)
