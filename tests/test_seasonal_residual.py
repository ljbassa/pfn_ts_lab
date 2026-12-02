"""Focused tests for the context-only seasonal residual path (CPU debug PFN)."""
from copy import deepcopy

import pytest
import torch

from pfn_ts.data.episodes import EpisodeBatch, ForecastInputs
from pfn_ts.model import TemporalPFN
from pfn_ts.modules.seasonal import fit_seasonal_baseline
from pfn_ts.synthetic.optimization import full_target_backward, monolithic_full_loss


CFG = {'periods_hours': [6., 24., 168., 720.], 'ridge_lambda': .01}


def times(length, step=1.):
    return (torch.arange(length, dtype=torch.float64) * step).unsqueeze(0)


def test_eligibility_per_episode_and_common_future_independent_of_horizon():
    t = torch.cat([times(96, 1), times(96, .25)])
    q = t[:, -1:] + torch.tensor([[1., 2., 3.], [.25, .5, .75]], dtype=torch.float64)
    y = torch.randn(2, 96, 3, generator=torch.Generator().manual_seed(11))
    bc, bq, debug = fit_seasonal_baseline(y, t, q, CFG)
    assert debug['active_periods_hours'] == [[6., 24.], [6.]]
    bc2, bq2, _ = fit_seasonal_baseline(y, t, q[:, :1], CFG)
    torch.testing.assert_close(bc, bc2)
    torch.testing.assert_close(bq[:, :1], bq2)
    torch.testing.assert_close(bc + (y - bc), y)
    t512 = times(512, .25)
    _, _, info = fit_seasonal_baseline(torch.randn(1,512,1), t512, t512[:, -1:]+.25, CFG)
    assert info['active_periods_hours'] == [[6.,24.]]


def test_irregular_context_rejected_but_irregular_future_allowed():
    t = times(96)
    y = torch.randn(1,96,2)
    q = t[:,-1:] + torch.tensor([[1., 3., 6.]], dtype=torch.float64)
    _, out, _ = fit_seasonal_baseline(y,t,q,CFG)
    assert out.shape == (1,3,2)
    t[:, 40] += .25
    with pytest.raises(ValueError, match='uniformly spaced'):
        fit_seasonal_baseline(y,t,q,CFG)


def test_no_valid_period_is_exact_zero_constant_and_autocast_are_finite():
    t = times(8, 1)
    q = t[:,-1:] + torch.arange(1,4)
    y = torch.full((1,8,2), 4., dtype=torch.float16)
    with torch.autocast(device_type='cpu',dtype=torch.bfloat16):
        bc, bq, info = fit_seasonal_baseline(y,t,q,CFG)
    assert info['active_periods_hours'] == [[]]
    assert torch.equal(bc,torch.zeros_like(y)) and torch.equal(bq,torch.zeros_like(bq))
    t = times(96)
    q = t[:,-1:] + torch.arange(1,4)
    y = torch.full((1,96,2), 4., dtype=torch.float16)
    with torch.autocast(device_type='cpu',dtype=torch.bfloat16):
        bc,bq,info = fit_seasonal_baseline(y,t,q,CFG)
    assert info['active_periods_hours'] == [[6.,24.]]
    assert torch.isfinite(bc).all() and torch.isfinite(bq).all()
    torch.testing.assert_close(bc.float(), torch.full((1,96,2),4.), atol=.01, rtol=0)


def cfg(enabled=False):
    return {'run': {'variant': 'B2'},
        'module': {'d_model': 8, 'n_heads': 2, 'n_layers': 1,
                   'dropout': 0., 'features_per_variable': 4,
                   'periods_hours': [6.,24.,168.,720.], 'time_scale_hours': 96.,
                   'context_std_eps': 1e-3},
        'backbone': {'name': 'debug_ridge', 'task_chunk_size': 2, 'checkpoint_tasks': False},
        'policy': {'mode': 'frozen', 'last_n_blocks': 1}, 'training': {'lr': 1e-3},
        'seasonal_residual': {**CFG, 'enabled': enabled}}


def batch():
    rng = torch.Generator().manual_seed(42)
    x = torch.randn(1, 32, 3, generator=rng)
    y = torch.randn(1, 7, 3, generator=rng)
    t = times(39)
    return EpisodeBatch(ForecastInputs(x,t[:,:32],t[:,32:]), y, torch.tensor([0]))


def test_model_no_period_matches_original_and_frontend_sees_original(monkeypatch):
    torch.manual_seed(3)
    original = TemporalPFN(cfg()).eval()
    changed = deepcopy(original)
    changed.cfg = deepcopy(changed.cfg)
    changed.cfg['seasonal_residual'] = {'enabled':True, 'periods_hours':[1000.]}
    b = batch()
    with torch.no_grad():
        expected=original(b.inputs)
        actual=changed(b.inputs)
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    labels,_ = changed.pfn_targets(changed.make_features(b.inputs)[1],b.inputs)
    torch.testing.assert_close(labels, changed.make_features(b.inputs)[1], atol=0, rtol=0)


def test_final_loss_chunk_gradients_and_future_target_isolation():
    torch.manual_seed(21)
    reference=TemporalPFN(cfg(True)).train()
    chunked=deepcopy(reference)
    b=batch()
    feats,z,stats=reference.make_features(b.inputs)
    labels,baseline=reference.pfn_targets(z,b.inputs)
    assert not torch.allclose(labels,z)
    normalized_prediction=reference.predict_normalized(feats,labels)
    torch.testing.assert_close(reference(b.inputs),stats.denormalize(normalized_prediction+baseline))
    expected=monolithic_full_loss(reference,b)
    direct=(stats.normalize(reference(b.inputs))-stats.normalize(b.target)).square().mean()
    torch.testing.assert_close(expected,direct,atol=1e-5,rtol=1e-5)
    expected.backward()
    actual,report=full_target_backward(chunked,b,target_chunk_size=2)
    torch.testing.assert_close(torch.tensor(actual),expected.detach(),atol=1e-5,rtol=1e-4)
    assert report['target_coverage']=='3/3'
    for (_,a),(_,c) in zip(reference.feature_generator.named_parameters(),chunked.feature_generator.named_parameters()):
        assert a.grad is not None and c.grad is not None and torch.isfinite(c.grad).all()
        torch.testing.assert_close(a.grad,c.grad,atol=2e-4,rtol=1e-3)
    assert any(p.grad.abs().sum()>0 for p in chunked.feature_generator.parameters() if p.grad is not None)
    assert all(p.grad is None for p in chunked.backbone.parameters())
    changed=EpisodeBatch(b.inputs,b.target+13,b.origins)
    assert not torch.equal(monolithic_full_loss(chunked,changed),expected)
    torch.testing.assert_close(reference(b.inputs),reference(changed.inputs),atol=0,rtol=0)


def test_flat_context_constant_residual_and_varying_future_has_finite_backward():
    torch.manual_seed(58)
    model=TemporalPFN(cfg(True)).train()
    b=batch()
    b.inputs.z_context.fill_(2.)
    labels,baseline=model.pfn_targets(model.make_features(b.inputs)[1],b.inputs)
    assert torch.isfinite(labels).all() and torch.isfinite(baseline).all()
    value,report=full_target_backward(model,b,target_chunk_size=2)
    assert torch.isfinite(torch.tensor(value)) and report['target_coverage']=='3/3'
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in model.feature_generator.parameters() if p.requires_grad)
