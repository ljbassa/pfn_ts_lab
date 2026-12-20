"""Ablation semantics, history-only estimation, training and checkpoint contracts."""
from copy import deepcopy
from pathlib import Path
import math

import pytest
import torch
from torch import nn

from pfn_ts.data.episodes import ForecastInputs
from pfn_ts.engine.repro import state_digest
from pfn_ts.model import TemporalPFN
from pfn_ts.modules.config import module_defaults
from pfn_ts.modules.history_conv import HistoryHarmonics, HistoryConvFeatureGenerator
from pfn_ts.modules.temporal import TemporalFeatureGenerator, TimeQueryAttention
from pfn_ts.synthetic.config import load_config


ROOT = Path(__file__).parents[1]
VARIANTS = [('attention', True), ('attention', False), ('history_conv', True), ('history_conv', False)]


def sample_inputs(channels=3, lookback=24, horizon=8):
    return ForecastInputs(torch.randn(2, lookback, channels),
                          torch.arange(lookback).double()[None].expand(2, -1) + 1e9,
                          torch.arange(lookback, lookback+horizon).double()[None].expand(2, -1) + 1e9)


@pytest.mark.parametrize('frontend,channel_attention', VARIANTS)
def test_forecast_invariance_and_frozen_pfn_gradient(cfg, frontend, channel_attention):
    cfg['module'].update(frontend=frontend, channel_attention=channel_attention)
    model = TemporalPFN(cfg).eval()
    inputs = sample_inputs()
    predictions = model(inputs)
    assert predictions.shape == (2, 8, 3)
    permutation = torch.tensor([4, 0, 7, 3, 2, 5, 1, 6])
    prefix = model(ForecastInputs(inputs.z_context, inputs.t_context, inputs.t_query[:, :3]))
    permuted = model(ForecastInputs(inputs.z_context, inputs.t_context, inputs.t_query[:, permutation]))
    torch.testing.assert_close(predictions[:, :3], prefix, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(predictions[:, permutation], permuted, atol=1e-4, rtol=1e-4)
    before = state_digest(model.backbone)
    feature_before = state_digest(model.feature_generator)
    optimizer = torch.optim.Adam(model.optimizer_groups())
    predictions.square().mean().backward()
    for name, parameter in model.feature_generator.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
    if frontend == 'history_conv':
        assert sum(p.grad.abs().sum() for p in model.feature_generator.local.parameters()) > 0
    assert all(p.grad is None for p in model.backbone.parameters())
    optimizer.step()
    assert state_digest(model.backbone) == before
    assert state_digest(model.feature_generator) != feature_before


@pytest.mark.parametrize('channel_attention', [False, True])
def test_history_conv_has_no_temporal_attention_and_c40_width(cfg, channel_attention):
    cfg['module'].update(features_per_variable=4, periods_hours=[6., 24., 168., 720.],
                         channel_attention=channel_attention)
    module = HistoryConvFeatureGenerator(module_defaults(cfg['module'])).eval()
    assert not any(isinstance(m, TimeQueryAttention) for m in module.modules())
    attention = [name for name, m in module.named_modules() if isinstance(m, nn.MultiheadAttention)]
    assert attention == (['channel_interaction.block.self_attn'] if channel_attention else [])
    for channels in (40, 7, 1):
        inputs = sample_inputs(channels, 96, 96)
        features = module(inputs.z_context, inputs.t_context, inputs.t_query)
        assert features.x_context.shape == features.x_query.shape == (2, 96, 9+4*channels)
        assert torch.isfinite(features.x_query).all()


@pytest.mark.parametrize('frontend', ['attention', 'history_conv'])
def test_no_feature_attention_is_channel_independent(cfg, frontend):
    cfg['module'].update(frontend=frontend, channel_attention=False)
    generator = TemporalPFN(cfg).feature_generator.eval()
    inputs = sample_inputs()
    original = generator(inputs.z_context, inputs.t_context, inputs.t_query)
    changed = inputs.z_context.clone()
    changed[:, :, 1:] += torch.randn_like(changed[:, :, 1:]) * 20
    perturbed = generator(changed, inputs.t_context, inputs.t_query)
    psi = generator.time.out_dim
    p = cfg['module']['features_per_variable']
    for field in ('x_context', 'x_query'):
        torch.testing.assert_close(getattr(original, field)[..., psi:psi+p],
                                   getattr(perturbed, field)[..., psi:psi+p], atol=0, rtol=0)
    # Shared per-variable processing also preserves channel permutation.
    perm = torch.tensor([2, 0, 1])
    shuffled = generator(inputs.z_context[:, :, perm], inputs.t_context, inputs.t_query)
    expected = original.x_query[..., psi:].reshape(2, 8, 3, p)[:, :, perm]
    torch.testing.assert_close(shuffled.x_query[..., psi:].reshape_as(expected), expected)


def test_shared_history_readout_uses_same_last_and_mean_at_every_timestamp():
    cfg = load_config(ROOT/'configs/experiment/synthetic_full40_history_conv_shared.yaml')['module']
    model = HistoryConvFeatureGenerator(cfg).eval()
    inputs = sample_inputs(40, 96, 96)
    memory, decoder_inputs = [], []
    model.channel_interaction.register_forward_hook(lambda _, args, output: memory.append(output))
    model.decoder.register_forward_pre_hook(lambda _, args: decoder_inputs.append(args[0]))
    features = model(inputs.z_context, inputs.t_context, inputs.t_query)
    expected = torch.cat([memory[0][:, :, -1], memory[0].mean(dim=2)], dim=-1)
    actual = decoder_inputs[0][..., :expected.size(-1)]
    torch.testing.assert_close(actual, expected[:, None].expand_as(actual), rtol=0, atol=0)
    assert features.x_context.shape == features.x_query.shape == (2, 96, 169)
    features.x_query[..., model.time.out_dim:].square().mean().backward()
    gradient = model.local[0].convs[0].weight.grad
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0


def test_recovers_history_trend_period_phase_and_extrapolates():
    time = torch.arange(96, dtype=torch.float64)[None] * 0.5 + 1e9
    tau = (time - time[:, -1:]).float()
    phase = 0.7
    values = 0.3 + 0.02*tau + 1.2*torch.sin(2*math.pi*tau/8 + phase)
    fitted = HistoryHarmonics(top_k=1, ridge=1e-6).fit(values.unsqueeze(-1), time)
    torch.testing.assert_close(fitted.periods, torch.tensor([[[8.]]]))
    torch.testing.assert_close(fitted.phase, torch.tensor([[[phase]]]), atol=1e-4, rtol=1e-4)
    query = time[:, -1:] + torch.arange(1, 25)[None]*0.5
    terms = fitted.at(query)
    predicted = terms[..., 0] + terms[..., 1]
    future = (query-time[:, -1:]).float()
    truth = 0.3 + 0.02*future + 1.2*torch.sin(2*math.pi*future/8+phase)
    torch.testing.assert_close(predicted.squeeze(-1), truth, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize('length', [4, 5, 96])
@pytest.mark.parametrize('signal', ['constant', 'linear'])
def test_degenerate_histories_are_finite(cfg, length, signal):
    cfg['module'].update(frontend='history_conv', channel_attention=False)
    model = TemporalPFN(cfg)
    inputs = sample_inputs(1, length, 5)
    z = torch.ones_like(inputs.z_context)
    if signal == 'linear':
        z = z * torch.arange(length)[None, :, None]
    z.requires_grad_()
    prediction = model(ForecastInputs(z, inputs.t_context, inputs.t_query))
    prediction.square().mean().backward()
    assert torch.isfinite(prediction).all() and torch.isfinite(z.grad).all()


def test_rejects_irregular_history():
    fit = HistoryHarmonics()
    with pytest.raises(ValueError, match='regularly spaced'):
        fit.fit(torch.randn(1, 4, 1), torch.tensor([[0., 1., 3., 4.]]))


def test_configs_match_training_protocol_and_override_independently():
    names = ['attention_baseline', 'no_feature_attention', 'history_conv',
             'history_conv_no_feature_attention']
    configs = [load_config(ROOT/f'configs/experiment/synthetic_full40_{name}.yaml') for name in names]
    for cfg in configs:
        assert cfg['data']['channels'] == cfg['validation']['channels'] == 40
        assert cfg['training']['max_updates'] == 40000
        for key in ('data', 'training', 'validation', 'policy', 'backbone'):
            assert cfg[key] == configs[0][key]
    overridden = load_config(ROOT/'configs/experiment/synthetic_full40.yaml',
                             ['module.frontend=history_conv', 'module.channel_attention=false'])
    assert overridden['module']['frontend'] == 'history_conv'
    assert overridden['module']['channel_attention'] is False


@pytest.mark.parametrize('override,match', [
    ('module.frontend=typo', 'frontend'), ('module.channel_attention=0', 'boolean'),
    ('module.history_top_k=0', 'positive'), ('module.conv_kernel_sizes=[4]', 'odd'),
    ('module.history_ridge=0', 'positive')])
def test_invalid_frontend_options_fail_early(override, match):
    with pytest.raises(ValueError, match=match):
        load_config(ROOT/'configs/experiment/synthetic_full40.yaml', [override])


def test_legacy_attention_keeps_state_dict_and_initialization(cfg):
    legacy = deepcopy(cfg['module'])
    for key in ('frontend', 'channel_attention', 'history_top_k', 'history_ridge', 'conv_kernel_sizes'):
        legacy.pop(key, None)
    torch.manual_seed(71)
    old = TemporalFeatureGenerator(legacy)
    torch.manual_seed(71)
    new = TemporalFeatureGenerator(module_defaults(legacy))
    assert state_digest(old) == state_digest(new)
