"""Opt-in rotary attention, legacy weights, and fixed-shape update regression."""
from copy import deepcopy

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from pfn_ts.modules.temporal import TemporalFeatureGenerator, RotaryTemporalEncoderLayer
from pfn_ts.synthetic.config import load_config
from pfn_ts.synthetic.lengths import LengthMixtureSampler
from test_fresh_corpus import fixture_bank


def config():
    cfg = load_config('configs/conditional_events/conditional_v2_global_hold_shape_mse.yaml')['module']
    return dict(cfg, time_feature_mode='relative', d_model=16)


def test_default_off_preserves_stock_layer_weights_and_outputs():
    cfg = config()
    torch.manual_seed(3)
    implicit = TemporalFeatureGenerator(cfg)
    torch.manual_seed(3)
    explicit = TemporalFeatureGenerator(dict(cfg, temporal_rope=False))
    assert type(implicit.temporal.layers[0]) is nn.TransformerEncoderLayer
    explicit.load_state_dict(implicit.state_dict(), strict=True)
    x = torch.randn(6, 9, 16)
    for training in (True, False):
        implicit.train(training); explicit.train(training)
        with torch.no_grad():
            assert torch.equal(implicit.temporal(x), explicit.temporal(x))


@pytest.mark.parametrize('embedding', [True, False])
def test_rotary_frontend_backward_preserves_pfn_time_columns(embedding):
    cfg = config()
    legacy = TemporalFeatureGenerator(cfg)
    model = TemporalFeatureGenerator(dict(cfg, temporal_rope=True, temporal_time_embedding=embedding))
    model.load_state_dict(legacy.state_dict(), strict=True)
    z = torch.randn(2, 9, 3)
    tc = torch.arange(9.).repeat(2, 1)
    tq = torch.arange(9., 12.).repeat(2, 1)
    reference, output = legacy(z, tc, tq), model(z, tc, tq)
    assert torch.equal(reference.x_query[..., :model.time.out_dim], output.x_query[..., :model.time.out_dim])
    loss = output.x_query.square().mean()
    loss.backward()
    assert torch.isfinite(loss)
    for parameter in model.parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    assert model.time_embedding.weight.requires_grad is embedding


def test_rotary_qk_only_matches_masked_reference_and_fixed_positions():
    layer = RotaryTemporalEncoderLayer(16, 4, dropout=0., batch_first=True).double()
    x = torch.randn(3, 5, 16, dtype=torch.float64, requires_grad=True)
    q, k, v = F.linear(x, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias).chunk(3, -1)
    q, k, v = [t.reshape(3, 5, 4, 4).transpose(1, 2) for t in (q, k, v)]
    q, k = layer._rotate(q), layer._rotate(k)
    mask = torch.ones(5, 5, dtype=torch.bool).triu(1)
    padding = torch.zeros(3, 5, dtype=torch.bool); padding[:, -1] = True
    scores = (q @ k.transpose(-1, -2) / 2).masked_fill(mask, -torch.inf)
    scores = scores.masked_fill(padding[:, None, None, :], -torch.inf)
    expected = layer.self_attn.out_proj((scores.softmax(-1) @ v).transpose(1, 2).reshape(3, 5, 16))
    actual = layer._sa_block(x, mask, padding, True)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    actual.square().mean().backward()
    assert actual.dtype == x.dtype and torch.isfinite(x.grad).all()
    repeated = torch.randn(1, 4, 8, 4).expand(6, -1, -1, -1)
    rotated = layer._rotate(repeated)
    assert torch.equal(rotated[0], rotated[-1])
    assert torch.equal(rotated[:, :, 0], repeated[:, :, 0])
    assert torch.equal(layer._rotate(repeated[:, :, :5]), rotated[:, :, :5])


def test_same_shape_accumulation_covers_cartesian_cycle_and_resumes(tmp_path):
    bank = fixture_bank(tmp_path, 'rope_shapes', channels=40, length=32, independent_count=81)
    pairs, widths = [(4, 3), (7, 3), (10, 3), (13, 3)], [7, 16, 24, 40]
    def make():
        return LengthMixtureSampler(bank, pairs, seed=0, channel_mix=widths,
                                   shape_schedule='balanced_cartesian_update')
    sampler, seen = make(), set()
    for update in range(16):
        shapes = []
        for microbatch in range(4):
            batch = sampler.batch(1, update, noise=.1)
            shapes.append((batch.inputs.z_context.shape[1], batch.target.shape[-1]))
            if update == 2 and microbatch == 1:
                state = deepcopy(sampler.state_dict())
                resumed = make(); resumed.load_state_dict(state)
            elif update == 2 and microbatch == 2:
                other = resumed.batch(1, update, noise=.1)
                assert torch.equal(batch.target, other.target)
                assert sampler.last_refs == resumed.last_refs
        assert len(set(shapes)) == 1
        seen.update(shapes)
    assert seen == {(L, C) for L, _ in pairs for C in widths}
