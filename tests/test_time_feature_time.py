"""The optional second temporal layer processes each channel's observed history."""
from contextlib import ExitStack

import pytest
import torch
from torch import nn

from pfn_ts.data.continuous_calendar import assemble14
from pfn_ts.modules.temporal import TemporalFeatureGenerator


@pytest.fixture(params=['add', 'concat'])
def frontend(request):
    def build(**options):
        cfg = dict(time_feature_mode='continuous_calendar14', d_model=64, n_heads=4,
                   n_layers=1, dropout=0.0, features_per_variable=4,
                   embedding_fusion=request.param, **options)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            return TemporalFeatureGenerator(cfg)

    return build


@pytest.fixture
def inputs():
    rng = torch.Generator().manual_seed(41)
    times = torch.arange(13, dtype=torch.float64).expand(2, -1)
    tc, tq = times[:, :8], times[:, 8:]
    psi = assemble14(torch.rand(2, 13, 12, generator=rng), tc, tq)
    return dict(z_context=torch.randn(2, 8, 3, generator=rng), t_context=tc, t_query=tq,
                time_features_context=psi[:, :8], time_features_query=psi[:, 8:])


def test_default_keeps_original_parameters_and_path(frontend, inputs):
    default, disabled = frontend(), frontend(post_feature_temporal=False)
    assert default.post_feature_temporal is disabled.post_feature_temporal is None
    assert not any(k.startswith('post_feature_temporal.') for k in default.state_dict())
    torch.testing.assert_close(default.state_dict(), disabled.state_dict(), rtol=0, atol=0)
    after_channel, before_cross = [], []
    with default.channel_interaction.register_forward_hook(
            lambda _, args, out: after_channel.append(out)), default.cross_attention.register_forward_pre_hook(
            lambda _, args: before_cross.append(args[1])):
        original = default(**inputs)
    assert torch.equal(after_channel[0], before_cross[0])
    explicit = disabled(**inputs)
    assert torch.equal(original.x_context, explicit.x_context)
    assert torch.equal(original.x_query, explicit.x_query)


def test_post_feature_temporal_requires_boolean(frontend):
    with pytest.raises(ValueError, match='post_feature_temporal'):
        frontend(post_feature_temporal='false')


def test_independent_temporal_layer_preserves_shared_initialization(frontend):
    original, extended = frontend(), frontend(post_feature_temporal=True)
    post = extended.post_feature_temporal
    assert isinstance(post, nn.TransformerEncoderLayer)
    assert post.self_attn.batch_first and post.self_attn.num_heads == 4
    shared = {k: v for k, v in extended.state_dict().items() if not k.startswith('post_feature_temporal.')}
    torch.testing.assert_close(shared, original.state_dict(), rtol=0, atol=0)
    prior = {p.untyped_storage().data_ptr() for block in (extended.temporal, extended.channel_interaction)
             for p in block.parameters()}
    assert prior.isdisjoint(p.untyped_storage().data_ptr() for p in post.parameters())


def test_time_feature_time_order_packing_and_gradients(frontend, inputs):
    model = frontend(post_feature_temporal=True)
    calls = {}

    def record(name):
        def hook(_, args, output):
            assert name not in calls
            calls[name] = (args, output)
        return hook

    order = ('temporal', 'channel_interaction', 'post_feature_temporal', 'cross_attention')
    with ExitStack() as stack:
        for name in order:
            stack.enter_context(getattr(model, name).register_forward_hook(record(name)))
        table = model(**inputs)
    assert tuple(calls) == order
    # B=2, C=3, L=8, H=5. Only the query attention sees future timestamps.
    _, first = calls['temporal']
    (channel_in,), channel_out = calls['channel_interaction']
    (post_in,), post_out = calls['post_feature_temporal']
    (timestamps, memory), _ = calls['cross_attention']
    assert torch.equal(channel_in, first.reshape(2, 3, 8, 64))
    assert torch.equal(post_in, channel_out.reshape(6, 8, 64))
    assert torch.equal(memory, post_out.reshape(2, 3, 8, 64))
    assert table.x_context.shape == (2, 8, 14 + 4 * 3)
    assert table.x_query.shape == (2, 5, 14 + 4 * 3)
    assert torch.equal(timestamps[:, :8], inputs['time_features_context'])
    assert torch.equal(timestamps[:, 8:], inputs['time_features_query'])
    assert torch.equal(table.x_context[..., :14], timestamps[:, :8])
    assert torch.equal(table.x_query[..., :14], timestamps[:, 8:])
    table.x_query[..., 14:].square().mean().backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
    for block in (model.temporal.layers[0], model.channel_interaction.block, model.post_feature_temporal):
        assert block.self_attn.in_proj_weight.grad.abs().sum() > 0
