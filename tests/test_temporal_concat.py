"""Check feature fusion at the input to the temporal encoder."""
import pytest
import torch

from pfn_ts.data.continuous_calendar import assemble14
from pfn_ts.modules.temporal import TemporalFeatureGenerator


def frontend(**overrides):
    cfg = dict(time_feature_mode='continuous_calendar14', d_model=64, n_heads=4,
               n_layers=1, dropout=0.0, features_per_variable=4)
    cfg.update(overrides)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        return TemporalFeatureGenerator(cfg)


def observe_encoder(model):
    # Distinct batch and channel axes expose incorrect broadcasting or packing.
    rng = torch.Generator().manual_seed(19)
    z = torch.randn(2, 8, 3, generator=rng)
    times = torch.arange(13, dtype=torch.float64).expand(2, -1)
    tc, tq = times[:, :8], times[:, 8:]
    psi = assemble14(torch.rand(2, 13, 12, generator=rng), tc, tq)
    seen = []
    with model.temporal.register_forward_pre_hook(lambda _, args: seen.append(args[0].detach())):
        table = model(z, tc, tq, time_features_context=psi[:, :8], time_features_query=psi[:, 8:])
    assert len(seen) == 1 and seen[0].shape == (6, 8, 64)
    assert table.x_context.shape == (2, 8, 14 + 3 * 4)
    assert table.x_query.shape == (2, 5, 14 + 3 * 4)
    assert torch.equal(table.x_context[..., :14], psi[:, :8])
    assert torch.equal(table.x_query[..., :14], psi[:, 8:])
    with torch.no_grad():
        signal = model.value_embedding(z.unsqueeze(-1))
        calendar = model.time_embedding(psi[:, :8])[:, :, None, :].expand(-1, -1, 3, -1)
    tokens = seen[0].reshape(2, 3, 8, 64).transpose(1, 2)
    return table, tokens, signal, calendar


def test_default_and_explicit_add_preserve_legacy_embeddings():
    default, explicit = frontend(), frontend(embedding_fusion='add')
    torch.testing.assert_close(default.state_dict(), explicit.state_dict(), rtol=0, atol=0)
    table, tokens, signal, calendar = observe_encoder(default)
    assert signal.shape[-1] == calendar.shape[-1] == 64
    assert torch.equal(tokens, signal + calendar)
    other, *_ = observe_encoder(explicit)
    assert torch.equal(table.x_context, other.x_context)
    assert torch.equal(table.x_query, other.x_query)


def test_concat_packs_signal_then_shared_time_and_trains_both():
    model = frontend(embedding_fusion='concat')
    table, tokens, signal, calendar = observe_encoder(model)
    assert torch.equal(tokens[..., :32], signal)
    assert torch.equal(tokens[..., 32:], calendar)
    table.x_query[..., 14:].square().mean().backward()
    for embedding in (model.value_embedding, model.time_embedding):
        grad = embedding.weight.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_concat_preserves_initialization_of_shared_blocks():
    add, concat = frontend(), frontend(embedding_fusion='concat')
    for name in ('temporal', 'channel_interaction', 'cross_attention', 'projection'):
        torch.testing.assert_close(getattr(add, name).state_dict(), getattr(concat, name).state_dict(),
                                   rtol=0, atol=0)


def test_concat_splits_any_even_width_and_rejects_odd_width():
    model = frontend(embedding_fusion='concat', d_model=48)
    assert model.value_embedding.out_features == model.time_embedding.out_features == 24
    # 63 is divisible by three heads, so head divisibility cannot mask this error.
    with pytest.raises(ValueError):
        frontend(embedding_fusion='concat', d_model=63, n_heads=3)


def test_unknown_fusion_is_rejected():
    with pytest.raises(ValueError):
        frontend(embedding_fusion='invalid')


def test_rotary_concat_with_calendar_embedding_disabled():
    # The context encoder still needs d_model inputs with a disabled time half.
    model = frontend(embedding_fusion='concat', temporal_time_embedding=False,
                     temporal_rope=True, post_feature_temporal=True)
    table, tokens, signal, _ = observe_encoder(model)
    assert torch.equal(tokens[..., :32], signal)
    assert torch.count_nonzero(tokens[..., 32:]) == 0
    table.x_query[..., 14:].square().mean().backward()
    assert not model.time_embedding.weight.requires_grad
    assert model.time_embedding.weight.grad is None
    for block in (model.temporal.layers[0], model.post_feature_temporal):
        assert block.self_attn.in_proj_weight.grad.norm() > 0
