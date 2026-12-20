"""Packed QKV and output weight tests for the joint feature/sample LoRA arm."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from pfn_ts.backbones.limix_lora import install_lora, validate_lora
from pfn_ts.synthetic.config import load_config


class Attention(nn.Module):
    embed_dim, num_heads, head_dim = 16, 2, 8

    def __init__(self):
        super().__init__()
        self.qkv_proj_weight = nn.Parameter(torch.randn(3, 2, 8, 16))
        self.out_proj_weight = nn.Parameter(torch.randn(2, 8, 16))


def test_lora_all_layers_independent_qkv_and_output_orientation():
    cfg = load_config('configs/conditional_events/episode_parallel_lora.yaml')
    spec = cfg['backbone']['lora']
    validate_lora(spec)
    layers = [SimpleNamespace(feature_attentions=[Attention(), Attention()],
                              sequence_attentions=[Attention()]) for _ in range(2)]
    groups = [(m, r) for layer in layers for stack, r in (
        (layer.feature_attentions, 4), (layer.sequence_attentions, 8)) for m in stack]
    for m, _ in groups:
        m.requires_grad_(False)
    before = torch.get_rng_state()
    adapters = install_lora(SimpleNamespace(transformer_encoder=SimpleNamespace(layers=layers)), spec)
    assert torch.equal(before, torch.get_rng_state())
    assert len(adapters) == 2 * len(groups)
    for m, rank in groups:
        qkv = m.parametrizations.qkv_proj_weight
        out = m.parametrizations.out_proj_weight
        assert torch.equal(qkv.original, m.qkv_proj_weight)
        assert torch.equal(out.original, m.out_proj_weight)
        assert not qkv.original.requires_grad and not out.original.requires_grad
        assert qkv[0].A.shape == (3, rank, 16) and qkv[0].B.shape == (3, 16, rank)
        assert out[0].A.shape == (1, rank, 16)
        assert qkv[0].scale == out[0].scale == 2
        assert not torch.equal(qkv[0].A[0], qkv[0].A[1])
        with torch.no_grad():
            qkv[0].B[1].fill_(1.)
            out[0].B.normal_()
        assert torch.equal(m.qkv_proj_weight[[0, 2]], qkv.original[[0, 2]])
        assert not torch.equal(m.qkv_proj_weight[1], qkv.original[1])
        x = torch.randn(2, 16)
        expected = x @ out.original.reshape(16, 16) + 2 * (x @ out[0].A[0].T) @ out[0].B[0].T
        torch.testing.assert_close(x @ m.out_proj_weight.reshape(16, 16), expected)


@pytest.mark.parametrize('key, value', [('independent_qkv', False), ('dropout', .1),
                                        ('layers', 'last'), ('initialization', 'random')])
def test_invalid_lora_spec(key, value):
    cfg = load_config('configs/conditional_events/episode_parallel_lora.yaml')
    with pytest.raises(ValueError):
        validate_lora({**cfg['backbone']['lora'], key: value})
