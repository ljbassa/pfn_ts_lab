"""LoRA on LiMiX's native packed einsum parameters. No upstream code changes."""
import math

import torch
from torch import nn
from torch.nn.utils import parametrize


def validate_lora(cfg):
    if (cfg['dropout'] != 0 or cfg['independent_qkv'] is not True
            or cfg['layers'] != 'all' or cfg['initialization'] != 'zero_B'):
        raise ValueError('Expected all-layer, independent QKV, zero-B LoRA without dropout')
    for group in ('feature_attention', 'sample_attention'):
        if group == 'feature_attention' and group not in cfg:
            continue
        spec = cfg[group]
        if (spec['targets'] != ['Q', 'K', 'V', 'O'] or type(spec['rank']) is not int
                or spec['rank'] < 1 or not 0 < spec['alpha'] < math.inf):
            raise ValueError(f'Invalid LiMiX LoRA configuration for {group}')


class ProjectionLoRA(nn.Module):
    """Each packed Q/K/V slice has its own A and B. O is stored input-first."""

    def __init__(self, dim, spec, generator, *, output):
        super().__init__()
        self.output = output
        rank = spec['rank']
        self.scale = spec['alpha'] / rank
        n = 1 if output else 3
        self.A = nn.Parameter(torch.empty(n, rank, dim))
        self.B = nn.Parameter(torch.zeros(n, dim, rank))
        # Equivalent to Kaiming uniform with a=sqrt(5) on each 2D A.
        nn.init.uniform_(self.A, -dim ** -.5, dim ** -.5, generator=generator)

    def forward(self, weight):
        delta = torch.bmm(self.B, self.A)
        if self.output:
            delta = delta[0].T
        return weight + self.scale * delta.reshape_as(weight)


def install_lora(core, cfg):
    # The frontend warmup uses rank-specific RNGs. A must start identical on both
    # ranks, without consuming either rank's checkpointed RNG stream.
    generator = torch.Generator().manual_seed(cfg['seed'])
    adapters = []
    for layer in core.transformer_encoder.layers:
        stacks = [(layer.sequence_attentions, cfg['sample_attention'])]
        if 'feature_attention' in cfg:
            stacks.insert(0, (layer.feature_attentions, cfg['feature_attention']))
        for stack, spec in stacks:
            if not stack:
                raise ValueError('Missing LiMiX attention stack')
            for attention in stack:
                dim = attention.embed_dim
                shape = (attention.num_heads, attention.head_dim, dim)
                for name, output in (('qkv_proj_weight', False), ('out_proj_weight', True)):
                    weight = getattr(attention, name)
                    if weight.shape != (shape if output else (3, *shape)):
                        raise ValueError(f'Unexpected LiMiX layout for {name}')
                    adapter = ProjectionLoRA(dim, spec, generator, output=output).to(weight)
                    parametrize.register_parametrization(attention, name, adapter)
                    adapters.append(adapter)
    return adapters
