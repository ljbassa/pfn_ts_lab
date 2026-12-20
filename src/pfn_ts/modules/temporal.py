"""Basic memory -> time-query cross-attention -> shared linear readout.
No learned readout slots, no output-side mixing, no imputation head.
"""
from dataclasses import dataclass
import math
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from .time import ContinuousCalendarTimeFeatures, RunningCalendarTimeFeatures, build_time_features


def temporal_config(cfg):
    """Normalize opt-in settings, including configs from older checkpoints."""
    cfg = dict(cfg)
    cfg.setdefault('temporal_rope', False)
    cfg.setdefault('temporal_rope_base', 10000.0)
    cfg.setdefault('temporal_time_embedding', True)
    for key in ('temporal_rope', 'temporal_time_embedding'):
        if type(cfg[key]) is not bool:
            raise ValueError(f'module.{key} must be a boolean')
    base = cfg['temporal_rope_base']
    if isinstance(base, bool) or not isinstance(base, (float, int)) or not math.isfinite(base) or base <= 0:
        raise ValueError('module.temporal_rope_base must be finite and positive')
    if cfg['temporal_rope'] and (cfg['d_model'] // cfg['n_heads']) % 2:
        raise ValueError('Temporal RoPE requires an even head dimension')
    return cfg


class RotaryTemporalEncoderLayer(nn.TransformerEncoderLayer):
    """Same weights/norm/FFN as the legacy layer; rotate only projected Q/K."""

    def __init__(self, *args, rope_base=10000.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.rope_base = rope_base

    def _rotate(self, x):
        # [B*C, heads, L, head_dim]: positions are token indices, shared by
        # every column, independent of B/C and never normalized by context L.
        length, width = x.shape[-2:]
        frequency = self.rope_base ** (-torch.arange(0, width, 2, device=x.device, dtype=torch.float32) / width)
        angle = torch.arange(length, device=x.device, dtype=torch.float32)[:, None] * frequency
        cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)

    def _sa_block(self, x, attn_mask, key_padding_mask, is_causal=False):
        batch, length, width = x.shape
        heads = self.self_attn.num_heads
        q, k, v = F.linear(x, self.self_attn.in_proj_weight, self.self_attn.in_proj_bias).chunk(3, dim=-1)
        q, k, v = [t.reshape(batch, length, heads, width // heads).transpose(1, 2) for t in (q, k, v)]
        q, k = self._rotate(q), self._rotate(k)
        mask = attn_mask
        if mask is not None and mask.ndim == 3:
            mask = mask.reshape(batch, heads, length, length)
        if mask is not None and mask.dtype == torch.bool:
            mask = torch.zeros_like(mask, dtype=x.dtype).masked_fill(mask, float('-inf'))
        if key_padding_mask is not None:
            padding = key_padding_mask[:, None, None, :]
            if padding.dtype == torch.bool:
                padding = torch.zeros_like(padding, dtype=x.dtype).masked_fill(padding, float('-inf'))
            mask = padding if mask is None else mask + padding
        if is_causal and mask is not None:
            causal = torch.ones(length, length, device=x.device, dtype=torch.bool).triu(1)
            mask = mask.masked_fill(causal, float('-inf'))
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
            dropout_p=self.self_attn.dropout if self.training else 0.0,
            is_causal=is_causal and mask is None)
        h = h.transpose(1, 2).contiguous().reshape(batch, length, width)
        return self.dropout1(self.self_attn.out_proj(h))

    def forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal=False):
        # Explicit residual path prevents eval's fused encoder fastpath from
        # bypassing the rotary _sa_block. Both paths keep the original pre/post LN.
        x = src
        if self.norm_first:
            x = x + self._sa_block(self.norm1(x), src_mask, src_key_padding_mask, is_causal)
            x = x + self._ff_block(self.norm2(x))
        else:
            x = self.norm1(x + self._sa_block(x, src_mask, src_key_padding_mask, is_causal))
            x = self.norm2(x + self._ff_block(x))
        return x


@dataclass
class FeatureTable:
    x_context: Tensor
    x_query: Tensor


class TimeQueryAttention(nn.Module):
    def __init__(self,time_dim: int,d_model: int,n_heads: int):
        super().__init__()
        self.n_heads=n_heads
        self.q=nn.Linear(time_dim,d_model)
        self.k=nn.Linear(d_model,d_model)
        self.v=nn.Linear(d_model,d_model)
        self.out=nn.Linear(d_model,d_model)

    def forward(self,psi,memory):
        # psi [B,T,P], memory [B,C,L,D]; same time query for every variable.
        B,C,L,D=memory.shape
        T=psi.shape[1]; A=self.n_heads; d=D//A
        q=self.q(psi).view(B,T,A,d).permute(0,2,1,3)[:,None].expand(B,C,A,T,d)
        k=self.k(memory).view(B,C,L,A,d).permute(0,1,3,2,4)
        v=self.v(memory).view(B,C,L,A,d).permute(0,1,3,2,4)
        # Explicit softmax is the simplest debuggable implementation.
        weights=torch.softmax((q @ k.transpose(-1,-2))/math.sqrt(d),dim=-1)
        h=(weights @ v).permute(0,3,1,2,4).contiguous().view(B,T,C,D)
        return self.out(h)

class ChannelInteractionBlock(nn.Module):
    """Channel attention at each observed time: [B,C,L,D] -> [B,C,L,D]."""

    def __init__(self, d_model, n_heads, dropout=0.0):
        super().__init__()
        self.block = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

    def forward(self, memory):
        B, C, L, D = memory.shape

        # Each observed timestamp becomes a separate C-token sequence.
        x = memory.permute(0, 2, 1, 3).reshape(B * L, C, D)
        x = self.block(x)

        return (
            x.reshape(B, L, C, D)
            .permute(0, 2, 1, 3)
            .contiguous()
        )

class TemporalFeatureGenerator(nn.Module):
    def __init__(self,cfg: dict):
        super().__init__()
        cfg=temporal_config(cfg)
        self.temporal_rope=cfg['temporal_rope']
        self.temporal_time_embedding=cfg['temporal_time_embedding']
        D=cfg['d_model']; A=cfg['n_heads']
        self.time=build_time_features(cfg)
        self.embedding_fusion = cfg.get('embedding_fusion', 'add')
        if self.embedding_fusion not in ('add', 'concat'):
            raise ValueError("module.embedding_fusion must be 'add' or 'concat'")
        if self.embedding_fusion == 'concat' and D % 2:
            raise ValueError('concat requires an even d_model')
        # Draw both original projections before slicing, so a paired run
        # initializes every subsequent layer from the same RNG state.
        self.value_embedding=nn.Linear(1,D)
        self.time_embedding=nn.Linear(self.time.out_dim,D)
        if self.embedding_fusion == 'concat':
            for layer, rows in ((self.value_embedding, slice(0, D//2)),
                                (self.time_embedding, slice(D//2, D))):
                layer.weight = nn.Parameter(layer.weight.detach()[rows].clone())
                layer.bias = nn.Parameter(layer.bias.detach()[rows].clone())
                layer.out_features = D//2
        if not self.temporal_time_embedding:
            # Keep checkpoint keys but exclude this inactive bank from Adam.
            self.time_embedding.requires_grad_(False)

        def time_layer():
            layer_cls = RotaryTemporalEncoderLayer if self.temporal_rope else nn.TransformerEncoderLayer
            kwargs = {'rope_base': cfg['temporal_rope_base']} if self.temporal_rope else {}
            return layer_cls(D, A, dim_feedforward=4*D, dropout=cfg['dropout'],
                             activation='gelu', batch_first=True, norm_first=True, **kwargs)

        # n_layers independent copies of this block, preserving [B*C,L,D].
        self.temporal=nn.TransformerEncoder(time_layer(),cfg['n_layers'],enable_nested_tensor=False)
        self.cross_attention=TimeQueryAttention(self.time.out_dim,D,A)
        # Shared across C; NOT shared with a PFN encoder/decoder.
        # No bias: a time-constant bias is removed by contextual feature normalization anyway.
        self.projection=nn.Linear(D,cfg['features_per_variable'],bias=False)
        self.channel_interaction = (ChannelInteractionBlock(D, A, cfg['dropout'])
                                    if cfg.get('channel_attention', True) else nn.Identity())
        # Initialize the extra block last to preserve the baseline's shared weights.
        post_feature_temporal = cfg.get('post_feature_temporal', False)
        if type(post_feature_temporal) is not bool:
            raise ValueError('module.post_feature_temporal must be a boolean')
        self.post_feature_temporal = time_layer() if post_feature_temporal else None

    def forward(self,z_context,t_context,t_query, *,
                time_features_context=None,time_features_query=None) -> FeatureTable:
        B,L,C=z_context.shape
        origin=t_context[:,-1:]
        times=torch.cat([t_context,t_query],dim=1)
        if isinstance(self.time,ContinuousCalendarTimeFeatures):
            if time_features_context is None or time_features_query is None:
                raise ValueError('Continuous calendar14 features require context/query metadata')
            psi=self.time(t_context,t_query,
                          precomputed=torch.cat([time_features_context,time_features_query],dim=1))
        elif isinstance(self.time,RunningCalendarTimeFeatures):
            psi_context=self.time(t_context,origin,precomputed=time_features_context)
            psi_query=self.time(t_query,origin,precomputed=time_features_query)
            psi=torch.cat([psi_context,psi_query],dim=1)
        else:
            # Preserve the historical single-call relative-feature arithmetic.
            psi=self.time(times,origin)
        # Preserve the legacy 19D learned-input stabilization exactly. The new
        # bounded 14D basis goes directly into embedding/query projections.
        learned_psi=(torch.nn.functional.layer_norm(psi,(psi.shape[-1],))
                     if isinstance(self.time,RunningCalendarTimeFeatures) else psi)
        e = self.value_embedding(z_context.unsqueeze(-1))
        if self.temporal_time_embedding:
            calendar = self.time_embedding(learned_psi[:, :L])[:, :, None, :]
            if self.embedding_fusion == 'concat':
                e = torch.cat((e, calendar.expand_as(e)), dim=-1)
            else:
                e = e + calendar
        elif self.embedding_fusion == 'concat':
            # Retain the full input width when ablating the calendar half.
            e = torch.cat((e, torch.zeros_like(e)), dim=-1)
        D=e.shape[-1]
        # Each variable is a separate length-L sequence. Attention runs across
        # observed times, not across C. All variables share encoder parameters.
        # No causal mask is needed: all L values are already observed context.
        memory=self.temporal(e.permute(0,2,1,3).reshape(B*C,L,D)).reshape(B,C,L,D)
        memory = self.channel_interaction(memory)
        if self.post_feature_temporal is not None:
            # Revisit each variable's observed timeline after channel mixing.
            memory = self.post_feature_temporal(memory.reshape(B*C, L, D)).reshape(B, C, L, D)
        h=self.cross_attention(learned_psi,memory)
        feature_blocks=self.projection(h) # [B,L+H,C,p]
        x=torch.cat([psi,feature_blocks.flatten(2)],dim=-1)
        return FeatureTable(x[:,:L],x[:,L:])


class TimeOnlyFeatureGenerator(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.time=build_time_features(cfg)

    def forward(self,z_context,t_context,t_query, *,
                time_features_context=None,time_features_query=None):
        origin=t_context[:,-1:]
        if isinstance(self.time,ContinuousCalendarTimeFeatures):
            if time_features_context is None or time_features_query is None:
                raise ValueError('Continuous calendar14 features require context/query metadata')
            psi=self.time(t_context,t_query,
                          precomputed=torch.cat([time_features_context,time_features_query],dim=1))
            return FeatureTable(psi[:,:t_context.shape[1]],psi[:,t_context.shape[1]:])
        if isinstance(self.time,RunningCalendarTimeFeatures):
            return FeatureTable(
                self.time(t_context,origin,precomputed=time_features_context),
                self.time(t_query,origin,precomputed=time_features_query))
        return FeatureTable(self.time(t_context,origin),self.time(t_query,origin))
