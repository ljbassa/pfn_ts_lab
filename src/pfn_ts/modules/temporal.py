"""Basic memory -> time-query cross-attention -> shared linear readout.
No learned readout slots, no output-side mixing, no imputation head.
"""
from dataclasses import dataclass
import math
import torch
from torch import Tensor, nn
from .time import ContinuousCalendarTimeFeatures, RunningCalendarTimeFeatures, build_time_features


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
        # One encoder block: pre-LN time self-attention + D -> 4D -> D FFN.
        # D is the embedding width; A is the number of heads (width D/A each).
        def time_layer():
            return nn.TransformerEncoderLayer(D, A, dim_feedforward=4*D,
                dropout=cfg['dropout'], activation='gelu', batch_first=True, norm_first=True)
        # n_layers independent copies of this block, preserving [B*C,L,D].
        self.temporal=nn.TransformerEncoder(time_layer(),cfg['n_layers'],enable_nested_tensor=False)
        self.cross_attention=TimeQueryAttention(self.time.out_dim,D,A)
        # Shared across C; NOT shared with a PFN encoder/decoder.
        # No bias: a time-constant bias is removed by contextual feature normalization anyway.
        self.projection=nn.Linear(D,cfg['features_per_variable'],bias=False)
        self.channel_interaction = ChannelInteractionBlock(D, A, cfg["dropout"])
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
        values = self.value_embedding(z_context.unsqueeze(-1))
        calendar = self.time_embedding(learned_psi[:, :L])[:, :, None, :]
        if self.embedding_fusion == 'concat':
            e = torch.cat((values, calendar.expand_as(values)), dim=-1)
        else:
            e = values + calendar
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
