"""Small multi-output MLP baseline, shared across variables and query timestamps.

The model consumes each variable's full context history and mean/RMS summaries
of the generated feature table. Pooling over feature columns allows the same
weights to handle different variable counts (for example C=40 and C=7).
An empty hidden_dims list gives a single linear layer. Lookback is fixed;
variable count, feature count, and horizon are not fixed.
"""
import torch
from torch import nn
from .base import MultiOutputBackbone, check_multi_output_contract


class SharedMLPBackbone(MultiOutputBackbone):
    def __init__(self, lookback: int, hidden_dims=(64,64), dropout: float = 0.0):
        super().__init__()
        self.lookback=int(lookback)
        self.hidden_dims=tuple(int(width) for width in hidden_dims)
        if self.lookback<2 or any(width<1 for width in self.hidden_dims):
            raise ValueError('MLP requires lookback >= 2 and positive hidden widths')
        if not 0<=dropout<1:
            raise ValueError('MLP dropout must be in [0,1)')
        # L target values, 2*L pooled context features, and 2 query features.
        width=3*self.lookback+2
        self.hidden=nn.ModuleList()
        for next_width in self.hidden_dims:
            self.hidden.append(nn.Sequential(nn.Linear(width,next_width),nn.GELU(),nn.Dropout(dropout)))
            width=next_width
        self.head=nn.Linear(width,1)

    @staticmethod
    def _summaries(x):
        return torch.stack([x.mean(-1),x.square().mean(-1).add(1e-8).sqrt()],dim=-1)

    def forward(self, x_context, y_context, x_query):
        check_multi_output_contract(x_context,y_context,x_query)
        B,L,C=y_context.shape
        if L!=self.lookback:
            raise ValueError(f'MLP was built for lookback={self.lookback}, received {L}')
        H=x_query.shape[1]
        labels=y_context.transpose(1,2)[:,None].expand(B,H,C,L)
        context=self._summaries(x_context).flatten(1)[:,None,None].expand(B,H,C,2*L)
        query=self._summaries(x_query)[:,:,None].expand(B,H,C,2)
        hidden=torch.cat([labels,context,query],dim=-1)
        for layer in self.hidden: hidden=layer(hidden)
        return self.head(hidden).squeeze(-1)

    def adaptation_modules(self, mode, last_n):
        if mode=='head': return [self.head]
        if mode=='last_blocks':
            if not 1<=last_n<=len(self.hidden):
                raise ValueError(f'MLP has {len(self.hidden)} hidden blocks; requested last_n_blocks={last_n}')
            return [*list(self.hidden)[-last_n:],self.head]
        return super().adaptation_modules(mode,last_n)

    def identity(self):
        return {**super().identity(),'lookback':self.lookback,
                'hidden_dims':list(self.hidden_dims),'output_mode':'multi_output',
                'execution':'shared MLP over context labels and pooled generated features'}


def make_mlp(lookback: int, hidden_dims=(64,64), dropout: float = 0.0):
    """Example factory usable as backbone.factory=pfn_ts.backbones.mlp:make_mlp."""
    return SharedMLPBackbone(lookback,hidden_dims,dropout)
