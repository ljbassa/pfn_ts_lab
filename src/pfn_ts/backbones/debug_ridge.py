"""CPU test double. This is NOT a pretrained PFN and is NEVER a silent fallback."""
import torch
from torch import nn
from .base import ScalarBackbone, check_contract
from ..modules.normalization import normalize_features


class DebugRidgeBackbone(ScalarBackbone):
    debug_only=True
    def __init__(self):
        super().__init__()
        self.log_alpha=nn.Parameter(torch.tensor(-2.0))

    def forward_scalar(self,xc,yc,xq):
        check_contract(xc,yc,xq)
        xc,xq=normalize_features(xc,xq)
        a=torch.cat([xc,torch.ones_like(xc[...,:1])],-1)
        q=torch.cat([xq,torch.ones_like(xq[...,:1])],-1)
        eye=torch.eye(a.shape[-1],device=a.device,dtype=a.dtype)
        coef=torch.linalg.solve(a.transpose(1,2)@a+self.log_alpha.exp()*eye,
                                a.transpose(1,2)@yc.unsqueeze(-1))
        return (q@coef).squeeze(-1)

    def adaptation_modules(self,mode,last_n):
        return [] if mode=='frozen' else [self]
