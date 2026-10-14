"""Adapters expose a differentiable scalar-context regressor, not sklearn predict()."""
from abc import ABC, abstractmethod
import torch
from torch import Tensor, nn


class ScalarBackbone(nn.Module, ABC):
    debug_only = False

    @abstractmethod
    def forward(self, x_context: Tensor, y_context: Tensor, x_query: Tensor) -> Tensor:
        """[B,L,P], [B,L], [B,H,P] -> [B,H]; must preserve d output / d X."""
        raise NotImplementedError

    def adaptation_modules(self, mode: str, last_n: int) -> list[nn.Module]:
        if mode == 'full': return [self]
        if mode == 'frozen': return []
        raise NotImplementedError(f'{type(self).__name__} does not support policy {mode}')

    def configure_policy(self, mode: str, last_n: int = 1) -> None:
        for p in self.parameters(): p.requires_grad_(False)
        for module in self.adaptation_modules(mode,last_n):
            for p in module.parameters(): p.requires_grad_(True)
        self.adaptation_mode=mode
        if mode != 'frozen' and not any(p.requires_grad for p in self.parameters()):
            raise ValueError('Policy selected no trainable backbone parameters')

    def identity(self) -> dict:
        return {'adapter':type(self).__name__, 'debug_only':self.debug_only}


def check_contract(xc,yc,xq):
    if xc.ndim!=3 or xq.ndim!=3 or yc.shape!=xc.shape[:2]:
        raise ValueError('Expected xc[B,L,P], yc[B,L], xq[B,H,P]')
    if xc.shape[0]!=xq.shape[0] or xc.shape[-1]!=xq.shape[-1]:
        raise ValueError('Context/query batch and feature dimensions must agree')
    if xc.shape[1]<2 or xq.shape[1]<1:
        raise ValueError('Need at least two context rows and one query row')
    if not all(torch.isfinite(x).all() for x in [xc,yc,xq]):
        raise ValueError('Backbone inputs contain NaN/Inf')
