from dataclasses import dataclass
import torch
from torch import Tensor

@dataclass
class ContextStats:
    mean: Tensor
    std: Tensor
    def normalize(self,x): return (x-self.mean)/self.std
    def denormalize(self,x): return x*self.std+self.mean


def context_stats(context: Tensor, eps: float = 1e-3) -> ContextStats:
    # No future targets, validation stats or test stats are accepted here.
    return ContextStats(context.mean(1,keepdim=True),
                        context.std(1,correction=0,keepdim=True).clamp_min(eps))


def normalize_features(xc: Tensor,xq: Tensor,eps=1e-3):
    # Differentiable, context-only; no sklearn/NumPy in this path.
    mean=xc.mean(1,keepdim=True)
    std=xc.std(1,correction=0,keepdim=True).clamp_min(eps)
    return (xc-mean)/std,(xq-mean)/std
