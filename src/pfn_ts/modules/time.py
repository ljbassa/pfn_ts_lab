"""Horizon-independent real-time features. No date lookup / H-dependent scaling."""
import math
import torch
from torch import nn


class TimeFeatures(nn.Module):
    def __init__(self, periods_hours=(6.,24.,168.,720.), scale_hours=96.):
        super().__init__()
        self.register_buffer('periods',torch.tensor(periods_hours,dtype=torch.float32))
        self.scale_hours=float(scale_hours)

    @property
    def out_dim(self): return 1+2*self.periods.numel()

    def forward(self, times, origin):
        # origin is the last observed timestamp, never the last requested query.
        tau=(times-origin).float()
        angle=2*math.pi*tau.unsqueeze(-1)/self.periods
        return torch.cat([tau.unsqueeze(-1)/self.scale_hours,angle.sin(),angle.cos()],dim=-1)
