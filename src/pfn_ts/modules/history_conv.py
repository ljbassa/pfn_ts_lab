"""History-fitted harmonics and local convolutions, without temporal attention.

The optional channel block attends only across variables at an observed time.
No future values, horizon-dependent scaling, or query-to-query mixing is used.
"""
from dataclasses import dataclass
import math

import torch
from torch import nn

from .temporal import ChannelInteractionBlock, FeatureTable, TimeOnlyFeatureGenerator


@dataclass
class HistoryFit:
    origin: torch.Tensor                  # [B, 1]
    span: torch.Tensor                    # [B, 1]
    angular_frequency: torch.Tensor       # [B, C, K], radians / hour
    coefficients: torch.Tensor            # [B, C, 2+2K]: intercept, slope, sin, cos

    @property
    def periods(self):
        return 2 * math.pi / self.angular_frequency

    @property
    def phase(self):
        k = self.angular_frequency.shape[-1]
        return torch.atan2(self.coefficients[..., 2+k:], self.coefficients[..., 2:2+k])

    def at(self, times):
        """Trend, seasonal/quadrature pairs (amplitude + phase), and period/span."""
        tau = (times - self.origin).float()
        k = self.angular_frequency.shape[-1]
        beta = self.coefficients
        trend = beta[:, None, :, 0] + beta[:, None, :, 1] * (tau / self.span)[:, :, None]
        angle = tau[:, :, None, None] * self.angular_frequency[:, None]
        a, b = beta[:, None, :, 2:2+k], beta[:, None, :, 2+k:]
        seasonal = a * angle.sin() + b * angle.cos()
        quadrature = a * angle.cos() - b * angle.sin()
        periods = (self.periods / self.span[:, :, None])[:, None].expand(-1, times.shape[1], -1, -1)
        return torch.cat([trend.unsqueeze(-1), seasonal, quadrature, periods], dim=-1)


class HistoryHarmonics(nn.Module):
    """Select Fourier bins on detrended history, then jointly refit trend/harmonics.

    Period resolution is the observed DFT grid; periods longer than the history
    cannot be resolved. Ridge regression handles zero/weak signals and Nyquist
    degeneracy. Short histories pad unused harmonic slots with zero amplitude.
    """
    def __init__(self, top_k=3, ridge=1e-4):
        super().__init__()
        self.top_k = top_k
        self.ridge = ridge

    def fit(self, z_context, t_context):
        B, L, C = z_context.shape
        if L < 4:
            raise ValueError('history_conv requires at least four observed timestamps')
        delta = t_context[:, 1:] - t_context[:, :-1]
        if (not torch.isfinite(t_context).all() or not (delta > 0).all() or
                not torch.allclose(delta, delta[:, :1].expand_as(delta), rtol=1e-4, atol=1e-6)):
            raise ValueError('history_conv requires finite, increasing, regularly spaced context timestamps')
        origin = t_context[:, -1:]
        span = (origin - t_context[:, :1]).float()
        tau = (t_context - origin).float()
        u = tau / span
        centered = u - u.mean(1, keepdim=True)
        z = z_context.float().transpose(1, 2)  # [B,C,L]
        slope = (z * centered[:, None]).sum(-1) / centered.square().sum(1)[:, None]
        residual = z - z.mean(-1, keepdim=True) - slope[..., None] * centered[:, None]
        power = torch.fft.rfft(residual, dim=-1).abs().square()[..., 1:]
        k = min(self.top_k, power.shape[-1])
        # Stable ordering gives reproducible choices for tied/constant spectra.
        bins = power.argsort(dim=-1, descending=True, stable=True)[..., :k] + 1
        omega = 2 * math.pi * bins.float() / (L * delta[:, :1].float()[:, :, None])
        angle = tau[:, None, :, None] * omega[:, :, None, :]
        trend = torch.stack([torch.ones_like(u), u], dim=-1)[:, None].expand(-1, C, -1, -1)
        design = torch.cat([trend, angle.sin(), angle.cos()], dim=-1)
        transposed = design.transpose(-1, -2)
        gram = transposed @ design / L
        gram = gram + self.ridge * torch.eye(2 + 2*k, device=z.device, dtype=z.dtype)
        beta = torch.linalg.solve(gram, (transposed @ z.unsqueeze(-1)) / L).squeeze(-1)
        if k < self.top_k:
            padding = self.top_k - k
            omega = torch.cat([omega, omega[..., :1].expand(-1, -1, padding)], -1)
            zeros = beta.new_zeros(B, C, padding)
            beta = torch.cat([beta[..., :2], beta[..., 2:2+k], zeros, beta[..., 2+k:], zeros], -1)
        return HistoryFit(origin, span, omega, beta)


class LocalConvBlock(nn.Module):
    """Shared, multiscale depthwise convolutions along observed time only."""
    def __init__(self, width, kernels, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.convs = nn.ModuleList(nn.Conv1d(width, width, kernel, padding=kernel//2,
                                            groups=width, padding_mode='replicate') for kernel in kernels)
        self.mix = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout))

    def forward(self, x):
        normalized = self.norm(x).transpose(1, 2)
        local = torch.stack([conv(normalized) for conv in self.convs]).mean(0).transpose(1, 2)
        return x + self.mix(local)


class HistoryConvFeatureGenerator(TimeOnlyFeatureGenerator):
    def __init__(self, cfg):
        super().__init__(cfg)
        D = cfg['d_model']
        self.history_readout = cfg.get('history_readout', 'per_time')
        self.harmonics = HistoryHarmonics(cfg['history_top_k'], cfg['history_ridge'])
        self.value_embedding = nn.Linear(1, D)
        self.local = nn.Sequential(*(LocalConvBlock(D, cfg['conv_kernel_sizes'], cfg['dropout'])
                                     for _ in range(cfg['n_layers'])))
        self.channel_interaction = (ChannelInteractionBlock(D, cfg['n_heads'], cfg['dropout'])
                                    if cfg['channel_attention'] else nn.Identity())
        # Shared pointwise decoder: local descriptor, history mean, fitted basis,
        # and query timestamp. Each query is independent of the requested horizon.
        self.decoder = nn.Sequential(
            nn.Linear(2*D + 1 + 3*cfg['history_top_k'] + self.time.out_dim, D),
            nn.GELU(), nn.Linear(D, D), nn.GELU())
        self.projection = nn.Linear(D, cfg['features_per_variable'], bias=False)

    @staticmethod
    def _per_time_local(memory, times, t_context):
        B, C, L, D = memory.shape
        # Interpolate observed conv features; outside history use its boundary
        # descriptor. Future time dependence comes from fitted waves/trend + psi.
        position = ((times - t_context[:, :1]) /
                    (t_context[:, 1:2] - t_context[:, :1])).float().clamp(0, L-1)
        left = position.floor().long()
        right = (left + 1).clamp_max(L-1)
        def gather(index):
            return memory.gather(2, index[:, None, :, None].expand(B, C, -1, D)).transpose(1, 2)
        weight = (position - left)[:, :, None, None]
        return gather(left) * (1-weight) + gather(right) * weight

    def forward(self, z_context, t_context, t_query, *,
                time_features_context=None, time_features_query=None):
        B, L, C = z_context.shape
        times = torch.cat([t_context, t_query], dim=1)
        time_table = super().forward(z_context, t_context, t_query,
                                     time_features_context=time_features_context,
                                     time_features_query=time_features_query)
        psi = torch.cat([time_table.x_context, time_table.x_query], dim=1)
        fitted = self.harmonics.fit(z_context, t_context).at(times)
        memory = self.value_embedding(z_context.transpose(1, 2).unsqueeze(-1))
        D = memory.shape[-1]
        memory = self.local(memory.reshape(B*C, L, D)).reshape(B, C, L, D)
        memory = self.channel_interaction(memory)
        if self.history_readout == 'shared_last_mean':
            # Broadcast the same [last, mean] pair to context and query rows.
            local = memory[:, :, -1][:, None].expand(-1, times.shape[1], -1, -1)
        else:
            local = self._per_time_local(memory, times, t_context)
        summary = memory.mean(2)[:, None].expand(-1, times.shape[1], -1, -1)
        time = psi[:, :, None].expand(-1, -1, C, -1)
        blocks = self.projection(self.decoder(torch.cat([local, summary, fitted, time], -1)))
        x = torch.cat([psi, blocks.flatten(2)], -1)
        return FeatureTable(x[:, :L], x[:, L:])
