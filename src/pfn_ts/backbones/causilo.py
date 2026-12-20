"""Frozen Causilo 1.5 regression core with gradients to temporal features."""
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint

from ..engine.repro import sha256_file
from .base import ScalarBackbone, check_contract


def _numeric_features(xc, xq):
    """Continuous base view with context-only moments and soft outlier clipping."""
    scale, center = torch.std_mean(xc, dim=1, correction=0, keepdim=True)
    x = (torch.cat((xc, xq), dim=1) - center) / (scale + 1e-6)
    context = x[:, :xc.size(1)]
    # As in the upstream base view, refit bounds after excluding 4-sigma
    # outliers. No gradient through the discrete choice of inliers.
    with torch.no_grad():
        std, mean = torch.std_mean(context, dim=1, keepdim=True)
        keep = (context - mean).abs() <= 4 * std.clamp_min(1e-6)
        count = keep.sum(dim=1, keepdim=True)
        mean = (context * keep).sum(dim=1, keepdim=True) / count.clamp_min(1)
        var = ((context - mean).square() * keep).sum(dim=1, keepdim=True) / (count - 1).clamp_min(1)
        width = 4 * var.sqrt().clamp_min(1e-6)
    clipped = x.clamp(mean - width, mean + width)
    return clipped + torch.asinh(x - clipped)


def _paired_layer(features, latents, column, row, length):
    features = column(features.transpose(1, 2), length).transpose(1, 2)
    return row(latents, features)


class CausiloBackbone(ScalarBackbone):
    """One scalar task per target. Only the frontend may be optimized."""

    def __init__(self, cfg):
        super().__init__()
        try:
            import causilo
            from causilo.model_selection import read_local_checkpoint
            from causilo.v1_5.checkpoints import load_checkpoint
        except ImportError as exc:
            raise ImportError('Set up Causilo with scripts/bootstrap_causilo.py and '
                              'add vendor/causilo15 to PYTHONPATH') from exc
        if causilo.__version__ != '1.5.1':
            raise RuntimeError('Causilo internal module API requires causilo==1.5.1')
        weights = Path(cfg['checkpoint_path'])
        if Path(cfg['config_path']).resolve() != weights.with_name('config.json').resolve():
            raise ValueError('Causilo requires config.json beside model.safetensors')
        for key in ('config', 'checkpoint'):
            path = Path(cfg[key + '_path'])
            if not path.is_file():
                raise FileNotFoundError(f'{path} missing. Run scripts/bootstrap_causilo.py')
            if sha256_file(path) != cfg[key + '_sha256']:
                raise RuntimeError(f'Causilo {key} SHA256 mismatch')
        self.core = load_checkpoint(read_local_checkpoint(weights), 'regression')
        self.core.requires_grad_(False).eval()
        self._identity = dict(adapter=type(self).__name__, code_revision=causilo.__version__,
                              checkpoint_sha256=cfg['checkpoint_sha256'],
                              config_sha256=cfg['config_sha256'],
                              execution='continuous base view, single member, mean of 999 quantiles',
                              debug_only=False)

    def identity(self):
        return self._identity.copy()

    def adaptation_modules(self, mode, last_n):
        if mode != 'frozen':
            raise ValueError('Causilo 1.5 supports only policy.mode=frozen in this adapter')
        return []

    def forward_scalar(self, xc, yc, xq):
        # Select the same PyTorch SDPA path during validation. The optional
        # inference-only Triton kernels need a JIT toolchain and change numerics.
        # Detached inputs and frozen weights keep evaluation graph-free.
        if xc.is_cuda and not torch.is_grad_enabled():
            with torch.enable_grad():
                return self._predict(xc.detach(), yc.detach(), xq.detach())
        return self._predict(xc, yc, xq)

    def _predict(self, xc, yc, xq):
        # The upstream sklearn estimator runs in inference_mode. Invoke the
        # native blocks directly to keep the value embedding path differentiable.
        from causilo.v1_5.nn.ecdf import fit_ecdf_context

        check_contract(xc, yc, xq)
        core = self.core
        k, length, columns = xc.shape
        rows = length + xq.size(1)
        x = _numeric_features(xc, xq).transpose(1, 2).unsqueeze(-1)
        # Labels may be residuals. Restore only this local change of units.
        scale, center = torch.std_mean(yc, dim=1, correction=0, keepdim=True)
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        y = (yc - center) / scale
        features = core.feature_embedding(
            x, fit_ecdf_context(x, length), y[:, None, :].expand(-1, columns, -1)
        ).transpose(1, 2)
        latents = core.row.latents.expand(k, rows, -1, -1)
        # The chunked trainer releases graphs per target. For wide grids also
        # recompute one column/row pair at a time within that target.
        slots = core.columns.layers[0].latents.size(0)
        recompute = features.requires_grad and k * columns * max(rows, slots) > 32768
        for column, row in zip(core.columns.layers, core.row.layers, strict=True):
            args = features, latents, column, row, length
            if recompute:
                latents, features = checkpoint(_paired_layer, *args, use_reentrant=False,
                                               preserve_rng_state=False)
            else:
                latents, features = _paired_layer(*args)
        encoded = core.prediction.add_context_targets(core.row.pool_latents(latents), y)
        hidden = core.prediction(encoded, context_rows=length)
        return core.prediction.head(hidden).mean(dim=-1) * scale + center
