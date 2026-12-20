"""The numeric view is standalone. The integration test uses only local assets."""
from pathlib import Path

import pytest
import torch
import yaml

from pfn_ts.backbones.causilo import _numeric_features
from pfn_ts.backbones.registry import build_backbone


def test_numeric_view_no_future_statistics_or_constant_column_nan():
    xc = torch.tensor([[[1., 2.], [1., 3.], [1., 4.]]], requires_grad=True)
    xq = torch.tensor([[[3., 5.], [1., 7.]]], requires_grad=True)
    output = _numeric_features(xc, xq)
    torch.testing.assert_close(output[:, :-1], _numeric_features(xc, xq[:, :1]))
    assert torch.isfinite(output).all()
    output.square().sum().backward()
    for x in (xc, xq):
        assert torch.isfinite(x.grad).all() and x.grad.norm() > 0


def test_local_frozen_causilo_point_mean_and_gradients(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root)
    cfg = yaml.safe_load(Path('configs/backbone/causilo15.yaml').read_text())['backbone']
    if not Path(cfg['checkpoint_path']).is_file():
        pytest.skip('Optional Causilo 1.5 weights are not installed')
    monkeypatch.syspath_prepend(str(root / 'vendor/causilo15'))
    pytest.importorskip('causilo')
    from causilo.v1_5.execution.quantiles import regression_stats

    model = build_backbone(cfg)
    with pytest.raises(ValueError, match='frozen'):
        model.configure_policy('full')
    model.configure_policy('frozen')
    model.train()
    assert not model.core.training
    assert not any(p.requires_grad for p in model.parameters())
    g = torch.Generator().manual_seed(23)
    xc = torch.randn(1, 8, 3, generator=g, requires_grad=True)
    xq = torch.randn(1, 3, 3, generator=g, requires_grad=True)
    yc = torch.randn(1, 8, 2, generator=g) * 3 + 5
    heads = []
    hook = model.core.prediction.head.register_forward_hook(
        lambda _, inputs, output: heads.append(output.detach()))
    try:
        pred = model.predict(xc, yc, xq)
    finally:
        hook.remove()
    assert pred.shape == (1, 3, 2)
    assert heads[0].shape == (2, 3, 999)
    mean = regression_stats(heads[0], 'mean', None).T
    std, center = torch.std_mean(yc, dim=1, correction=0, keepdim=True)
    torch.testing.assert_close(pred, mean * std + center)
    pred.square().mean().backward()
    for x in (xc, xq):
        assert torch.isfinite(x.grad).all() and x.grad.norm() > 0
    assert all(p.grad is None for p in model.parameters())
    with torch.no_grad():
        model.task_chunk_size = 1
        torch.testing.assert_close(model.predict(xc, yc, xq), pred.detach(), rtol=1e-4, atol=1e-4)
