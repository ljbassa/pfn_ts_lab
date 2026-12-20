"""Check the sample-only arm on the native LiMiX core when its assets are installed."""
import json
from pathlib import Path
import sys

import pandas as pd
import pytest
import torch

from pfn_ts.data.continuous_calendar import continuous_calendar_features
from pfn_ts.data.episodes import EpisodeBatch, ForecastInputs
from pfn_ts.model import TemporalPFN
from pfn_ts.synthetic.config import load_config
from pfn_ts.synthetic.optimization import full_target_backward


def test_sample_only_lora_on_limix(monkeypatch):
    cfg = load_config('configs/conditional_events/episode_parallel_sample_lora.yaml')
    assert cfg['episode_parallel']['unfreeze_after'] == 2000
    assert cfg['episode_parallel']['joint_policy'] == 'lora'
    assert 'feature_attention' not in cfg['backbone']['lora']
    manifest = Path(cfg['backbone']['manifest'])
    if not manifest.exists():
        pytest.skip('Native LiMiX assets are not installed')
    assets = json.loads(manifest.read_text())
    if not all(Path(assets[k]).exists() for k in ('source_root', 'checkpoint_path')):
        pytest.skip('Native LiMiX files are not available here')
    cfg['run'].update(device='cpu', target_devices=['cpu'])
    monkeypatch.setattr(sys, 'path', list(sys.path))
    before = set(sys.modules)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(91)
            model = TemporalPFN(cfg).train()
            original = {p: p.detach().clone() for p in model.backbone.parameters()}
            assert all(not p.requires_grad for p in original)
            dates = pd.date_range('2020-01-01', periods=11, freq='h')
            calendar = continuous_calendar_features(dates[:8], dates[8:])[None]
            hours = torch.arange(11, dtype=torch.float64)[None]
            data = ForecastInputs(torch.randn(1, 8, 2), hours[:, :8], hours[:, 8:],
                                  calendar[:, :8], calendar[:, 8:])
            batch = EpisodeBatch(data, torch.randn(1, 3, 2), torch.tensor([8]))
            with torch.no_grad():
                reference = model(data)
            model.set_backbone_policy('lora')
            with torch.no_grad():
                assert torch.equal(reference, model(data))
            trainable = {n: p for n, p in model.backbone.named_parameters() if p.requires_grad}
            assert sum(p.numel() for p in trainable.values()) == 147456
            assert all('.sequence_attentions.' in n and n.endswith(('.A', '.B')) for n in trainable)
            assert all(p.requires_grad for p in model.feature_generator.parameters())
            assert len(model.backbone._lora_adapters) == 24
            assert all(m.scale == 2 and torch.count_nonzero(m.B) == 0 for m in model.backbone._lora_adapters)
            opt = torch.optim.AdamW(model.optimizer_groups())
            for step in range(2):
                opt.zero_grad(set_to_none=True)
                full_target_backward(model, batch, target_chunk_size=4, target_ids=torch.tensor([[1, 0]]))
                for m in model.backbone._lora_adapters:
                    assert m.B.grad.abs().sum((1, 2)).gt(0).all()
                    assert m.A.grad.abs().sum((1, 2)).gt(0).all().item() == bool(step)
                opt.step()
            assert all(p.grad is None and torch.equal(p, v) for p, v in original.items())
            with pytest.raises(ValueError):
                model.set_backbone_policy('full')
    finally:
        for name in set(sys.modules) - before:
            if name.split('.')[0] in ('model', 'utils', 'flash_attn'):
                sys.modules.pop(name, None)
