"""CPU integration checks for the two LiMiX-16M attention policies."""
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


@pytest.fixture
def limix_model(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / 'configs/conditional_events/episode_parallel_joint.yaml')
    manifest = root / cfg['backbone']['manifest']
    if not manifest.is_file():
        pytest.skip('Run scripts/bootstrap_limix.py for the LiMiX-16M integration test')
    assets = json.loads(manifest.read_text())
    if not Path(assets['source_root']).is_dir() or not Path(assets['checkpoint_path']).is_file():
        pytest.skip('Local LiMiX source or checkpoint is missing')
    cfg['backbone']['manifest'] = str(manifest)
    cfg['run'].update(device='cpu', target_devices=['cpu'])
    # The official loader installs top-level model/utils packages and changes sys.path.
    # Keep its namespace separate from tests using other upstream checkouts.
    monkeypatch.setattr(sys, 'path', list(sys.path))
    before = set(sys.modules)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            yield TemporalPFN(cfg)
    finally:
        for name in set(sys.modules) - before:
            if name.split('.')[0] in ('model', 'utils', 'flash_attn'):
                sys.modules.pop(name, None)


@pytest.mark.parametrize('policy, count', [('attention', 5_308_416), ('sample_attention', 1_769_472)])
def test_only_selected_limix_attention_updates(limix_model, policy, count):
    model = limix_model
    model.set_backbone_policy(policy)
    model.train()
    backbone = dict(model.backbone.named_parameters())
    expected = {name for name in backbone if '.sequence_attentions.' in name
                or (policy == 'attention' and '.feature_attentions.' in name)}
    assert sum(backbone[name].numel() for name in expected) == count
    assert {name for name, p in backbone.items() if p.requires_grad} == expected
    assert all(p.requires_grad for p in model.feature_generator.parameters())
    optimizer = torch.optim.AdamW(model.optimizer_groups())
    groups = {group['name']: set(group['params']) for group in optimizer.param_groups}
    assert groups == {'backbone': {backbone[name] for name in expected},
                      'new_modules': set(model.feature_generator.parameters())}

    before = {name: p.detach().clone() for name, p in backbone.items()}
    dates = pd.date_range('2020-01-01', periods=11, freq='h')
    calendar = continuous_calendar_features(dates[:8], dates[8:])[None]
    hours = torch.arange(11, dtype=torch.float64)[None]
    inputs = ForecastInputs(torch.randn(1, 8, 1), hours[:, :8], hours[:, 8:],
                            calendar[:, :8], calendar[:, 8:])
    batch = EpisodeBatch(inputs, torch.randn(1, 3, 1), torch.tensor([8]))
    full_target_backward(model, batch, target_chunk_size=4, target_ids=torch.tensor([[0]]))
    assert {name for name, p in backbone.items() if p.grad is not None} == expected
    assert all(torch.count_nonzero(backbone[name].grad) for name in expected)
    optimizer.step()
    assert {name for name, p in backbone.items() if not torch.equal(p, before[name])} == expected
