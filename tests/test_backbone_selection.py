"""Backbone presets must be swappable without installing optional model packages."""
from pathlib import Path

import pytest

from pfn_ts import config
from pfn_ts.backbones import causilo
from pfn_ts.backbones.debug_ridge import DebugRidgeBackbone
from pfn_ts.engine.checkpoints import needs_backbone_state
from pfn_ts.model import TemporalPFN
from pfn_ts.synthetic import config as synthetic


CONFIGS = Path(__file__).parents[1] / 'configs'


@pytest.mark.parametrize('loader,base', [
    (config.load_config, 'experiment/etth1_basic.yaml'),
    (synthetic.load_config, 'conditional_events/episode_parallel_frontend.yaml'),
])
def test_backbone_preset_switch(loader, base):
    path = CONFIGS / base
    cfg = loader(path, ['backbone=causilo15', 'backbone.task_chunk_size=3'])
    assert cfg['backbone']['name'] == 'causilo15'
    assert cfg['backbone']['task_chunk_size'] == 3
    assert not cfg['backbone'].get('manifest')
    assert cfg['backbone']['checkpoint_path'].endswith('model.safetensors')
    assert loader(path)['backbone']['name'] == 'limix'
    with pytest.raises(KeyError, match='typo'):
        loader(path, ['backbone=causilo15', 'backbone.typo=4'])
    with pytest.raises(ValueError, match='Unknown backbone preset'):
        loader(path, ['backbone=missing'])
    with pytest.raises(ValueError, match='policy.mode=frozen'):
        loader(path, ['backbone=causilo15', 'policy.mode=full'])
    with pytest.raises(ValueError, match='config_sha256'):
        loader(path, ['backbone=causilo15', 'backbone.config_sha256=null'])


def test_causilo_include_dispatch_and_checkpoint(monkeypatch):
    path = CONFIGS / 'conditional_events/episode_parallel_causilo15.yaml'
    cfg = synthetic.load_config(path)
    expected = synthetic.load_config(CONFIGS / 'conditional_events/episode_parallel_frontend.yaml',
                                     ['backbone=causilo15'])
    assert cfg['backbone'] == expected['backbone']
    restored = synthetic.load_config(path, ['backbone=limix16m'])
    assert restored['backbone']['name'] == 'limix'
    assert 'config_sha256' not in restored['backbone']

    # Test lazy dispatch and trainability without needing the 1 GB weights.
    received = []
    monkeypatch.setattr(causilo, 'CausiloBackbone',
                        lambda options: received.append(options) or DebugRidgeBackbone())
    model = TemporalPFN(cfg)
    assert received == [cfg['backbone']]
    assert not any(p.requires_grad for p in model.backbone.parameters())
    assert any(p.requires_grad for p in model.feature_generator.parameters())
    assert not needs_backbone_state(model, cfg)
    model._persist_backbone_state = True
    assert needs_backbone_state(model, cfg)
