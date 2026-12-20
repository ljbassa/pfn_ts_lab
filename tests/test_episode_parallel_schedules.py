"""Check episode policy selection without CUDA, model downloads or training data."""
from pathlib import Path

import pytest

from pfn_ts.synthetic.config import load_config
from pfn_ts.synthetic.episode_parallel import _episode_schedules


PRESETS = Path(__file__).resolve().parents[1] / 'configs' / 'conditional_events'


@pytest.mark.parametrize('name', ['limix', 'causilo15'])
def test_frozen_pfn_has_only_frontend_schedule(name):
    cfg = load_config(PRESETS / 'episode_parallel_frontend.yaml')
    cfg['backbone']['name'] = name
    assert set(_episode_schedules(cfg)) == {'new_modules'}


def test_scheduled_unfreeze_requires_supported_pfn():
    cfg = load_config(PRESETS / 'episode_parallel_joint.yaml')
    assert set(_episode_schedules(cfg)) == {'new_modules', 'backbone'}
    cfg['backbone']['name'] = 'causilo15'
    with pytest.raises(ValueError, match='Scheduled unfreezing'):
        _episode_schedules(cfg)
