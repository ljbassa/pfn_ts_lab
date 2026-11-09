"""Saved time schemas stay explicit when the default frontend changes."""
from copy import deepcopy

import pytest
import torch

from pfn_ts.engine.repro import state_digest
from pfn_ts.model import TemporalPFN
from pfn_ts.synthetic.checkpoints import restore_weights


@pytest.mark.parametrize('source_mode', ['relative', 'running_calendar'])
def test_old_frontend_cannot_be_silently_loaded_as_time14(cfg, source_mode):
    source_cfg = deepcopy(cfg)
    source_cfg['module']['time_feature_mode'] = source_mode
    source = TemporalPFN(source_cfg)
    target_cfg = deepcopy(cfg)
    target_cfg['module']['time_feature_mode'] = 'continuous_calendar14'
    target = TemporalPFN(target_cfg)
    saved = dict(config=source_cfg, feature_state=source.feature_generator.state_dict())
    before = state_digest(target.feature_generator)
    with pytest.raises(ValueError, match='Time-feature schema changed.*new run'):
        restore_weights(target, saved, parts='features')
    assert state_digest(target.feature_generator) == before


@pytest.mark.parametrize('mode', ['relative', 'running_calendar', 'continuous_calendar14'])
def test_matching_frontend_schemas_still_restore_exactly(cfg, mode):
    cfg['module']['time_feature_mode'] = mode
    torch.manual_seed(123)
    source = TemporalPFN(cfg)
    torch.manual_seed(456)
    target = TemporalPFN(cfg)
    saved = dict(config=deepcopy(cfg), feature_state=source.feature_generator.state_dict())
    restore_weights(target, saved, parts='features')
    assert state_digest(source.feature_generator) == state_digest(target.feature_generator)
