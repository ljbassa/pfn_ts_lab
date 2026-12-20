"""Exercise actual synthetic trainer/save/load/resume for both new frontends."""
from copy import deepcopy
import pytest
import torch

from test_fresh_runner import fresh_case
from pfn_ts.synthetic import runner, checkpoints
from pfn_ts.synthetic.evaluator import _check_initial
from pfn_ts.modules.config import module_defaults


@pytest.mark.parametrize('frontend,channel_attention', [
    ('attention', False), ('history_conv', True), ('history_conv', False)])
def test_ablation_train_resume_and_reload(fresh_case, frontend, channel_attention):
    cfg, run = fresh_case
    cfg['module'].update(frontend=frontend, channel_attention=channel_attention)
    cfg['training']['max_updates'] = 1
    runner.train(cfg, run)
    cfg['training']['max_updates'] = 2
    runner.train(cfg, run, resume=run/'last.pt')
    resumed = checkpoints.read(run/'last.pt')
    runner.train(cfg, run.parent/'continuous')
    continuous = checkpoints.read(run.parent/'continuous'/'last.pt')
    for key, value in resumed['feature_state'].items():
        assert torch.equal(value, continuous['feature_state'][key]), key
    assert resumed['backbone_current_digest'] == continuous['backbone_current_digest']
    model, _, loaded = checkpoints.load_model(run/'last.pt', 'cpu')
    assert loaded['module']['frontend'] == frontend
    assert loaded['module']['channel_attention'] == channel_attention
    mismatched = deepcopy(cfg)
    mismatched['module']['channel_attention'] = not channel_attention
    with pytest.raises(ValueError, match='configuration differs'):
        checkpoints.restore_weights(type(model)(mismatched), resumed, parts='features')


def test_historical_checkpoint_without_optional_keys(fresh_case):
    cfg, run = fresh_case
    cfg['training']['max_updates'] = 1
    runner.train(cfg, run)
    saved = checkpoints.read(run/'last.pt')
    initial = checkpoints.read(run/'initial.pt')
    optional = set(module_defaults({}))
    for old in (saved, initial):
        for key in optional:
            old['config']['module'].pop(key)
    torch.save(saved, run/'last.pt')
    torch.save(initial, run/'initial.pt')
    cfg['training']['max_updates'] = 2
    runner.train(cfg, run, resume=run/'last.pt')
    _check_initial(initial, checkpoints.read(run/'last.pt'))
