"""Configuration and dispatch for selective checkpoint adaptation."""
from copy import deepcopy
from pathlib import Path

import pytest

from pfn_ts.synthetic import cli, checkpoints, runner
from pfn_ts.synthetic.config import load_config, validate_config

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / 'configs/experiment/synthetic_full40.yaml'


def test_old_config_accepts_feature_freeze_and_mlp_overrides():
    cfg = load_config(CONFIG, ['policy.feature_mode=frozen', 'policy.mode=full',
                               'backbone.name=mlp', 'backbone.mlp_hidden_dims=[]'])
    assert cfg['policy']['feature_mode'] == 'frozen'
    assert cfg['backbone']['mlp_hidden_dims'] == []
    assert load_config(CONFIG)['policy']['feature_mode'] == 'trainable'


@pytest.mark.parametrize('feature_mode,mode', [('trainable', 'frozen'), ('trainable', 'full'),
                                             ('frozen', 'full'), ('frozen', 'head'),
                                             ('frozen', 'last_blocks')])
def test_independent_training_policies(feature_mode, mode):
    cfg = load_config(CONFIG)
    cfg['policy'].update(feature_mode=feature_mode, mode=mode)
    validate_config(cfg)


@pytest.mark.parametrize('policy,match', [
    ({'feature_mode': 'frozen', 'mode': 'frozen'}, 'No trainable'),
    ({'feature_mode': 'typo'}, 'feature_mode'),
    ({'mode': 'typo'}, 'policy.mode'),
    ({'pfn_lr': 0}, 'pfn_lr'),
    ({'pfn_lr': float('nan')}, 'pfn_lr'),
    ({'mode': 'last_blocks', 'last_n_blocks': 0}, 'last_n_blocks'),
])
def test_invalid_adaptation_policies_fail_before_training(policy, match):
    cfg = load_config(CONFIG)
    cfg['policy'].update(policy)
    with pytest.raises(ValueError, match=match):
        validate_config(cfg)


def test_init_from_inherits_old_checkpoint_config_and_starts_a_new_run(tmp_path, monkeypatch):
    source = load_config(CONFIG)
    source['policy'].pop('feature_mode')  # Pre-adaptation checkpoint schema.
    original = deepcopy(source)
    calls = []
    monkeypatch.setattr(checkpoints, 'read_initialization', lambda path: {'config': source}, raising=False)
    monkeypatch.setattr(runner, 'train', lambda cfg, run, **kwargs:
                        calls.append((cfg, run, kwargs)) or Path(run))
    cli.main(['train', '--run', str(tmp_path / 'adapted'), '--init-from', 'parent/last.pt',
              '--set', 'policy.feature_mode=frozen', '--set', 'policy.mode=full',
              '--max-updates', '2', '--device', 'cpu'])
    cfg, run, execution = calls[0]
    assert cfg['data'] == source['data']
    assert cfg['run']['output_dir'] == run
    assert cfg['training']['max_updates'] == 2
    assert cfg['policy']['feature_mode'] == 'frozen' and cfg['policy']['mode'] == 'full'
    assert execution == {'resume': None, 'init_from': 'parent/last.pt', 'load_parts': 'both'}
    assert source == original


def test_backend_replacement_uses_explicit_config_and_feature_weights(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(checkpoints, 'read_initialization',
                        lambda path: pytest.fail('Explicit config should not inherit source config'), raising=False)
    monkeypatch.setattr(runner, 'train', lambda cfg, run, **kwargs:
                        calls.append((cfg, kwargs)) or Path(run))
    cli.main(['train', '--config', str(ROOT / 'configs/experiment/synthetic_full40_mlp.yaml'),
              '--run', str(tmp_path / 'mlp'), '--init-from', 'parent/last.pt',
              '--load-parts', 'features', '--set', 'policy.feature_mode=frozen'])
    cfg, execution = calls[0]
    assert cfg['backbone']['name'] == 'mlp' and cfg['policy']['mode'] == 'full'
    assert cfg['backbone']['mlp_hidden_dims'] == []
    assert execution['load_parts'] == 'features'


def test_resume_and_initialization_are_distinct():
    parser = cli.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(['train', '--run', 'run', '--resume', 'run/last.pt',
                           '--init-from', 'parent/last.pt'])
    args = parser.parse_args(['train', '--run', 'run', '--load-parts', 'features'])
    with pytest.raises(ValueError, match='--load-parts requires --init-from'):
        cli._config_from_args(args)


@pytest.mark.parametrize('name', ['synthetic_full40_mlp', 'synthetic_mlp_smoke'])
def test_mlp_example_configs_are_valid(name):
    cfg = load_config(ROOT / f'configs/experiment/{name}.yaml')
    assert cfg['policy']['mode'] == 'full'
    assert cfg['backbone']['name'] == 'mlp'
    assert cfg['backbone']['mlp_hidden_dims'] == []


@pytest.mark.parametrize('consumer', ['evaluator', 'channel_diagnostic'])
def test_old_initial_checkpoint_matches_resumed_default_feature_policy(consumer):
    from importlib import import_module
    check_initial = import_module(f'pfn_ts.synthetic.{consumer}')._check_initial
    cfg = load_config(CONFIG)
    initial = {'phase': 'initial', 'global_update': 0, 'config': deepcopy(cfg)}
    initial['config']['policy'].pop('feature_mode')
    selected = {'phase': 'trained', 'global_update': 1, 'config': cfg}
    original = deepcopy(initial)
    check_initial(initial, selected)
    assert initial == original  # Read-only comparison does not rewrite old artifacts.
    selected['config']['policy']['feature_mode'] = 'frozen'
    with pytest.raises(ValueError, match='different policy'):
        check_initial(initial, selected)
