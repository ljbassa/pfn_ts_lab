"""Explicit length mixtures preserve the fixed protocol and channel constraints."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from pfn_ts.synthetic import cli
from pfn_ts.synthetic.config import load_config, normalize_config, validate_config
from pfn_ts.synthetic.lengths import resolve_length_pairs


ROOT = Path(__file__).parents[1]
CONFIG = ROOT / 'configs/experiment/synthetic_full160.yaml'
SHORT = [(96, 96), (96, 192), (96, 336)]
LONG = [(256, 96), (672, 192)]


def test_saved_json_config_preserves_numeric_types_and_length_overrides(tmp_path):
    config = load_config(CONFIG, ['data.length_mode=both'])
    config['policy']['pfn_lr'] = 1e-5
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(config))
    assert load_config(path) == config
    changed = load_config(path, ['data.length_mode=long'])
    assert resolve_length_pairs(changed['data']) == LONG
    assert changed['policy']['pfn_lr'] == 1e-5


@pytest.mark.parametrize('mode,expected', [
    ('fixed', [(96, 96)]), ('short', SHORT), ('long', LONG), ('both', SHORT + LONG),
])
def test_length_presets_are_explicit_and_do_not_require_pair_count_accumulation(mode, expected):
    config = load_config(CONFIG, [f'data.length_mode={mode}'])
    assert resolve_length_pairs(config['data']) == expected
    assert config['training']['grad_accum_steps'] == 1
    assert config['data']['channels'] == 160


def test_old_checkpoint_configuration_normalizes_without_mutating_source():
    old = load_config(CONFIG)
    del old['data']['length_mode']
    del old['data']['length_pairs']
    normalized = normalize_config(old)
    assert normalized['data']['length_mode'] == 'fixed'
    assert normalized['data']['length_pairs'] == []
    assert 'length_mode' not in old['data']
    validate_config(normalized)


@pytest.mark.parametrize('data_changes', [
    {'length_mode': 'unknown'},
    {'length_mode': 'custom', 'length_pairs': []},
    {'length_mode': 'custom', 'length_pairs': None},
    {'length_mode': 'custom', 'length_pairs': '96-96'},
    {'length_mode': 'custom', 'length_pairs': [[96, 96], [96, 96]]},
    {'length_mode': 'custom', 'length_pairs': [[0, 96]]},
    {'length_mode': 'custom', 'length_pairs': [[96, -1]]},
    {'length_mode': 'custom', 'length_pairs': [[96.0, 96]]},
    {'length_mode': 'custom', 'length_pairs': [[True, 96]]},
    {'length_mode': 'custom', 'length_pairs': [[96]]},
    {'length_mode': 'custom', 'length_pairs': [[96, 96, 96]]},
    {'length_mode': 'short', 'length_pairs': [[96, 96]]},
    {'length_mode': 'fixed', 'length_pairs': [[96, 96]]},
])
def test_invalid_length_configuration_is_rejected(data_changes):
    config = load_config(CONFIG)
    config['data'].update(data_changes)
    with pytest.raises(ValueError):
        validate_config(config)


@pytest.mark.parametrize('channels', [20, 40, 80, 160])
def test_full_profiles_allow_explicit_lengths_but_keep_channel_and_feature_guards(channels):
    config = load_config(ROOT / f'configs/experiment/synthetic_full{channels}.yaml')
    config['data'].update(length_mode='custom', length_pairs=[[12, 6], [32, 9]],
                          lookback=12, horizon=6)
    config['backbone']['task_chunk_size'] = 1
    validate_config(config)
    wrong_channels = deepcopy(config)
    wrong_channels['data']['channels'] = channels + 1
    with pytest.raises(ValueError, match='requires C='):
        validate_config(wrong_channels)
    wrong_features = deepcopy(config)
    wrong_features['module']['features_per_variable'] = 3
    with pytest.raises(ValueError, match='p=4'):
        validate_config(wrong_features)
    config['data'].update(length_mode='fixed', length_pairs=[])
    with pytest.raises(ValueError, match='L=96'):
        validate_config(config)


def test_channel_and_length_mixtures_keep_only_channel_accumulation_requirement():
    config = load_config(ROOT / 'configs/experiment/synthetic_mixed_mlp.yaml',
                         ['data.length_mode=short'])
    assert config['training']['grad_accum_steps'] == 5
    assert resolve_length_pairs(config['data']) == SHORT
    config['training']['grad_accum_steps'] = 3
    with pytest.raises(ValueError, match=r'len\(channel_mix\)'):
        validate_config(config)


def test_native_chunk_guard_uses_minimum_active_context_instead_of_legacy_lookback():
    config = load_config(CONFIG, ['data.length_mode=long'])
    config['backbone']['task_chunk_size'] = 256
    validate_config(config)
    config['data'].update(length_mode='custom', length_pairs=[[512, 96], [32, 96]])
    config['backbone']['task_chunk_size'] = 33
    with pytest.raises(ValueError, match='minimum active context'):
        validate_config(config)
    config['backbone']['task_chunk_size'] = 32
    validate_config(config)


@pytest.mark.parametrize('command,required', [
    ('train', ['--run', 'unused']), ('initialize', ['--run', 'unused', '--init-from', 'source.pt']),
    ('profile', ['--out', 'unused']), ('check-config', []),
])
def test_shared_commands_accept_length_presets_and_custom_pairs(command, required):
    parser = cli.build_parser()
    base = [command, '--config', str(CONFIG), *required]
    preset = cli._config_from_args(parser.parse_args(base + ['--length-mode', 'both']))
    assert resolve_length_pairs(preset['data']) == SHORT + LONG
    custom = cli._config_from_args(parser.parse_args(base + ['--length-pairs', '96-192', '672-192']))
    assert custom['data']['length_mode'] == 'custom'
    assert resolve_length_pairs(custom['data']) == [(96, 192), (672, 192)]


def test_cli_accepts_explicit_custom_mode_and_yaml_overrides():
    parser = cli.build_parser()
    args = parser.parse_args(['check-config', '--config', str(CONFIG),
                              '--length-mode', 'custom', '--length-pairs', '256-96'])
    assert resolve_length_pairs(cli._config_from_args(args)['data']) == [(256, 96)]
    config = load_config(CONFIG, ['data.length_mode=custom', 'data.length_pairs=[[256, 96]]'])
    assert resolve_length_pairs(config['data']) == [(256, 96)]


@pytest.mark.parametrize('mode', ['fixed', 'short', 'long', 'both'])
def test_cli_rejects_conflicting_mode_and_pairs(mode):
    args = cli.build_parser().parse_args(['check-config', '--config', str(CONFIG),
                                          '--length-mode', mode, '--length-pairs', '96-96'])
    with pytest.raises(ValueError, match='--length-pairs requires'):
        cli._config_from_args(args)


@pytest.mark.parametrize('mode,expected', [
    ('fixed', [(96, 96)]), ('short', SHORT), ('long', LONG), ('both', SHORT + LONG),
])
def test_explicit_cli_mode_replaces_inherited_custom_pairs(mode, expected, tmp_path, monkeypatch):
    from pfn_ts.synthetic import checkpoints
    custom = load_config(CONFIG, ['data.length_mode=custom', 'data.length_pairs=[[96, 192]]'])
    path = tmp_path / 'custom.yaml'
    path.write_text(yaml.safe_dump(custom))
    parser = cli.build_parser()
    args = parser.parse_args(['check-config', '--config', str(path), '--length-mode', mode,
                              '--set', 'data.length_pairs=[[256,96]]'])
    config = cli._config_from_args(args)
    assert config['data']['length_pairs'] == []
    assert resolve_length_pairs(config['data']) == expected
    monkeypatch.setattr(checkpoints, 'read_initialization', lambda path: {'config': custom})
    args = parser.parse_args(['train', '--init-from', 'custom.pt', '--run', 'new-run',
                              '--length-mode', mode])
    config = cli._config_from_args(args)
    assert config['data']['length_pairs'] == []
    assert resolve_length_pairs(config['data']) == expected


@pytest.mark.parametrize('pair', ['96', '96:96', '96-96-96', '96.0-96', '0-96', '96-0', 'x-96'])
def test_cli_reports_malformed_pairs_as_argument_errors(pair, capsys):
    with pytest.raises(SystemExit, match='2'):
        cli.build_parser().parse_args(['check-config', '--length-pairs', pair])
    assert 'positive CONTEXT-HORIZON' in capsys.readouterr().err


def test_resume_cli_defaults_old_checkpoint_lengths_to_fixed(monkeypatch):
    from pfn_ts.synthetic import checkpoints
    old = load_config(CONFIG)
    del old['data']['length_mode']
    del old['data']['length_pairs']
    monkeypatch.setattr(checkpoints, 'read', lambda path: {'config': old})
    args = cli.build_parser().parse_args(['train', '--run', 'same-run', '--resume', 'old.pt'])
    config = cli._config_from_args(args)
    assert config['data']['length_mode'] == 'fixed'
    assert resolve_length_pairs(config['data']) == [(96, 96)]


@pytest.mark.parametrize('option', ['--prediction-length', '--horizon'])
def test_cli_dispatches_prediction_length(option, tmp_path, monkeypatch):
    from pfn_ts.synthetic import evaluator
    calls = []
    monkeypatch.setattr(evaluator, 'evaluate', lambda *args, **kwargs: calls.append(kwargs) or [])
    cli.main(['evaluate', '--checkpoint', 'best.pt', '--out', str(tmp_path), '--allow-test',
              '--context-length', '672', option, '192'])
    assert calls[0]['context_length'] == 672
    assert calls[0]['prediction_length'] == 192


@pytest.mark.parametrize('prediction_length', [0, -1, True, 192.5, 8640])
def test_prediction_length_guard_precedes_checkpoint_and_csv_reads(prediction_length, tmp_path, monkeypatch):
    from pfn_ts.synthetic import evaluator
    from pfn_ts.multidata import data
    def unexpected_read(*args, **kwargs):
        pytest.fail('Invalid prediction length must fail before checkpoint/CSV IO')
    monkeypatch.setattr(evaluator.checkpoints, 'load_model', unexpected_read)
    monkeypatch.setattr(data, 'read_table', unexpected_read)
    with pytest.raises(ValueError):
        evaluator.evaluate('missing.pt', out=tmp_path, allow_test=True,
                           prediction_length=prediction_length)


@pytest.mark.parametrize('context_length,prediction_length', SHORT + LONG)
def test_evaluation_writes_requested_shapes_and_preserves_training_config(
        context_length, prediction_length, tmp_path, monkeypatch):
    from pfn_ts.synthetic import evaluator
    from pfn_ts.multidata import data
    from test_fresh_cli_eval import PredictFromContext, fake_table, saved_state
    config = load_config(CONFIG, ['data.length_mode=both', 'run.device=cpu'])
    original = deepcopy(config)
    model = PredictFromContext()
    checkpoint = tmp_path / 'best.pt'
    checkpoint.write_bytes(b'length evaluation fixture')
    monkeypatch.setattr(evaluator.checkpoints, 'load_model',
                        lambda *args, **kwargs: (model, saved_state(config), config))
    monkeypatch.setattr(data, 'read_table', lambda name, root, *, lookback, horizon, time_feature_mode, calendar_timezone=None:
                        fake_table(lookback, horizon, train_end=1000, val_end=1200, test_end=1600))
    result = evaluator.evaluate(checkpoint, ['ETTh1'], out=tmp_path / 'eval', allow_test=True,
                                context_length=context_length, prediction_length=prediction_length,
                                stride=100, batch_size=2)
    assert config == original
    assert all(inputs.z_context.shape[1] == context_length and
               inputs.t_query.shape[1] == prediction_length for inputs in model.calls)
    protocol = json.loads((tmp_path / 'eval/evaluation_protocol.json').read_text())
    for record in [result[0], protocol]:
        assert record['train_lookback'] == record['train_horizon'] == 96
        assert record['eval_lookback'] == context_length
        assert record['eval_horizon'] == prediction_length
        assert record['evaluation_overrides']['prediction_length'] == prediction_length
        assert record['train_length_mode'] == 'both'
        assert record['train_length_pairs'] == [list(pair) for pair in SHORT + LONG]
    with np.load(tmp_path / 'eval/ETTh1/B2_test/predictions.npz') as predictions:
        assert predictions['pred'].shape[1:] == (prediction_length, 7)
        assert predictions['target'].shape == predictions['pred'].shape


def test_channel_diagnostic_rejects_length_mixtures_before_output_or_model_io(tmp_path, monkeypatch):
    from pfn_ts.synthetic import channel_diagnostic
    def unexpected_io(*args, **kwargs):
        pytest.fail('Unsupported length diagnostic must fail before snapshot/model/corpus IO')
    monkeypatch.setattr(channel_diagnostic.checkpoints, 'read',
                        lambda path: {'config': {'data': {'length_mode': 'both'}}})
    monkeypatch.setattr(channel_diagnostic, '_snapshot', unexpected_io)
    monkeypatch.setattr(channel_diagnostic, 'CorpusBank', unexpected_io)
    monkeypatch.setattr(channel_diagnostic.checkpoints, 'load_model', unexpected_io)
    output = tmp_path / 'diagnostic'
    with pytest.raises(ValueError, match='requires fixed length training'):
        channel_diagnostic.evaluate_channels(['initial.pt', 'last.pt'], out=output, device='cpu')
    assert not output.exists()
