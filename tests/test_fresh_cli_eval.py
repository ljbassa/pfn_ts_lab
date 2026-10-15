"""Fresh entry point and post-training evaluation remain separate from ETT training."""
from copy import deepcopy
from pathlib import Path
import json
import re
import shlex
from types import SimpleNamespace

import pytest
import torch

from pfn_ts.data.episodes import SeriesTable
from pfn_ts.synthetic.config import load_config, normalize_config, validate_config

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / 'configs/experiment/synthetic_full160.yaml'


def fresh_config():
    config = load_config(CONFIG)
    config['run']['device'] = 'cpu'
    return config


def test_full_config_has_no_real_training_schema_or_caps():
    config = fresh_config()
    assert config['strict_synthetic']
    assert (config['data']['lookback'], config['data']['horizon'], config['data']['channels']) == (96, 96, 160)
    assert not {'csv_path', 'columns', 'train_end', 'val_end', 'test_end'} & config['data'].keys()
    assert config['data']['max_series'] is config['data']['max_channels'] is None
    assert config['module']['features_per_variable'] * 160 + 9 == 649
    assert config['training']['max_updates'] == 50000
    assert not config['training']['early_stopping']['enabled']
    assert config['validation']['fixed_seed'] == 910001
    assert config['validation']['num_episodes'] == 32


@pytest.mark.parametrize('key,value', [('channels', 7), ('max_series', 2048), ('max_channels', 7)])
def test_full_profile_refuses_reduced_training(key, value):
    config = fresh_config()
    config['data'][key] = value
    with pytest.raises(ValueError):
        validate_config(config)


def test_real_selection_requires_explicit_opt_out_and_none_disables_selection():
    config = fresh_config()
    config['validation'].update(mode='both', real_datasets=['ETTh1'])
    with pytest.raises(ValueError, match='Strict'):
        validate_config(config)
    config['strict_synthetic'] = False
    validate_config(config)
    config['validation'].update(mode='none', selection_source=None, real_datasets=[])
    validate_config(config)
    config['training']['early_stopping']['enabled'] = True
    with pytest.raises(ValueError, match='none'):
        validate_config(config)


def test_updates_alias_is_explicit_and_epoch_budget_is_rejected():
    config = fresh_config()
    config['training']['updates'] = config['training'].pop('max_updates')
    assert normalize_config(config)['training']['max_updates'] == 50000
    config['training']['max_updates'] = 11
    with pytest.raises(ValueError, match='disagree'):
        normalize_config(config)
    config['training'].pop('updates')
    config['training']['epochs'] = 3
    with pytest.raises(ValueError, match='optimizer'):
        normalize_config(config)


def test_native_validation_chunks_cannot_mask_observed_context_labels():
    config = fresh_config()
    config['backbone']['task_chunk_size'] = 160
    with pytest.raises(ValueError, match='LimiX validation guard'):
        validate_config(config)
    config['backbone']['task_chunk_size'] = 96
    validate_config(config)


@pytest.mark.parametrize('group,key,value', [
    ('validation', 'batch_size', 0), ('validation', 'real_stride', 0),
    ('validation', 'real_max_origins', -1), ('module', 'context_std_eps', 0),
    ('data', 'noise', float('nan')), ('validation', 'noise', -0.1),
])
def test_validation_and_context_scale_config_guards(group, key, value):
    config = fresh_config()
    config[group][key] = value
    with pytest.raises(ValueError):
        validate_config(config)


def test_cli_fresh_dispatch_has_no_parent(tmp_path, monkeypatch, capsys):
    from pfn_ts.synthetic import cli
    from pfn_ts.synthetic import runner
    calls = []
    monkeypatch.setattr(runner, 'train', lambda cfg, run, resume=None: calls.append((cfg, run, resume)) or Path(run))
    result = cli.main(['train', '--config', str(CONFIG), '--run', str(tmp_path/'fresh'),
                       '--device', 'cpu', '--max-updates', '2'])
    cfg, run, resume = calls[0]
    assert cfg['training']['max_updates'] == 2 and resume is None
    assert result == Path(run)
    assert 'init_from' not in cfg and 'parent' not in cfg
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(['train', '--run', str(tmp_path/'x'), '--init-from', 'real.pt'])


def test_cli_real_opt_out_records_matching_selection_metric(tmp_path):
    from pfn_ts.synthetic.cli import build_parser, _config_from_args
    args = build_parser().parse_args([
        'train', '--config', str(CONFIG), '--run', str(tmp_path), '--validation-mode', 'both',
        '--selection-source', 'real', '--allow-real-validation',
        '--set', 'validation.real_datasets=[ETTh1,ETTh2]',
    ])
    cfg = _config_from_args(args)
    assert not cfg['strict_synthetic']
    assert cfg['validation']['metric'] == 'target_train_standardized_mse'
    assert cfg['real_validation_opt_out']
    cfg['validation']['metric'] = 'context_normalized_mse'
    with pytest.raises(ValueError, match='metric'):
        validate_config(cfg)


class PredictFromContext(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('anchor', torch.tensor(0.5))
        self.calls = []
        self.backbone = SimpleNamespace(debug_only=True, identity=lambda: {'adapter': 'fixture'})

    def forward(self, inputs):
        self.calls.append(inputs)
        return inputs.z_context[:, -1:, :].expand(-1, inputs.t_query.shape[1], -1) * self.anchor


def fake_table():
    from pfn_ts.multidata.data import COLUMNS
    n = 292
    values = torch.arange(n * 7, dtype=torch.float32).reshape(n, 7) / 100
    cfg = dict(lookback=96, horizon=96, train_end=96, val_end=192, test_end=292,
               allow_context_before_split=True)
    return SeriesTable(values, torch.arange(n, dtype=torch.float64), list(COLUMNS),
                       [f'time_{i}' for i in range(n)], torch.zeros(7), torch.ones(7), 'fixturehash', cfg)


def saved_state(config, *, phase='trained', update=500):
    return dict(config=deepcopy(config), fresh_suite=config['protocol'], global_update=update,
                phase=phase, provenance=dict(strict_synthetic=True, real_gradient_exposure=[],
                                           real_selection_exposure=[], real_monitoring_exposure=[]),
                selection=dict(best_metric=0.1, best_update=update),
                train_corpus_sha256='train', validation_corpus_sha256='val', fixed_validation_sha256='fixed',
                backbone_identity={'adapter': 'fixture'})


def test_evaluate_test_guard_runs_before_checkpoint_or_csv_reads(tmp_path, monkeypatch):
    from pfn_ts.synthetic import evaluator
    monkeypatch.setattr(evaluator.checkpoints, 'load_model', lambda *a, **kw: pytest.fail('Must guard before loading'))
    with pytest.raises(PermissionError, match='allow-test'):
        evaluator.evaluate('missing.pt', out=tmp_path)


def test_evaluation_full_test_origins_and_separate_c7_schema(tmp_path, monkeypatch):
    from pfn_ts.synthetic import evaluator
    from pfn_ts.multidata import data
    config = fresh_config()
    model = PredictFromContext()
    checkpoint = tmp_path / 'best.pt'
    checkpoint.write_bytes(b'fresh fixture')
    state = saved_state(config)
    monkeypatch.setattr(evaluator.checkpoints, 'load_model', lambda *a, **kw: (model, state, config))
    monkeypatch.setattr(data, 'read_table', lambda *a, **kw: fake_table())
    results = evaluator.evaluate(checkpoint, ['ETTh1', 'ETTh2'], out=tmp_path/'eval', allow_test=True)
    assert len(results) == 2
    assert all(r['n_origins'] == 5 and r['n_variables'] == 7 for r in results)
    assert all(r['train_channels'] == 160 and r['eval_channels'] == 7 for r in results)
    assert all(inputs.z_context.shape[-1] == 7 for inputs in model.calls)
    assert config['data']['channels'] == 160 and 'columns' not in config['data']
    for name in ['ETTh1', 'ETTh2']:
        folder = tmp_path/'eval'/name/'B2_test'
        assert all((folder / file).is_file() for file in ['metrics.json', 'predictions.npz', 'origins.csv',
                                                        'per_horizon.csv', 'per_variable.csv'])
    protocol = json.loads((tmp_path/'eval'/'evaluation_protocol.json').read_text())
    assert protocol['target_train_statistics_used_for_metrics_only']
    assert not protocol['test_results_used_for_training_or_checkpoint_selection']
    assert protocol['model_state_unchanged']
    with pytest.raises(FileExistsError, match='Completed evaluation'):
        evaluator.evaluate(checkpoint, ['ETTh1'], out=tmp_path/'eval', allow_test=True)


def test_none_evaluation_reports_optimization_state_without_selection(tmp_path, monkeypatch):
    from pfn_ts.synthetic import evaluator
    from pfn_ts.multidata import data
    cfg = fresh_config()
    cfg['validation'].update(mode='none', selection_source=None)
    model = PredictFromContext()
    checkpoint = tmp_path/'last.pt'
    checkpoint.write_bytes(b'fixture')
    state = saved_state(cfg)
    state['selection'] = dict(best_metric=None, best_update=None)
    state['provenance']['selection_source'] = None
    monkeypatch.setattr(evaluator.checkpoints, 'load_model', lambda *a, **kw: (model, state, cfg))
    monkeypatch.setattr(data, 'read_table', lambda *a, **kw: fake_table())
    results = evaluator.evaluate(checkpoint, ['ETTh1'], out=tmp_path/'eval', allow_test=True)
    assert 'selection disabled' in results[0]['qualification']
    assert results[0]['selection_provenance']['best_metric'] is None


def test_b1_uses_same_fresh_initial_checkpoint_and_refuses_other_lineage(tmp_path, monkeypatch):
    from pfn_ts.synthetic import evaluator
    from pfn_ts.multidata import data
    cfg = fresh_config()
    best = tmp_path/'best.pt'; best.write_bytes(b'best')
    initial = tmp_path/'initial.pt'; initial.write_bytes(b'initial')
    selected_state = saved_state(cfg)
    initial_state = saved_state(cfg, phase='initial', update=0)
    selected_model, initial_model = PredictFromContext(), PredictFromContext()
    def load(path, **kwargs):
        return ((initial_model, initial_state, cfg) if Path(path).name == 'initial.pt'
                else (selected_model, selected_state, cfg))
    monkeypatch.setattr(evaluator.checkpoints, 'load_model', load)
    monkeypatch.setattr(data, 'read_table', lambda *a, **kw: fake_table())
    results = evaluator.evaluate(best, ['ETTh1'], out=tmp_path/'eval', allow_test=True, variants=['B1', 'B2'])
    assert [r['selected_step'] for r in results] == [0, 500]
    assert initial_model.calls and selected_model.calls
    initial_state['train_corpus_sha256'] = 'other'
    with pytest.raises(ValueError, match='different fresh protocol'):
        evaluator.evaluate(best, ['ETTh1'], out=tmp_path/'bad', allow_test=True, variants=['B1', 'B2'])


def test_documented_fresh_commands_match_parser():
    """Read actual README shell examples, including continued argument lines."""
    from pfn_ts.synthetic.cli import build_parser, _config_from_args
    parser = build_parser()
    readme = (ROOT/'README_SYNTHETIC.md').read_text()
    text = '\n'.join(re.findall(r'```bash\n(.*?)```', readme, flags=re.DOTALL)).replace('\\\n', ' ')
    parsed = []
    for line in text.splitlines():
        if 'scripts/synthetic_experiments.py' not in line:
            continue
        words = shlex.split(line, comments=True)
        if 'scripts/synthetic_experiments.py' in words:
            index = words.index('scripts/synthetic_experiments.py')
            # Parser-only fixture values, never used to generate a recipe/corpus.
            args = ['1.0' if word.startswith('$TIMEPFN_') else word for word in words[index+1:]]
            parsed_args = parser.parse_args(args)
            parsed.append(parsed_args)
            if parsed_args.command in ['train', 'profile', 'check-config']:
                _config_from_args(parsed_args)
    assert {'official-source', 'official-generate', 'import-corpus', 'corpus-audit', 'profile',
            'train', 'validate', 'evaluate', 'check-config'} <= {p.command for p in parsed}
