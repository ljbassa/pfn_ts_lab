"""CPU fixtures only: update semantics, fresh lineage, and reproducible resume."""
from copy import deepcopy
from pathlib import Path
import json
import random
import numpy as np
import pytest
import torch
from torch import nn

from pfn_ts.backbones.base import ScalarBackbone
from pfn_ts.synthetic.config import load_config
from pfn_ts.synthetic.corpus import import_arrow, CorpusBank, FixedValidation
from pfn_ts.synthetic import runner, checkpoints
from pfn_ts.synthetic.validation import SelectionController, synthetic_metrics
from pfn_ts.engine.checkpoints import capture_rng
from pfn_ts.engine.repro import state_digest


class CPUFixtureBackbone(ScalarBackbone):
    debug_only = True

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, xc, yc, xq):
        attention = (xq @ xc.transpose(-1, -2) / xc.shape[-1]).softmax(-1)
        return (attention * yc[:, None]).sum(-1)*self.scale + xq.square().mean(-1)*0.05


@pytest.fixture
def fresh_case(tmp_path, monkeypatch):
    pa = pytest.importorskip('pyarrow')
    from pyarrow import ipc
    from pfn_ts import model as model_module
    monkeypatch.setattr(model_module, 'build_backbone', lambda cfg: CPUFixtureBackbone())
    roots = {}
    for purpose, seed in [('train', 187), ('validation', 891)]:
        rng = np.random.default_rng(seed)
        files = []
        for family, n, size in [('correlated', 2, 12*160), ('independent', 181, 12)]:
            f = tmp_path/f'{purpose}_{family}.arrow'
            table = pa.table({'target': [rng.normal(size=size).astype(np.float32).tolist() for _ in range(n)]})
            with pa.OSFile(str(f), 'wb') as sink:
                with ipc.new_file(sink, table.schema) as writer:
                    writer.write_table(table)
            files.append(f)
        root = tmp_path/purpose
        import_arrow([files[0]], [files[1]], root, origin='test_fixture', namespace=purpose,
                     purpose=purpose, recipe={'fixture': True}, length=12, smoke=True)
        roots[purpose] = root
    cfg = load_config(Path(__file__).parents[1]/'configs/experiment/synthetic_full160.yaml')
    cfg.update(profile_name='debug_smoke', debug_smoke=True)
    cfg['data'].update(train_corpus=str(roots['train']), validation_corpus=str(roots['validation']),
                       lookback=4, horizon=3, crop_stride=1, independent_first_updates=0)
    cfg['module'].update(d_model=8, n_heads=2, n_layers=1, dropout=0.0)
    cfg['run'].update(device='cpu', seed=42)
    cfg['backbone'].update(name='debug_ridge', checkpoint_tasks=False, task_chunk_size=32)
    cfg['training'].update(max_updates=3, val_every=2, save_last_every=2,
                           target_chunk_size=32, allow_debug_backbone=True, log_every=1)
    cfg['validation'].update(num_episodes=2, batch_size=1)
    return cfg, tmp_path/'run'


def scripted_validation(monkeypatch, values):
    curve = iter(values)
    monkeypatch.setattr(runner, 'evaluate_validation', lambda *args:
                        {'selection_metric': next(curve), 'selection_source': 'synthetic'})


def test_strict_fresh_without_real_csv_random_initialization_and_all160(fresh_case, monkeypatch):
    cfg, run = fresh_case
    import pandas as pd
    monkeypatch.setattr(pd, 'read_csv', lambda *a, **k: pytest.fail('Strict trainer opened real CSV'))
    assert 'columns' not in cfg['data'] and 'init_from' not in cfg
    result = runner.train(cfg, run)
    initial = checkpoints.read(result/'initial.pt')
    last = checkpoints.read(result/'last.pt')
    assert initial['global_update'] == 0 and initial['phase'] == 'initial'
    assert initial['provenance']['fresh_random_feature_initialization']
    assert last['global_update'] == 3 and last['backbone_state'] is None
    assert last['throughput']['target_tasks'] == 3*160
    assert last['throughput']['forecast_values'] == 3*160*3
    assert last['training_schema']['channels'] == 160
    assert not last['provenance']['real_gradient_exposure']
    assert initial['backbone_current_digest'] == last['backbone_current_digest']
    assert any(not torch.equal(v, last['feature_state'][k]) for k, v in initial['feature_state'].items())
    # Dedicated checkpoint loader checks parameter/PFN identity without ETT sources.
    model, _, _ = checkpoints.load_model(result/'last.pt', 'cpu')
    state = state_digest(model)
    with torch.no_grad():
        for channels in (160, 7, 1, 16):
            from pfn_ts.data.episodes import ForecastInputs
            inputs = ForecastInputs(torch.randn(1, 4, channels), torch.arange(4)[None], torch.arange(4, 7)[None])
            assert model(inputs).shape == (1, 3, channels)
    assert state_digest(model) == state


def test_best_true_minimum_ties_min_delta_and_last_not_best(fresh_case, monkeypatch):
    cfg, run = fresh_case
    cfg['training'].update(max_updates=5, val_every=2)
    cfg['training']['early_stopping'].update(enabled=False, min_delta=0.1)
    scripted_validation(monkeypatch, [1.0, 0.99, 0.99, 1.2])
    runner.train(cfg, run)
    best, last = checkpoints.read(run/'best.pt'), checkpoints.read(run/'last.pt')
    assert best['global_update'] == 2 and best['selection']['best_metric'] == 0.99
    assert last['global_update'] == 5 and last['selection']['validation_count'] == 4
    assert last['selection']['best_update'] == 2
    assert last['selection']['last_validation_update'] == 5
    assert sorted(x.name for x in (run/'validation').iterdir()) == [
        'update_0000000.json', 'update_0000002.json', 'update_0000004.json', 'update_0000005.json']
    assert any(not torch.equal(v, last['feature_state'][k]) for k, v in best['feature_state'].items())


def test_enabled_patience_counts_validations_and_initial_best(fresh_case, monkeypatch):
    cfg, run = fresh_case
    cfg['training'].update(max_updates=20, val_every=2)
    cfg['training']['early_stopping'].update(enabled=True, patience_validations=2, min_delta=0.1)
    scripted_validation(monkeypatch, [1.0, 1.2, 1.3])
    runner.train(cfg, run)
    last = checkpoints.read(run/'last.pt')
    best = checkpoints.read(run/'best.pt')
    assert last['global_update'] == 4 and last['stop_reason'] == 'early_stopping'
    assert best['phase'] == 'initial' and best['global_update'] == 0
    assert last['selection']['validation_count'] == 3


def test_validation_none_no_best_and_exact_accumulation_updates(fresh_case):
    cfg, run = fresh_case
    cfg['validation'].update(mode='none', selection_source=None)
    cfg['training'].update(grad_accum_steps=2)
    cfg['data']['validation_corpus'] = str(run/'no_validation_bank')
    runner.train(cfg, run)
    assert (run/'initial.pt').exists() and (run/'last.pt').exists() and not (run/'best.pt').exists()
    last = checkpoints.read(run/'last.pt')
    assert last['global_update'] == 3 and last['throughput']['microbatches'] == 6
    assert last['throughput']['target_tasks'] == 960
    assert last['selection']['validation_count'] == 0


def test_resume_matches_continuous_rng_sampler_weights(fresh_case):
    cfg, run = fresh_case
    cfg['module']['dropout'] = 0.2
    cfg['training']['max_updates'] = 2
    runner.train(cfg, run)
    cfg['training']['max_updates'] = 4
    runner.train(cfg, run, resume=run/'last.pt')
    resumed = checkpoints.read(run/'last.pt')
    continuous_dir = run.parent/'continuous'
    runner.train(cfg, continuous_dir)
    continuous = checkpoints.read(continuous_dir/'last.pt')
    assert resumed['global_update'] == continuous['global_update'] == 4
    for key, value in resumed['feature_state'].items():
        assert torch.equal(value, continuous['feature_state'][key]), key
    for key in ['cursor', 'epoch', 'phase', 'rng', 'exposures']:
        assert resumed['sampler_state'][key] == continuous['sampler_state'][key]
    assert torch.equal(resumed['rng']['torch'], continuous['rng']['torch'])


def test_resume_changed_protocol_and_legacy_real_rejected(fresh_case):
    cfg, run = fresh_case
    runner.train(cfg, run)
    cfg['training']['max_updates'] = 4
    altered = deepcopy(cfg)
    altered['data']['noise'] = 0.2
    with pytest.raises(ValueError, match='Resume changes'):
        runner.train(altered, run, resume=run/'last.pt')
    legacy = run/'legacy.pt'
    torch.save({'format_version': 1, 'data_manifest': {'columns': ['ETTh1']}}, legacy)
    with pytest.raises(ValueError, match='Not a fresh'):
        checkpoints.read(legacy)
    forged = checkpoints.read(run/'last.pt')
    forged['provenance']['real_gradient_exposure'] = ['ETTh1']
    torch.save(forged, run/'last.pt')
    with pytest.raises(ValueError, match='real_gradient'):
        runner.train(cfg, run, resume=run/'last.pt')


def test_validation_restores_rng_model_mode_and_fixed_noise(fresh_case):
    cfg, run = fresh_case
    bank = CorpusBank(cfg['data']['validation_corpus'], allow_smoke=True)
    fixed = FixedValidation.create(bank, run/'fixed.json', 4, 3, 2, 910001, stride=1, noise=0.1)
    model = runner.TemporalPFN(cfg).train()
    random.seed(12); np.random.seed(12); torch.manual_seed(12)
    before = capture_rng()
    score1 = synthetic_metrics(model, fixed, 'cpu')
    after = capture_rng()
    assert before['python'] == after['python'] and before['numpy'] == after['numpy']
    assert torch.equal(before['torch'], after['torch']) and model.training
    assert score1 == synthetic_metrics(model, fixed, 'cpu')


def test_strict_guard_real_both_before_loader(fresh_case):
    cfg, run = fresh_case
    for mode in ['real', 'both']:
        c = deepcopy(cfg)
        c['validation'].update(mode=mode, selection_source='real', real_datasets=['ETTh1'])
        with pytest.raises((ValueError, PermissionError), match='Strict|strict'):
            runner.train(c, run)


def test_controller_nan_and_duplicate_are_explicit_fatal():
    control = SelectionController({'enabled': False, 'patience_validations': 2, 'min_delta': 0.1})
    assert control.observe(1.0, 0) == (True, False)
    assert control.observe(0.99, 1) == (True, False)
    assert control.observe(0.99, 2) == (False, False)
    with pytest.raises(ValueError, match='Duplicate'):
        control.observe(0.9, 2)
    with pytest.raises(FloatingPointError, match='finite'):
        control.observe(float('nan'), 3)


def test_interrupted_partial_optimizer_step_rolls_back_complete_boundary(fresh_case, monkeypatch):
    cfg, run = fresh_case
    original = torch.optim.AdamW.step
    def interrupted_step(self, *args, **kwargs):
        original(self, *args, **kwargs)
        raise KeyboardInterrupt('fixture interrupt after optimizer mutated')
    with monkeypatch.context() as patch:
        patch.setattr(torch.optim.AdamW, 'step', interrupted_step)
        with pytest.raises(KeyboardInterrupt):
            runner.train(cfg, run)
    initial, last = checkpoints.read(run/'initial.pt'), checkpoints.read(run/'last.pt')
    assert last['global_update'] == 0 and last['stop_reason'] == 'interrupted'
    assert last['optimizer']['state'] == initial['optimizer']['state'] == {}
    for key, value in initial['feature_state'].items():
        assert torch.equal(value, last['feature_state'][key]), key
    assert last['sampler_state']['cursor'] == initial['sampler_state']['cursor']
    assert last['sampler_state']['rng'] == initial['sampler_state']['rng']
    assert torch.equal(last['rng']['torch'], initial['rng']['torch'])
    runner.train(cfg, run, resume=run/'last.pt')
    assert checkpoints.read(run/'last.pt')['global_update'] == cfg['training']['max_updates']


@pytest.mark.parametrize('mode,selection', [('real', 'real'), ('both', 'real'), ('both', 'synthetic')])
def test_real_optout_separate_metrics_provenance_and_resume_data_identity(fresh_case, monkeypatch, mode, selection):
    import pandas as pd
    from pfn_ts.multidata import data as real_data
    cfg, run = fresh_case
    cfg['strict_synthetic'] = False
    cfg['validation'].update(mode=mode, selection_source=selection, real_datasets=['ETTh1'],
        metric='target_train_standardized_mse' if selection == 'real' else 'context_normalized_mse',
        real_data_root=str(run.parent/'real'), real_max_origins=2)
    real_root = Path(cfg['validation']['real_data_root'])
    real_root.mkdir()
    spec = real_data.SPECS['ETTh1']
    monkeypatch.setitem(real_data.SPECS, 'ETTh1', real_data.ETTSpec('ETTh1', spec.station, 1., 16, 32, 48))
    values = np.random.default_rng(49).normal(size=(48, 7))
    frame = pd.DataFrame(values, columns=real_data.COLUMNS)
    frame.insert(0, 'date', pd.date_range('2000-01-01', periods=48, freq='h'))
    csv_path = real_root/'ETTh1.csv'
    frame.to_csv(csv_path, index=False)
    if mode == 'real':
        cfg['data']['validation_corpus'] = str(run.parent/'absent_val_bank')
    runner.train(cfg, run)
    saved = checkpoints.read(run/'last.pt')
    assert saved['provenance']['real_gradient_exposure'] == []
    assert saved['provenance']['real_monitoring_exposure'] == ['ETTh1']
    assert saved['provenance']['real_selection_exposure'] == (['ETTh1'] if selection == 'real' else [])
    metrics = json.loads((run/'validation/update_0000000.json').read_text())
    assert metrics['selection_metric'] == metrics[selection]['overall']
    if mode == 'both':
        assert set(metrics) >= {'synthetic', 'real'}
    assert saved['real_validation_sha256']
    frame.loc[0, real_data.COLUMNS[0]] += 1.0
    frame.to_csv(csv_path, index=False)
    cfg['training']['max_updates'] = 4
    with pytest.raises(ValueError, match='Resume changed.*real_validation'):
        runner.train(cfg, run, resume=run/'last.pt')


def test_full_training_rejects_validation_purpose_even_without_selection(fresh_case):
    cfg, run = fresh_case
    cfg['data']['train_corpus'] = cfg['data']['validation_corpus']
    cfg['validation'].update(mode='none', selection_source=None)
    with pytest.raises(ValueError, match='validation corpus cannot'):
        runner.train(cfg, run)


def test_resume_fixed_episode_manifest_cannot_change(fresh_case):
    cfg, run = fresh_case
    runner.train(cfg, run)
    cfg['training']['max_updates'] = 4
    path = run/'validation_episodes.json'
    manifest = json.loads(path.read_text())
    manifest['episodes'][0]['noise_seed'] += 1
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='Immutable'):
        runner.train(cfg, run, resume=run/'last.pt')
