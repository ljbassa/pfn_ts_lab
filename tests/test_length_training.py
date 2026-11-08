"""CPU integration of changing context/horizon lengths and exact resume."""
from copy import deepcopy
import csv
import json
import math
from pathlib import Path

import pytest
import torch

from pfn_ts.synthetic import checkpoints, runner
from pfn_ts.synthetic.config import load_config
from test_fresh_corpus import fixture_bank


ROOT = Path(__file__).parents[1]
PAIRS = [[4, 3], [7, 2], [4, 5]]


def _same_tree(actual, expected):
    if isinstance(expected, torch.Tensor):
        assert torch.equal(actual, expected)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _same_tree(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected):
            _same_tree(left, right)
    else:
        assert actual == expected


@pytest.fixture
def length_case(tmp_path):
    roots = {}
    for purpose, seed in [('train', 187), ('validation', 891)]:
        roots[purpose] = fixture_bank(tmp_path, purpose, purpose=purpose, seed=seed,
                                      length=16, channels=20, correlated_count=2,
                                      independent_count=41).root
    cfg = load_config(ROOT / 'configs/experiment/synthetic_full160.yaml')
    cfg.update(profile_name='debug_smoke', debug_smoke=True)
    cfg['data'].update(train_corpus=str(roots['train']),
                       validation_corpus=str(roots['validation']), channels=20,
                       lookback=4, horizon=3, length_mode='custom', length_pairs=deepcopy(PAIRS),
                       crop_stride=1, independent_first_updates=0)
    cfg['module'].update(d_model=4, n_heads=1, n_layers=1, features_per_variable=1,
                         periods_hours=[6., 24.], dropout=0.0, time_feature_mode='relative')
    cfg['run'].update(device='cpu', seed=42)
    cfg['backbone'].update(name='debug_ridge', checkpoint_tasks=False, task_chunk_size=20)
    cfg['training'].update(max_updates=3, batch_size=2, grad_accum_steps=2,
                           target_chunk_size=20, val_every=2, save_last_every=1,
                           allow_debug_backbone=True, log_every=1)
    cfg['validation'].update(num_episodes=2, channels=20, batch_size=1)
    return cfg, tmp_path / 'run'


@pytest.mark.parametrize('channel_mix', [[], [10, 20]])
def test_train_validates_every_length_and_counts_actual_forecast_values(
        length_case, monkeypatch, channel_mix):
    cfg, run = length_case
    cfg['data']['channel_mix'] = channel_mix
    seen = []
    original = runner.full_target_backward

    def record(model, batch, **kwargs):
        loss, stats = original(model, batch, **kwargs)
        seen.append((*batch.inputs.z_context.shape, batch.target.shape[1]))
        assert stats['input_grad_finite']
        return loss, stats

    monkeypatch.setattr(runner, 'full_target_backward', record)
    runner.train(cfg, run)
    initial, last = checkpoints.read(run / 'initial.pt'), checkpoints.read(run / 'last.pt')
    assert last['global_update'] == 3
    assert len(seen) == last['throughput']['microbatches'] == 6
    assert last['throughput']['episodes'] == 12
    assert last['throughput']['target_tasks'] == sum(b * c for b, _, c, _ in seen)
    assert last['throughput']['forecast_values'] == sum(b * c * h for b, _, c, h in seen)
    assert sorted((l, h) for _, l, _, h in seen) == sorted(map(tuple, PAIRS * 2))
    exposure = last['throughput']['corpus_exposure']
    assert exposure['microbatches_per_length_pair'] == {f'{l}-{h}': 2 for l, h in PAIRS}
    assert exposure['total_target_tasks'] == last['throughput']['target_tasks']
    assert exposure['total_target_values'] == last['throughput']['forecast_values']
    assert last['training_schema']['length_pairs'] == PAIRS
    assert last['provenance']['real_gradient_exposure'] == []
    assert last['provenance']['real_selection_exposure'] == []
    assert last['backbone_current_digest'] == initial['backbone_current_digest']
    assert any(not torch.equal(value, last['feature_state'][key])
               for key, value in initial['feature_state'].items())
    with (run / 'history.csv').open(newline='') as stream:
        history = list(csv.DictReader(stream))
    assert len(history) == 3
    assert all(math.isfinite(float(row['loss'])) and math.isfinite(float(row['grad_norm']))
               for row in history)
    metrics = json.loads((run / 'validation/update_0000003.json').read_text())
    synthetic = metrics['synthetic']
    expected_count = 2 * (len(channel_mix) or 1)
    assert synthetic['length_episode_counts'] == {f'{l}-{h}': expected_count for l, h in PAIRS}
    assert synthetic['episodes'] == len(PAIRS) * expected_count
    assert synthetic['overall'] == pytest.approx(sum(synthetic['lengths'].values()) / len(PAIRS))
    assert metrics['selection_metric'] == synthetic['overall']
    reloaded = runner.validate_checkpoint(run / 'last.pt', run / 'revalidated.json', device='cpu')
    assert reloaded['synthetic'] == synthetic


def test_interrupted_accumulation_resumes_identical_length_schedule_weights_and_rng(
        length_case, monkeypatch):
    cfg, run = length_case
    cfg['module']['dropout'] = 0.2
    cfg['training'].update(max_updates=4,
                           scheduler=dict(name='cosine', start_update=0, end_update=4, min_lr=1e-6))
    original = runner.full_target_backward
    calls = 0

    def interrupt_after_backward(*args, **kwargs):
        nonlocal calls
        calls += 1
        result = original(*args, **kwargs)
        if calls == 4:
            raise KeyboardInterrupt('fixture interrupt in the second accumulation microbatch')
        return result

    monkeypatch.setattr(runner, 'full_target_backward', interrupt_after_backward)
    with pytest.raises(KeyboardInterrupt, match='fixture interrupt'):
        runner.train(cfg, run)
    interrupted = checkpoints.read(run / 'last.pt')
    assert interrupted['global_update'] == 1
    assert interrupted['throughput']['microbatches'] == 2
    assert interrupted['stop_reason'] == 'interrupted'
    monkeypatch.setattr(runner, 'full_target_backward', original)
    runner.train(cfg, run, resume=run / 'last.pt')
    continuous_dir = run.parent / 'continuous'
    runner.train(cfg, continuous_dir)
    resumed, continuous = (checkpoints.read(path / 'last.pt') for path in (run, continuous_dir))
    assert resumed['global_update'] == continuous['global_update'] == 4
    for key in ('feature_state', 'backbone_state', 'optimizer', 'scheduler', 'sampler_state',
                'rng', 'selection', 'throughput'):
        _same_tree(resumed[key], continuous[key])


def test_resume_rejects_changed_length_protocol_without_overwriting_checkpoint(length_case):
    cfg, run = length_case
    cfg['training']['max_updates'] = 1
    runner.train(cfg, run)
    saved = (run / 'last.pt').read_bytes()
    altered = deepcopy(cfg)
    altered['data']['length_pairs'] = [[4, 3], [8, 2], [4, 5]]
    altered['training']['max_updates'] = 2
    with pytest.raises(ValueError, match='Resume changes'):
        runner.train(altered, run, resume=run / 'last.pt')
    assert (run / 'last.pt').read_bytes() == saved


def test_legacy_fixed_checkpoint_validation_and_exact_resume(length_case):
    cfg, run = length_case
    cfg['data'].update(length_mode='fixed', length_pairs=[])
    cfg['training'].update(max_updates=1, val_every=1)
    runner.train(cfg, run)
    before = runner.validate_checkpoint(run / 'last.pt', run / 'before.json', device='cpu')
    saved = checkpoints.read(run / 'last.pt')
    for key in ('length_mode', 'length_pairs'):
        del saved['config']['data'][key]
    torch.save(saved, run / 'last.pt')
    checkpoint_bytes = (run / 'last.pt').read_bytes()
    after = runner.validate_checkpoint(run / 'last.pt', run / 'after.json', device='cpu')
    assert after == before
    assert (run / 'last.pt').read_bytes() == checkpoint_bytes
    cfg['training']['max_updates'] = 2
    runner.train(cfg, run, resume=run / 'last.pt')
    continuous_dir = run.parent / 'continuous_fixed'
    runner.train(cfg, continuous_dir)
    resumed, continuous = (checkpoints.read(path / 'last.pt') for path in (run, continuous_dir))
    for key in ('feature_state', 'backbone_state', 'optimizer', 'scheduler', 'sampler_state',
                'rng', 'selection', 'throughput'):
        _same_tree(resumed[key], continuous[key])


def test_profile_sweeps_every_active_length_with_distinct_reports(tmp_path, monkeypatch):
    cfg = load_config(ROOT / 'configs/experiment/synthetic_full160.yaml', ['data.length_mode=both'])
    pairs = [(96, 96), (96, 192), (96, 336), (256, 96), (672, 192)]
    calls = []
    def profile_pair(config, out, device=None, pair=None):
        calls.append((pair, Path(out), device))
        return {'status': 'passed', 'lookback': pair[0], 'horizon': pair[1]}
    monkeypatch.setattr(runner, '_profile_pair', profile_pair)
    output = tmp_path / 'profile.json'
    result = runner.profile(cfg, output, device='cuda:0')
    assert calls == [(pair, tmp_path / f'profile_{pair[0]}-{pair[1]}.json', 'cuda:0')
                     for pair in pairs]
    assert result['status'] == 'passed'
    assert result['length_mode'] == 'both'
    assert list(result['lengths']) == [f'{L}-{H}' for L, H in pairs]
    assert json.loads(output.read_text()) == result
