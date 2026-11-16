"""Balanced L/C accumulation over unchanged C40 priors and exact noisy resume."""
from copy import deepcopy
import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from pfn_ts.synthetic import checkpoints, runner
from pfn_ts.synthetic.config import load_config, validate_config
from pfn_ts.synthetic.corpus import CorpusBank
from pfn_ts.synthetic.lengths import LengthFixedValidation, LengthMixtureSampler
from pfn_ts.synthetic.mixed import MixedChannelSampler, MixedFixedValidation
from test_fresh_corpus import fixture_bank


ROOT = Path(__file__).parents[1]
PAIRS = [(96, 96), (192, 96), (336, 96), (512, 96)]
MIX = [7, 16, 24, 40]


def sampler(bank, pairs=PAIRS, seed=17):
    return LengthMixtureSampler(bank, pairs, stride=8, seed=seed,
        independent_first_updates=0, channel_mix=MIX, shape_schedule='balanced_cartesian')


def test_each_accumulation_contains_distinct_lengths_channels_and_cartesian_supercycle(tmp_path):
    bank = fixture_bank(tmp_path, 'c40_shapes', channels=40, length=608,
                        independent_count=81, correlated_count=2)
    source = bank.trajectory('correlated', 0).copy()
    sample = sampler(bank)
    torch_rng = torch.random.get_rng_state().clone()
    numpy_rng = np.random.get_state()
    all_pairs = {(L, C) for L, _ in PAIRS for C in MIX}
    for _ in range(2):
        observed = []
        for update in range(4):
            group = []
            for _ in range(4):
                batch = sample.batch(2, update, noise=.1)
                B, L, C = batch.inputs.z_context.shape
                assert (B, batch.target.shape[1]) == (2, 96)
                full = bank.batch(sample.last_refs, L, 96, noise=.1)
                for row, ref in enumerate(sample.last_refs):
                    assert torch.equal(batch.inputs.z_context[row],
                                       full.inputs.z_context[row][:, ref['channel_indices']])
                    assert torch.equal(batch.target[row], full.target[row][:, ref['channel_indices']])
                assert torch.equal(batch.inputs.time_features_context, full.inputs.time_features_context)
                group.append((L, C))
            assert sorted(L for L, C in group) == [96, 192, 336, 512]
            assert sorted(C for L, C in group) == MIX
            observed.extend(group)
        assert len(set(observed)) == 16 and set(observed) == all_pairs
    report = sample.exposure_report()
    assert report['microbatches_per_channel_count'] == {str(C): 8 for C in MIX}
    assert all(counts == {str(C): 2 for C in MIX}
               for counts in report['microbatches_per_length_channel_count'].values())
    assert report['total_target_tasks'] == 16 * sum(MIX)
    np.testing.assert_array_equal(source, bank.trajectory('correlated', 0))
    assert torch.equal(torch_rng, torch.random.get_rng_state())
    after = np.random.get_state()
    np.testing.assert_array_equal(numpy_rng[1], after[1])
    assert numpy_rng[2:] == after[2:]


def test_midcycle_checkpoint_restores_joint_schedule_subsets_noise_and_exposure(tmp_path):
    bank = fixture_bank(tmp_path, 'resume_shapes', channels=40, length=32, independent_count=81)
    pairs = [(4, 3), (7, 3), (10, 3), (13, 3)]
    sample = sampler(bank, pairs)
    for i in range(5):
        sample.batch(2, i // 4, noise=.2)
    path = tmp_path / 'sampler.pt'
    torch.save(sample.state_dict(), path)
    state = torch.load(path, weights_only=True)
    resumed = sampler(bank, pairs, seed=919)
    resumed.load_state_dict(state)
    for i in range(5, 37):
        left = sample.batch(1 + i % 2, i // 4, noise=.2)
        right = resumed.batch(1 + i % 2, i // 4, noise=.2)
        assert sample.last_refs == resumed.last_refs
        assert torch.equal(left.inputs.z_context, right.inputs.z_context)
        assert torch.equal(left.target, right.target)
    assert sample.exposure_report() == resumed.exposure_report()
    broken = deepcopy(state)
    broken['channel_order'][0], broken['channel_order'][1] = broken['channel_order'][1], broken['channel_order'][0]
    with pytest.raises(ValueError, match='balanced'):
        sampler(bank, pairs).load_state_dict(broken)
    legacy = LengthMixtureSampler(bank, pairs, stride=8, channel_mix=MIX)
    with pytest.raises(ValueError, match='shape_schedule'):
        legacy.load_state_dict(state)
    with pytest.raises(ValueError, match='External channel'):
        sample.samplers['4-3'].batch()
    with pytest.raises(ValueError, match='external channel'):
        MixedChannelSampler(bank, 4, 3, channel_mix=MIX).batch(channels=7)


def test_new_profile_uses_explicit_c40_source_and_requires_balanced_accumulation():
    cfg = load_config(ROOT / 'configs/experiment/synthetic_full40.yaml')
    cfg['profile_name'] = 'mixed_channels40'
    cfg['data'].update(length_mode='custom', length_pairs=[list(p) for p in PAIRS],
                       channel_mix=MIX, shape_schedule='balanced_cartesian')
    cfg['training']['grad_accum_steps'] = 4
    validate_config(cfg)
    for changes, match in [({'channels': 160}, 'C40 source'),
                            ({'length_pairs': [[96, 96], [192, 96]]}, 'equally many'),
                            ({'length_pairs': [[96, 96], [96, 192], [336, 96], [512, 96]]}, 'distinct context'),
                            ({'shape_schedule': 'implicit'}, 'shape_schedule')]:
        invalid = deepcopy(cfg)
        invalid['data'].update(changes)
        with pytest.raises(ValueError, match=match):
            validate_config(invalid)
    cfg['training']['grad_accum_steps'] = 3
    with pytest.raises(ValueError, match='grad_accum_steps'):
        validate_config(cfg)


def test_fixed_validation_budget_is_256_balanced_across_16_shapes(tmp_path):
    bank = fixture_bank(tmp_path, 'val_shapes', purpose='validation', channels=40,
                        length=736, independent_count=81, correlated_count=2)
    fixed = LengthFixedValidation.create(bank, tmp_path / 'fixed.json', PAIRS,
        num_episodes=16, seed=91, stride=8, noise=.1, channel_mix=MIX)
    assert len(fixed.refs) == fixed.manifest['total_num_episodes'] == 256
    for L, H in PAIRS:
        for C in MIX:
            assert sum((ref['lookback'], ref['horizon'], ref['channels']) == (L, H, C)
                       for ref in fixed.refs) == 16
    for batch, _ in fixed.iter_batches(3):
        assert batch.inputs.z_context.shape[-1] == batch.target.shape[-1]
        assert (batch.inputs.z_context.shape[1], batch.target.shape[1]) in PAIRS


@pytest.mark.parametrize('factory', [LengthFixedValidation, MixedFixedValidation])
def test_mixed_validation_identity_includes_enabled_calendar_shift(tmp_path, factory):
    ordinary = fixture_bank(tmp_path, 'calendar_val', purpose='validation', channels=40,
                            length=32, independent_count=81)
    shift = dict(enabled=True, seed=17, start_year=2000, end_year=2035, timezone=None)
    bank = CorpusBank(ordinary.root, allow_smoke=True, calendar_shift=shift)
    path = tmp_path / 'shifted.json'
    args = ([(4, 3), (7, 3)],) if factory is LengthFixedValidation else (4, 3)
    fixed = factory.create(bank, path, *args, num_episodes=2, stride=1, channel_mix=MIX)
    assert fixed.manifest['calendar_shift'] == bank.calendar_shift_identity
    first = next(fixed.batches())
    assert torch.isfinite(first.inputs.time_features_context).all()
    assert first.inputs.time_features_context.shape[-1] == 14
    changed = CorpusBank(ordinary.root, allow_smoke=True, calendar_shift={**shift, 'seed': 18})
    with pytest.raises(ValueError, match='identity/schema'):
        factory(changed, path)


def tiny_training_config(tmp_path):
    roots = {}
    for purpose, seed in [('train', 41), ('validation', 51)]:
        roots[purpose] = fixture_bank(tmp_path, purpose, purpose=purpose, seed=seed,
                                      length=24, channels=40, independent_count=81).root
    cfg = load_config(ROOT / 'configs/experiment/synthetic_full40.yaml')
    cfg.update(profile_name='debug_smoke', debug_smoke=True)
    cfg['data'].update(train_corpus=str(roots['train']), validation_corpus=str(roots['validation']),
        lookback=4, horizon=3, length_mode='custom', length_pairs=[[4, 3], [7, 3], [10, 3], [13, 3]],
        channel_mix=MIX, shape_schedule='balanced_cartesian', crop_stride=1)
    cfg['module'].update(d_model=4, n_heads=1, n_layers=1, features_per_variable=1,
                         dropout=0., time_feature_mode='relative', periods_hours=[6., 24.])
    cfg['backbone'].update(name='debug_ridge', task_chunk_size=40, checkpoint_tasks=False)
    cfg['run'].update(device='cpu', target_devices=[], seed=17)
    cfg['training'].update(max_updates=2, grad_accum_steps=4, batch_size=1, target_chunk_size=40,
                           val_every=2, save_last_every=1, allow_debug_backbone=True, log_every=1)
    cfg['validation'].update(num_episodes=2, batch_size=1)
    return cfg


def test_forward_shapes_change_only_between_accumulation_microbatches_and_backbone_stays_frozen(tmp_path, monkeypatch):
    cfg = tiny_training_config(tmp_path)
    seen = []
    original = runner.full_target_backward
    def record(model, batch, **kwargs):
        result = original(model, batch, **kwargs)
        seen.append((batch.inputs.z_context.shape[1], batch.inputs.z_context.shape[-1]))
        assert kwargs['loss_divisor'] == 4 and result[1]['input_grad_finite']
        return result
    monkeypatch.setattr(runner, 'full_target_backward', record)
    run = tmp_path / 'run'
    runner.train(cfg, run)
    assert len(seen) == 8
    for start in (0, 4):
        assert sorted(L for L, C in seen[start:start+4]) == [4, 7, 10, 13]
        assert sorted(C for L, C in seen[start:start+4]) == MIX
    initial, last = checkpoints.read(run / 'initial.pt'), checkpoints.read(run / 'last.pt')
    assert initial['backbone_current_digest'] == last['backbone_current_digest']
    assert any(not torch.equal(initial['feature_state'][k], v) for k, v in last['feature_state'].items())
    assert last['training_schema']['shape_schedule'] == 'balanced_cartesian'
    with (run / 'history.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert all(sorted(json.loads(row['channel_counts'])) == MIX for row in rows)


def test_runtime_stop_saves_committed_update_before_interruptible_final_validation(tmp_path, monkeypatch):
    cfg = tiny_training_config(tmp_path)
    cfg['training'].update(max_updates=3, val_every=5, save_last_every=10)
    original_backward = runner.full_target_backward
    original_validation = runner.evaluate_validation
    completed_microbatches = 0
    validation_calls = 0
    def backward(*args, **kwargs):
        nonlocal completed_microbatches
        result = original_backward(*args, **kwargs)
        completed_microbatches += 1
        return result
    def validation(*args, **kwargs):
        nonlocal validation_calls
        validation_calls += 1
        if validation_calls > 1:
            raise KeyboardInterrupt('hard deadline during final validation')
        return original_validation(*args, **kwargs)
    monkeypatch.setattr(runner, 'full_target_backward', backward)
    monkeypatch.setattr(runner, 'evaluate_validation', validation)
    monkeypatch.setattr(runner.time, 'perf_counter', lambda: 1000. if completed_microbatches >= 4 else 0.)
    run = tmp_path / 'deadline_run'
    with pytest.raises(KeyboardInterrupt, match='hard deadline'):
        runner.train(cfg, run, max_runtime_hours=10 / 3600)
    saved = checkpoints.read(run / 'last.pt')
    assert saved['global_update'] == 1 and saved['stop_reason'] == 'runtime_budget'
    assert saved['selection']['last_validation_update'] == 0
