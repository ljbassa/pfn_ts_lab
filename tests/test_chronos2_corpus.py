"""The Chronos adapter preserves full systems and predicts every raw channel."""
from copy import deepcopy
import json
import random

import numpy as np
import pytest
import torch

from pfn_ts.synthetic import chronos2_corpus as adapter
from pfn_ts.synthetic.chronos2_style import sample_system, generate_raw
from pfn_ts.synthetic.corpus import FixedValidation, ExhaustiveSampler
from pfn_ts.synthetic.lengths import LengthMixtureSampler, LengthFixedValidation, _pair_seed
from pfn_ts.synthetic.chronos2_style.rng import component_rng, lineage


def bank_options(**changes):
    options = dict(name='chronos2_style', length=64, channels=4, burn_in=32,
        master_seed=91, train_num_series=8, validation_num_series=8, cache_size=2,
        base_weights=dict(ar=1, ets=0, tsi=0, kernel_synth_style=0),
        branch_weights=dict(instantaneous_linear=1, instantaneous_mlp=0,
                            sequential_tcm=0, sequential_rnn=0),
        tcm=dict(max_lag=4, endogenous_l1_budget=.9, max_exogenous=4))
    options.update(changes)
    return adapter.validate_prior_selection(options)


def bank(tmp_path, split='train', **options):
    return adapter.Chronos2StyleCorpusBank(tmp_path/split, prior=bank_options(**options), split=split)


def test_full_trajectory_reused_across_crops_cache_and_core(tmp_path, monkeypatch):
    calls = []
    original = adapter.core.generate_raw
    def counted(system, length=None):
        calls.append(system)
        return original(system, length=length)
    monkeypatch.setattr(adapter.core, 'generate_raw', counted)
    b = bank(tmp_path)
    ref = dict(family='chronos2_style', trajectory=3, start=2, noise_seed=17)
    x = b.episode(ref, 8, 4)
    y = b.episode(dict(ref, start=3), 16, 4)
    assert len(calls) == 1
    expected, _ = original(sample_system(b.core_config, 91, 'train', 3), length=64)
    np.testing.assert_array_equal(x.inputs.z_context.numpy(), expected[2:10])
    np.testing.assert_array_equal(y.target.numpy(), expected[19:23])
    assert x.inputs.z_context.shape == (8, 4) and x.target.shape == (4, 4)
    assert not b.trajectory('chronos2_style', 3).flags.writeable
    for i in (0, 1, 2):
        b.trajectory('chronos2_style', i)
    assert len(b._cache) == 2
    np.testing.assert_array_equal(b.trajectory('chronos2_style', 3), expected)
    assert len(calls) == 5
    assert set(vars(x.inputs)) == {'z_context', 't_context', 't_query', 'time_features_context', 'time_features_query'}


def test_independent_observation_noise_time_mapping_and_boundary(tmp_path):
    b = adapter.Chronos2StyleCorpusBank(tmp_path, prior=bank_options(), split='train', step_hours=.5)
    ref = dict(family='chronos2_style', trajectory=0, start=0, noise_seed=2)
    episode = b.episode(ref, 60, 4, noise=.1)
    expected = b.trajectory('chronos2_style', 0).copy()
    expected *= np.random.default_rng(2).normal(1., .1, expected.shape).astype(np.float32)
    np.testing.assert_array_equal(episode.inputs.z_context.numpy(), expected[:60])
    np.testing.assert_array_equal(episode.target.numpy(), expected[60:])
    assert torch.equal(episode.inputs.t_query, torch.arange(60, 64, dtype=torch.float64)*.5)
    assert episode.inputs.time_features_context.shape == (60, 14)
    with pytest.raises(ValueError, match='crosses trajectory'):
        b.episode(dict(ref, start=53), 8, 4)
    with pytest.raises(ValueError, match='channel subset'):
        b.episode(dict(ref, channel_indices=[0, 1]), 8, 4)
    inventory = b.inventory(8, 4)['chronos2_style']
    assert inventory['crop_stride'] == 1
    assert inventory['windows_per_trajectory'] == 64 - 8 - 4 + 1


def test_complete_system_splits_and_process_order_not_global_rng(tmp_path):
    a, v = bank(tmp_path), bank(tmp_path, 'validation')
    assert adapter.validate_disjoint(a, v)['disjoint']
    assert a.manifest['core_split'] == 'train' and v.manifest['core_split'] == 'val'
    assert not set(a.system_lineages) & set(v.system_lineages)
    before = random.getstate(), np.random.get_state(), torch.get_rng_state()
    xs = {i: a.trajectory('chronos2_style', i).copy() for i in (4, 1, 3)}
    other = bank(tmp_path/'other')
    for i in (3, 4, 1):
        np.testing.assert_array_equal(xs[i], other.trajectory('chronos2_style', i))
    assert random.getstate() == before[0]
    assert np.random.get_state()[0] == before[1][0]
    np.testing.assert_array_equal(np.random.get_state()[1], before[1][1])
    assert np.random.get_state()[2:] == before[1][2:]
    assert torch.equal(torch.get_rng_state(), before[2])
    v.system_lineages = a.system_lineages
    with pytest.raises(ValueError, match='overlap'):
        adapter.validate_disjoint(a, v)


def test_length_mixture_resume_keeps_all_targets(tmp_path):
    b = bank(tmp_path)
    def sampler():
        return LengthMixtureSampler(b, [(8, 4), (16, 4), (24, 4), (32, 4)],
                                    stride=8, seed=22, independent_first_updates=0)
    s = sampler()
    for i in range(7):
        assert s.batch(global_update=i//4).target.shape[-1] == 4
    restored = sampler()
    restored.load_state_dict(deepcopy(s.state_dict()))
    for _ in range(9):
        x, y = s.batch(), restored.batch()
        assert s.last_refs == restored.last_refs
        assert torch.equal(x.inputs.z_context, y.inputs.z_context)
        assert torch.equal(x.target, y.target)
    report = s.exposure_report()
    assert report['total_episodes'] == 16
    assert report['total_target_tasks'] == 64


@pytest.mark.parametrize('variable_lengths', [False, True])
def test_immutable_validation_and_source_environment_guards(tmp_path, variable_lengths):
    b = bank(tmp_path, 'validation')
    path = tmp_path/'fixed.json'
    if variable_lengths:
        make = lambda: LengthFixedValidation.create(b, path, [(8, 4), (32, 4)], 2, stride=8)
    else:
        make = lambda: FixedValidation.create(b, path, 8, 4, 2, stride=8)
    panel = make()
    assert panel.digest == make().digest
    assert all(x.target.shape[-1] == 4 for x in panel.batches())
    assert b.manifest['numpy_version'] == np.__version__
    assert b.manifest['blas_config']
    assert b.manifest['generator_source']['core_files']
    assert b.manifest['target_mode'] == 'all_channels'
    changed = bank(tmp_path, 'validation', master_seed=92)
    with pytest.raises(ValueError, match='changed|another'):
        type(panel)(changed, path)


def test_diagnostics_cannot_change_samples_or_enter_inputs(tmp_path):
    path = tmp_path/'diagnostics/train_systems.jsonl'
    b = adapter.Chronos2StyleCorpusBank(tmp_path, prior=bank_options(), split='train', diagnostics_path=path)
    ref = dict(family='chronos2_style', trajectory=0, start=0, noise_seed=17)
    episode = b.episode(ref, 8, 4, .1)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 1 and rows[0]['model_input_contains_generator_metadata'] is False
    assert rows[0]['lineage_key'] == adapter.lineage_key(91, 'train', 0)
    assert rows[0]['lineage_id'] == rows[0]['lineage_key']
    without = bank(tmp_path/'without')
    same = without.episode(ref, 8, 4, .1)
    assert torch.equal(episode.inputs.z_context, same.inputs.z_context)
    assert torch.equal(episode.target, same.target)
    saved = json.loads(path.with_name('train_episodes.jsonl').read_text())
    assert saved['target_mode'] == 'all_channels' and saved['channels'] == 4
    assert saved['known_future_channels'] == []
    again = adapter.Chronos2StyleCorpusBank(tmp_path, prior=bank_options(), split='train', diagnostics_path=path)
    again.trajectory('chronos2_style', 0)
    assert len(path.read_text().splitlines()) == 1
    with pytest.raises(ValueError, match='another'):
        adapter.Chronos2StyleCorpusBank(tmp_path, prior=bank_options(master_seed=92), split='train', diagnostics_path=path)


@pytest.mark.parametrize('key,value', [('start', .5), ('start', True), ('trajectory', 1.5)])
def test_episode_indices_are_not_coerced(tmp_path, key, value):
    ref = dict(family='chronos2_style', trajectory=0, start=0)
    ref[key] = value
    with pytest.raises(ValueError, match='integer'):
        bank(tmp_path).episode(ref, 8, 4)


@pytest.mark.parametrize('change', [dict(name='unknown'), dict(cache_size=0),
    dict(train_num_series=True), dict(master_seed=-1), dict(extra=3), dict(backend='tempo')])
def test_invalid_wrapper_config(change):
    with pytest.raises(ValueError):
        bank_options(**change)


def test_resume_identity_excludes_cache_but_guards_source_numpy_blas(tmp_path, monkeypatch):
    original = bank(tmp_path)
    resized = bank(tmp_path, cache_size=3)
    assert original.digest == resized.digest
    source = deepcopy(original.manifest['generator_source'])
    source['core_files']['core.py'] = 'changed-source'
    monkeypatch.setattr(adapter, '_source_identity', lambda: source)
    assert bank(tmp_path).digest != original.digest
    monkeypatch.undo()
    monkeypatch.setattr(adapter.np, '__version__', 'changed-numpy')
    assert bank(tmp_path).digest != original.digest
    monkeypatch.undo()
    monkeypatch.setattr(adapter.np.__config__, 'CONFIG', {'BLAS': 'changed-version'})
    assert bank(tmp_path).digest != original.digest


def test_canonical_crop_and_validation_streams_match_exact_components(tmp_path):
    training = bank(tmp_path)
    seed, L, H = 29, 8, 4
    expected = component_rng(lineage(91, 'train', 0),
                             f'crop/exhaustive/L/{L}/H/{H}/schedule_seed/{seed}')
    sampler = ExhaustiveSampler(training, L, H, seed=seed, independent_first_updates=0)
    total = sampler.counts['chronos2_style']
    index = int(expected.permutation(total)[0])
    noise_seed = int(expected.integers(0, 2**63 - 1))
    sampler.batch(noise=.1)
    windows = training.inventory(L, H)['chronos2_style']['windows_per_trajectory']
    assert sampler.last_refs == [dict(family='chronos2_style', trajectory=index//windows,
                                     start=index%windows, noise_seed=noise_seed)]
    validation = bank(tmp_path, 'validation')
    for variable in (False, True):
        if variable:
            actual = LengthFixedValidation.create(validation, tmp_path/'length.json',
                [(L, H), (16, H)], 2, seed=seed)
            schedule_seed = _pair_seed(seed, (L, H))
            component = f'length-validation/L/{L}/H/{H}'
        else:
            actual = FixedValidation.create(validation, tmp_path/'fixed.json', L, H, 2, seed=seed)
            schedule_seed = seed
            component = f'fixed-validation/L/{L}/H/{H}'
        expected = component_rng(lineage(91, 'val', 0),
            f'crop/{component}/schedule_seed/{schedule_seed}')
        indices = expected.choice(total, size=2, replace=False)
        refs = []
        for index in indices:
            ref = dict(family='chronos2_style', trajectory=int(index)//windows,
                       start=int(index)%windows, noise_seed=int(expected.integers(0, 2**63-1)))
            if variable:
                ref.update(lookback=L, horizon=H)
            refs.append(ref)
        assert actual.refs[:2] == refs
    assert training.manifest['sampling_rng']['version'] == 'chronos2-style-crop-v1'
    assert training.manifest['generator_source']['shared_sampler_files']


def test_length_order_uses_separate_canonical_component(tmp_path):
    b = bank(tmp_path)
    sampler = LengthMixtureSampler(b, [(8, 4), (16, 4)], seed=19,
                                  independent_first_updates=0)
    expected = component_rng(lineage(91, 'train', 0),
        'crop/length-order/8-4,16-4/schedule_seed/19')
    order = expected.permutation(2).tolist()
    sampler.batch()
    assert sampler.order == order
    assert sampler.rng.bit_generator.state == expected.bit_generator.state
