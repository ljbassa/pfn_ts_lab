"""The indexed adapter preserves full trajectories and the legacy episode contract."""
from copy import deepcopy
import json
import random

import numpy as np
import pytest
import torch

from pfn_ts.synthetic.apollopfn_like import PriorConfig, generate
from pfn_ts.synthetic.apollopfn_corpus import (
    ApolloPFNCorpusBank, system_seed, validate_disjoint, validate_prior_selection)
from pfn_ts.synthetic.corpus import ExhaustiveSampler, FixedValidation
from pfn_ts.synthetic.lengths import LengthMixtureSampler, LengthFixedValidation
from pfn_ts.synthetic.mixed import MixedFixedValidation


def bank_options(**changes):
    return validate_prior_selection(dict(name='apollopfn_like', length=64, channels=4,
        nodes=12, base_seed=91, train_num_series=8, validation_num_series=8,
        cache_size=2, **changes))


def bank(tmp_path, split='train', **options):
    return ApolloPFNCorpusBank(tmp_path/split, prior=bank_options(**options), split=split)


def test_full_trajectory_crop_cache_and_exact_core(tmp_path, monkeypatch):
    import pfn_ts.synthetic.apollopfn_corpus as adapter
    calls = []
    original = adapter.generate
    def counted(cfg):
        calls.append(cfg.seed)
        return original(cfg)
    monkeypatch.setattr(adapter, 'generate', counted)
    b = bank(tmp_path)
    ref = dict(family='apollopfn_like', trajectory=3, start=2, noise_seed=17)
    a = b.episode(ref, 8, 4)
    c = b.episode(dict(ref, start=3), 16, 4)
    assert len(calls) == 1
    expected, _ = generate(PriorConfig(length=64, channels=4, nodes=12,
                                      seed=system_seed(91, 'train', 3)))
    np.testing.assert_array_equal(a.inputs.z_context.numpy(), expected[2:10])
    np.testing.assert_array_equal(c.target.numpy(), expected[19:23])
    assert not b.trajectory('apollopfn_like', 3).flags.writeable
    for i in (0, 1, 2):
        b.trajectory('apollopfn_like', i)
    assert len(b._cache) == 2
    np.testing.assert_array_equal(b.trajectory('apollopfn_like', 3), expected)
    assert calls.count(system_seed(91, 'train', 3)) == 2
    assert b.last_episode_metadata['episode_start'] == 3
    assert b.last_trajectory_metadata['selected_nodes']
    assert set(vars(a.inputs)) == {'z_context', 't_context', 't_query', 'time_features_context', 'time_features_query'}


def test_boundaries_noise_and_hourly_calendar_inherited(tmp_path):
    b = bank(tmp_path)
    ref = dict(family='apollopfn_like', trajectory=0, start=0, noise_seed=2)
    first = b.episode(ref, 60, 4, noise=.1)
    last = b.episode(dict(ref, start=52), 8, 4, noise=.1)
    expected = b.trajectory('apollopfn_like', 0).copy()
    # Existing observation noise is drawn over each complete crop, separately
    # from the full-system generator's private stream.
    expected *= np.random.default_rng(2).normal(1., .1, expected.shape).astype(np.float32)
    np.testing.assert_array_equal(first.inputs.z_context.numpy(), expected[:60])
    assert torch.equal(last.inputs.t_context, torch.arange(52, 60, dtype=torch.float64))
    assert torch.equal(last.inputs.t_query, torch.arange(60, 64, dtype=torch.float64))
    assert last.inputs.time_features_context.shape == (8, 14)
    with pytest.raises(ValueError, match='crosses trajectory'):
        b.episode(dict(ref, start=53), 8, 4)


def test_split_and_worker_order_independence_without_global_rng(tmp_path):
    a, v = bank(tmp_path), bank(tmp_path, 'validation')
    assert validate_disjoint(a, v)['disjoint']
    assert not set(a.system_seeds) & set(v.system_seeds)
    python_before, numpy_before, torch_before = random.getstate(), np.random.get_state(), torch.get_rng_state()
    xs = {i: a.trajectory('apollopfn_like', i).copy() for i in (4, 1, 3)}
    other = bank(tmp_path/'other')
    for i in (3, 4, 1):
        np.testing.assert_array_equal(xs[i], other.trajectory('apollopfn_like', i))
    assert random.getstate() == python_before
    assert np.random.get_state()[0] == numpy_before[0]
    np.testing.assert_array_equal(np.random.get_state()[1], numpy_before[1])
    assert np.random.get_state()[2:] == numpy_before[2:]
    assert torch.equal(torch_before, torch.get_rng_state())
    v.system_seeds = a.system_seeds
    with pytest.raises(ValueError, match='overlap'):
        validate_disjoint(a, v)


def test_single_family_balanced_schedule_and_exact_resume(tmp_path):
    a = bank(tmp_path)
    def sampler():
        return LengthMixtureSampler(a, [(8, 4), (16, 4), (24, 4), (32, 4)],
            stride=8, seed=22, independent_first_updates=0,
            channel_mix=[1, 2, 3, 4], shape_schedule='balanced_cartesian')
    s = sampler()
    for i in range(7):
        s.batch(global_update=i//4)
    state = deepcopy(s.state_dict())
    restored = sampler()
    restored.load_state_dict(state)
    for i in range(9):
        x, y = s.batch(global_update=2), restored.batch(global_update=2)
        assert s.last_refs == restored.last_refs
        assert torch.equal(x.inputs.z_context, y.inputs.z_context)
        assert torch.equal(x.target, y.target)
    report = s.exposure_report()
    assert set(report['families']) == {'apollopfn_like'}
    assert report['total_episodes'] == 16
    assert report['total_target_tasks'] == 40
    assert all(all(n == 1 for n in row.values())
               for row in report['microbatches_per_length_channel_count'].values())
    assert all(ref['family'] == 'apollopfn_like' for ref in s.last_refs)


@pytest.mark.parametrize('mode', ['fixed', 'mixed', 'length'])
def test_immutable_single_family_validation(tmp_path, mode):
    b = bank(tmp_path, 'validation')
    path = tmp_path/f'{mode}.json'
    if mode == 'fixed':
        make = lambda: FixedValidation.create(b, path, 8, 4, 2, stride=8)
    elif mode == 'mixed':
        make = lambda: MixedFixedValidation.create(b, path, 8, 4, 2, stride=8, channel_mix=[1, 4])
    else:
        make = lambda: LengthFixedValidation.create(b, path, [(8, 4), (32, 4)], 2,
                                                   stride=8, channel_mix=[1, 4])
    panel, again = make(), make()
    assert panel.digest == again.digest
    assert set(panel.manifest['family_counts']) == {'apollopfn_like'}
    for batch in panel.batches():
        assert batch.target.shape[-1] in (1, 4)


def test_diagnostic_metadata_is_persisted_without_extra_draws(tmp_path):
    path = tmp_path/'diagnostics/train.jsonl'
    b = ApolloPFNCorpusBank(tmp_path/'train', prior=bank_options(), split='train', diagnostics_path=path)
    x = b.trajectory('apollopfn_like', 0).copy()
    b.trajectory('apollopfn_like', 0)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]['root'] == 1 and len(rows[0]['selected_nodes']) == 4
    assert rows[0]['system_seed'] == system_seed(91, 'train', 0)
    again = ApolloPFNCorpusBank(tmp_path/'train', prior=bank_options(), split='train', diagnostics_path=path)
    np.testing.assert_array_equal(x, again.trajectory('apollopfn_like', 0))
    assert len(path.read_text().splitlines()) == 1
    b.episode(dict(family='apollopfn_like', trajectory=0, start=0,
                   noise_seed=17, channel_indices=[1, 3]), 8, 4, .1)
    episode = json.loads((path.parent/'train_episodes.jsonl').read_text())
    assert episode['selected_channels'] == [1, 3]
    assert episode['context_length'] == 8 and episode['prediction_length'] == 4
    assert episode['noise_seed'] == 17


@pytest.mark.parametrize('key,value', [('start', .5), ('start', True), ('trajectory', 1.5)])
def test_episode_integer_boundaries_are_not_silently_coerced(tmp_path, key, value):
    ref = dict(family='apollopfn_like', trajectory=0, start=0)
    ref[key] = value
    with pytest.raises(ValueError, match='integer'):
        bank(tmp_path).episode(ref, 8, 4)


@pytest.mark.parametrize('change', [dict(name='typo'), dict(nodes=4), dict(cache_size=0),
    dict(train_num_series=True), dict(base_seed=-1), dict(extra=3), dict(profile='official')])
def test_bad_wrapper_config(change):
    options = dict(name='apollopfn_like', channels=4, nodes=12)
    options.update(change)
    with pytest.raises(ValueError):
        validate_prior_selection(options)
