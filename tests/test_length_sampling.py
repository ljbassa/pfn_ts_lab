"""Variable-length shape balance, exact noisy resume, and validation weighting."""
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from test_fresh_corpus import fixture_bank
from pfn_ts.data.episodes import EpisodeBatch, ForecastInputs
from pfn_ts.synthetic.lengths import LengthFixedValidation, LengthMixtureSampler, resolve_length_pairs
from pfn_ts.synthetic.validation import synthetic_metrics


PAIRS = [(4, 3), (8, 3), (4, 6)]


@pytest.fixture
def bank(tmp_path):
    return fixture_bank(tmp_path, 'length_train', channels=20, independent_count=61, length=16)


def _same_tree(actual, expected):
    if isinstance(expected, torch.Tensor):
        assert torch.equal(actual, expected)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _same_tree(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            _same_tree(a, b)
    else:
        assert actual == expected


def test_requested_presets_materialize_real_lengths_and_balanced_cycles(tmp_path):
    bank = fixture_bank(tmp_path, 'requested_lengths', channels=20,
                        correlated_count=2, independent_count=41, length=864)
    pairs = resolve_length_pairs({'length_mode': 'both'})
    assert pairs == [(96, 96), (96, 192), (96, 336), (256, 96), (672, 192)]
    sampler = LengthMixtureSampler(bank, pairs, seed=12)
    tasks = values = 0
    for _ in range(2):
        cycle = []
        for update in range(len(pairs)):
            batch = sampler.batch(2, update, noise=0.1)
            L, H = batch.inputs.z_context.shape[1], batch.target.shape[1]
            cycle.append((L, H))
            assert batch.inputs.z_context.shape == (2, L, 20)
            assert batch.target.shape == (2, H, 20)
            assert all((ref['lookback'], ref['horizon']) == (L, H) for ref in sampler.last_refs)
            tasks += 40
            values += H * 40
        assert set(cycle) == set(pairs)
    report = sampler.exposure_report()
    assert report['microbatches_per_length_pair'] == {f'{L}-{H}': 2 for L, H in pairs}
    assert report['episodes_per_length_pair'] == {f'{L}-{H}': 4 for L, H in pairs}
    assert report['total_episodes'] == 20
    assert report['total_target_tasks'] == tasks
    assert report['total_target_values'] == values
    assert report['source_corpus_unchanged']
    assert sum(f['target_values'] for f in report['families'].values()) == values


@pytest.mark.parametrize('channel_mix', [None, [5, 20]])
@pytest.mark.parametrize('curriculum', [None, 0, 2])
def test_noisy_midcycle_resume_restores_all_cursors_refs_and_exposure(bank, tmp_path, channel_mix, curriculum):
    sampler = LengthMixtureSampler(bank, PAIRS, stride=2, seed=41,
                                    independent_first_updates=curriculum, channel_mix=channel_mix)
    sampler.batch(2, 0, noise=0.2)
    sampler.batch(1, 1, noise=0.2)
    checkpoint = tmp_path / 'length_cursor.pt'
    torch.save(sampler.state_dict(), checkpoint)
    state = torch.load(checkpoint, weights_only=True)
    resumed = LengthMixtureSampler(bank, PAIRS, stride=2, seed=999,
                                    independent_first_updates=curriculum, channel_mix=channel_mix)
    resumed.load_state_dict(state)
    _same_tree(resumed.state_dict(), sampler.state_dict())
    assert resumed.last_refs == sampler.last_refs
    torch_rng = torch.random.get_rng_state().clone()
    numpy_rng = np.random.get_state()
    for update in range(2, 17):
        a = sampler.batch(2, update, noise=0.2)
        b = resumed.batch(2, update, noise=0.2)
        assert sampler.last_refs == resumed.last_refs
        assert torch.equal(a.inputs.z_context, b.inputs.z_context)
        assert torch.equal(a.target, b.target)
    _same_tree(resumed.state_dict(), sampler.state_dict())
    assert resumed.exposure_report() == sampler.exposure_report()
    assert torch.equal(torch_rng, torch.random.get_rng_state())
    np.testing.assert_array_equal(numpy_rng[1], np.random.get_state()[1])
    assert numpy_rng[2:] == np.random.get_state()[2:]
    report = sampler.exposure_report()
    assert report['total_episodes'] == 33
    for family, entry in report['families'].items():
        assert entry['actual_visited_base_rows'] <= bank.manifest['families'][family]['original_rows']
        if channel_mix:
            assert entry['unique_source_windows'] + entry['repeated_source_window_draws'] == entry['episodes']
        else:
            assert entry['unique_episodes'] + entry['duplicate_exposures'] == entry['episodes']
    with pytest.raises(ValueError, match='resume changed'):
        LengthMixtureSampler(bank, PAIRS[::-1], stride=2, channel_mix=channel_mix).load_state_dict(state)


def test_channel_counts_balance_independently_within_every_length(bank):
    sampler = LengthMixtureSampler(bank, PAIRS, seed=9, channel_mix=[5, 20])
    observed = {pair: [] for pair in PAIRS}
    tasks = values = 0
    for update in range(12):
        batch = sampler.batch(1, update)
        pair = (batch.inputs.z_context.shape[1], batch.target.shape[1])
        C = batch.target.shape[-1]
        observed[pair].append(C)
        tasks += C
        values += pair[1] * C
    assert all(sorted(sizes) == [5, 5, 20, 20] for sizes in observed.values())
    report = sampler.exposure_report()
    assert report['microbatches_per_channel_count'] == {'5': 6, '20': 6}
    assert report['total_target_tasks'] == tasks
    assert report['total_target_values'] == values


def test_invalid_batches_do_not_advance_schedule_and_short_corpus_fails(bank):
    sampler = LengthMixtureSampler(bank, PAIRS)
    initial = deepcopy(sampler.state_dict())
    for kwargs in [dict(batch_size=0), dict(batch_size=True), dict(noise=float('nan')), dict(noise=-1)]:
        with pytest.raises(ValueError):
            sampler.batch(**kwargs)
        _same_tree(sampler.state_dict(), initial)
    with pytest.raises(ValueError, match='fit entirely'):
        LengthMixtureSampler(bank, [(12, 5)])


@pytest.mark.parametrize('channel_mix', [None, [5, 20]])
def test_fixed_length_validation_is_immutable_reproducible_and_shape_separated(tmp_path, channel_mix):
    bank = fixture_bank(tmp_path, 'length_validation', seed=82, purpose='validation',
                        channels=20, independent_count=61, length=16)
    path = tmp_path / 'length_fixed.json'
    opts = dict(num_episodes=4, seed=17, stride=1, noise=0.2, channel_mix=channel_mix)
    fixed = LengthFixedValidation.create(bank, path, PAIRS, **opts)
    original = path.read_bytes()
    assert LengthFixedValidation.create(bank, path, PAIRS, **opts).digest == fixed.digest
    assert LengthFixedValidation(bank, path).refs == fixed.refs
    n = 4 * len(PAIRS) * len(channel_mix or [20])
    assert len(fixed.refs) == fixed.manifest['total_num_episodes'] == n
    assert fixed.manifest['episodes_per_length_pair'] == {f'{L}-{H}': n // len(PAIRS) for L, H in PAIRS}
    torch_rng = torch.random.get_rng_state().clone()
    numpy_rng = np.random.get_state()
    first, second = list(fixed.batches()), list(fixed.batches())
    for ref, a, b in zip(fixed.refs, first, second):
        assert torch.equal(a.inputs.z_context, b.inputs.z_context)
        assert torch.equal(a.target, b.target)
        full = bank.batch([ref], ref['lookback'], ref['horizon'], noise=0.2)
        if channel_mix:
            indices = ref['channel_indices']
            assert torch.equal(a.inputs.z_context, full.inputs.z_context[:, :, indices])
            assert torch.equal(a.target, full.target[:, :, indices])
        else:
            assert torch.equal(a.target, full.target)
    assert torch.equal(torch_rng, torch.random.get_rng_state())
    np.testing.assert_array_equal(numpy_rng[1], np.random.get_state()[1])
    assert numpy_rng[2:] == np.random.get_state()[2:]
    grouped = list(fixed.iter_batches(batch_size=3))
    assert sum(batch.target.shape[0] for batch, _ in grouped) == n
    assert all(len(families) == batch.target.shape[0] for batch, families in grouped)
    assert all(batch.target.shape[0] <= 3 for batch, _ in grouped)
    for changed in [dict(seed=18), dict(noise=0.1), dict(num_episodes=3)]:
        with pytest.raises(ValueError, match='Immutable'):
            LengthFixedValidation.create(bank, path, PAIRS, **{**opts, **changed})
        assert path.read_bytes() == original
    with pytest.raises(ValueError, match='Immutable'):
        LengthFixedValidation.create(bank, path, PAIRS[::-1], **opts)
    manifest = json.loads(original)
    manifest['episodes'][0]['lookback'] = 15
    broken = tmp_path / 'broken.json'
    broken.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='group count'):
        LengthFixedValidation(bank, broken)


def test_validation_macro_weights_length_and_channel_groups():
    class ZeroPrediction(nn.Module):
        cfg = {'module': {'context_std_eps': 1e-3}}

        def forward(self, inputs):
            return inputs.z_context.new_zeros((1, inputs.t_query.shape[1], inputs.z_context.shape[-1]))

    def batch(L, H, C, target):
        context = torch.tensor([-1., 1.] * (L // 2)).reshape(1, L, 1).expand(1, L, C)
        inputs = ForecastInputs(context, torch.arange(L)[None], torch.arange(L, L + H)[None])
        return EpisodeBatch(inputs, torch.full((1, H, C), float(target)), torch.tensor([L]))

    batches = [batch(2, 1, 1, 1), batch(2, 1, 1, 1), batch(2, 1, 4, 2),
               batch(4, 3, 1, 3), batch(4, 3, 4, 4)]
    manifest = {'length_pairs': [[2, 1], [4, 3]], 'channel_mix': [1, 4],
                'episodes': [{'family': 'independent'}] * len(batches)}
    fixed = SimpleNamespace(manifest=manifest, digest='fixture', batches=lambda batch_size: iter(batches))
    model = ZeroPrediction().train()
    metrics = synthetic_metrics(model, fixed, 'cpu')
    assert metrics['overall'] == 7.5
    assert metrics['lengths'] == {'2-1': 2.5, '4-3': 12.5}
    assert metrics['length_episode_counts'] == {'2-1': 3, '4-3': 2}
    assert metrics['channels'] == {'1': 5., '4': 10.}
    assert metrics['length_channels'] == {'2-1': {'1': 1., '4': 4.}, '4-3': {'1': 9., '4': 16.}}
    assert model.training
    # Fixed-C variable lengths also receive equal weights even with unequal
    # episode counts, preserving the short-context/long-horizon objective.
    manifest['channel_mix'] = []
    selected = [batches[0], batches[1], batches[3]]
    manifest['episodes'] = manifest['episodes'][:3]
    fixed.batches = lambda batch_size: iter(selected)
    metrics = synthetic_metrics(model, fixed, 'cpu')
    assert metrics['overall'] == 5.
    assert metrics['lengths'] == {'2-1': 1., '4-3': 9.}
