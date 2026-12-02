"""CPU fixtures for mixed channel schedules, paired validation, and exact resume."""
from copy import deepcopy
import json

import numpy as np
import pytest
import torch

from pfn_ts.synthetic.corpus import ExhaustiveSampler, FixedValidation, validate_disjoint
from pfn_ts.synthetic.mixed import MixedChannelSampler, MixedFixedValidation
from test_fresh_corpus import fixture_bank


MIX = [10, 20, 40, 80, 160]


@pytest.fixture
def mixed_bank(tmp_path):
    return fixture_bank(tmp_path, 'mixed_train', length=12, channels=160)


def _sampler(bank, *, seed=19, curriculum=0):
    return MixedChannelSampler(bank, 4, 3, stride=1, seed=seed,
                               independent_first_updates=curriculum, channel_mix=MIX)


def _assert_selected(batch, full, refs):
    for row, ref in enumerate(refs):
        selected = ref['channel_indices']
        assert selected == sorted(set(selected))
        assert len(selected) == ref['channels'] == batch.target.shape[-1]
        assert torch.equal(batch.inputs.z_context[row], full.inputs.z_context[row][:, selected])
        assert torch.equal(batch.target[row], full.target[row][:, selected])
    assert torch.equal(batch.inputs.t_context, full.inputs.t_context)
    assert torch.equal(batch.inputs.t_query, full.inputs.t_query)
    assert torch.equal(batch.origins, full.origins)


def test_balanced_cycles_select_identical_context_target_columns_without_source_changes(mixed_bank):
    sampler = _sampler(mixed_bank)
    reference = ExhaustiveSampler(mixed_bank, 4, 3, stride=1, seed=19, independent_first_updates=0)
    torch_rng = torch.random.get_rng_state().clone()
    numpy_rng = np.random.get_state()
    source = mixed_bank.trajectory('correlated', 0).copy()
    widths = []
    tasks = 0
    for update in range(15):
        batch = sampler.batch(2, update, noise=0.1)
        full = reference.batch(2, update, noise=0.1)
        _assert_selected(batch, full, sampler.last_refs)
        assert [{key: value for key, value in ref.items() if key not in ('channels', 'channel_indices')}
                for ref in sampler.last_refs] == reference.last_refs
        width = batch.target.shape[-1]
        widths.append(width)
        tasks += 2 * width
        assert batch.inputs.z_context.shape == (2, 4, width)
        assert batch.target.shape == (2, 3, width)
        if width < 160:
            assert sampler.last_refs[0]['channel_indices'] != sampler.last_refs[1]['channel_indices']
    for start in range(0, len(widths), len(MIX)):
        assert sorted(widths[start:start + len(MIX)]) == MIX
    report = sampler.exposure_report()
    assert report['total_episodes'] == 30
    assert report['total_target_tasks'] == tasks == 6 * sum(MIX)
    assert report['total_target_values'] == 3 * tasks
    assert report['microbatches_per_channel_count'] == {str(c): 3 for c in MIX}
    assert report['episodes_per_channel_count'] == {str(c): 6 for c in MIX}
    assert sum(entry['target_values'] for entry in report['families'].values()) == 3 * tasks
    assert not report['all_source_channels_per_episode']
    assert 'all_targets_per_episode' not in report
    np.testing.assert_array_equal(source, mixed_bank.trajectory('correlated', 0))
    assert torch.equal(torch_rng, torch.random.get_rng_state())
    assert numpy_rng[0] == np.random.get_state()[0]
    np.testing.assert_array_equal(numpy_rng[1], np.random.get_state()[1])
    assert numpy_rng[2:] == np.random.get_state()[2:]


@pytest.mark.parametrize('curriculum', [None, 0, 2])
def test_mixed_sampler_torch_checkpoint_resumes_schedule_subsets_noise_and_exposure(
        mixed_bank, tmp_path, curriculum):
    sampler = _sampler(mixed_bank, curriculum=curriculum)
    for update in range(3):
        sampler.batch(2, update)
    path = tmp_path/'mixed_sampler.pt'
    torch.save(sampler.state_dict(), path)
    state = torch.load(path, weights_only=True)
    resumed = _sampler(mixed_bank, seed=9876, curriculum=curriculum)
    resumed.load_state_dict(state)
    assert resumed.last_refs == sampler.last_refs
    for update in range(3, 14):
        batch_size = 1 + update % 3
        expected = sampler.batch(batch_size, update, noise=0.2)
        actual = resumed.batch(batch_size, update, noise=0.2)
        assert resumed.last_refs == sampler.last_refs
        assert torch.equal(expected.inputs.z_context, actual.inputs.z_context)
        assert torch.equal(expected.target, actual.target)
        assert torch.equal(expected.origins, actual.origins)
        assert sampler.exposure_report() == resumed.exposure_report()
    incompatible = MixedChannelSampler(mixed_bank, 4, 3, stride=1, channel_mix=[20, 40])
    with pytest.raises(ValueError, match='channel_mix'):
        incompatible.load_state_dict(state)


def test_mixed_sampler_snapshot_is_not_mutated_by_subsequent_batches(mixed_bank):
    sampler = _sampler(mixed_bank)
    sampler.batch(2)
    state = sampler.state_dict()
    refs, seen = deepcopy(state['last_refs']), state['independent_rows_seen'].clone()
    counts = deepcopy(state['episode_counts'])
    for _ in range(9):
        sampler.batch(3)
    assert state['last_refs'] == refs and state['episode_counts'] == counts
    assert torch.equal(state['independent_rows_seen'], seen)
    restored = _sampler(mixed_bank)
    restored.load_state_dict(state)
    assert restored.exposure_report()['total_episodes'] == 2


def test_independent_exposure_counts_selected_base_rows_not_whole_source_groups(mixed_bank):
    sampler = _sampler(mixed_bank, curriculum=None)
    # Find a seeded first microbatch with fewer than the full source channels.
    for seed in range(20):
        sampler = _sampler(mixed_bank, seed=seed, curriculum=None)
        batch = sampler.batch(1, 0, noise=0)
        if batch.target.shape[-1] < 160:
            break
    ref = sampler.last_refs[0]
    assert ref['family'] == 'independent' and ref['channels'] < 160
    exposure = sampler.exposure_report()['families']['independent']
    assert exposure['actual_visited_base_rows'] == ref['channels']
    assert exposure['target_tasks'] == ref['channels']
    assert exposure['target_values'] == 3 * ref['channels']


def test_fixed_validation_pairs_base_windows_and_noise_across_sizes(mixed_bank, tmp_path):
    bank = fixture_bank(tmp_path, 'mixed_validation', seed=82, purpose='validation', length=12)
    assert validate_disjoint(mixed_bank, bank)['disjoint']
    fixed = MixedFixedValidation.create(bank, tmp_path/'mixed_fixed.json', 4, 3,
                                        num_episodes=6, seed=91, stride=1, noise=0.15, channel_mix=MIX)
    ordinary = FixedValidation.create(bank, tmp_path/'ordinary_fixed.json', 4, 3,
                                      num_episodes=6, seed=91, stride=1, noise=0.15)
    assert len(fixed.refs) == fixed.manifest['total_num_episodes'] == 30
    assert fixed.manifest['episodes_per_channel_count'] == 6
    assert fixed.manifest['family_counts_per_channel_count'] == {
        str(c): ordinary.manifest['family_counts'] for c in MIX}
    torch_rng = torch.random.get_rng_state().clone()
    numpy_rng = np.random.get_state()
    first, second = list(fixed.batches()), list(fixed.batches())
    for i, (batch, duplicate) in enumerate(zip(first, second)):
        ref = fixed.refs[i]
        base_ref = ordinary.refs[ref['paired_episode']]
        assert {key: ref[key] for key in base_ref} == base_ref
        full = bank.batch([base_ref], 4, 3, noise=0.15)
        _assert_selected(batch, full, [ref])
        assert torch.equal(batch.inputs.z_context, duplicate.inputs.z_context)
        assert torch.equal(batch.target, duplicate.target)
        if i >= 6:
            smaller = fixed.refs[i - 6]
            assert set(smaller['channel_indices']) < set(ref['channel_indices'])
    assert torch.equal(torch_rng, torch.random.get_rng_state())
    assert numpy_rng[0] == np.random.get_state()[0]
    np.testing.assert_array_equal(numpy_rng[1], np.random.get_state()[1])
    assert numpy_rng[2:] == np.random.get_state()[2:]
    for (batch, families), expected, ref in zip(fixed.iter_batches(), first, fixed.refs):
        assert families == [ref['family']]
        assert torch.equal(batch.target, expected.target)
    with pytest.raises(ValueError, match='batch_size=1'):
        list(fixed.batches(batch_size=2))


def test_mixed_fixed_manifest_is_immutable_and_reload_keeps_subsets(tmp_path):
    bank = fixture_bank(tmp_path, 'validation', seed=15, purpose='validation', length=12)
    path = tmp_path/'fixed.json'
    opts = dict(num_episodes=4, seed=77, stride=1, noise=0.1, channel_mix=MIX)
    fixed = MixedFixedValidation.create(bank, path, 4, 3, **opts)
    before = path.read_bytes()
    assert MixedFixedValidation.create(bank, path, 4, 3, **opts).digest == fixed.digest
    loaded = MixedFixedValidation(bank, path)
    assert loaded.refs == fixed.refs
    for changed in [dict(seed=78), dict(noise=0.2), dict(channel_mix=[10, 20, 40]), dict(num_episodes=5)]:
        with pytest.raises(ValueError, match='Immutable'):
            MixedFixedValidation.create(bank, path, 4, 3, **{**opts, **changed})
        assert path.read_bytes() == before
    manifest = json.loads(before)
    manifest['episodes'][0]['channel_indices'][1] = manifest['episodes'][0]['channel_indices'][0]
    broken = tmp_path/'broken.json'
    broken.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='channel indices'):
        MixedFixedValidation(bank, broken)


def test_single_channel_count_supports_specialization_resume_and_validation(mixed_bank, tmp_path):
    sampler = MixedChannelSampler(mixed_bank, 4, 3, stride=1, seed=19, channel_mix=[7])
    assert sampler.batch(noise=0.1).target.shape == (1, 3, 7)
    resumed = MixedChannelSampler(mixed_bank, 4, 3, stride=1, seed=19, channel_mix=[7])
    resumed.load_state_dict(sampler.state_dict())
    expected = sampler.batch(noise=0.1)
    actual = resumed.batch(noise=0.1)
    assert torch.equal(actual.target, expected.target)
    assert torch.equal(actual.inputs.z_context, expected.inputs.z_context)
    bank = fixture_bank(tmp_path, 'single_validation', seed=82, purpose='validation', length=12)
    fixed = MixedFixedValidation.create(bank, tmp_path/'single_fixed.json', 4, 3,
                                       num_episodes=4, seed=91, stride=1, channel_mix=[7])
    assert len(fixed.refs) == 4
    assert all(batch.target.shape == (1, 3, 7) for batch in fixed.batches())


@pytest.mark.parametrize('mix', [[], [20, 20], [0, 20], [20, 161], [True, 20], [10.0, 20]])
def test_invalid_channel_mixtures_fail_before_sampling(mixed_bank, mix):
    with pytest.raises(ValueError, match='channel_mix'):
        MixedChannelSampler(mixed_bank, 4, 3, channel_mix=mix)
