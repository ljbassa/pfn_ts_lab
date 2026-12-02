"""Event semantics, full-trajectory application, and legacy crop pairing."""
import numpy as np
import pytest
import torch

from pfn_ts.synthetic.corpus import CorpusBank, ExhaustiveSampler
from pfn_ts.synthetic.events import apply_events, event_episode_stats, keyed_rng, validate_event_config
from pfn_ts.synthetic.mixed import MixedChannelSampler
from test_fresh_corpus import fixture_bank


def config(**updates):
    return validate_event_config(dict(enabled=True, **updates))


def trajectory():
    x = np.arange(400, dtype=np.float32)
    return np.stack((np.sin(x / 10), x / 50, np.cos(x / 7)), axis=1)


def sample(family, seed=3, **updates):
    base = trajectory()
    result, meta = apply_events(base, config(**updates), np.random.default_rng(seed), forced_family=family)
    return base, result, meta


def test_disabled_preserves_identity_and_source():
    base = trajectory()
    saved = base.copy()
    output, meta = apply_events(base, None, np.random.default_rng(0))
    assert np.array_equal(base, saved) and np.array_equal(output, saved)
    assert not np.shares_memory(base, output) and meta['family'] == 'clean'


@pytest.mark.parametrize('family', ['transient_shock', 'permanent_shift',
                                     'amplitude_suppression', 'observed_hold'])
def test_prefix_unselected_channels_and_source_preserved(family):
    base, out, meta = sample(family, channel_group_probabilities={'single': 1., 'subset': 0., 'all': 0.})
    assert np.array_equal(out[:meta['start']], base[:meta['start']])
    unselected = [c for c in range(base.shape[1]) if c not in meta['channels']]
    assert np.array_equal(out[:, unselected], base[:, unselected])
    assert np.array_equal(base, trajectory())


def test_shock_decays_and_permanent_shift_never_recovers():
    base, out, m = sample('transient_shock')
    a, c = m['start'], m['channels'][0]
    first, later = out[a, c]-base[a, c], out[a+8, c]-base[a+8, c]
    assert np.sign(first) == np.sign(m['amplitudes'][0])
    assert np.isclose(later/first, np.exp(-8/m['tau']), rtol=1e-4)
    base, out, m = sample('permanent_shift')
    c = m['channels'][0]
    assert m['end'] is None and m['persistent']
    assert np.isclose(out[-1, c]-base[-1, c], m['amplitudes'][0], rtol=1e-4)


def test_suppression_release_returns_current_phase_and_censored_metadata():
    # Search seeds for both natural release and right censoring without altering RNG logic.
    found = set()
    for seed in range(500):
        base, out, m = sample('amplitude_suppression', seed)
        c = m['channels'][0]
        if m['right_censored']:
            assert m['end'] > len(base)
            found.add('censored')
        else:
            assert m['end'] <= len(base)
            if m['end'] < len(base):
                assert out[m['end'], c] == base[m['end'], c]
                assert np.array_equal(out[m['end']:, c], base[m['end']:, c])
                found.add('release')
        if len(found) == 2:
            break
    assert len(found) == 2


def test_hold_future_labels_before_and_after_release_and_through_horizon():
    for seed in range(500):
        base, out, m = sample('observed_hold', seed)
        if m['end'] + 2 < len(base) and m['duration'] >= 8:
            a, b = m['start'], m['end']
            c = m['channels'][0]
            assert np.all(out[a:b, c] == base[a-1, c])
            origin = b-3
            target = out[origin:b+2, c]
            assert np.all(target[:3] == base[a-1, c])
            assert np.array_equal(target[3:], base[b:b+2, c])
            assert np.all(out[a:a+4, c] == base[a-1, c])
            stats = event_episode_stats(m, out[a-1:b+2], a-1, origin-(a-1), 5)
            assert stats['release_in_horizon'] and stats['active_at_context_end']
            break
    else:
        pytest.fail('No bounded hold fixture found')


def test_too_short_explicit_and_seeded_channel_group():
    with pytest.raises(ValueError, match='prefix_steps'):
        apply_events(np.zeros((64, 1), np.float32), config(), np.random.default_rng(2))
    for C in (1, 2, 3):
        out, meta = apply_events(np.ones((100, C), np.float32), config(),
                                 np.random.default_rng(2), forced_family='observed_hold')
        assert out.shape == (100, C) and 1 <= len(meta['channels']) <= C


def test_validation_attempt_changes_event_rng_but_not_base_noise():
    cfg = config(seed=12)
    ref = dict(family='correlated', trajectory=2, start=30, noise_seed=42)
    def draw(attempt, component):
        return keyed_rng(cfg, 'corpus', dict(ref, event_attempt=attempt), 96, 24,
                         component=component).random(8)
    assert np.array_equal(draw(0, 'event'), draw(0, 'event'))
    assert not np.array_equal(draw(0, 'event'), draw(1, 'event'))
    assert np.array_equal(draw(0, 'outside_noise'), draw(1, 'outside_noise'))


def test_full_corpus_event_pairing_noise_and_sampler_rng(tmp_path):
    original = fixture_bank(tmp_path, 'event_train', length=160, channels=20,
                            correlated_count=3, independent_count=61)
    augmented = CorpusBank(original.root, allow_smoke=True, events={'enabled': True, 'seed': 12})
    plain = ExhaustiveSampler(original, 40, 30, stride=1, seed=19, independent_first_updates=0)
    event_sampler = ExhaustiveSampler(augmented, 40, 30, stride=1, seed=19, independent_first_updates=0)
    for step in range(6):
        before, changed = plain.batch(1, step, noise=.2), event_sampler.batch(1, step, noise=.2)
        assert plain.last_refs == event_sampler.last_refs
        assert torch.equal(before.inputs.t_context, changed.inputs.t_context)
        assert torch.equal(before.inputs.time_features_context, changed.inputs.time_features_context)
        ref = plain.last_refs[0]
        # Forced clean proves the full-trajectory route preserves the legacy crop.
        clean = augmented.episode(dict(ref, event_family='clean'), 40, 30, noise=.2)
        assert torch.equal(before.inputs.z_context[0], clean.inputs.z_context)
        assert torch.equal(before.target[0], clean.target)
        a = augmented.episode(ref, 40, 30, noise=.2)
        m = augmented.last_event_metadata.copy()
        b = augmented.episode(ref, 40, 30, noise=.2)
        assert torch.equal(a.inputs.z_context, b.inputs.z_context)
        assert torch.equal(a.target, b.target) and m == augmented.last_event_metadata
    assert augmented.event_statistics()['episodes'] == 24


def test_mixed_channel_events_target_actual_selected_width(tmp_path):
    original = fixture_bank(tmp_path, 'mixed_event_train', length=160, channels=20,
                            correlated_count=3, independent_count=61)
    cfg = {'enabled': True, 'seed': 12,
           'family_probabilities': {'clean': 0., 'transient_shock': 0.,
                                    'permanent_shift': 0., 'amplitude_suppression': 0.,
                                    'observed_hold': 1.},
           'channel_group_probabilities': {'single': 1., 'subset': 0., 'all': 0.}}
    augmented = CorpusBank(original.root, allow_smoke=True, events=cfg)
    plain = MixedChannelSampler(original, 40, 30, stride=1, seed=19, independent_first_updates=0,
                                channel_mix=[7, 16], externally_scheduled=True)
    treated = MixedChannelSampler(augmented, 40, 30, stride=1, seed=19, independent_first_updates=0,
                                  channel_mix=[7, 16], externally_scheduled=True)
    for step in range(4):
        plain.batch(1, step, noise=.2, channels=7)
        result = treated.batch(1, step, noise=.2, channels=7)
        assert plain.last_refs == treated.last_refs
        meta = augmented.last_event_metadata
        assert len(meta['channels']) == 1
        assert set(meta['channels']).issubset(treated.last_refs[0]['channel_indices'])
        assert augmented.last_event_stats['channels'] == result.target.shape[-1] == 7
        assert augmented.last_event_stats['event_channels'] == 1
    assert augmented.event_statistics()['channels'] == 4*7
