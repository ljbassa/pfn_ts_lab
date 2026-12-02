"""All-channel outage semantics, prefix invariance, and serialized continuation."""
import json

import numpy as np
import pytest

from pfn_ts.synthetic.global_hold import (advance_global_hold,
                                         validate_global_hold_config)


def test_all_channels_copy_actual_noisy_observation_and_release_normally():
    rng = np.random.default_rng(4)
    latent = np.arange(60, dtype=float).reshape(12, 5)
    observation = latent + rng.normal(size=latent.shape)
    original = observation.copy()
    result = advance_global_hold(observation, config=dict(enabled=True,
        duration_range=[3, 3], onset_probability=1.))
    np.testing.assert_array_equal(observation, original)
    assert not result['gate'][0]
    np.testing.assert_array_equal(np.flatnonzero(result['onset']), [1, 5, 9])
    np.testing.assert_array_equal(np.flatnonzero(result['release']), [4, 8])
    for event in result['events']:
        a, b = event['onset'], event['release']
        assert event['channels'] == list(range(5))
        np.testing.assert_array_equal(result['observed'][a:min(b, len(latent))],
            np.repeat(result['observed'][a-1:a], min(b, len(latent))-a, axis=0))
        if b < len(latent):
            assert not result['gate'][b] and not result['onset'][b]
            np.testing.assert_array_equal(result['observed'][b], observation[b])
    assert result['events'][-1]['release'] == 12  # Not clipped to chunk end.


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_chunked_json_continuation_matches_full_bitwise_and_pending_release(dtype):
    observed = np.random.default_rng(7).normal(size=(1000, 9)).astype(dtype)
    options = dict(seed=19, identity=dict(corpus='fixture', trajectory=3),
        config=dict(enabled=True, duration_range=[4, 64], onset_probability=.17))
    full = advance_global_hold(observed, **options)
    state = None
    pieces = []
    boundaries = [0, 1, 2, 5, 17, 43, 44, 85, 349, 350, 997, 1000]
    for start, end in zip(boundaries, boundaries[1:]):
        piece = advance_global_hold(observed[start:end], state=state, **options)
        pieces.append(piece)
        state = json.loads(json.dumps(piece['state'], allow_nan=False))
    for name in ('observed', 'gate', 'onset', 'release'):
        np.testing.assert_array_equal(np.concatenate([p[name] for p in pieces]), full[name])
    assert state == full['state']
    assert full['observed'].dtype == dtype
    # Same seed/identity replays the exact state as well as observations.
    assert advance_global_hold(observed, **options)['state'] == full['state']
    head = advance_global_hold(observed[:2], config=dict(enabled=True,
        onset_probability=1., duration_range=[64, 64]))
    assert head['events'][0]['target_release'] == 65
    tail = advance_global_hold(observed[2:70], config=dict(enabled=True,
        onset_probability=1., duration_range=[64, 64]),
        state=json.loads(json.dumps(head['state'])))
    np.testing.assert_array_equal(np.flatnonzero(tail['release']), [63])
    assert tail['onset'][64]  # Earliest next onset is the tick after release.


def test_schedule_ignores_values_and_channels_and_full_prefix_is_invariant():
    config = dict(enabled=True, duration_range=[4, 64], onset_probability=.2)
    original = np.random.default_rng(3).normal(size=(1200, 7))
    options = dict(seed=81, identity=dict(trajectory=2), config=config)
    full = advance_global_hold(original, **options)
    prefix = advance_global_hold(original[:117], **options)
    changed = advance_global_hold(np.full((1200, 3), 1e8), **options)
    for name in ('gate', 'onset', 'release'):
        np.testing.assert_array_equal(prefix[name], full[name][:117])
        np.testing.assert_array_equal(changed[name], full[name])
    np.testing.assert_array_equal(prefix['observed'], full['observed'][:117])
    assert [e['duration'] for e in prefix['events']] == [
        e['duration'] for e in full['events'] if e['onset'] < 117]
    assert all(4 <= e['duration'] <= 64 for e in full['events'])
    assert len({e['duration'] for e in full['events']}) > 10
    assert all(b['onset'] > a['release']
               for a, b in zip(full['events'], full['events'][1:]))


def test_opt_in_disabled_and_zero_probability_preserve_observations():
    observed = np.random.default_rng(13).normal(size=(100, 4))
    for config in (None, {}, dict(enabled=False),
                   dict(enabled=True, onset_probability=0.)):
        result = advance_global_hold(observed, config=config)
        np.testing.assert_array_equal(result['observed'], observed)
        assert not result['gate'].any() and result['events'] == []
    assert validate_global_hold_config()['duration_range'] == [4, 64]


@pytest.mark.parametrize('config', [[], {'extra': 1}, {'enabled': 1},
    {'duration_range': [4]}, {'duration_range': [0, 64]},
    {'duration_range': [65, 64]}, {'duration_range': [True, 64]},
    {'duration_range': [4., 64]}, {'onset_probability': float('nan')},
    {'onset_probability': -1}, {'onset_probability': 1.1},
    {'onset_probability': True}])
def test_bad_config_rejected(config):
    with pytest.raises(ValueError):
        validate_global_hold_config(config)


def test_continuation_rejects_changed_identity_or_settings():
    observed = np.zeros((10, 3))
    config = dict(enabled=True)
    state = advance_global_hold(observed, seed=4, identity='trajectory0',
                                config=config)['state']
    with pytest.raises(ValueError, match='another trajectory/config'):
        advance_global_hold(observed, seed=4, identity='trajectory1',
                            config=config, state=state)
    with pytest.raises(ValueError, match='another trajectory/config'):
        advance_global_hold(observed, seed=4, identity='trajectory0',
            config=dict(config, duration_range=[1, 1]), state=state)
