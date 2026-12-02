"""The opt-in pool preserves canonical v2 mechanics and pairs both arms."""
from collections import Counter
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
import torch

from pfn_ts.synthetic.conditional_v2 import Mechanism, SystemMechanism, advance_system
from pfn_ts.synthetic.corpus import import_arrow
from pfn_ts.data.episodes import collate_episodes
from pfn_ts.synthetic.mixed import _select_channels
from pfn_ts.synthetic.narrow_shift import (NarrowWitnessedShiftCorpusBank,
    validate_narrow_shift_config, witnessed_shift_crop)
from test_fresh_corpus import write_arrow


def system(channels=7):
    return SystemMechanism('narrow-test', Mechanism(4., 8, .6, .2),
        'permanent_shift', 0, 1, (2, 3), 1, 0., 1.,
        (0., .5, -1.25, .75)+(0.,)*(channels-4), 2., .25,
        (0.,)*channels, (1.,)*channels, (0, 0), 'train')


def base():
    clock = np.arange(512)
    values = np.zeros((512, 7), dtype=np.float32)
    values[:, 1:] = np.sin(2*np.pi*clock[:, None]/24)
    values[[100, 190, 350, 440], 0] = 10.
    return values


@pytest.fixture
def paired_banks(tmp_path):
    z = np.pad(base(), ((0, 0), (0, 13)))
    c, i = tmp_path/'c.arrow', tmp_path/'i.arrow'
    write_arrow(c, [(z+1e-4*j).T.reshape(-1) for j in range(3)])
    write_arrow(i, [z[:, j%7]+1e-5*j for j in range(61)])
    path = import_arrow([c], [i], tmp_path/'bank', origin='test_fixture',
        namespace='narrow-fixture', recipe={'explicit_test_fixture':True},
        purpose='train', length=512, channels=20, smoke=True)
    config = dict(family='permanent_shift', tau_range=[2., 8.],
        delay_range=[4, 16], burnin_steps=64, seed=91)
    banks = []
    for mode in ('event', 'carrier_only'):
        bank = NarrowWitnessedShiftCorpusBank(path, allow_smoke=True,
            conditional_events=config, narrow_shift={'enabled':True, 'render_mode':mode})
        bank.system = lambda ref: system(20)
        banks.append(bank)
    return banks


def test_admission_requires_past_response_and_observed_future_cause():
    s = system()
    rendered = advance_system(base(), s)
    active = witnessed_shift_crop(rendered, s, 96, 96, 96)
    assert active['accepted'] and active['family'] == 'permanent_shift'
    assert active['future_cause_fully_in_context']
    assert active['visible_past_witness_count'] == 1
    # The next future event is caused by a driver impulse AFTER the cut.
    unseen = witnessed_shift_crop(rendered, s, 86, 96, 96)
    assert not unseen['accepted'] and unseen['unseen_future_cause_count'] == 1
    # A visible pending event with no previous response remains inadmissible.
    cold = witnessed_shift_crop(rendered, s, 6, 96, 96)
    assert not cold['accepted'] and cold['visible_past_witness_count'] == 0
    clean = witnessed_shift_crop(rendered, s, 144, 96, 96)
    assert clean['accepted'] and clean['family'] == 'clean'


def test_quiet_retains_historical_shift_but_has_no_increment_mask(paired_banks):
    bank, _ = paired_banks
    ref = dict(family='correlated', trajectory=0, start=144,
        channel_indices=list(range(7)), v2_sampling='explicit', event_family='clean')
    batch = bank.episode(ref, 96, 96)
    meta = bank.last_event_metadata
    rendered, _ = bank.rendered_trajectory(meta['accepted_crop'])
    assert np.any(rendered['effect'][240:336] != 0)
    assert not np.asarray(meta['narrow_shift']['event_region_mask']).any()
    np.testing.assert_array_equal(batch.target, rendered['observed'][240:336].astype(np.float32))


def test_control_pairs_crop_carrier_noise_and_calendars(paired_banks):
    event, control = paired_banks
    ref = dict(family='correlated', trajectory=0, start=96,
        channel_indices=list(range(7)), v2_sampling='explicit', event_family='permanent_shift')
    a, b = event.episode(ref, 96, 96, .1), control.episode(ref, 96, 96, .1)
    am, bm = event.last_event_metadata, control.last_event_metadata
    assert am['accepted_crop'] == bm['accepted_crop']
    assert am['system'] == bm['system'] and am['clean_base_sha256'] == bm['clean_base_sha256']
    assert am['narrow_shift']['admission'] == bm['narrow_shift']['admission']
    assert am['narrow_shift']['event_region_mask'] == bm['narrow_shift']['event_region_mask']
    rendered, _ = event.rendered_trajectory(am['accepted_crop'], .1)
    expected = (rendered['observed']-rendered['effect'])[96:288].astype(np.float32)
    np.testing.assert_array_equal(b.inputs.z_context, expected[:96])
    np.testing.assert_array_equal(b.target, expected[96:])
    assert torch.equal(a.inputs.t_context, b.inputs.t_context)
    assert torch.equal(a.inputs.time_features_query, b.inputs.time_features_query)
    assert not torch.equal(a.target, b.target)
    mask = np.asarray(am['narrow_shift']['event_region_mask'])
    assert not mask[:6].any() and mask[6:, [2, 3]].all()
    assert not mask[:, [0, 1, 4, 5, 6]].any()
    assert set(vars(a.inputs)) == {'z_context', 't_context', 't_query',
        'time_features_context', 'time_features_query'}


def test_balanced_quota_and_rng_restore_preserve_arm_pairing(paired_banks):
    event, control = paired_banks
    counts = Counter()
    for index in range(20):
        ref = dict(family='correlated', trajectory=0, start=0,
            channel_indices=list(range(7)), noise_seed=index)
        event.episode(ref, 96, 96, .1)
        control.episode(ref, 96, 96, .1)
        a, b = event.last_event_metadata, control.last_event_metadata
        assert a['accepted_crop'] == b['accepted_crop'] and a['family'] == b['family']
        counts[a['family']] += 1
        assert a['narrow_shift']['admission']['accepted']
    assert counts == {'clean':10, 'permanent_shift':10}
    saved = deepcopy(event._event_stats)
    ref['noise_seed'] = 25
    first = event.episode(ref, 96, 96, .1)
    meta = deepcopy(event.last_event_metadata)
    event._event_stats = saved
    replay = event.episode(ref, 96, 96, .1)
    assert torch.equal(first.target, replay.target)
    assert event.last_event_metadata == meta


def test_natural_pool_remains_explicitly_unfiltered(paired_banks):
    bank, _ = paired_banks
    bank.episode(dict(family='correlated', trajectory=0, start=0,
        channel_indices=list(range(7)), v2_sampling='natural'), 96, 96)
    meta = bank.last_event_metadata
    assert meta['selection']['evidence_filter'] is False
    assert meta['narrow_shift']['oracle_for_audit_only']


def test_actual_bank_metadata_drives_separate_event_metrics(paired_banks):
    from pfn_ts.synthetic.narrow_shift_validation import NarrowShiftDiagnostics
    bank = paired_banks[0]
    diagnostic = NarrowShiftDiagnostics()
    for stratum, start in [('clean', 144), ('permanent_shift', 96)]:
        example = bank.episode(dict(family='correlated', trajectory=0, start=start,
            channel_indices=list(range(7)), v2_sampling='explicit', event_family=stratum), 96, 96)
        batch = _select_channels(collate_episodes([example]), [list(range(7))])
        diagnostic.add(batch.target, batch,
            {'event_family':stratum, 'event_metadata':bank.last_event_metadata}, 1e-3)
    result = diagnostic.result()
    assert result['groups']['clean']['model']['all_channels']['context_normalized_mse'] == 0.
    assert result['groups']['active']['model']['event_region']['context_normalized_mse'] == 0.
    assert result['groups']['active']['model']['event_region']['elements'] > 0


@pytest.mark.parametrize('value', [dict(enabled=False), dict(unknown=True),
    dict(render_mode='bad'), dict(training_stratum='event'), dict(max_trajectory_proposals=0)])
def test_reject_malformed_opt_in(value):
    with pytest.raises(ValueError):
        validate_narrow_shift_config(value)


def test_reject_different_shapes(paired_banks):
    with pytest.raises(ValueError, match='96->96/C7'):
        paired_banks[0].episode(dict(family='correlated', trajectory=0, start=0,
            channel_indices=list(range(7))), 192, 96)
