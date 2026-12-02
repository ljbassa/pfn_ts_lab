"""Opt-in fifth stratum, exact measurement freeze, and old-prior preservation."""
from collections import Counter
from copy import deepcopy
import hashlib
import json

import numpy as np
import pytest
import torch

from pfn_ts.synthetic.conditional_v2 import (
    GLOBAL_HOLD_FAMILY, STRATA, ACTIVE_MIX, active_mix, strata_weights,
    validate_v2_config, draw_system, advance_system, quiet_horizon, audit_context,
)
from pfn_ts.synthetic.conditional_v2_corpus import ConditionalV2CorpusBank
from pfn_ts.synthetic import runner
from test_conditional_training import fixture_config


def extension(**kwargs):
    return dict(enabled=True, duration_range=[4,64], onset_probability=1/128, **kwargs)


def configuration(tmp_path):
    cfg = fixture_config(tmp_path)
    cfg['data']['channel_mix'] = []
    cfg['conditional_events'] = validate_v2_config(dict(seed=91, burnin_steps=64,
        quota_attempts=1024, global_hold=extension()))
    cfg['validation']['conditional_v2_panel'] = deepcopy(cfg['conditional_events'])
    return cfg


def test_opt_in_changes_only_declared_mixture_and_disabled_matches_frozen_prior():
    original = validate_v2_config({})
    assert validate_v2_config({'global_hold':{'enabled':False}}) == original
    assert 'global_hold' not in original
    assert strata_weights(original) == STRATA
    assert active_mix(original) == ACTIVE_MIX
    enabled = validate_v2_config({'global_hold':{'enabled':True}})
    assert enabled['global_hold']['duration_range'] == [4,64]
    assert strata_weights(enabled) == {'clean':.5, **dict.fromkeys((*ACTIVE_MIX,GLOBAL_HOLD_FAMILY),.1)}
    assert active_mix(enabled) == dict.fromkeys((*ACTIVE_MIX,GLOBAL_HOLD_FAMILY),.2)
    # Golden values were captured from the immutable pre-extension training
    # source. Adding an opt-in must not perturb existing draws or observations.
    calibration = np.random.default_rng(3).normal(size=(128,7))
    system = draw_system({},dict(system=17),calibration,list(range(7)),'train')
    assert system.system_id == '98955143164083619e173402fe1f0370a5278afc3a84667326404b946b130a63'
    z = np.random.default_rng(11).normal(size=(300,7))
    noise = np.random.default_rng(12).normal(0,.1,z.shape)
    result = advance_system(z,system,noise)
    assert hashlib.sha256(result['observed'].tobytes()).hexdigest() == 'd2baa2230c23c596698bf54aad719aa05dae5130391b28a6f22a43c75a606e12'
    assert hashlib.sha256(json.dumps(result['state'],sort_keys=True).encode()).hexdigest() == '3a2e4f98ea9d9cfefa32466a8582b50f2662f0bf380ed316d743eff743501ac7'


def test_global_hold_all_channels_after_noise_and_exact_serialized_continuation():
    rng = np.random.default_rng(19)
    z = rng.normal(size=(2000,7))
    noise = rng.normal(0,.1,z.shape)
    cfg = validate_v2_config(dict(family=GLOBAL_HOLD_FAMILY,global_hold=extension()))
    system = draw_system(cfg,{'test':'all-channels'},z,list(range(7)),'train')
    assert set(system.affected) == set(range(7))
    assert {system.driver,system.sentinel}.issubset(system.affected)
    options = dict(global_hold=cfg['global_hold'],global_hold_identity='trajectory_a')
    full = advance_system(z,system,noise,**options)
    assert full['gate'].any() and (~full['gate']).any()
    np.testing.assert_array_equal(full['observed'][~full['gate']],(full['normal']+noise)[~full['gate']])
    for event in full['state']['events']:
        a,b = event['target_onset'],min(len(z),event['target_release'])
        assert 4 <= event['duration'] <= 64
        assert 'source_onset' not in event
        expected = np.repeat(full['observed'][a-1:a],b-a,axis=0)
        np.testing.assert_array_equal(full['observed'][a:b],expected)
        # The latent process advances while the recorded measurement freezes.
        assert not np.array_equal(full['normal'][a:b],expected)
    state, chunks = None, []
    for a,b in [(0,1),(1,17),(17,113),(113,512),(512,971),(971,2000)]:
        part = advance_system(z[a:b],system,noise[a:b],state,**options)
        chunks.append(part['observed'])
        state = json.loads(json.dumps(part['state']))
    np.testing.assert_array_equal(np.concatenate(chunks),full['observed'])
    assert state == full['state']
    changed = advance_system(z*17+4,system,noise*3,**options)
    np.testing.assert_array_equal(full['gate'],changed['gate'])
    other = advance_system(z,system,noise,global_hold=cfg['global_hold'],global_hold_identity='trajectory_b')
    assert not np.array_equal(full['gate'],other['gate'])
    event = next(e for e in full['state']['events'] if 72 < e['target_onset'] < 1800)
    cut = event['target_onset']
    audit = audit_context(full,system,cut-72,72,96)
    assert audit['current_cause'] == audit['mechanism_evidence'] == 'exogenous_random'
    assert audit['trigger_required'] is False
    assert not audit['source_visible_onset'] and not audit['source_visible_release']
    assert quiet_horizon(full,system,cut,96) is False
    # A release at the first future tick is still a changed future observation.
    release = event['target_release']
    assert quiet_horizon(full,system,release,1) is False


def test_bank_exact_50_10_quota_crop_invariance_and_audit(tmp_path):
    cfg = configuration(tmp_path)
    bank = ConditionalV2CorpusBank(cfg['data']['train_corpus'],allow_smoke=True,
                                  conditional_events=cfg['conditional_events'])
    counts = Counter()
    for i in range(20):
        bank.episode(dict(family='correlated',trajectory=0,start=0,noise_seed=i),72,16,noise=.1)
        audit = bank.last_event_metadata
        counts[audit['family']] += 1
        assert audit['base_lineage_id']['regime'] == 'correlated'
        assert audit['selection']['evidence_filter'] is False
        if audit['family'] == GLOBAL_HOLD_FAMILY:
            assert audit['channels'] == list(range(20))
            assert audit['driver_channels'] == audit['sentinel_channels'] == []
            assert audit['trigger_required'] is False
    assert counts == {'clean':10,**dict.fromkeys((*ACTIVE_MIX,GLOBAL_HOLD_FAMILY),2)}
    forced = deepcopy(cfg['conditional_events']); forced['family'] = GLOBAL_HOLD_FAMILY
    bank = ConditionalV2CorpusBank(cfg['data']['train_corpus'],allow_smoke=True,conditional_events=forced)
    ref = dict(family='correlated',trajectory=0,system_index=0,start=64,v2_sampling='explicit')
    first = bank.episode(ref,72,16,noise=.1)
    second = bank.episode(dict(ref,start=80),56,16,noise=.1)
    assert torch.equal(first.target,second.target)
    assert torch.equal(first.inputs.z_context[16:],second.inputs.z_context)
    assert not {'gate','family','event_metadata'}.intersection(vars(first.inputs))


def test_fixed_validation_six_strata_and_natural_replay(tmp_path):
    cfg = configuration(tmp_path)
    _,_,panel,_ = runner._banks(cfg,tmp_path/'panel')
    assert panel.manifest['event_weights'] == strata_weights(cfg['conditional_events'])
    count = Counter(r.get('event_family','natural') for r in panel.refs)
    assert set(count) == {'natural',*strata_weights(cfg['conditional_events'])}
    assert len(set(count.values())) == 1
    assert len(panel.refs) == 7*cfg['validation']['num_episodes']
    for entry in panel.refs:
        ref = {k:v for k,v in entry.items() if k not in ('event_metadata','event_stats')}
        panel.bank.episode(ref,int(entry.get('lookback',panel.manifest['lookback'])),
            int(entry.get('horizon',panel.manifest['horizon'])),noise=panel.manifest['noise'])
        assert json.loads(json.dumps(panel.bank.last_event_metadata)) == entry['event_metadata']


def test_existing_trainer_scores_new_family_with_declared_weights(tmp_path):
    cfg = configuration(tmp_path)
    cfg['training']['max_updates'] = 1
    run = tmp_path/'training'
    runner.train(cfg,run)
    result = json.loads((run/'validation/update_0000001.json').read_text())['synthetic']
    weights = strata_weights(cfg['conditional_events'])
    assert result['event_weights'] == weights
    assert set(result['event_families']) == set(weights)
    expected = sum(weights[k]*result['event_families'][k] for k in weights)
    assert result['overall'] == pytest.approx(expected,abs=1e-12)
    assert result['conditional_event_diagnostics']['groups']['stratified/'+GLOBAL_HOLD_FAMILY]['episodes'] == cfg['validation']['num_episodes']
    assert json.loads((run/'training_summary.json').read_text())['frozen_state_unchanged']


@pytest.mark.parametrize('config',[
    {'family':GLOBAL_HOLD_FAMILY},
    {'global_hold':{'enabled':1}},
    {'global_hold':{'enabled':True,'duration_range':[0,64]}},
    {'global_hold':{'enabled':True,'duration_range':[4.5,64]}},
])
def test_invalid_global_extension_rejected(config):
    with pytest.raises(ValueError):
        validate_v2_config(config)
