"""Causal mechanisms, immutable controls, and crop/driver correctness."""
from copy import deepcopy
from dataclasses import fields

import numpy as np
import pytest
import torch

from pfn_ts.data.episodes import ForecastInputs
from pfn_ts.synthetic.conditional_events import (driver_state, delayed_state,
    render_event, validate_conditional_config, episode_audit)
from pfn_ts.synthetic.conditional_corpus import ConditionalCorpusBank, ConditionalSamplingError
from pfn_ts.synthetic.corpus import CorpusBank
from pfn_ts.synthetic.events import apply_events, validate_event_config
from test_fresh_corpus import fixture_bank


def reference():
    u = np.zeros(192)
    u[57:81] = 1
    r, q = driver_state(u, .8, .59, .41)
    s, rises, falls = delayed_state(q, 48)
    wave = np.array([2, 4, 3, 1, -1, -2, -3, -4.])
    base = (10+wave[(np.arange(192)-107) % 8])[:, None]
    return u, r, q, s, rises, falls, base


def test_spec_numeric_fixture_and_four_distinct_release_rules():
    _, r, q, s, rises, falls, base = reference()
    np.testing.assert_array_equal(np.flatnonzero(q), np.arange(60,84))
    np.testing.assert_array_equal(np.flatnonzero(s), np.arange(108,132))
    np.testing.assert_array_equal(np.flatnonzero(rises), [108])
    np.testing.assert_array_equal(np.flatnonzero(falls), [132])
    np.testing.assert_allclose(r[[59,60,80,81,83,84]],
        [.488,.5904,.995277634,.796222107,.509582148,.407665719], atol=1e-9)
    expected = {
        'transient_shock': [12,11,10.6,9.08,7.464,6.7712,11.982291126,13.985832901,12.988666320],
        'permanent_shift': [12,11,10,8,6,5,9,11,10],
        'amplitude_suppression': [12,10.4,10.3,10.1,9.9,9.8,10.2,14,13],
        'observed_hold': [12,12,12,12,12,12,12,14,13],
    }
    sample = [107,108,109,110,111,112,131,132,133]
    original = base.copy()
    for family, values in expected.items():
        U, Y, aux = render_event(base, family, s, [0], amplitude=-3, rho=.8, gamma=.1, center=10)
        np.testing.assert_allclose(Y[sample,0], values, atol=1e-8, rtol=0)
        np.testing.assert_array_equal(base, original)
        if family == 'transient_shock':
            assert aux['shock_residual'][132,0] != 0
        if family == 'permanent_shift':
            assert Y[-1,0] == base[-1,0]-3
        if family == 'observed_hold':
            np.testing.assert_array_equal(U, base)
            np.testing.assert_array_equal(Y[120:132,0], np.full(12,12.))


def test_prefix_causality_non_circular_delay_and_exact_noisy_hold():
    u, r, q, s, _, _, base = reference()
    changed = u.copy()
    changed[96:] = 100
    r2,q2 = driver_state(changed,.8,.59,.41)
    s2,_,_ = delayed_state(q2,48)
    np.testing.assert_array_equal(r2[:96],r[:96])
    np.testing.assert_array_equal(q2[:96],q[:96])
    np.testing.assert_array_equal(s2[:144],s[:144])
    late = np.zeros(12,bool)
    late[-2:] = True
    assert not delayed_state(late,4)[0].any()
    noise = np.linspace(-.1,.1,192)[:,None]
    _,Y,_ = render_event(base,'observed_hold',s,[0],observation_noise=noise)
    np.testing.assert_array_equal(Y[108:132,0],np.full(24,base[107,0]+noise[107,0]))
    assert Y[132,0] == base[132,0]+noise[132,0]
    _,clean,_ = render_event(base,'clean',np.zeros(192,bool),[])
    np.testing.assert_array_equal(clean,base)


@pytest.fixture
def controlled_bank(tmp_path, monkeypatch):
    original = fixture_bank(tmp_path, 'controlled', length=320, channels=20, independent_count=61)
    bank = ConditionalCorpusBank(original.root, allow_smoke=True,
        conditional_events={'theta_on':3., 'seed':41})
    t = np.arange(320)
    pulse = ((t>=120)&(t<160)).astype(float)*5
    values = np.stack([10+c+.1*np.sin(t*2*np.pi/16)+pulse for c in range(20)],axis=1).astype(np.float32)
    monkeypatch.setattr(bank,'trajectory',lambda *args: values)
    return bank,values


@pytest.mark.parametrize('family',['transient_shock','permanent_shift','amplitude_suppression','observed_hold'])
def test_conditional_driver_payload_and_overlapping_crops(controlled_bank,family):
    bank,original = controlled_bank
    pristine = original.copy()
    ref=dict(family='correlated',trajectory=0,start=110,channel_indices=[0,2,4,6,8,10,12],event_family=family)
    Y,clean,a=bank.trajectory_with_events(ref,.1)
    assert set(a['driver_channels']).isdisjoint(a['channels'])
    assert set(a['driver_channels']+a['channels']).issubset(ref['channel_indices'])
    assert a['destination_onset']==a['source_onset']+16
    assert a['destination_release']==a['source_release']+16
    driver=a['driver_channels'][0]
    np.testing.assert_array_equal(Y[:,driver],clean[:,driver])
    assert np.sign(a['response_parameters']['amplitudes'][a['channels'][0]])==a['direction']
    first=bank.episode(ref,72,32,noise=.1)
    second=bank.episode(dict(ref,start=130,noise_seed=999),96,48,noise=.1)
    first_values=torch.cat([first.inputs.z_context,first.target])
    second_values=torch.cat([second.inputs.z_context,second.target])
    assert torch.equal(first_values[20:],second_values[:84])
    # Changing only crop/query length does not rerun the response with new state.
    assert bank.last_conditional_audit['trajectory_id']==a['trajectory_id']
    np.testing.assert_array_equal(original,pristine)
    b=bank.trajectory_with_events(dict(ref,channel_indices=list(reversed(ref['channel_indices']))),.1)
    np.testing.assert_array_equal(Y,b[0])
    assert b[2]['trajectory_id']==a['trajectory_id']


def test_matched_modes_clean_policies_and_no_random_fallback(controlled_bank):
    bank,base=controlled_bank
    ref=dict(family='independent',trajectory=0,start=0,event_family='observed_hold')
    values=[]
    plans=[]
    for mode in ('off','legacy_random','conditional'):
        bank.conditional['event_mode']=mode
        bank._conditional_cache.clear()
        y,z,a=bank.trajectory_with_events(ref,.1)
        values.append((y,z,a))
        plans.append(a['clean_base_sha256'])
    assert len(set(plans))==1
    np.testing.assert_array_equal(values[0][0],values[0][1])
    bank.conditional['event_mode']='conditional'
    bank._conditional_cache.clear()
    y,z,a=bank.trajectory_with_events(dict(ref,event_family='clean'),.1)
    np.testing.assert_array_equal(y,z)
    bank.conditional['clean_mode']='conditioned_no_event'
    bank._conditional_cache.clear()
    y,z,a=bank.trajectory_with_events(dict(ref,event_family='clean'),.1)
    assert a['number_of_root_events']==0
    np.testing.assert_array_equal(y,z)
    bank.conditional.update(theta_on=1e9,theta_off=1e8,mechanism_proposals_per_base=2,max_base_attempts=2)
    bank._conditional_cache.clear()
    with pytest.raises(ConditionalSamplingError,match='no fallback') as exc:
        bank.trajectory_with_events(ref,0.)
    assert exc.value.audit['requested_family']=='observed_hold'
    assert exc.value.audit['rejections']=={'no_root':4}


def test_existing_adapter_and_legacy_event_function_unchanged(tmp_path):
    bank=fixture_bank(tmp_path,'legacy',channels=20,independent_count=61)
    ref=dict(family='correlated',trajectory=0,start=0,noise_seed=91)
    original=bank.batch([ref],96,96,.1)
    reopened=CorpusBank(bank.root,allow_smoke=True)
    assert torch.equal(original.inputs.z_context,reopened.batch([ref],96,96,.1).inputs.z_context)
    base=bank.trajectory('correlated',0)
    output,meta=apply_events(base,validate_event_config(),np.random.default_rng(7))
    np.testing.assert_array_equal(output,base)
    assert meta['enabled'] is False
    assert {f.name for f in fields(ForecastInputs)}=={'z_context','t_context','t_query','time_features_context','time_features_query'}


def test_cutoff_visibility_uses_first_future_index_and_censoring():
    _,_,_,s,_,_,base=reference()
    _,Y,_=render_event(base,'observed_hold',s,[0])
    cfg=validate_conditional_config({'delay_steps':48})
    audit=dict(family='observed_hold',channels=[0],source_onset=60,source_release=84,
               destination_onset=108,destination_release=132)
    row=episode_audit(audit,Y,base,0,96,96,cfg)
    assert row['forecast_cut']==96 and row['source_visible_onset'] and row['source_visible_release']
    assert row['source_indices_visible_in_future']==48
    assert row['destination_onset_in_future'] and row['gate_release_in_future']
    future_source=dict(audit,source_onset=100)
    assert not episode_audit(future_source,Y,base,0,96,96,cfg)['driver_filter_history_covered']
    audit['destination_release']=None
    row=episode_audit(audit,Y,base,0,96,96,cfg)
    assert not row['release_in_horizon'] and row['persists_to_horizon_end']


def test_conditional_defaults_are_saved_only_for_opted_in_configs():
    from pfn_ts.synthetic.config import load_config,normalize_config
    from pathlib import Path
    original=load_config(Path(__file__).parents[1]/'configs/experiment/synthetic_full160.yaml')
    assert 'conditional_events' not in original
    changed=deepcopy(original)
    changed['conditional_events']={}
    resolved=normalize_config(changed)
    assert resolved['conditional_events']['delay_steps']==16
    assert resolved['conditional_events']['clean_mode']=='original_unconditional'


def test_right_censored_hold_never_fabricates_release(controlled_bank,monkeypatch):
    bank,base=controlled_bank
    changed=base.copy()
    changed[160:]=changed[159]
    monkeypatch.setattr(bank,'trajectory',lambda *args:changed)
    ref=dict(family='correlated',trajectory=0,start=180,event_family='observed_hold')
    Y,clean,audit=bank.trajectory_with_events(ref)
    assert audit['source_release'] is None and audit['destination_release'] is None
    assert audit['gate_right_censored']
    assert audit['effect_release'] is None
    onset=audit['destination_onset']
    affected=audit['channels']
    np.testing.assert_array_equal(Y[onset:,affected],np.broadcast_to(clean[onset-1,affected],Y[onset:,affected].shape))
