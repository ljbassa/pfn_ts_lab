"""Timing, serialized streaming, noise order and quiet-boundary semantics."""
from dataclasses import replace
import json
import numpy as np
import pytest
from pfn_ts.synthetic.conditional_v2 import (Mechanism,SystemMechanism,simulate_source,
    normal_carrier,render_response,advance_system,quiet_horizon,audit_context,
    validate_v2_config,draw_system,fit_normal_dynamics,threshold_landmark_witness,
    RESPONSE_FAMILIES,WAIT_RESET,clock_duration)


def system(family='observed_hold',tau=4.,delay=8):
    return SystemMechanism('fixture',Mechanism(tau,delay,.6,.2),family,
        0,1,(2,3),1,0.,1.,(0.,.5,-1.25,.75,0.),2.,.25,(0.,)*5,(1.,)*5,(0,0),'train')


@pytest.mark.parametrize('family',RESPONSE_FAMILIES)
def test_production_matches_reference_and_serialized_chunk_carry(family):
    s=system(family)
    z=np.zeros((300,5));z[[20,80,290],0]=10.
    z[:,1:]=np.arange(300)[:,None]/100+3
    noise=np.random.default_rng(17).normal(0,.1,z.shape);noise[:,0]=0
    trace=simulate_source(z[:,0],s.mechanism)
    normal=normal_carrier(z,trace,s.mechanism,np.array(s.loading))
    ref=render_response(normal,trace,s.mechanism,family,list(s.affected),
        loading=np.array(s.loading),gain=s.gain,gamma=s.gamma,center=np.array(s.center),observation_noise=noise)
    full=advance_system(z,s,noise)
    np.testing.assert_array_equal(full['source'].q,trace.q)
    np.testing.assert_allclose(full['observed'],ref['observed'],atol=1e-13)
    state=None;chunks=[]
    for a,b in [(0,23),(23,28),(28,35),(35,86),(86,295),(295,300)]:
        part=advance_system(z[a:b],s,noise[a:b],state)
        chunks.append(part['observed']);state=json.loads(json.dumps(part['state']))
    np.testing.assert_array_equal(full['observed'],np.concatenate(chunks))
    assert state==full['state']
    assert full['state']['events'][-1]['target_release']>len(z)
    assert full['state']['events'][-1]['target_onset']==298
    np.testing.assert_array_equal(full['observed'][:,1],normal[:,1]+noise[:,1])
    np.testing.assert_array_equal(full['observed'][:,0],z[:,0])


def test_committed_clock_rearm_and_future_input_intervention():
    m=Mechanism(4,8,.6,.2)
    u=np.zeros(220);u[100]=10.
    first=simulate_source(u,m)
    u[102],u[105]=-50.,100.
    second=simulate_source(u,m)
    np.testing.assert_array_equal(first.q,second.q)
    np.testing.assert_array_equal(first.w,second.w)
    assert second.phase[110]==WAIT_RESET and not second.onset[110]


@pytest.mark.parametrize('tau',[2.,4.,12.,64.])
@pytest.mark.parametrize('duration',[1,2,3,10,40])
def test_scheduled_release_matches_recurrence_at_float_threshold(tau,duration):
    import math
    beta=math.exp(-1/tau);off=beta**duration
    m=Mechanism(tau,8,(off+1)/2,off)
    u=np.zeros(500);u[0]=1/(1-beta)
    source=simulate_source(u,m)
    actual=int(np.flatnonzero(source.release)[0])
    assert clock_duration(float(source.load_impulse[0]),m)==actual


def test_boundaries_short_long_context_and_pending_beyond_storage():
    s=system(tau=64,delay=128)
    z=np.zeros((1200,5));z[:,2:]=10.+np.arange(1200)[:,None]/100
    z[470,0]=2./(1-s.mechanism.beta)
    full=advance_system(z,s)
    assert full['state']['events'][0]['target_onset']==598
    assert full['state']['events'][0]['target_release']==746
    np.testing.assert_array_equal(full['observed'][604:746,2],np.full(142,z[597,2]))
    short=audit_context(full,s,604,96,96);long=audit_context(full,s,188,512,96)
    assert short['source_before_context'] and short['left_censored']
    assert long['current_source_onset_visible'] and not short['current_source_onset_visible']
    np.testing.assert_array_equal(full['observed'][604:796][-96:],full['observed'][188:796][-96:])
    assert not quiet_horizon(full,s,746,20)
    assert quiet_horizon(full,s,747,20)
    assert not quiet_horizon(full,s,650,96)
    head=advance_system(z[:610],s)
    tail=advance_system(z[610:],s,state=json.loads(json.dumps(head['state'])))
    np.testing.assert_array_equal(tail['observed'],full['observed'][610:])


@pytest.mark.parametrize('family',RESPONSE_FAMILIES)
def test_clean_is_retrospective_quiet_not_event_off(family):
    s=system(family)
    z=np.zeros((300,5));z[20,0]=10.
    r=advance_system(z,s)
    assert not quiet_horizon(r,s,28,16)
    assert quiet_horizon(r,s,150,16)
    if family=='permanent_shift':assert r['effect'][150,2]!=0


def test_system_draw_fixed_and_combination_holdout():
    calibration=np.random.default_rng(3).normal(size=(128,7))
    cfg=validate_v2_config({});train=[]
    for idx in range(32):
        identity=dict(system=idx)
        a=draw_system(cfg,identity,calibration,list(range(7)),'train')
        b=draw_system(cfg,identity,calibration,list(range(7)),'holdout')
        assert a==draw_system(cfg,identity,calibration,list(range(7)),'train')
        assert sum(a.parameter_cell)%2==0 and sum(b.parameter_cell)%2==1
        train.append(a)
    assert min(x.mechanism.tau for x in train)<4 and max(x.mechanism.tau for x in train)>40
    assert min(x.mechanism.delay for x in train)<20 and max(x.mechanism.delay for x in train)>140


def test_controlled_observation_only_inverse_and_threshold_landmarks():
    u=np.zeros(104);u[20]=.1;u[100]=10.
    m=Mechanism(4.,8,.6,.2)
    source=simulate_source(u,m)
    sentinel=normal_carrier(np.full((104,1),7.3),source,m,1.7)[:,0]
    result=fit_normal_dynamics(u,sentinel,range(1,31),[2,3,4,6,8,12,16])
    assert result['best']['tau']==4 and result['best']['delay']==8
    assert result['best']['mse']<1e-22
    assert threshold_landmark_witness(m.beta,[.9,1.4],[7,8],.55,1.2)['predicted_duration']==8


@pytest.mark.parametrize('bad',[{'delay_range':[True,8]}, {'gamma_range':[.1,1.]},
    {'family':'clean'},{'normal_carrier':1},{'split':'leaky'}, {'burnin_steps':1}])
def test_bad_v2_settings_rejected(bad):
    with pytest.raises(ValueError):validate_v2_config(bad)
