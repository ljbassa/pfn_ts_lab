"""Generator contracts, stream isolation and the observed/future boundary."""
from copy import deepcopy
import hashlib
import json
import os
import subprocess
import sys
import numpy as np
import pytest
from pfn_ts.synthetic.chronos2_style import validate_config, sample_system, generate_raw, make_episode
from pfn_ts.synthetic.chronos2_style.core import calibrate_driver
from pfn_ts.synthetic.chronos2_style.rng import component_rng, lineage, canonical_bytes

def fast(**kw):
    return validate_config(dict(length=192,channels=7,burn_in=32,
        base_weights={'ar':1},branch_weights={'instantaneous_linear':1},**kw))

@pytest.mark.parametrize('bad',[
    {'channels':0},{'length':1},{'channels':True},{'latent_count':0},
    {'burn_in':31},{'burn_in':23,'driver_calibration':'none'},
    {'measurement_noise_std':-1},{'measurement_noise_std':float('nan')},
    {'base_weights':{'ar':-1}},{'base_weights':{'unknown':1}},
    {'branch_weights':{'instantaneous_linear':0}},
    {'tcm':{'max_lag':0}},{'tcm':{'max_exogenous':0}},
    {'tcm':{'endogenous_l1_budget':1}}, {'tcm':{'endogenous_l1_budget':0}},
    {'rnn':{'residual_gain':-1}},{'backend':'tempo'}, {'failure_policy':'retry'},
    {'version':'chronos2_style_fast_proxy_v1'}, {'unknown':0}])
def test_invalid_config(bad):
    with pytest.raises(ValueError): validate_config(bad)

def test_seed_bytes_are_versioned_canonical_sha_little_endian():
    key=lineage(123,'val',4)
    payload=canonical_bytes({'root':key,'component':'base/0/params'})
    digest=hashlib.sha256(payload).digest()
    expected=np.random.Generator(np.random.PCG64(np.random.SeedSequence(np.frombuffer(digest[:16],dtype='<u4'))))
    np.testing.assert_array_equal(component_rng(key,'base/0/params').normal(size=20),expected.normal(size=20))
    assert canonical_bytes({'b':2,'a':'한'}) == '{"a":"한","b":2}'.encode()

def test_parameters_independent_of_requested_length_and_global_rng():
    a=sample_system(fast(),123,'train',4)
    np.random.seed(999)
    b=sample_system({**fast(),'length':608},123,'train',4)
    for key in ('lineage','lineage_id','selected_branch','coupling','bases'):
        assert a[key] == b[key]
    assert a['config_hash'] != b['config_hash']

def test_determinism_split_and_order():
    cfg=fast()
    a,ma=generate_raw(sample_system(cfg,123,'train',4))
    generate_raw(sample_system(cfg,123,'train',99))
    b,mb=generate_raw(sample_system(cfg,123,'train',4))
    c,mc=generate_raw(sample_system(cfg,123,'val',4))
    np.testing.assert_array_equal(a,b)
    assert ma == mb and ma['lineage_id'] != mc['lineage_id']
    assert not np.array_equal(a,c)

def test_reproducible_subprocesses():
    code="""import hashlib
from pfn_ts.synthetic.chronos2_style import sample_system,generate_raw
c=dict(length=32,channels=1,burn_in=32,base_weights={'ar':1})
z,m=generate_raw(sample_system(c,123,'train',5))
print(hashlib.sha256(z.tobytes()).hexdigest())
"""
    env=dict(os.environ)
    env['PYTHONPATH']=str(__import__('pathlib').Path(__file__).resolve().parents[1]/'src')
    a=subprocess.check_output([sys.executable,'-c',code],env={**env,'PYTHONHASHSEED':'1'})
    b=subprocess.check_output([sys.executable,'-c',code],env={**env,'PYTHONHASHSEED':'2'})
    assert a == b

def test_calibration_uses_only_burn_in():
    a=np.arange(100,dtype=float)
    b=a.copy(); b[32:]=1e8
    x,s=calibrate_driver(a,32,'burn_in')
    y,t=calibrate_driver(b,32,'burn_in')
    assert s == t
    np.testing.assert_array_equal(x[:32],y[:32])
    np.testing.assert_array_equal(calibrate_driver(a,32,'none')[0],a)

@pytest.mark.parametrize('branch',['instantaneous_linear','instantaneous_mlp','sequential_tcm','sequential_rnn'])
def test_measurement_noise_not_fed_back(branch):
    cfg={**fast(),'branch_weights':{branch:1},'length':40,'channels':3}
    system=sample_system(cfg,123,'train',8)
    raw,meta=generate_raw(system)
    zero=sample_system({**cfg,'measurement_noise_std':0},123,'train',8)
    noiseless,_=generate_raw(zero)
    assert system['coupling'] == zero['coupling'] and system['bases'] == zero['bases']
    expected=component_rng(system['lineage'],'measurement').normal(scale=.02,size=(72,3))[32:]
    np.testing.assert_allclose(raw.astype(float)-noiseless,expected,atol=2e-5,rtol=0)

def test_all_targets_and_no_hidden_future_in_episode():
    raw=np.arange(32*160,dtype=np.float32).reshape(32,160)
    a=make_episode(raw,start=0,context_length=16,prediction_length=16)
    raw[16:]+=100000
    b=make_episode(raw,start=0,context_length=16,prediction_length=16)
    assert set(a)=={'inputs','target'} and set(a['inputs'])=={'z_context','t_context','t_query'}
    assert a['target'].shape == (16,160)
    for key in a['inputs']: np.testing.assert_array_equal(a['inputs'][key],b['inputs'][key])
    assert not np.array_equal(a['target'],b['target'])
    with pytest.raises(ValueError): make_episode(raw,start=0,context_length=96,prediction_length=96)

def test_c1_bypasses_coupling_and_system_mutation_fails():
    cfg={**fast(),'length':32,'channels':1}
    system=sample_system(cfg,123,'train',1)
    z,m=generate_raw(system)
    assert z.shape==(32,1) and z.dtype==np.float32 and m['effective_branch']=='univariate'
    system['config']['channels']=2
    with pytest.raises(ValueError): generate_raw(system)

def test_production_config_keeps_all_channels_and_mixed_lengths():
    from pathlib import Path
    from pfn_ts.synthetic.config import load_config
    cfg=load_config(Path(__file__).resolve().parents[1]/'configs/experiment/synthetic_chronos2_style_calendar14_mixed.yaml')
    assert cfg['profile_name']=='full40'
    assert cfg['data']['channels']==cfg['prior']['channels']==40
    assert cfg['data']['channel_mix']==[] and cfg['data']['crop_stride']==1
    assert cfg['data']['length_pairs']==[[96,96],[192,96],[336,96],[512,96]]
    assert cfg['training']['max_updates']==50000
    assert cfg['policy']['mode']=='frozen' and cfg['module']['features_per_variable']==4
