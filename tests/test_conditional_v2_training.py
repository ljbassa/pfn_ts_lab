"""Actual existing runner, common panel, immutable inputs and exact resume."""
from copy import deepcopy
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from pfn_ts.synthetic import runner,checkpoints
from pfn_ts.synthetic.conditional_v2_corpus import ConditionalV2CorpusBank,QuotaExhausted
from pfn_ts.synthetic.conditional_v2 import validate_v2_config
from test_conditional_training import fixture_config


def config(tmp_path):
    cfg=fixture_config(tmp_path)
    cfg['data'].update(channel_mix=[],lookback=72,horizon=16)
    cfg['conditional_events']=validate_v2_config(dict(seed=91,burnin_steps=64,quota_attempts=512))
    cfg['validation']['conditional_v2_panel']=deepcopy(cfg['conditional_events'])
    return cfg


def test_v2_bank_system_reuse_crop_invariance_and_quota_failure(tmp_path):
    cfg=config(tmp_path)
    bank=ConditionalV2CorpusBank(cfg['data']['train_corpus'],allow_smoke=True,
                               conditional_events=cfg['conditional_events'])
    ref=dict(family='correlated',trajectory=0,system_index=0,start=64,v2_sampling='explicit')
    first=bank.system(ref)
    assert bank.system(dict(ref,trajectory=1)) is first
    a=bank.episode(ref,72,16,noise=.1)
    b=bank.episode(dict(ref,start=80),56,16,noise=.1)
    assert torch.equal(a.target,b.target)
    assert torch.equal(a.inputs.z_context[16:],b.inputs.z_context)
    assert set(vars(a.inputs))=={'z_context','t_context','t_query','time_features_context','time_features_query'}
    old=first.mechanism
    assert old==bank.system(dict(ref,start=95)).mechanism
    ablation=deepcopy(cfg['conditional_events']);ablation['normal_carrier']=False
    other=ConditionalV2CorpusBank(cfg['data']['train_corpus'],allow_smoke=True,conditional_events=ablation)
    paired,sys2=other.rendered_trajectory(ref,.1)
    full,sys1=bank.rendered_trajectory(ref,.1)
    assert sys1==sys2
    np.testing.assert_array_equal(full['observed'][:,sys1.driver],paired['observed'][:,sys1.driver])
    # One fixed system never silently becomes a new system to satisfy a quota.
    bad=dict(ref,v2_sampling='stratified',event_family='clean')
    bank.conditional['quota_attempts']=1
    # Either valid acceptance or explicit finite shortage, never a fallback.
    try:bank.episode(bad,72,16)
    except QuotaExhausted as exc:assert exc.audit['requested_stratum']=='clean'


def test_accepted_quota_cycle_is_exact_and_preserves_regime(tmp_path):
    from collections import Counter
    cfg=config(tmp_path)
    bank=ConditionalV2CorpusBank(cfg['data']['train_corpus'],allow_smoke=True,conditional_events=cfg['conditional_events'])
    counts=Counter()
    for i in range(20):
        bank.episode(dict(family='correlated',trajectory=0,start=0,noise_seed=i),72,16)
        meta=bank.last_event_metadata
        counts[meta['family']]+=1
        assert meta['base_lineage_id']['regime']=='correlated'
    assert counts==dict(clean=10,transient_shock=3,permanent_shift=2,amplitude_suppression=3,observed_hold=2)


def test_v2_trainer_resume_and_common_v1_randomization_panel(tmp_path,monkeypatch):
    cfg=config(tmp_path)
    outputs={}
    for mode in ('conditional_v1','parameter_randomization_only','conditional_v2'):
        c=deepcopy(cfg)
        if mode=='conditional_v1':c['conditional_events']={'seed':91,'event_mode':'conditional'}
        if mode=='parameter_randomization_only':c['conditional_events']['normal_carrier']=False
        run=tmp_path/mode
        runner.train(c,run)
        outputs[mode]=checkpoints.read(run/'last.pt')
        result=json.loads((run/'validation'/'update_0000002.json').read_text())['synthetic']
        diag=result['conditional_event_diagnostics']
        assert diag['natural_pool']['episodes']>0 and diag['groups']
        assert outputs[mode]['global_update']==2
        assert json.loads((run/'training_summary.json').read_text())['frozen_state_unchanged']
    assert len({x['fixed_validation_sha256'] for x in outputs.values()})==1
    original=runner.full_target_backward;calls=0
    def interrupt(*args,**kwargs):
        nonlocal calls
        calls+=1
        if calls==3:raise KeyboardInterrupt('v2 mid-update interruption')
        return original(*args,**kwargs)
    path=tmp_path/'resumed'
    with monkeypatch.context() as patch:
        patch.setattr(runner,'full_target_backward',interrupt)
        with pytest.raises(KeyboardInterrupt):runner.train(cfg,path)
    assert checkpoints.read(path/'last.pt')['global_update']==1
    runner.train(cfg,path,resume=path/'last.pt')
    resumed=checkpoints.read(path/'last.pt');expected=outputs['conditional_v2']
    for key,value in expected['feature_state'].items():assert torch.equal(value,resumed['feature_state'][key])
    for key in ('pairing_lineage','event_statistics'):assert resumed['throughput'][key]==expected['throughput'][key]
    model,_,_=checkpoints.load_model(path/'last.pt',device='cpu')
    _,_,panel,_=runner._banks(cfg,path)
    batch=next(panel.batches())
    assert json.loads(json.dumps(panel.bank.last_event_metadata))==panel.refs[0]['event_metadata']
    before=model(batch.inputs)
    batch.target.add_(123)
    assert torch.equal(before,model(batch.inputs))


@pytest.mark.parametrize('target_devices',[None,['cpu','cpu']],ids=['single','target_parallel'])
def test_v2_cli_cpu_smoke_and_checkpoint_mode_guard(tmp_path,target_devices):
    cfg=config(tmp_path)
    path=tmp_path/'config.json';path.write_text(json.dumps(cfg))
    root=Path(__file__).resolve().parents[1]
    base=[sys.executable,str(root/'scripts/run_conditional_events_v2.py'),
          '--config',str(path),'--output-root',str(tmp_path/'cli')]
    if target_devices:
        base+=['--target-devices',*target_devices]
    else:
        base+=['--device','cpu']
    result=subprocess.run(base+['--stage','smoke'],cwd=root,env=os.environ.copy(),capture_output=True,text=True)
    assert result.returncode==0,result.stderr+result.stdout
    run=tmp_path/'cli/conditional_v2/smoke/conditional_v2/seed_0'
    report=json.loads((run/'run_manifest.json').read_text())
    assert report['global_update']==2 and report['mode']=='conditional_v2'
    saved=checkpoints.read(run/'last.pt')
    assert saved['config']['run']['target_devices']==(target_devices or [])
    protocol=json.loads((run/'protocol.json').read_text())
    assert protocol['target_execution']['devices']==(target_devices or [])
    valid=subprocess.run(base+['--stage','validate','--profile','smoke'],cwd=root,capture_output=True,text=True)
    assert valid.returncode==0,valid.stderr+valid.stdout
    bad=subprocess.run(base+['--stage','validate','--profile','smoke','--mode','conditional_v1',
        '--checkpoint',str(run/'best.pt')],cwd=root,capture_output=True,text=True)
    assert bad.returncode!=0 and 'Checkpoint does not match' in bad.stderr


def test_v2_launcher_resolves_target_devices_and_rejects_mismatches(tmp_path):
    root=Path(__file__).resolve().parents[1]
    resolve=runpy.run_path(str(root/'scripts/run_conditional_events_v2.py'))['resolve']
    args=SimpleNamespace(config=str(root/'configs/conditional_events/conditional_v2.yaml'),
        mode='conditional_v2',stage='inspect',profile='proxy',seed=0,
        output_root=str(tmp_path),target_devices=['cuda:4','cuda:5'])
    cfg,_=resolve(args,'cuda:4')
    assert cfg['run']['device']=='cuda:4'
    assert cfg['run']['target_devices']==['cuda:4','cuda:5']
    with pytest.raises(ValueError,match='First --target-devices entry must match --device'):
        resolve(args,'cuda:5')
    args.target_devices=['cuda:4','cuda:4']
    with pytest.raises(ValueError,match='distinct explicit CUDA devices'):
        resolve(args,'cuda:4')
    args.target_devices=None
    cfg,_=resolve(args,'cuda:4')
    assert cfg['run']['target_devices']==['cuda:4']
