"""CPU tests only; debug_ridge is NOT a pretrained PFN or an accuracy benchmark."""
from copy import deepcopy
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
import torch
from pfn_ts.synthetic.legacy.bank import PriorConfig,generate_bank,SyntheticBank,sample_trajectory,import_coreg_arrow
from pfn_ts.synthetic.legacy.runner import train,evaluate_continuation,synth_step,synthetic_loss
from pfn_ts.multidata import runner as real_runner, checkpoints, data as md
from pfn_ts.engine.repro import sha256_file

@pytest.fixture
def mini_bank(tmp_path):
    p=tmp_path/'bank'
    generate_bank(p,train_count=8,val_count=3,seed=999,cfg=PriorConfig(length=32,channels=7))
    return p

@pytest.fixture
def continuation_case(cfg,tmp_path,monkeypatch,mini_bank):
    root=tmp_path/'ett';root.mkdir()
    for name,s in list(md.SPECS.items()):
        k=1 if s.step_hours==1 else 4
        monkeypatch.setitem(md.SPECS,name,md.ETTSpec(name,s.station,s.step_hours,96*k,144*k,192*k))
        time=np.arange(192*k)*s.step_hours
        f=pd.DataFrame({'date':pd.date_range('2000-01-01',periods=len(time),freq=pd.Timedelta(hours=s.step_hours))})
        for j,c in enumerate(md.COLUMNS):f[c]=j+np.sin(time/(3+j))+.1*np.cos(time/(2+j))
        f.to_csv(root/f'{name}.csv',index=False)
    c=deepcopy(cfg);c['data']=md.data_config('ETTh1',root,8,6)
    c['run']['output_dir']=str(tmp_path/'parent')
    c['training'].update(allow_debug_backbone=True,require_preflight=False,log_every=1)
    o=dict(sources=['ETTh1'],select_on=['ETTh1'],exclude_station=None,data_root=str(root),
        updates=2,val_every=2,val_origins=2,patience=0,train_fraction=1.)
    parent=real_runner.train(c,o)/'best.pt'
    opts=dict(init_from=str(parent),mode='mixed',sources=['ETTh1'],bank=str(mini_bank),run=str(tmp_path/'child'),
        selection='real',select_on=['ETTh1'],synthetic_fraction=.5,device='cpu',data_root=str(root),
        seed=0,updates=4,lr=1e-4,val_every=2,val_origins=2,synthetic_val_episodes=2,noise=.1,resume=None)
    return opts,root


def test_prior_reproducibility_and_shapes():
    c=PriorConfig(length=32,channels=4,independent_fraction=0)
    a,ma=sample_trajectory(1,0,0,c);b,mb=sample_trajectory(1,0,0,c)
    assert np.array_equal(a,b) and ma==mb and a.shape==(32,4)
    assert not ma['independent'] and 2<=ma['n_latents']<=4
    other,_=sample_trajectory(1,1,0,c);assert not np.array_equal(a,other)


def test_bank_split_and_boundaries(mini_bank):
    bank=SyntheticBank(mini_bank)
    a=bank.batch('train',8,20,8,2);assert a.target.shape==(2,20,7)
    assert a.inputs.z_context.shape==(2,8,7)
    assert torch.all(a.inputs.t_query[:,0]>a.inputs.t_context[:,-1])
    with pytest.raises(ValueError):bank.batch('train',16,17,3)
    train_ids={json.loads(s)['id'] for s in (mini_bank/'train_meta.jsonl').read_text().splitlines()}
    val_ids={json.loads(s)['id'] for s in (mini_bank/'val_meta.jsonl').read_text().splitlines()}
    assert not train_ids.intersection(val_ids)


def test_noise_reproducible_and_channel_subset(mini_bank):
    b=SyntheticBank(mini_bank)
    a=b.batch('train',8,6,4,channels=3,noise=.1);c=b.batch('train',8,6,4,channels=3,noise=.1)
    assert torch.equal(a.inputs.z_context,c.inputs.z_context)
    assert a.target.shape==(1,6,3)


def test_bank_checksum_guard(mini_bank):
    with (mini_bank/'train.npy').open('ab') as f:f.write(b'changed')
    with pytest.raises(RuntimeError):SyntheticBank(mini_bank)


def test_loss_scale_context_only(mini_bank):
    b=SyntheticBank(mini_bank).batch('train',8,6,4)
    pred=torch.zeros_like(b.target,requires_grad=True)
    before=b.inputs.z_context.clone()
    loss=synthetic_loss(pred,b);loss.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
    assert torch.equal(before,b.inputs.z_context)


def test_schedule_exact():
    assert sum(synth_step(i,'mixed',.5) for i in range(1,101))==50
    assert sum(synth_step(i,'mixed',.25) for i in range(1,101))==25
    assert not synth_step(1,'real',.5) and synth_step(1,'synthetic',.5)


def test_warm_start_continuation_and_eval(continuation_case):
    o,root=continuation_case;parent=checkpoints.read(o['init_from']);run=train(o)
    start=checkpoints.read(run/'start.pt');last=checkpoints.read(run/'last.pt')
    for k,v in parent['feature_state'].items():assert torch.equal(v,start['feature_state'][k])
    assert last['continuation_counts']=={'real':2,'synthetic':2}
    assert last['backbone_current_digest']==parent['backbone_current_digest']
    assert list(last['source_manifests'])==['ETTh1']
    with pytest.raises(PermissionError):evaluate_continuation(run/'best.pt',['ETTh2'],device='cpu',data_root=root,
                                                           split='test',out=run/'denied')
    m=evaluate_continuation(run/'best.pt',['ETTh2'],device='cpu',data_root=root,split='val',stride=12,out=run/'val')[0]
    assert m['regime']=='unseen_station' and m['debug_only']
    assert m['parent_sha256']==sha256_file(o['init_from'])


def test_resume_equal_to_uninterrupted(continuation_case):
    o,_=continuation_case;o['updates']=2;run=train(o)
    o['updates']=4;o['resume']=str(run/'last.pt');train(o)
    a=checkpoints.read(run/'last.pt')
    o['resume']=None;o['run']=str(run.parent/'uninterrupted');run2=train(o)
    b=checkpoints.read(run2/'last.pt')
    for k,v in a['feature_state'].items():assert torch.equal(v,b['feature_state'][k]),k


def test_select_on_unseen_rejected(continuation_case):
    o,_=continuation_case;o['select_on']=['ETTh2']
    with pytest.raises(ValueError,match='unseen'):train(o)


def test_synthetic_continuation_keeps_real_ancestry(continuation_case):
    o,_=continuation_case;o.update(mode='synthetic',sources=[],selection='synthetic',updates=2)
    run=train(o);s=checkpoints.read(run/'last.pt')
    assert list(s['source_manifests'])==['ETTh1']
    assert s['continuation_counts']=={'real':0,'synthetic':2}
    assert s['parent_sha256']==sha256_file(o['init_from'])


def test_import_arrow_shape_and_split(tmp_path):
    pa=pytest.importorskip('pyarrow');from pyarrow import ipc
    p=tmp_path/'upstream.arrow'
    rng=np.random.default_rng(80)
    rows=[rng.normal(size=32*9).astype(np.float32).tolist() for _ in range(8)]
    table=pa.table({'target':rows})
    with pa.OSFile(str(p),'wb') as out:
        with ipc.new_file(out,table.schema) as writer:writer.write_table(table)
    root=tmp_path/'imported';import_coreg_arrow([p],root,length=32,channels=7,val_count=2,max_series=8)
    b=SyntheticBank(root);assert b.arrays['train'].shape==(6,32,7)
    assert b.arrays['val'].shape==(2,32,7)
    assert b.manifest['generator']=='official-coreg-Arrow import'
