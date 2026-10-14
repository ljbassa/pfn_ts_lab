"""Offline regression tests. Debug ridge is a test double, NOT reported PFN accuracy."""
from copy import deepcopy
from pathlib import Path
import csv
import json
import numpy as np
import pandas as pd
import pytest
import torch
from pfn_ts.data.episodes import EpisodeDataset, SeriesTable
from pfn_ts.engine.trainer import train as legacy_train
from pfn_ts.engine.checkpoints import read_checkpoint
from pfn_ts.engine.repro import state_digest
from pfn_ts.multidata import data as md
from pfn_ts.multidata import runner, checkpoints

@pytest.fixture
def ett_case(cfg, tmp_path, monkeypatch):
    root=tmp_path/'data';root.mkdir()
    rng=np.random.default_rng(62)
    for n,s in list(md.SPECS.items()):
        k=1 if s.step_hours==1 else 4
        spec=md.ETTSpec(n,s.station,s.step_hours,96*k,144*k,192*k)
        monkeypatch.setitem(md.SPECS,n,spec)
        t=np.arange(192*k)*s.step_hours
        frame=pd.DataFrame({'date':pd.date_range('2000-01-01',periods=len(t),freq=pd.Timedelta(hours=s.step_hours))})
        for j,col in enumerate(md.COLUMNS):
            frame[col]=(1+0.2*int(n[-1]))*np.sin(t/(4+j))+0.01*rng.normal(size=len(t))+j
        frame.to_csv(root/f'{n}.csv',index=False)
    c=deepcopy(cfg)
    c['data']=md.data_config('ETTh1',root,8,6)
    c['run']['output_dir']=str(tmp_path/'multi_run')
    c['training'].update(allow_debug_backbone=True,require_preflight=True,log_every=1)
    c['evaluation'].update(batch_size=1,save_predictions=True)
    o=dict(sources=['ETTh1'],select_on=None,exclude_station=None,data_root=str(root),
           updates=4,val_every=2,val_origins=3,patience=0,train_fraction=1.)
    return c,o,root

def test_native_minute_and_audit(ett_case):
    _,_,root=ett_case
    t=md.read_table('ETTm2',root,8,6)
    assert float(t.hours[1]-t.hours[0])==.25
    assert runner.audit_indices(t)['target_intersections']['train__test']==0
    d=md.data_config('ETTm2',root,8,6)
    assert d['train_end']==384 and not d['require_hourly']

def test_prefix_pool_excludes_unavailable_rows(ett_case):
    _,_,root=ett_case;t=md.read_table('ETTh1',root,8,6)
    ds,pool,std,end=md.train_pool(t,.5)
    assert end==48
    assert all(ds.origins[int(i)]+6<=48 for i in pool)
    assert torch.allclose(std,t.values[:48].double().std(0,correction=0).float())
    with pytest.raises(ValueError):md.train_pool(t,.01)

def test_station_group_labels(ett_case):
    assert md.provenance(['ETTh1'],'ETTm1')==('same_station_cross_resolution',False)
    assert md.provenance(['ETTh1','ETTm1'],'ETTm2')==('unseen_station',True)
    assert md.provenance(['ETTh1','ETTh2'],'ETTh2')==('in_domain_future',False)

def test_source_only_selection_guard(ett_case):
    c,o,_=ett_case;o['select_on']=['ETTh2']
    with pytest.raises(ValueError,match='SOURCE'):runner.train(c,o)
    o['select_on']=None;o['exclude_station']='station1'
    with pytest.raises(ValueError,match='held-out station'):runner.train(c,o)

def test_balanced_training_and_new_checkpoint(ett_case):
    c,o,root=ett_case;o['sources']=['ETTh1','ETTh2'];o['select_on']=['ETTh2']
    run=runner.train(c,o)
    s=checkpoints.read(run/'last.pt')
    summary=json.loads((run/'training_summary.json').read_text())
    assert summary['source_updates']=={'ETTh1':2,'ETTh2':2}
    assert summary['matched_update_budget'] and summary['frozen_state_unchanged']
    assert not summary['test_evaluated']
    assert set(s['source_manifests'])=={'ETTh1','ETTh2'}
    assert s['backbone_state'] is None
    restored,_,_=checkpoints.load(run/'best.pt','cpu',root)
    assert state_digest(restored.backbone)==s['backbone_current_digest']

def test_cross_dataset_evaluation_b0_b1_b2(ett_case):
    c,o,root=ett_case;o['updates']=2;run=runner.train(c,o)
    with pytest.raises(PermissionError):
        runner.evaluate_checkpoint(run/'best.pt',['ETTh2'],device='cpu',data_root=root,
                                   out=run/'denied')
    scores=runner.evaluate_checkpoint(run/'best.pt',['ETTh2'],device='cpu',data_root=root,
              split='test',allow_test=True,stride=12,out=run/'transfer',require_unseen_station=True)
    assert len(scores)==4 # B0/B1/B2 + persistence; L=8 cannot form daily baseline.
    for s in [v for v in scores if v['variant'] in ['B0','B1','B2']]:
        assert s['dataset']=='ETTh2' and s['regime']=='unseen_station'
        assert not s['target_used_for_gradient_updates']
        assert s['n_variables']==7 and s['debug_only']
    assert (run/'transfer/ETTh2/B2_test/predictions.npz').is_file()
    p=runner.summarize(run/'transfer',run/'summary.csv')
    assert len(pd.read_csv(p))==4
    with pytest.raises(ValueError,match='NOT an unseen station'):
        runner.evaluate_checkpoint(run/'best.pt',['ETTm1'],device='cpu',data_root=root,
              allow_test=True,require_unseen_station=True,out=run/'bad_related')

def test_source_integrity_not_silently_bypassed(ett_case):
    c,o,root=ett_case;o['updates']=2;run=runner.train(c,o)
    path=root/'ETTh1.csv';path.write_text(path.read_text()+'\n')
    with pytest.raises(RuntimeError,match='Source data verification'):
        checkpoints.load(run/'best.pt','cpu',root)

def test_existing_legacy_checkpoint_transfer(ett_case):
    c,o,root=ett_case
    c['training'].update(epochs=1,steps_per_epoch=1)
    c['run']['output_dir']=str(Path(c['run']['output_dir']).parent/'legacy')
    run=legacy_train(c)
    saved=read_checkpoint(run/'best.pt')
    assert 'suite_format' not in saved
    scores=runner.evaluate_checkpoint(run/'best.pt',['ETTh2'],device='cpu',data_root=root,
                   split='val',out=run/'transfer',stride=12,variants=['B2'])
    assert scores[0]['regime']=='unseen_station'

def test_metric_std_never_enters_forecasting(ett_case):
    c,o,root=ett_case;o['updates']=2;run=runner.train(c,o)
    model,_,cfg=checkpoints.load(run/'best.pt','cpu',root)
    t=md.read_table('ETTh2',root,8,6)
    a=runner.evaluate(model,t,'ETTh2',cfg,split='val',stride=12,out=run/'metric_a')
    t.train_std=t.train_std*10
    b=runner.evaluate(model,t,'ETTh2',cfg,split='val',stride=12,out=run/'metric_b')
    za=np.load(run/'metric_a/predictions.npz');zb=np.load(run/'metric_b/predictions.npz')
    assert np.array_equal(za['pred'],zb['pred'])
    assert b['mse']==pytest.approx(a['mse']/100,rel=1e-5)

def test_minute_daily_naive_uses_96_samples(ett_case):
    c,_,root=ett_case;t=md.read_table('ETTm1',root,96,6)
    out=Path(c['run']['output_dir'])/'daily'
    runner.evaluate(None,t,'ETTm1',c,split='val',stride=48,naive='seasonal_day',out=out)
    z=np.load(out/'predictions.npz');o=int(z['origins'][0])
    np.testing.assert_array_equal(z['pred'][0],t.values[o-96:o-96+6].numpy())

def test_resume_matches_fixed_budget_training(ett_case):
    c,o,root=ett_case;o['sources']=['ETTh1','ETTh2'];o['updates']=2
    run=runner.train(c,o);o['updates']=4
    runner.train(c,o,resume=run/'last.pt')
    resumed=checkpoints.read(run/'last.pt')
    c2=deepcopy(c);c2['run']['output_dir']=str(run.parent/'uninterrupted')
    run2=runner.train(c2,o);full=checkpoints.read(run2/'last.pt')
    assert resumed['step']==full['step']==4
    for k in full['feature_state']:
        assert torch.equal(resumed['feature_state'][k],full['feature_state'][k]),k

def test_validation_subset_not_one_midnight_phase(ett_case):
    _,_,root=ett_case;t=md.read_table('ETTh1',root,8,6)
    ds=md.stratified_origins(EpisodeDataset(t,'val'),12)
    phases={o%24 for o in ds.origins}
    assert len(phases)>1
