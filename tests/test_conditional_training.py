"""Actual trainer integration on explicitly synthetic CPU debug fixtures."""
from copy import deepcopy
from pathlib import Path
import json

import numpy as np
import pytest
import torch

from pfn_ts.synthetic import runner, checkpoints
from pfn_ts.synthetic.config import load_config
from pfn_ts.synthetic.corpus import import_arrow, CorpusBank
from pfn_ts.synthetic.conditional_corpus import ConditionalCorpusBank
from test_fresh_corpus import write_arrow


def pulse_bank(tmp_path, name, seed=1, purpose='train'):
    rng = np.random.default_rng(seed)
    t = np.arange(256)
    pulse = 3*((t>=120)&(t<160))
    def row(channels):
        return (rng.uniform(5,20,size=(channels,1))+pulse[None]).astype(np.float32)
    c,i = tmp_path/f'{name}_c.arrow',tmp_path/f'{name}_i.arrow'
    write_arrow(c,[row(20) for _ in range(3)])
    write_arrow(i,[row(1).reshape(-1) for _ in range(61)])
    return import_arrow([c],[i],tmp_path/name, origin='test_fixture',namespace=name,
        purpose=purpose,recipe={'conditional_pulse_fixture':True},length=256,channels=20,smoke=True)


def fixture_config(tmp_path):
    train=pulse_bank(tmp_path,'train')
    val=pulse_bank(tmp_path,'val',seed=2,purpose='validation')
    cfg=load_config(Path(__file__).parents[1]/'configs/experiment/synthetic_full160.yaml')
    cfg.update(profile_name='debug_smoke',debug_smoke=True)
    cfg['data'].update(train_corpus=str(train),validation_corpus=str(val),channels=20,
        channel_mix=[7,16],lookback=72,horizon=16,crop_stride=1,independent_first_updates=0)
    cfg['module'].update(d_model=8,n_heads=2,n_layers=1,features_per_variable=2,
        time_feature_mode='relative',dropout=.2)
    cfg['backbone'].update(name='debug_ridge',checkpoint_tasks=False,task_chunk_size=4)
    cfg['run'].update(seed=42,device='cpu',target_devices=[])
    cfg['training'].update(max_updates=2,val_every=1,save_last_every=1,grad_accum_steps=2,
        target_chunk_size=4,allow_debug_backbone=True,log_every=1)
    cfg['validation'].update(num_episodes=2,batch_size=1,channels=20,
        event_panel={'enabled':True,'seed':910125})
    cfg['conditional_events']={'event_mode':'conditional','seed':91}
    return cfg


def test_opt_in_bank_selection_common_validation_and_resume(tmp_path,monkeypatch):
    cfg=fixture_config(tmp_path)
    legacy=deepcopy(cfg)
    del legacy['conditional_events']
    old_bank,_,_,_=runner._banks(legacy,tmp_path/'old')
    assert type(old_bank) is CorpusBank
    outputs={}
    for mode in ('off','legacy_random','conditional'):
        current=deepcopy(cfg)
        current['conditional_events']['event_mode']=mode
        run=tmp_path/mode
        runner.train(current,run)
        outputs[mode]=checkpoints.read(run/'last.pt')
        metric=json.loads((run/'validation'/'update_0000002.json').read_text())
        diagnostics=metric['synthetic']['conditional_event_diagnostics']
        assert diagnostics['groups']
        assert outputs[mode]['global_update']==2
        assert json.loads((run/'training_summary.json').read_text())['frozen_state_unchanged']
    assert len({c['fixed_validation_sha256'] for c in outputs.values()})==1
    assert len({c['throughput']['pairing_lineage']['base_crop_sha256'] for c in outputs.values()})==1
    for key,value in checkpoints.read(tmp_path/'off'/'initial.pt')['feature_state'].items():
        assert torch.equal(value,checkpoints.read(tmp_path/'conditional'/'initial.pt')['feature_state'][key])
    run=tmp_path/'resumed'
    original=runner.full_target_backward
    count=0
    def interrupt(*args,**kwargs):
        nonlocal count
        count+=1
        if count==3:
            raise KeyboardInterrupt('conditional fixture interruption')
        return original(*args,**kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(runner,'full_target_backward',interrupt)
        with pytest.raises(KeyboardInterrupt):
            runner.train(cfg,run)
    assert checkpoints.read(run/'last.pt')['global_update']==1
    runner.train(cfg,run,resume=run/'last.pt')
    actual=checkpoints.read(run/'last.pt')
    expected=outputs['conditional']
    for key,value in expected['feature_state'].items():
        assert torch.equal(value,actual['feature_state'][key])
    for key in ('pairing_lineage','event_statistics'):
        assert actual['throughput'][key]==expected['throughput'][key]
    altered=deepcopy(cfg)
    altered['conditional_events']['delay_steps']=17
    with pytest.raises(ValueError,match='Resume changes protocol/config'):
        runner.train(altered,run,resume=run/'last.pt')


def test_fixed_family_panel_and_future_targets_are_loss_only(tmp_path):
    cfg=fixture_config(tmp_path)
    cfg['conditional_events']['family']='observed_hold'
    cfg['training']['max_updates']=1
    run=tmp_path/'family'
    runner.train(cfg,run)
    model,saved,_=checkpoints.load_model(run/'last.pt',device='cpu')
    bank,_,fixed,_=runner._banks(cfg,run)
    assert isinstance(bank,ConditionalCorpusBank)
    assert fixed.manifest['event_weights']=={'observed_hold':1.}
    value=next(fixed.batches())
    before=model(value.inputs)
    value.target.add_(123)
    assert torch.equal(before,model(value.inputs))
    assert not {'audit','family','driver_channels','gate'}.intersection(vars(value.inputs))
