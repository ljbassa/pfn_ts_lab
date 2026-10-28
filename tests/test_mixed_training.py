"""CPU integration for balanced mixed-C MLP training and exact same-run resume."""
from copy import deepcopy
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from test_fresh_runner import fresh_case
from pfn_ts.data.episodes import EpisodeBatch, ForecastInputs
from pfn_ts.synthetic import checkpoints, runner
from pfn_ts.synthetic.config import load_config, normalize_config, validate_config
from pfn_ts.synthetic.validation import synthetic_metrics


ROOT=Path(__file__).parents[1]
MIX=[10,20,40,80,160]


def _same_tree(actual,expected):
    if isinstance(expected,torch.Tensor):
        assert torch.equal(actual,expected)
    elif isinstance(expected,dict):
        assert actual.keys()==expected.keys()
        for key in expected:
            _same_tree(actual[key],expected[key])
    elif isinstance(expected,(list,tuple)):
        assert len(actual)==len(expected)
        for observed,reference in zip(actual,expected):
            _same_tree(observed,reference)
    else:
        assert actual==expected


def test_mixed_mlp_training_resume_matches_continuous_and_reports_actual_coverage(fresh_case,monkeypatch):
    from pfn_ts import model as model_module
    from pfn_ts.backbones.registry import build_backbone
    import pandas as pd

    cfg,run=fresh_case
    monkeypatch.setattr(model_module,'build_backbone',build_backbone)
    monkeypatch.setattr(pd,'read_csv',lambda *a,**k:pytest.fail('Strict mixed training opened real CSV'))
    cfg['data']['channel_mix']=MIX.copy()
    cfg['backbone'].update(name='mlp',mlp_hidden_dims=[8],mlp_dropout=0.0,checkpoint_tasks=False)
    cfg['policy'].update(mode='full',feature_mode='trainable')
    cfg['training'].update(max_updates=1,batch_size=2,grad_accum_steps=5,val_every=1,
                           scheduler=dict(name='cosine',start_update=0,end_update=2,min_lr=1e-6))
    cfg['validation'].update(num_episodes=2,batch_size=1)
    runner.train(cfg,run)
    first=checkpoints.read(run/'last.pt')
    cfg['training']['max_updates']=2
    runner.train(cfg,run,resume=run/'last.pt')
    resumed=checkpoints.read(run/'last.pt')
    continuous_run=run.parent/'continuous_mixed'
    runner.train(cfg,continuous_run)
    continuous=checkpoints.read(continuous_run/'last.pt')
    for key in ('feature_state','backbone_state','optimizer','scheduler','sampler_state','rng','selection'):
        _same_tree(resumed[key],continuous[key])
    assert resumed['global_update']==continuous['global_update']==2
    assert first['throughput']['target_tasks']==2*sum(MIX)==620
    assert resumed['throughput']['target_tasks']==1240
    assert resumed['throughput']['forecast_values']==3*1240
    assert resumed['throughput']['microbatches']==10 and resumed['throughput']['episodes']==20
    exposure=resumed['throughput']['corpus_exposure']
    assert exposure['microbatches_per_channel_count']=={str(c):2 for c in MIX}
    assert exposure['episodes_per_channel_count']=={str(c):4 for c in MIX}
    assert exposure['source_corpus_unchanged'] and not exposure['all_source_channels_per_episode']
    assert exposure['total_target_tasks']==1240 and exposure['total_target_values']==3*1240
    assert resumed['training_schema']['source_channels']==160
    assert resumed['training_schema']['channel_mix']==MIX
    assert resumed['provenance']['real_gradient_exposure']==[]
    assert resumed['provenance']['real_selection_exposure']==[]
    with (run/'history.csv').open(newline='') as stream:
        history=list(csv.DictReader(stream))
    assert len(history)==2
    for row in history:
        assert sorted(json.loads(row['channel_counts']))==MIX
        assert int(row['target_tasks'])==620
        assert int(row['feature_width_min'])==49 and int(row['feature_width_max'])==649
        assert int(row['feature_width'])==649
    metrics=json.loads((run/'validation/update_0000002.json').read_text())
    synthetic=metrics['synthetic']
    assert synthetic['episodes']==10
    assert synthetic['channel_episode_counts']=={str(c):2 for c in MIX}
    assert sorted(map(int,synthetic['channels']))==MIX
    assert synthetic['overall']==pytest.approx(sum(synthetic['channels'].values())/len(MIX))
    assert metrics['selection_metric']==synthetic['overall']
    fixed=json.loads((run/'validation_episodes.json').read_text())
    assert fixed['total_num_episodes']==10 and fixed['episodes_per_channel_count']==2
    assert fixed['paired_base_windows_across_channel_counts']
    status=json.loads((run/'status.json').read_text())
    assert status['global_update']==2 and status['status']!='initialized'


def test_mixed_validation_macro_weights_channel_counts_instead_of_elements_or_episode_totals():
    class ZeroPrediction(nn.Module):
        cfg={'module':{'context_std_eps':1e-3}}

        def forward(self,inputs):
            return inputs.z_context.new_zeros((1,1,inputs.z_context.shape[-1]))

    def batch(channels,target):
        context=torch.tensor([-1.,1.]).reshape(1,2,1).expand(1,2,channels)
        inputs=ForecastInputs(context,torch.tensor([[0.,1.]]),torch.tensor([[2.]]))
        return EpisodeBatch(inputs,torch.full((1,1,channels),float(target)),torch.tensor([2]))

    batches=[batch(1,1),batch(1,1),batch(4,4)]
    fixed=SimpleNamespace(manifest={'channel_mix':[1,4],
                                   'episodes':[{'family':'independent'},{'family':'independent'},
                                               {'family':'correlated'}]},
                          digest='fixture',batches=lambda batch_size:iter(batches))
    model=ZeroPrediction().train()
    rng=torch.random.get_rng_state()
    metrics=synthetic_metrics(model,fixed,'cpu')
    assert metrics['channels']=={'1':1.,'4':16.}
    assert metrics['channel_episode_counts']=={'1':2,'4':1}
    assert metrics['overall']==8.5
    assert metrics['overall']!=pytest.approx((1+1+4*16)/6)
    assert metrics['overall']!=pytest.approx((1+1+16)/3)
    assert model.training and torch.equal(torch.random.get_rng_state(),rng)


def test_example_mixed_mlp_and_pfn_transfer_configs_preserve_frontend_architecture():
    mixed=load_config(ROOT/'configs/experiment/synthetic_mixed_mlp.yaml')
    adapted=load_config(ROOT/'configs/experiment/synthetic_mlp_to_pfn40.yaml')
    assert mixed['profile_name']=='mixed_channels'
    assert mixed['data']['channels']==160 and mixed['data']['channel_mix']==MIX
    assert (mixed['data']['lookback'],mixed['data']['horizon'])==(96,96)
    assert mixed['backbone']['name']=='mlp' and mixed['policy']['mode']=='full'
    assert mixed['training']['grad_accum_steps']%len(MIX)==0
    assert mixed['module']==adapted['module']
    assert adapted['profile_name']=='full40' and adapted['data']['channels']==40
    assert adapted['data']['channel_mix']==[] and adapted['backbone']['name']=='limix'
    assert adapted['policy']['mode']=='frozen' and adapted['policy']['feature_mode']=='trainable'


@pytest.mark.parametrize('field,value,match',[
    ('profile_name','full160','explicit mixed_channels profile'),
    ('data.channels',40,'within the source corpus'),
    ('data.lookback',8,'C160 source'),
    ('data.horizon',8,'C160 source'),
    ('data.channel_mix',[],'explicit channel_mix'),
    ('data.channel_mix',[10,10],'distinct positive'),
    ('data.channel_mix',[10,161],'distinct positive'),
    ('data.channel_mix','10,20','must be a list'),
    ('training.grad_accum_steps',4,'multiple of len'),
    ('module.features_per_variable',2,'p=4 and d_psi=9'),
])
def test_invalid_mixed_training_configs_fail_before_training(field,value,match):
    cfg=load_config(ROOT/'configs/experiment/synthetic_mixed_mlp.yaml')
    node=cfg
    parts=field.split('.')
    for part in parts[:-1]:
        node=node[part]
    node[parts[-1]]=value
    with pytest.raises(ValueError,match=match):
        validate_config(cfg)


def test_legacy_fixed_channel_configs_gain_empty_mix_without_changing_resume_identity():
    cfg=load_config(ROOT/'configs/experiment/synthetic_full40.yaml')
    legacy=deepcopy(cfg)
    del legacy['data']['channel_mix']
    normalized=normalize_config(legacy)
    assert normalized['data']['channel_mix']==[]
    assert 'channel_mix' not in legacy['data']
    assert runner._resume_config(legacy)==runner._resume_config(cfg)
