"""Update-zero transfer snapshots must be evaluable and exactly resumable."""
from copy import deepcopy
import csv
import json
from pathlib import Path

import pytest
import torch

from test_fresh_runner import CPUFixtureBackbone, fresh_case
from pfn_ts.synthetic import checkpoints, cli, runner
from pfn_ts.synthetic.config import load_config


ROOT=Path(__file__).parents[1]


def _same_state(actual,expected):
    assert actual.keys()==expected.keys()
    for key in actual:
        assert torch.equal(actual[key],expected[key]),key


def test_initialize_cli_forwards_transfer_without_training(tmp_path,monkeypatch):
    calls=[]
    monkeypatch.setattr(runner,'train',lambda cfg,run,**kwargs:
                        calls.append((cfg,run,kwargs)) or Path(run))
    monkeypatch.setattr(checkpoints,'read_initialization',
                        lambda _:pytest.fail('Explicit target config must not inherit source config'))
    cli.main(['initialize','--config',str(ROOT/'configs/experiment/synthetic_full40.yaml'),
              '--run',str(tmp_path/'initialized'),'--init-from','mlp/best.pt',
              '--device','cpu','--set','policy.feature_mode=trainable','--set','policy.mode=frozen'])
    cfg,run,kwargs=calls[0]
    assert cfg['run']['output_dir']==run and cfg['run']['device']=='cpu'
    assert cfg['backbone']['name']=='limix'
    assert cfg['policy']['feature_mode']=='trainable' and cfg['policy']['mode']=='frozen'
    assert kwargs==dict(init_from='mlp/best.pt',load_parts='features',initialize_only=True)


def test_initialize_cli_inherits_source_config_when_explicit_target_is_omitted(tmp_path,monkeypatch):
    parent=load_config(ROOT/'configs/experiment/synthetic_full40_mlp.yaml')
    original=deepcopy(parent)
    calls=[]
    monkeypatch.setattr(checkpoints,'read_initialization',lambda _:dict(config=parent))
    monkeypatch.setattr(runner,'train',lambda cfg,run,**kwargs:calls.append((cfg,kwargs)) or Path(run))
    cli.main(['initialize','--run',str(tmp_path/'initialized'),'--init-from','mlp/best.pt',
              '--load-parts','both','--device','cpu'])
    cfg,kwargs=calls[0]
    assert cfg['backbone']==parent['backbone']
    assert kwargs['load_parts']=='both' and kwargs['initialize_only']
    assert parent==original


def test_initialize_requires_source_and_does_not_accept_resume():
    parser=cli.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(['initialize','--run','new'])
    with pytest.raises(SystemExit):
        parser.parse_args(['initialize','--run','new','--init-from','source.pt','--resume','new/last.pt'])


@pytest.mark.parametrize('kwargs',[{},dict(init_from='source.pt',resume='new/last.pt')])
def test_initialize_api_rejects_missing_transfer_or_resume_before_loading(tmp_path,kwargs):
    with pytest.raises(ValueError,match='initialize_only requires --init-from'):
        runner.train({},tmp_path/'new',initialize_only=True,**kwargs)
    assert not (tmp_path/'new').exists()


def _train_mlp_parent(cfg,run,monkeypatch):
    from pfn_ts import model as model_module
    from pfn_ts.backbones.mlp import SharedMLPBackbone

    def factory(backbone_cfg):
        if backbone_cfg['name']=='mlp':
            return SharedMLPBackbone(backbone_cfg['lookback'],[])
        return CPUFixtureBackbone()

    monkeypatch.setattr(model_module,'build_backbone',factory)
    parent_cfg=deepcopy(cfg)
    parent_cfg['backbone'].update(name='mlp',mlp_hidden_dims=[],checkpoint_tasks=False)
    parent_cfg['policy'].update(mode='full',feature_mode='trainable')
    parent_cfg['training']['max_updates']=1
    runner.train(parent_cfg,run)
    return run/'last.pt'


def test_initialize_transfers_features_without_optimizer_sampling_or_real_data(fresh_case,monkeypatch):
    import pandas as pd
    from pfn_ts.synthetic import evaluator

    cfg,parent_run=fresh_case
    source=_train_mlp_parent(cfg,parent_run,monkeypatch)
    parent=checkpoints.read(source)
    destination=parent_run.parent/'initialized'
    cfg['policy'].update(mode='frozen',feature_mode='trainable')
    cfg['training']['scheduler']=dict(name='cosine',start_update=0,end_update=3,min_lr=1e-6)
    with monkeypatch.context() as guard:
        guard.setattr(torch.optim.AdamW,'step',lambda *a,**k:pytest.fail('Initialization performed an optimizer step'))
        guard.setattr(runner.ExhaustiveSampler,'batch',lambda *a,**k:pytest.fail('Initialization sampled training data'))
        guard.setattr(pd,'read_csv',lambda *a,**k:pytest.fail('Initialization read real CSV data'))
        guard.setattr(evaluator,'evaluate',lambda *a,**k:pytest.fail('Initialization performed ETT evaluation'))
        result=runner.train(cfg,destination,init_from=source,load_parts='features',initialize_only=True)
    assert result==destination
    for name in ('initial.pt','best.pt','last.pt'):
        saved=checkpoints.read(destination/name)
        assert saved['global_update']==0 and saved['phase']=='initial'
        _same_state(saved['feature_state'],parent['feature_state'])
        assert saved['backbone_identity']['adapter']=='CPUFixtureBackbone'
        assert saved['backbone_state'] is None
        assert saved['optimizer']['state']=={}
        assert saved['scheduler']['last_update']==0
        assert saved['throughput']['optimizer_updates']==0
        assert saved['throughput']['episodes']==0 and saved['throughput']['microbatches']==0
        assert saved['sampler_state']['cursor']==0 and saved['sampler_state']['phase'] is None
        assert sum(saved['sampler_state']['exposures'].values())==0
        assert saved['selection']['best_update']==0
        assert saved['provenance']['initialization']['load_parts']=='features'
        assert saved['provenance']['initialization']['source_update']==1
        loaded,_,_=checkpoints.load_model(destination/name,'cpu')
        assert not any(parameter.requires_grad for parameter in loaded.backbone.parameters())
    assert not (destination/'training_summary.json').exists()
    status=json.loads((destination/'status.json').read_text())
    assert status['status']=='initialized' and status['global_update']==0
    assert status['optimizer_updates']==0 and not status['test_evaluated']
    with (destination/'history.csv').open(newline='') as stream:
        assert list(csv.DictReader(stream))==[]
    with pytest.raises(FileExistsError):
        runner.train(cfg,destination,init_from=source,load_parts='features',initialize_only=True)


def test_initialized_resume_matches_uninterrupted_transfer(fresh_case,monkeypatch):
    from pfn_ts.synthetic.evaluator import _check_initial

    cfg,parent_run=fresh_case
    source=_train_mlp_parent(cfg,parent_run,monkeypatch)
    cfg['policy'].update(mode='frozen',feature_mode='trainable')
    cfg['training']['max_updates']=2
    cfg['training']['scheduler']=dict(name='cosine',start_update=0,end_update=2,min_lr=1e-6)
    destination=parent_run.parent/'initialized'
    runner.train(cfg,destination,init_from=source,load_parts='features',initialize_only=True)
    initial=checkpoints.read(destination/'initial.pt')
    initial_bytes=(destination/'initial.pt').read_bytes()
    runner.train(cfg,destination,resume=destination/'last.pt')
    resumed=checkpoints.read(destination/'last.pt')
    continuous=parent_run.parent/'continuous'
    runner.train(cfg,continuous,init_from=source,load_parts='features')
    expected=checkpoints.read(continuous/'last.pt')
    _same_state(resumed['feature_state'],expected['feature_state'])
    assert resumed['backbone_current_digest']==expected['backbone_current_digest']
    assert resumed['global_update']==expected['global_update']==2
    assert resumed['selection']==expected['selection']
    assert resumed['scheduler']==expected['scheduler']
    assert resumed['optimizer']['param_groups']==expected['optimizer']['param_groups']
    assert resumed['optimizer']['state'].keys()==expected['optimizer']['state'].keys()
    for parameter,state in resumed['optimizer']['state'].items():
        _same_state(state,expected['optimizer']['state'][parameter])
    assert torch.equal(resumed['rng']['torch'],expected['rng']['torch'])
    assert resumed['rng']['python']==expected['rng']['python']
    assert resumed['rng']['numpy']==expected['rng']['numpy']
    assert resumed['sampler_state']['exposures']==expected['sampler_state']['exposures']
    assert resumed['sampler_state']['cursor']==expected['sampler_state']['cursor']
    assert (destination/'initial.pt').read_bytes()==initial_bytes
    _check_initial(initial,resumed)
    assert (destination/'training_summary.json').is_file()
