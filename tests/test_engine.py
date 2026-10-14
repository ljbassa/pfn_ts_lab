from copy import deepcopy
from pathlib import Path
import json
import pytest
import torch
from pfn_ts.config import load_config
from pfn_ts.engine.trainer import train
from pfn_ts.engine.evaluator import evaluate
from pfn_ts.engine.checkpoints import read_checkpoint,restore_model
from pfn_ts.data.episodes import SeriesTable
from pfn_ts.model import TemporalPFN
from pfn_ts.cli import eval_checkpoint


def test_config_composition_and_override():
    p=Path(__file__).parents[1]/'configs/experiment/etth1_basic.yaml'
    cfg=load_config(p,['run.seed=5','training.lr=0.0002'])
    assert cfg['run']['seed']==5 and cfg['data']['lookback']==96
    with pytest.raises(KeyError): load_config(p,['training.lrr=0.1'])


def test_test_guard(cfg):
    m=TemporalPFN(cfg);table=SeriesTable.read(cfg['data'])
    with pytest.raises(PermissionError): evaluate(m,table,'test',cfg)


def test_training_checkpoint_and_separate_evaluation(cfg):
    cfg['training']['epochs']=1
    run=train(cfg)
    assert (run/'initial.pt').exists() and (run/'best.pt').exists() and (run/'last.pt').exists()
    summary=json.loads((run/'training_summary.json').read_text())
    assert not summary['test_evaluated'] and summary['frozen_state_unchanged']
    initial=read_checkpoint(run/'initial.pt');assert initial['backbone_state'] is None
    model=TemporalPFN(cfg);table=SeriesTable.read(cfg['data']);restore_model(model,initial,table)
    score=eval_checkpoint(run/'best.pt','val',False,device='cpu')
    assert score['debug_only'] and score['n_origins']>0
    with pytest.raises(PermissionError): eval_checkpoint(run/'best.pt','test',False,device='cpu')
    test=eval_checkpoint(run/'best.pt','test',True,device='cpu')
    assert test['split']=='test' and test['lookback']==8
    # Running the separate evaluator must not update the saved experiment.
    after=read_checkpoint(run/'initial.pt')
    assert after['backbone_current_digest']==initial['backbone_current_digest']


def test_resume(cfg):
    cfg['training']['epochs']=1
    run=train(cfg)
    c=deepcopy(cfg);c['training']['epochs']=2
    train(c,resume=run/'last.pt')
    last=read_checkpoint(run/'last.pt')
    assert last['epoch']==1 and last['step']==4


def test_debug_backbone_no_silent_scientific_use(cfg):
    cfg['training']['allow_debug_backbone']=False
    with pytest.raises(ValueError,match='not a PFN'): train(cfg)


def test_resume_rejects_isolated_relocation(cfg):
    cfg['training']['epochs']=1
    run=train(cfg)
    c=deepcopy(cfg);c['training']['epochs']=2;c['run']['output_dir']=str(run.parent/'other_run')
    with pytest.raises(ValueError,match='SAME run directory'):
        train(c,resume=run/'last.pt')
    assert not (Path(c['run']['output_dir'])/'config.json').exists()


def test_restore_rejects_changed_dataset_interpretation(cfg):
    cfg['training']['epochs']=1
    run=train(cfg);saved=read_checkpoint(run/'initial.pt')
    altered=deepcopy(cfg);altered['data']['columns']=list(reversed(altered['data']['columns']))
    table=SeriesTable.read(altered['data']);model=TemporalPFN(altered)
    with pytest.raises(RuntimeError,match='interpretation changed'):
        restore_model(model,saved,table)
