"""Run from the repository root. Train never calls test evaluation."""
from __future__ import annotations
import argparse
from copy import deepcopy
from pathlib import Path
import json
import csv
import torch
from .config import load_config,validate
from .model import TemporalPFN
from .data.episodes import SeriesTable
from .engine.repro import seed_all,atomic_json,environment_info
from .engine.audit import split_audit,preflight
from .engine.trainer import train
from .engine.evaluator import evaluate
from .engine.checkpoints import read_checkpoint,restore_model


def eval_checkpoint(path,split,allow_test,device=None,lookback=None,horizon=None,stride=None,outdir=None):
    saved=read_checkpoint(path);cfg=deepcopy(saved['config'])
    cfg['evaluation']['allow_test']=allow_test
    if device: cfg['run']['device']=device
    if lookback: cfg['data']['lookback']=lookback
    if horizon: cfg['data']['horizon']=horizon
    if stride: cfg['evaluation']['stride']=stride
    validate(cfg);seed_all(cfg['run']['seed'],cfg['run']['deterministic'])
    table=SeriesTable.read(cfg['data'],time_feature_mode=cfg['module'].get('time_feature_mode','relative'));model=TemporalPFN(cfg).to(cfg['run']['device'])
    restore_model(model,saved,table)
    outdir=outdir or Path(path).parent/f"eval_{Path(path).stem}_{split}_L{cfg['data']['lookback']}_H{cfg['data']['horizon']}"
    result=evaluate(model,table,split,cfg,outdir,{'variant':'B1' if saved['phase']=='initial' and Path(path).stem=='initial' else 'B2',
                   'selected_epoch':saved['epoch'],'phase':saved['phase'],'seed':cfg['run']['seed'],
                   'backbone':model.backbone.identity(),'debug_only':model.backbone.debug_only})
    print(json.dumps(result,indent=2));return result


def baseline(cfg,split,allow_test,outdir=None):
    cfg=deepcopy(cfg);cfg['run']['variant']='B0';cfg['policy']['mode']='frozen'
    cfg['evaluation']['allow_test']=allow_test
    seed_all(cfg['run']['seed'],cfg['run']['deterministic'])
    table=SeriesTable.read(cfg['data'],time_feature_mode=cfg['module'].get('time_feature_mode','relative'));model=TemporalPFN(cfg).to(cfg['run']['device'])
    out=Path(outdir or cfg['run']['output_dir'])
    info={'variant':'B0','seed':cfg['run']['seed'],'backbone':model.backbone.identity(),'debug_only':model.backbone.debug_only}
    score=evaluate(model,table,split,cfg,out,info)
    for name in ['persistence','seasonal24']:
        if name=='seasonal24' and cfg['data']['lookback']<24: continue
        evaluate(None,table,split,cfg,out.parent/(out.name+'_'+name),
                 {'variant':name,'seed':cfg['run']['seed'],'debug_only':False},naive=name)
    print(json.dumps(score,indent=2))


def summarize(root,out):
    rows=[]
    for f in sorted(Path(root).rglob('metrics.json')):
        m=json.loads(f.read_text())
        rows.append({k:m.get(k) for k in ['variant','split','seed','lookback','horizon','stride','mse','mae','n_origins','phase','debug_only']}|{'path':str(f)})
    if not rows: raise FileNotFoundError(f'No metrics.json under {root}')
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(f'Wrote {out}; verify split/stride/L/H match before comparing rows.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    for name in ['audit','smoke','train','baseline','inspect-backbone']:
        s=sub.add_parser(name);s.add_argument('--config',default='configs/experiment/etth1_basic.yaml')
        s.add_argument('--set',action='append',default=[],metavar='key=value')
        if name=='train': s.add_argument('--resume')
        if name=='baseline':
            s.add_argument('--split',choices=['val','test'],default='val');s.add_argument('--allow-test',action='store_true');s.add_argument('--out')
    e=sub.add_parser('evaluate');e.add_argument('--checkpoint',required=True)
    e.add_argument('--split',choices=['val','test'],default='val');e.add_argument('--allow-test',action='store_true')
    e.add_argument('--device');e.add_argument('--lookback',type=int);e.add_argument('--horizon',type=int)
    e.add_argument('--stride',type=int);e.add_argument('--out')
    s=sub.add_parser('summarize');s.add_argument('--root',default='runs');s.add_argument('--out',default='runs/summary.csv')
    args=p.parse_args()
    if args.command=='evaluate':
        eval_checkpoint(args.checkpoint,args.split,args.allow_test,args.device,args.lookback,args.horizon,args.stride,args.out);return
    if args.command=='summarize': summarize(args.root,args.out);return
    cfg=load_config(args.config,args.set)
    if args.command=='train': train(cfg,args.resume);return
    if args.command=='baseline': baseline(cfg,args.split,args.allow_test,args.out);return
    table=SeriesTable.read(cfg['data'],time_feature_mode=cfg['module'].get('time_feature_mode','relative'))
    if args.command=='audit':
        info=split_audit(table,'artifacts/split_audit.json');print(json.dumps(info,indent=2));return
    seed_all(cfg['run']['seed'],cfg['run']['deterministic'])
    model=TemporalPFN(cfg).to(cfg['run']['device'])
    if args.command=='smoke':
        result=preflight(model,table,cfg,'artifacts/preflight.json');print(json.dumps(result,indent=2));return
    info={'identity':model.backbone.identity(),'parameters':{n:{'shape':list(p.shape),'trainable':p.requires_grad}
                                                            for n,p in model.backbone.named_parameters()}}
    atomic_json('artifacts/backbone_parameters.json',info)
    print(json.dumps({'identity':info['identity'],'n_parameters':sum(p.numel() for p in model.backbone.parameters()),
                      'n_trainable':sum(p.numel() for p in model.backbone.parameters() if p.requires_grad)},indent=2))

if __name__=='__main__': main()
