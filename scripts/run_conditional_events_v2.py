#!/usr/bin/env python3
"""Run one selected prior, using the existing trainer and a common v2 panel."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['PYTHONNOUSERSITE']='1'

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts'))

from run_conditional_events import select_device, manifest
from pfn_ts.synthetic.config import load_config, normalize_config, validate_config
from pfn_ts.synthetic.conditional_v2 import validate_v2_config
from pfn_ts.engine.repro import atomic_json,python_source_digest


def resolve(args,device):
    cfg=load_config(args.config)
    method=validate_v2_config(cfg['conditional_events'])
    cfg['validation']['conditional_v2_panel']=deepcopy(method)
    if args.mode in ('conditional_v2','parameter_randomization_only'):
        method['normal_carrier']=args.mode=='conditional_v2'
        cfg['conditional_events']=method
    elif args.mode=='conditional_v1':
        old=load_config('configs/conditional_events/conditional_v1.yaml')
        cfg['conditional_events']=old['conditional_events']
    else:
        cfg.pop('conditional_events')
        cfg['events'].update(enabled=args.mode=='legacy_random')
    profile='smoke' if args.stage=='smoke' else args.profile
    if profile in ('smoke','proxy'):
        cfg['training'].update(max_updates=2 if profile=='smoke' else 1000,
            val_every=2 if profile=='smoke' else 250,save_last_every=1 if profile=='smoke' else 10)
        cfg['validation']['num_episodes']=2
    target_devices=getattr(args,'target_devices',None)
    if target_devices and target_devices[0]!=device:
        raise ValueError('First --target-devices entry must match --device')
    cfg['run'].update(seed=args.seed,device=device,
        target_devices=list(target_devices) if target_devices else [device] if device.startswith('cuda') else [])
    run=Path(args.output_root)/'conditional_v2'/profile/args.mode/f'seed_{args.seed}'
    cfg['run']['output_dir']=str(run)
    cfg['conditional_study']=dict(suite_id='conditional_v2',profile=profile,mode=args.mode,
        seed=args.seed,source_sha256=python_source_digest(ROOT/'src/pfn_ts'),
        comparison='common held-out v2 panel; natural pool reported separately',
        randomization_only_scope='v2 recurrence/clock retained, normal carrier disabled; no evidence filtering in either arm')
    cfg=normalize_config(cfg)
    validate_config(cfg)
    return cfg,run


def preflight(cfg,num):
    from pfn_ts.synthetic.conditional_v2_corpus import ConditionalV2CorpusBank,QuotaExhausted
    from pfn_ts.synthetic.lengths import resolve_length_pairs
    method=cfg.get('conditional_events',{})
    if method.get('version')!='conditional_v2':
        method=cfg['validation']['conditional_v2_panel']
    d=cfg['data']
    bank=ConditionalV2CorpusBank(d['train_corpus'],conditional_events=method,
        time_feature_mode=cfg['module']['time_feature_mode'],calendar_shift=d.get('calendar_shift'))
    accepted,underlying,evidence,failures,examples=Counter(),Counter(),Counter(),[],[]
    pairs=resolve_length_pairs(d)
    widths=d.get('channel_mix') or [d['channels']]
    def reference(regime,index):
        import numpy as np
        ref=dict(family=regime,trajectory=index%bank.family_inventory[regime]['trajectories'],
                 start=0,noise_seed=cfg['run']['seed']+index)
        C=widths[(index//len(pairs))%len(widths)]
        channels=np.random.default_rng(cfg['run']['seed']+index).choice(bank.channels,C,replace=False)
        ref['channel_indices']=sorted(map(int,channels))
        return ref
    for regime in ('independent','correlated'):
        for index in range(num):
            L,H=pairs[index%len(pairs)]
            ref=reference(regime,index)
            try:
                bank.episode(ref,L,H,noise=d['noise'])
            except QuotaExhausted as exc:
                failures.append(exc.audit)
                continue
            meta=bank.last_event_metadata
            accepted[meta['family']]+=1;underlying[meta['response_family']]+=1
            for key,value in meta['episode_audit'].items():
                if type(value) is bool:evidence[key]+=int(value)
            if len(examples)<8:examples.append(deepcopy(meta))
    # Same natural system pool is independent of retrospective quota acceptance.
    natural=Counter()
    for index in range(num):
        L,H=pairs[index%len(pairs)]
        ref=reference('correlated',index);ref['v2_sampling']='natural'
        bank.episode(ref,L,H,noise=d['noise'])
        natural[bank.last_event_metadata['family']]+=1
    return dict(status='passed' if not failures else 'failed',accepted_strata=dict(accepted),
        accepted_underlying_families=dict(underlying),natural_pool=dict(natural),
        structural_evidence=dict(evidence),statistics=bank.event_statistics(),examples=examples,
        failures=failures,cpu_cores=1,
        note='Per-regime shuffled 20-acceptance quota cycles (10/3/2/3/2); finite exhaustion is an error. '
             'Natural and stratified distributions differ. Structural evidence is not identified mechanism.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',required=True,choices=['inspect','preflight','smoke','train','validate','evaluate'])
    p.add_argument('--mode',choices=['off','legacy_random','conditional_v1','parameter_randomization_only','conditional_v2'],default='conditional_v2')
    p.add_argument('--config',default='configs/conditional_events/conditional_v2.yaml')
    p.add_argument('--profile',choices=['smoke','proxy','full'],default='proxy')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--device')
    p.add_argument('--target-devices',nargs='+',
        help='Target-parallel devices; the first is the primary device and must match --device when specified')
    p.add_argument('--cpu-core',type=int)
    p.add_argument('--output-root',default='runs/conditional_events')
    p.add_argument('--num-trajectories',type=int,default=20)
    p.add_argument('--resume')
    p.add_argument('--checkpoint')
    p.add_argument('--max-runtime-hours',type=float)
    p.add_argument('--out')
    p.add_argument('--datasets',nargs='+',choices=['ETTh1','ETTh2'],default=['ETTh1','ETTh2'])
    p.add_argument('--context-len',type=int,default=96)
    p.add_argument('--pred-len',type=int,default=96)
    p.add_argument('--stride',type=int,default=96)
    args=p.parse_args()
    os.chdir(ROOT)
    allowed=os.sched_getaffinity(0)
    core=min(allowed) if args.cpu_core is None else args.cpu_core
    if core not in allowed:p.error('CPU core is outside allowed affinity')
    os.sched_setaffinity(0,{core})
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    primary=args.device or (args.target_devices[0] if args.target_devices else None)
    device=(primary or 'cpu') if args.stage in ('inspect','preflight') else select_device(primary)
    cfg,run=resolve(args,device)
    if args.stage=='inspect':
        result=dict(run=str(run),config=cfg,cpu_cores=1)
    elif args.stage=='preflight':
        if args.num_trajectories<1:p.error('--num-trajectories must be positive')
        result=preflight(cfg,args.num_trajectories)
        target=Path(args.out) if args.out else run/'preflight.json'
        atomic_json(target,result)
        print(json.dumps(dict(path=str(target),**{k:v for k,v in result.items() if k not in ('statistics','examples','failures')}),indent=2))
        if result['status']!='passed':raise SystemExit(1)
        return
    elif args.stage in ('smoke','train'):
        from pfn_ts.synthetic import runner,checkpoints
        if args.resume and checkpoints.read(args.resume)['config']['training']['max_updates']!=cfg['training']['max_updates']:
            raise ValueError('Resume must preserve optimizer budget')
        runner.train(cfg,run,resume=args.resume,max_runtime_hours=args.max_runtime_hours)
        if cfg.get('conditional_events') is None:
            # Common manifest helper expects a method field only for its report.
            cfg['conditional_events']={'event_mode':args.mode}
        manifest(run,cfg)
        report=json.loads((run/'run_manifest.json').read_text())
        report['note']='Fresh seeded frontend; common v2 validation. Training distributions differ by named mode.'
        atomic_json(run/'run_manifest.json',report)
        result=dict(run=str(run),checkpoint=str(run/'best.pt'),device=device)
    else:
        from pfn_ts.synthetic import runner,checkpoints
        checkpoint=Path(args.checkpoint) if args.checkpoint else run/'best.pt'
        saved=checkpoints.read(checkpoint)
        if any(saved['config'].get('conditional_study',{}).get(k)!=cfg['conditional_study'][k] for k in ('suite_id','profile','mode','seed')):
            raise ValueError('Checkpoint does not match requested v2 study')
        if args.stage=='validate':
            result=runner.validate_checkpoint(checkpoint,Path(args.out) if args.out else run/'validation_v2.json',device=device)
        else:
            from pfn_ts.synthetic.evaluator import evaluate
            result=evaluate(checkpoint,args.datasets,out=Path(args.out) if args.out else run/'evaluation'/f'L{args.context_len}_H{args.pred_len}_s{args.stride}',
                device=device,split='test',allow_test=True,stride=args.stride,batch_size=1,
                context_length=args.context_len,prediction_length=args.pred_len,variants=('B2',))
    print(json.dumps(result,indent=2,ensure_ascii=False,default=str))


if __name__=='__main__':main()
