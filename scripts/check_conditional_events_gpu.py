#!/usr/bin/env python3
"""Bounded real-LimiX gradient smoke: one update per family, no formal run."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['PYTHONNOUSERSITE']='1'

import argparse
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device')
    parser.add_argument('--out',default='artifacts/conditional_event_v1_gpu_smoke.json')
    args=parser.parse_args()
    os.chdir(ROOT)
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    import numpy as np
    import torch
    from run_conditional_events import select_device
    from pfn_ts.synthetic.config import load_config
    from pfn_ts.synthetic.conditional_events import validate_conditional_config,render_event
    from pfn_ts.synthetic.conditional_corpus import ConditionalCorpusBank
    from pfn_ts.synthetic.optimization import full_target_backward
    from pfn_ts.model import TemporalPFN
    from pfn_ts.engine.repro import atomic_json,seed_all,state_digest,python_source_digest
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    device=select_device(args.device)
    cfg=load_config('configs/conditional_events/conditional_v1.yaml')
    cfg['conditional_events']=validate_conditional_config(cfg['conditional_events'])
    cfg['run'].update(device=device,target_devices=[device],seed=0)
    seed_all(0,True)
    model=TemporalPFN(cfg).to(device).train()
    initial=deepcopy(model.feature_generator.state_dict())
    frozen=state_digest(model.backbone)
    bank=ConditionalCorpusBank(cfg['data']['train_corpus'],
        conditional_events=cfg['conditional_events'],
        time_feature_mode=cfg['module']['time_feature_mode'],calendar_shift=cfg['data']['calendar_shift'])
    results=[]
    for family in ('transient_shock','permanent_shift','amplitude_suppression','observed_hold','flat_hold_stress'):
        model.feature_generator.load_state_dict(initial)
        optimizer=torch.optim.AdamW(model.optimizer_groups(),weight_decay=cfg['training']['weight_decay'])
        optimizer.zero_grad(set_to_none=True)
        ref=dict(family='correlated',trajectory=0,start=0,
                 event_family='observed_hold' if family=='flat_hold_stress' else family)
        _,clean,audit=bank.trajectory_with_events(ref,cfg['data']['noise'])
        if family=='flat_hold_stress':
            cut=256
        else:
            cut=audit['source_onset']+8
            if family in ('observed_hold','amplitude_suppression') and audit['source_release'] is not None:
                cut=audit['source_release']+8
            cut=min(max(cut,96),bank.length-96)
        ref['start']=cut-96
        batch=bank.batch([ref],96,96,noise=cfg['data']['noise'])
        if family=='flat_hold_stress':
            state=np.zeros(bank.length,dtype=bool)
            state[128:300]=True
            _,values,_=render_event(clean,'observed_hold',state,audit['channels'])
            batch=replace(batch,inputs=replace(batch.inputs,
                z_context=torch.from_numpy(values[160:256].copy()).unsqueeze(0)),
                target=torch.from_numpy(values[256:352].copy()).unsqueeze(0))
        batch=batch.to(device)
        torch.cuda.reset_peak_memory_stats(device)
        loss,report=full_target_backward(model,batch,target_chunk_size=cfg['training']['target_chunk_size'])
        gradients=[p.grad for p in model.feature_generator.parameters() if p.requires_grad]
        finite=all(g is not None and torch.isfinite(g).all() for g in gradients)
        nonzero=any(g is not None and bool(g.abs().sum()>0) for g in gradients)
        pfn_excluded=not {id(p) for p in model.backbone.parameters()}.intersection(
            id(p) for group in optimizer.param_groups for p in group['params'])
        grad_norm=float(torch.nn.utils.clip_grad_norm_(model.feature_generator.parameters(),1.,error_if_nonfinite=True))
        optimizer.step()
        unchanged=state_digest(model.backbone)==frozen
        row=dict(family=family,loss=loss,updates=1,target_coverage=report['target_coverage'],
            all_gradients_finite=bool(finite),nonzero_frontend_gradient=nonzero,
            backbone_excluded_from_optimizer=pfn_excluded,backbone_unchanged=unchanged,
            gradient_norm=grad_norm,peak_allocated_gib=round(torch.cuda.max_memory_allocated(device)/2**30,2),
            source_onset=None if family=='flat_hold_stress' else audit['source_onset'],
            destination_onset=128 if family=='flat_hold_stress' else audit['destination_onset'],
            source_release=None if family=='flat_hold_stress' else audit['source_release'],
            destination_release=300 if family=='flat_hold_stress' else audit['destination_release'],
            driver_channels=audit['driver_channels'],affected_targets=len(audit['channels']),
            debug_fixture='synthetic exact-hold numerical stress' if family=='flat_hold_stress' else None)
        if not (finite and nonzero and unchanged and pfn_excluded and report['target_coverage']=='40/40'):
            raise AssertionError(row)
        row['status']='passed'
        results.append(row)
        atomic_json(args.out,dict(status='running' if len(results)<5 else 'passed',
            device=device,cpu_cores=1,shape=dict(B=1,L=96,H=96,C=40),results=results,
            python_source_sha256=python_source_digest(ROOT/'src/pfn_ts'),
            note='Five independent one-update functional checks; no formal checkpoints or accuracy comparison.'))
        print(row,flush=True)


if __name__=='__main__':
    main()
