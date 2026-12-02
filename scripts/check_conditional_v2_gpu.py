#!/usr/bin/env python3
"""Four one-update real-LimiX v2 checks; no formal run/checkpoints."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['PYTHONNOUSERSITE']='1'
from copy import deepcopy
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device')
    p.add_argument('--out',default='artifacts/conditional_v2_gpu_smoke.json')
    args=p.parse_args();os.chdir(ROOT)
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    import torch
    from run_conditional_events import select_device
    from pfn_ts.synthetic.config import load_config
    from pfn_ts.synthetic.conditional_v2_corpus import ConditionalV2CorpusBank
    from pfn_ts.synthetic.conditional_v2 import RESPONSE_FAMILIES
    from pfn_ts.synthetic.optimization import full_target_backward
    from pfn_ts.model import TemporalPFN
    from pfn_ts.engine.repro import atomic_json,seed_all,state_digest,python_source_digest
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    device=select_device(args.device)
    cfg=load_config('configs/conditional_events/conditional_v2.yaml')
    cfg['run'].update(device=device,target_devices=[device],seed=0)
    seed_all(0,True)
    model=TemporalPFN(cfg).to(device).train()
    initial=deepcopy(model.feature_generator.state_dict());frozen=state_digest(model.backbone)
    bank=ConditionalV2CorpusBank(cfg['data']['train_corpus'],conditional_events=cfg['conditional_events'],
        time_feature_mode=cfg['module']['time_feature_mode'],calendar_shift=cfg['data']['calendar_shift'])
    results=[]
    for family in RESPONSE_FAMILIES:
        model.feature_generator.load_state_dict(initial)
        opt=torch.optim.AdamW(model.optimizer_groups(),weight_decay=cfg['training']['weight_decay'])
        opt.zero_grad(set_to_none=True)
        ref=dict(family='correlated',trajectory=0,start=0,event_family=family,noise_seed=0)
        batch=bank.batch([ref],96,96,cfg['data']['noise']).to(device)
        meta=bank.last_event_metadata
        torch.cuda.reset_peak_memory_stats(device)
        loss,report=full_target_backward(model,batch,target_chunk_size=cfg['training']['target_chunk_size'])
        grads=[p.grad for p in model.feature_generator.parameters() if p.requires_grad]
        finite=all(g is not None and torch.isfinite(g).all() for g in grads)
        nonzero=any(g is not None and bool(g.abs().sum()>0) for g in grads)
        excluded=not {id(p) for p in model.backbone.parameters()}.intersection(id(p) for g in opt.param_groups for p in g['params'])
        norm=float(torch.nn.utils.clip_grad_norm_(model.feature_generator.parameters(),1.,error_if_nonfinite=True))
        opt.step();unchanged=state_digest(model.backbone)==frozen
        row=dict(family=family,updates=1,loss=loss,target_coverage=report['target_coverage'],
            all_gradients_finite=bool(finite),nonzero_frontend_gradient=nonzero,
            backbone_excluded_from_optimizer=excluded,backbone_unchanged=unchanged,gradient_norm=norm,
            peak_allocated_gib=round(torch.cuda.max_memory_allocated(device)/2**30,2),
            system=meta['system'],episode_audit=meta['episode_audit'])
        if not (finite and nonzero and excluded and unchanged and report['target_coverage']=='40/40'):
            raise AssertionError(row)
        row['status']='passed';results.append(row)
        atomic_json(args.out,dict(status='passed' if len(results)==4 else 'running',device=device,cpu_cores=1,
            shape=dict(B=1,L=96,H=96,C=40),results=results,python_source_sha256=python_source_digest(ROOT/'src/pfn_ts'),
            note='Four independent one-update functional checks; no accuracy comparison or formal checkpoint.'))
        print(dict(family=family,status='passed',loss=loss,peak_gib=row['peak_allocated_gib']),flush=True)


if __name__=='__main__':main()
