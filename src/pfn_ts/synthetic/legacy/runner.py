"""Controlled continuation of an EXISTING frozen PFN-TS checkpoint.

Does not turn a real-data-trained ancestor into a zero-shot/synthetic-only model.
Evaluation is through this entry point so ancestry and new synthetic exposure are saved.
"""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import csv
import json
import time
import numpy as np
import torch
from ...data.episodes import collate_episodes
from ...data.calendar import DEFAULT_CALENDAR_START
from ...engine.checkpoints import cpu_state, capture_rng, restore_rng
from ...engine.repro import atomic_json, environment_info, seed_all, sha256_file, state_digest
from ...multidata import checkpoints
from ...multidata.data import read_table, train_pool, provenance
from ...multidata.runner import evaluate
from .bank import SyntheticBank

SUITE='pfn-ts-synthetic-continuation-v1'


def synth_step(step,mode,p):
    if mode=='real':return False
    if mode=='synthetic':return True
    # Exact cumulative allocation for the user-selected fraction.
    return int(step*p+1e-10)>int((step-1)*p+1e-10)


def synthetic_loss(pred,batch,eps=.05):
    # Forecast labels never determine the input statistics or this local loss scale.
    std=batch.inputs.z_context.double().std(1,correction=0).float().clamp_min(eps)[:,None,:]
    return ((pred-batch.target)/std).square().mean()


def synth_validation(model,bank,L,H,count,device,channels,noise):
    was=model.training;model.eval();scores=[]
    try:
        with torch.no_grad():
            for i in range(count):
                b=bank.batch('val',L,H,100000000+i,1,channels,noise).to(device)
                y=model(b.inputs)
                if y.shape!=b.target.shape or not torch.isfinite(y).all():raise RuntimeError('Invalid synthetic prediction')
                scores.append(float(synthetic_loss(y,b)))
    finally:model.train(was)
    return float(np.mean(scores))


def train(o):
    o=deepcopy(o);run=Path(o['run'])
    if o['mode'] not in ['real','mixed','synthetic']:raise ValueError('Unknown continuation mode')
    if not 0<o['synthetic_fraction']<1:raise ValueError('mixed fraction must be in (0,1)')
    if min(o['updates'],o['val_every'],o['synthetic_val_episodes'])<1 or o['val_origins']<0:
        raise ValueError('Invalid budget')
    if o['mode']!='synthetic' and not o['sources']:raise ValueError('Real/mixed requires real training sources')
    if len(set(o['sources']))!=len(o['sources']):raise ValueError('Duplicate real source')
    if run.exists() and any(run.iterdir()) and not o['resume']:raise FileExistsError(f'Use NEW run or --resume: {run}')
    parent_path=Path(o['init_from'])
    parent=checkpoints.read(parent_path);parent_hash=sha256_file(parent_path)
    if parent['config']['policy']['mode']!='frozen':raise ValueError('This controlled data experiment accepts FROZEN parents only')
    original_sources=checkpoints.source_names(parent)
    real_sources=o['sources'] if o['mode']!='synthetic' else []
    exposure=list(dict.fromkeys(original_sources+real_sources))
    selection=o['select_on'] or original_sources
    if not set(selection).issubset(exposure):raise ValueError('Do not select on an unseen target; choose training-source validation')
    if o['selection']=='synthetic' and not o['bank']:raise ValueError('Synthetic selection needs --bank')
    cfg=deepcopy(parent['config']);cfg['run'].update(device=o['device'],output_dir=str(run),variant='B2',seed=o['seed'])
    cfg['training']['lr']=o['lr'];cfg['evaluation']['allow_test']=False
    cfg['data']['csv_path']=str(Path(o['data_root'])/Path(cfg['data']['csv_path']).name)
    L,H=int(cfg['data']['lookback']),int(cfg['data']['horizon'])
    if o['mode']!='real' and not o['bank']:raise ValueError('Synthetic/mixed training requires --bank')
    bank=(SyntheticBank(o['bank'], calendar_start=cfg['data'].get('calendar_start', DEFAULT_CALENDAR_START),
                        time_feature_mode=cfg['module'].get('time_feature_mode','relative'))
          if o['bank'] else None)
    channels=len(cfg['data']['columns'])
    if bank and (bank.channels<channels or bank.arrays['train'].shape[1]<L+H):
        raise ValueError('Synthetic bank is too small for current L,H,C')
    bank_hash=bank.digest if bank else None
    model,_,_=checkpoints.load(parent_path,o['device'],o['data_root'])
    model.cfg=cfg;model.variant='B2'
    for p in model.feature_generator.parameters():p.requires_grad_(True)
    if any(p.requires_grad for p in model.backbone.parameters()):raise RuntimeError('Parent backbone is not frozen')
    if model.backbone.debug_only and not cfg['training'].get('allow_debug_backbone'):
        raise ValueError('Debug model is not a pretrained PFN')
    tables={n:read_table(n,o['data_root'],L,H,time_feature_mode=cfg['module'].get('time_feature_mode','relative'),
                           calendar_timezone=cfg['data'].get('calendar_timezone')) for n in exposure}
    pools={n:train_pool(tables[n],1.0) for n in real_sources}
    source_manifests={n:dict(data_config=t.cfg,manifest=t.manifest()) for n,t in tables.items()}
    if parent.get('source_manifests'):
        # Keep the verified original source manifests, not a rewritten lineage.
        source_manifests.update(deepcopy(parent['source_manifests']))
    seed_all(o['seed'],cfg['run']['deterministic'])
    optimizer=torch.optim.AdamW(model.optimizer_groups(),weight_decay=cfg['training']['weight_decay'])
    frozen=state_digest(model.backbone);step=0;best=float('inf');best_step=0
    counts={'real':0,'synthetic':0};source_counts={n:0 for n in real_sources}
    saved=None
    if o['resume']:
        if Path(o['resume']).resolve().parent!=run.resolve():raise ValueError('Resume must stay in SAME directory')
        saved=checkpoints.read(o['resume'])
        if saved.get('synthetic_suite')!=SUITE:raise ValueError('Not a synthetic-continuation checkpoint')
        a=deepcopy(saved['continuation_options']);b=deepcopy(o)
        for d in [a,b]:d.pop('resume');d.pop('updates')
        if a!=b or saved['parent_sha256']!=parent_hash or saved['synthetic_bank_sha256']!=bank_hash:
            raise ValueError('Resume changed protocol, parent or bank')
        for f in ['start.pt','best.pt','history.csv']:
            if not (run/f).is_file():raise FileNotFoundError(run/f)
        if o['updates']<=saved['step']:raise ValueError('New total updates must exceed saved step')
        model.feature_generator.load_state_dict(saved['feature_state'],strict=True)
        optimizer.load_state_dict(saved['optimizer']);restore_rng(saved['rng'])
        step=saved['step'];best=saved['best_metric'];best_step=saved['best_step']
        counts=saved['continuation_counts'];source_counts=saved['continuation_source_counts']
    run.mkdir(parents=True,exist_ok=True)
    atomic_json(run/'config.json',cfg);atomic_json(run/'environment.json',environment_info())
    protocol=dict(**o,parent_sha256=parent_hash,inherited_real_sources=original_sources,
        real_gradient_exposure=exposure,selection_datasets=selection if o['selection']=='real' else [],
        synthetic_bank_sha256=bank_hash,
        synthetic_prior=(bank.manifest if bank else None),
        claim='Continuation/augmentation, NOT synthetic-only pretraining or fresh zero-shot model',
        real_loss='unchanged official train-split per-variable standardized MSE',
        synthetic_loss='per-episode context-std MSE, std floor 0.05; synthetic noise '+str(o['noise']),
        target_truth_passed_to_forward=False,test_used_for_training_or_selection=False)
    atomic_json(run/'protocol.json',protocol)
    if bank:atomic_json(run/'synthetic_bank_manifest.json',bank.manifest)
    started=time.perf_counter()

    def validation():
        real={}
        if o['selection']=='real':
            for n in selection:
                real[n]=evaluate(model,tables[n],n,cfg,split='val',stride=1,max_origins=o['val_origins'])['mse']
        syn=synth_validation(model,bank,L,H,o['synthetic_val_episodes'],o['device'],channels,o['noise']) if bank else None
        value=float(np.mean(list(real.values()))) if o['selection']=='real' else syn
        atomic_json(run/'validation'/f'step_{step:07d}.json',dict(step=step,selection_value=value,
                    source_val_mse=real,synthetic_val_context_mse=syn))
        return value,real,syn

    def save(filename,phase):
        s=dict(format_version=2,suite_format=checkpoints.FORMAT,synthetic_suite=SUITE,
            config=deepcopy(cfg),feature_state=cpu_state(model.feature_generator),backbone_state=None,
            backbone_identity=model.backbone.identity(),backbone_current_digest=state_digest(model.backbone),
            source_manifests=source_manifests,options=dict(sources=exposure,select_on=selection,val_every=o['val_every']),
            step=step,epoch=step//o['val_every']-1,best_metric=best,best_step=best_step,bad_epochs=0,phase=phase,
            rng=capture_rng(),optimizer=optimizer.state_dict(),coverage={},
            parent_path=str(parent_path),parent_sha256=parent_hash,parent_selected_step=parent['step'],
            ancestry=deepcopy(parent.get('ancestry',[]))+[dict(path=str(parent_path),sha256=parent_hash,
                     real_sources=original_sources,selected_step=parent['step'])],
            continuation_options=deepcopy(o),continuation_counts=deepcopy(counts),
            continuation_source_counts=deepcopy(source_counts),synthetic_bank_sha256=bank_hash)
        path=run/filename;tmp=path.with_suffix('.tmp');torch.save(s,tmp);tmp.replace(path)
    if saved is None:
        best,_,_=validation();save('start.pt','warm_start');save('best.pt','warm_start')
    fields=['step','train_real_mse','train_synthetic_context_mse','selection_value','best_value','best_step',
            'val_synthetic_context_mse','real_updates','synthetic_updates','grad_norm','seconds']
    fields += [f'val_{n}' for n in selection if o['selection']=='real']
    recent={'real':[],'synthetic':[]}
    with (run/'history.csv').open('a' if saved else 'w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        if saved is None:writer.writeheader()
        for step in range(step+1,o['updates']+1):
            is_syn=synth_step(step,o['mode'],o['synthetic_fraction'])
            typ='synthetic' if is_syn else 'real';model.train();optimizer.zero_grad(set_to_none=True)
            if is_syn:
                batch=bank.batch('train',L,H,o['seed']+1000003*step,cfg['training']['batch_size'],channels,o['noise']).to(o['device'])
            else:
                # Balanced real sources. Real-only and mixed see the same real prefix sequence.
                n=real_sources[counts['real']%len(real_sources)];ds,pool,std,_=pools[n]
                gen=torch.Generator().manual_seed(o['seed']+700001*(counts['real']+1))
                index=pool[torch.randint(len(pool),(cfg['training']['batch_size'],),generator=gen)]
                batch=collate_episodes([ds[int(i)] for i in index]).to(o['device']);source_counts[n]+=1
            pred=model(batch.inputs)
            if pred.shape!=batch.target.shape:raise ValueError('Prediction shape mismatch')
            loss=synthetic_loss(pred,batch) if is_syn else ((pred-batch.target)/std.to(o['device'])).square().mean()
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
            loss.backward()
            params=[p for p in model.feature_generator.parameters() if p.requires_grad]
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in params):
                raise RuntimeError('Missing/nonfinite feature-generator gradient through frozen PFN')
            gn=float(torch.nn.utils.clip_grad_norm_(params,cfg['training']['clip_grad_norm'],error_if_nonfinite=True))
            optimizer.step();counts[typ]+=1;recent[typ].append(float(loss.detach()))
            if step%cfg['training']['log_every']==0:
                print(json.dumps(dict(step=step,batch_type=typ,loss=float(loss.detach()),grad_norm=gn)),flush=True)
            if step%o['val_every'] and step!=o['updates']:continue
            if state_digest(model.backbone)!=frozen:raise RuntimeError('Frozen PFN state changed')
            value,real,syn=validation()
            if value<best-cfg['training']['min_delta']:
                best=value;best_step=step;save('best.pt','trained')
            save('last.pt','trained')
            row=dict(step=step,train_real_mse=np.mean(recent['real']) if recent['real'] else '',
                train_synthetic_context_mse=np.mean(recent['synthetic']) if recent['synthetic'] else '',
                selection_value=value,best_value=best,best_step=best_step,val_synthetic_context_mse=syn,
                real_updates=counts['real'],synthetic_updates=counts['synthetic'],grad_norm=gn,
                seconds=time.perf_counter()-started)
            row.update({f'val_{n}':v for n,v in real.items()});writer.writerow(row);stream.flush()
            print(json.dumps(row),flush=True);recent={'real':[],'synthetic':[]}
    atomic_json(run/'training_summary.json',dict(completed_updates=step,best_step=best_step,best_selection_value=best,
        parent_sha256=parent_hash,inherited_real_sources=original_sources,real_sources=exposure,
        continuation_counts=counts,continuation_source_counts=source_counts,
        frozen_state_unchanged=state_digest(model.backbone)==frozen,test_evaluated=False,
        debug_only=model.backbone.debug_only))
    return run


def evaluate_continuation(path,targets,*,device='cuda:0',data_root='assets/data',split='val',
                          allow_test=False,stride=1,out=None):
    if split=='test' and not allow_test:raise PermissionError('Test requires --allow-test')
    if out is None:raise ValueError('An explicit output directory is required')
    model,saved,cfg=checkpoints.load(path,device,data_root)
    if saved.get('synthetic_suite')!=SUITE:raise ValueError('Use the existing ETT evaluator for legacy checkpoints')
    exposure=checkpoints.source_names(saved);results=[];before=state_digest(model)
    for name in targets:
        table=read_table(name,data_root,cfg['data']['lookback'],cfg['data']['horizon'],
                         time_feature_mode=cfg['module'].get('time_feature_mode','relative'),
                           calendar_timezone=cfg['data'].get('calendar_timezone'))
        regime,unseen=provenance(exposure,name)
        meta=dict(variant='B2',phase=saved['phase'],seed=cfg['run']['seed'],regime=regime,
            source_datasets=exposure,selected_step=saved['step'],debug_only=model.backbone.debug_only,
            target_station_unseen_by_new_module=unseen,
            parent_sha256=saved['parent_sha256'],continuation_counts=saved['continuation_counts'],
            continuation_mode=saved['continuation_options']['mode'],
            synthetic_bank_sha256=saved['synthetic_bank_sha256'],
            checkpoint_sha256=sha256_file(path),backbone=model.backbone.identity(),
            qualification='Inherited real-data exposure retained; NOT synthetic-only zero-shot')
        results.append(evaluate(model,table,name,cfg,split=split,stride=stride,allow_test=allow_test,
                       out=Path(out)/name/f'B2_{split}',metadata=meta))
    if state_digest(model)!=before:raise RuntimeError('Evaluation changed parameters/buffers')
    return results
