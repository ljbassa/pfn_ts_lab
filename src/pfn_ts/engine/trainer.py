from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import csv
import json
import time
import torch
from tqdm import trange
from ..data.episodes import SeriesTable,EpisodeDataset,collate_episodes
from ..model import TemporalPFN
from ..config import with_defaults
from .repro import seed_all,state_digest,atomic_json,environment_info
from .checkpoints import save_checkpoint,read_checkpoint,restore_model,restore_rng
from .audit import split_audit,preflight
from .evaluator import evaluate


def train(cfg, resume=None):
    if cfg['run']['variant']!='B2': raise ValueError('train is for B2. B0/B1 are untrained baselines.')
    if cfg['backbone']['name']=='debug_ridge' and not cfg['training']['allow_debug_backbone']:
        raise ValueError('Debug ridge is not a PFN; explicit allow_debug_backbone is required')
    cfg=deepcopy(cfg)
    cfg['evaluation']['allow_test']=False  # a training entry point CANNOT turn on test evaluation
    seed=cfg['run']['seed'];seed_all(seed,cfg['run']['deterministic'])
    device=torch.device(cfg['run']['device'])
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable')
    table=SeriesTable.read(cfg['data'],time_feature_mode=cfg['module'].get('time_feature_mode','relative'))
    run=Path(cfg['run']['output_dir'])
    if (run/'config.json').exists() and resume is None:
        raise FileExistsError(f'{run} already contains a run. Choose a new output_dir or use --resume.')
    saved=None
    if resume is not None:
        # Resume the entire run directory, not an isolated last.pt: best/initial/history
        # are necessary for valid model selection and baseline provenance.
        if Path(resume).resolve().parent != run.resolve():
            raise ValueError('Resume from a checkpoint in the SAME run directory; copy the whole run to relocate it.')
        for required in ['config.json','initial.pt','best.pt','history.csv']:
            if not (run/required).is_file():
                raise FileNotFoundError(f'Resume needs the complete run directory: missing {required}')
        saved=read_checkpoint(resume)
        a=with_defaults(saved['config']);b=with_defaults(cfg)
        for c in [a,b]:
            c['training'].pop('epochs',None);c['run'].pop('output_dir',None)
        if a!=b:
            raise ValueError('Resume config mismatch; for a new experiment use a new output_dir')
        if cfg['training']['epochs'] <= saved['epoch']+1:
            raise ValueError('Set training.epochs higher than the completed epoch count to resume.')
    run.mkdir(parents=True,exist_ok=True)
    atomic_json(run/'config.json',cfg);atomic_json(run/'environment.json',environment_info())
    # Split audit inspects only indices/statistics, not validation/test labels in training.
    split_audit(table,run/'split_audit.json')
    model=TemporalPFN(cfg).to(device)
    atomic_json(run/'backbone.json',model.backbone.identity())
    optimizer=torch.optim.AdamW(model.optimizer_groups(),weight_decay=cfg['training']['weight_decay'])
    trainable_names={n for n,p in model.backbone.named_parameters(remove_duplicate=False) if p.requires_grad}
    # Buffers in trainable modules (for example BatchNorm running statistics)
    # legitimately update. Parameters still follow requires_grad exactly.
    mutable_buffers=set()
    for module_name,module in model.backbone.named_modules():
        if module.training:
            mutable_buffers.update(f'{module_name}.{name}' if module_name else name
                                   for name,_ in module.named_buffers(recurse=False))
    frozen_names=[n for n in model.backbone.state_dict() if n not in trainable_names|mutable_buffers]
    frozen_digest=state_digest(model.backbone,frozen_names)
    start_epoch=0;step=0;bad_epochs=0;best=float('inf');best_epoch=-1
    if resume is not None:
        restore_model(model,saved,table)
        optimizer.load_state_dict(saved['optimizer'])
        start_epoch=saved['epoch']+1;step=saved['step'];bad_epochs=saved['bad_epochs'];best=saved['best_metric']
        restore_rng(saved['rng'])
        frozen_digest=state_digest(model.backbone,frozen_names)
    else:
        if cfg['training']['require_preflight']: preflight(model,table,cfg,run/'preflight.json')
        initial=evaluate(model,table,'val',cfg,run/'initial_val',{'variant':'B1','phase':'initial',
                            'debug_only':model.backbone.debug_only})
        best=initial['mse']
        save_checkpoint(run/'initial.pt',model,cfg,table,epoch=-1,step=0,best_metric=best,
                        bad_epochs=0,optimizer=optimizer,phase='initial')
        # Initial weights are an explicit checkpoint candidate. No hidden forced degradation.
        save_checkpoint(run/'best.pt',model,cfg,table,epoch=-1,step=0,best_metric=best,
                        bad_epochs=0,optimizer=optimizer,phase='initial')
    ds=EpisodeDataset(table,'train',stride=1)
    num_overfit=cfg['training']['overfit_episodes']
    if num_overfit:
        # Sample a fixed few TRAIN origins across the train split, never val/test.
        pool=torch.linspace(0,len(ds)-1,min(num_overfit,len(ds))).long()
    else: pool=torch.arange(len(ds))
    train_std=table.train_std.to(device)
    logpath=run/'history.csv'
    append=resume is not None and logpath.exists()
    with logpath.open('a' if append else 'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['epoch','step','train_mse','val_mse','val_mae','best_val_mse',
                                          'grad_norm','epoch_seconds','peak_cuda_mb'])
        if not append: writer.writeheader()
        for epoch in range(start_epoch,cfg['training']['epochs']):
            model.train();loss_sum=0.;grad_norm=0.;tic=time.perf_counter()
            if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
            sampler=torch.Generator().manual_seed(seed+100003*(epoch+1))
            nsteps=cfg['training']['steps_per_epoch'];batchsize=cfg['training']['batch_size']
            chosen=pool[torch.randint(len(pool),(nsteps,batchsize),generator=sampler)]
            bar=trange(nsteps,desc=f'epoch {epoch+1}',leave=False)
            for it in bar:
                batch=collate_episodes([ds[int(k)] for k in chosen[it]]).to(device)
                optimizer.zero_grad(set_to_none=True)
                pred=model(batch.inputs)
                loss=((pred-batch.target)/train_std).square().mean()
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite training loss')
                loss.backward()
                params=[p for p in model.parameters() if p.requires_grad]
                grad_norm=float(torch.nn.utils.clip_grad_norm_(params,cfg['training']['clip_grad_norm'],error_if_nonfinite=True))
                optimizer.step();step+=1;loss_sum+=float(loss.detach())
                if (it+1)%cfg['training']['log_every']==0: bar.set_postfix(mse=loss_sum/(it+1))
            if state_digest(model.backbone,frozen_names)!=frozen_digest:
                raise RuntimeError('Frozen backbone state changed; aborting the experiment')
            val=evaluate(model,table,'val',cfg)
            if val['mse'] < best-cfg['training']['min_delta']:
                best=val['mse'];bad_epochs=0;best_epoch=epoch
                save_checkpoint(run/'best.pt',model,cfg,table,epoch=epoch,step=step,best_metric=best,
                                bad_epochs=bad_epochs,optimizer=optimizer,phase='trained')
            else: bad_epochs+=1
            save_checkpoint(run/'last.pt',model,cfg,table,epoch=epoch,step=step,best_metric=best,
                            bad_epochs=bad_epochs,optimizer=optimizer,phase='trained')
            row={'epoch':epoch,'step':step,'train_mse':loss_sum/nsteps,'val_mse':val['mse'],'val_mae':val['mae'],
                 'best_val_mse':best,'grad_norm':grad_norm,'epoch_seconds':time.perf_counter()-tic,
                 'peak_cuda_mb':torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else 0.}
            writer.writerow(row);f.flush()
            print(json.dumps(row),flush=True)
            if bad_epochs>=cfg['training']['patience']: break
    best_state=read_checkpoint(run/'best.pt')
    atomic_json(run/'training_summary.json',{'best_epoch':best_state['epoch'],'best_val_mse':best_state['best_metric'],
        'best_phase':best_state['phase'],'optimizer_steps':step,'frozen_state_unchanged':True,
        'test_evaluated':False,'debug_only':model.backbone.debug_only,
        'note':'epoch=-1 means validation selected the untrained initial checkpoint'})
    return run
