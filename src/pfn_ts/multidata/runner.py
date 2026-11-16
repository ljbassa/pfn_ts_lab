"""Single-domain, balanced multi-domain, and explicitly labelled cross-domain experiments."""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import csv
import json
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from ..data.episodes import EpisodeDataset, collate_episodes
from ..model import TemporalPFN
from ..engine.audit import preflight
from ..engine.checkpoints import restore_rng
from ..engine.metrics import calculate, write_evaluation
from ..engine.repro import seed_all, state_digest, atomic_json, environment_info, sha256_file
from .data import SPECS, data_config, read_table, train_pool, stratified_origins, provenance
from . import checkpoints


def audit_indices(table):
    """Boundary-only audit: does not materialize all overlapping target-index sets."""
    result = table.manifest(); result['episodes'] = {}
    for split in ['train','val','test']:
        ds = EpisodeDataset(table, split)
        lo, hi = table.interval(split)
        if not (ds.origins[0] >= lo and ds.origins[-1] + ds.H <= hi):
            raise AssertionError('Target exceeds its temporal split')
        result['episodes'][split] = dict(n_origins_stride1=len(ds), first_origin=ds.origins[0],
                                        last_origin=ds.origins[-1], target_end_exclusive=ds.origins[-1]+ds.H)
    result['target_intersections'] = {'train__val':0,'train__test':0,'val__test':0}
    return result


def evaluate(model, table, name, cfg, *, split='val', stride=1, allow_test=False,
             max_origins=0, out=None, metadata=None, naive=None):
    if split not in ['val','test']:
        raise ValueError('Evaluation supports val/test only')
    if split == 'test' and not allow_test:
        raise PermissionError('Test requires --allow-test; training only calls source val')
    if stride < 1:
        raise ValueError('stride must be positive')
    if split == 'test' and max_origins:
        raise ValueError('Test subsampling is disabled; choose the explicit stride instead')
    if out and (Path(out)/'metrics.json').exists():
        raise FileExistsError(f'Refusing to overwrite completed evaluation {out}')
    ds = stratified_origins(EpisodeDataset(table, split, stride=stride), max_origins)
    device = torch.device(cfg['run']['device'])
    loader = DataLoader(ds, batch_size=cfg['evaluation']['batch_size'], shuffle=False,
                        num_workers=0, collate_fn=collate_episodes)
    was_training = model.training if model is not None else False
    if model is not None: model.eval()
    all_pred=[]; all_true=[]; all_orig=[]
    day_steps = int(round(24/SPECS[name].step_hours))
    try:
        with torch.no_grad():
            for raw in loader:
                b=raw.to(device)
                if naive=='persistence':
                    pred=b.inputs.z_context[:,-1:,:].expand(-1,ds.H,-1)
                elif naive=='seasonal_day':
                    if ds.L < day_steps: raise ValueError('A full daily season is needed for seasonal_day')
                    ix=torch.arange(ds.H,device=device)%day_steps
                    pred=b.inputs.z_context[:,-day_steps:,:][:,ix,:]
                else:
                    pred=model(b.inputs)
                if pred.shape!=b.target.shape or not torch.isfinite(pred).all():
                    raise RuntimeError('Invalid forecast output')
                all_pred.append(pred.cpu());all_true.append(b.target.cpu());all_orig.append(b.origins.cpu())
    finally:
        if model is not None: model.train(was_training)
    pred=torch.cat(all_pred);truth=torch.cat(all_true);origins=torch.cat(all_orig)
    hours=[int(table.timestamps[o][11:13]) for o in ds.origins]
    info=dict(dataset=name,station=SPECS[name].station,step_hours=SPECS[name].step_hours,
              split=split,stride=stride,lookback=ds.L,lookback_hours=ds.L*SPECS[name].step_hours,
              horizon_hours=ds.H*SPECS[name].step_hours,
              metric_scale='target dataset official TRAIN-split std, ddof=0; scoring only',
              metric_std_used_by_forecaster=False,rolling_origin=True,
              future_truth_used_during_forecast=False,
              validation_origin_cap=max_origins,
              first_query_hour_counts={str(h):hours.count(h) for h in range(24)},
              source_metric_comparison='within-dataset; do not pool raw units across datasets',
              target_data_manifest=table.manifest(),**(metadata or {}))
    if out:
        return write_evaluation(out,pred,truth,origins,table,info,cfg['evaluation']['save_predictions'])
    return {**calculate(pred,truth,table.train_std),**info}


def _choose_source(step, names, seed):
    # Every completed cycle has exactly one update per dataset, independent of dataset size.
    n=len(names);cycle=(step-1)//n;position=(step-1)%n
    g=torch.Generator().manual_seed(seed+73129*(cycle+1))
    return names[int(torch.randperm(n,generator=g)[position])]


def train(cfg, options, resume=None, init_from=None):
    cfg=deepcopy(cfg);o=deepcopy(options)
    if resume is not None and init_from is not None:
        raise ValueError('--resume and --init-from are mutually exclusive')
    names=list(o['sources'])
    if not names or len(set(names)) != len(names): raise ValueError('sources must be unique and nonempty')
    if cfg['policy']['mode']!='frozen':
        raise ValueError('This data-diversity protocol requires a frozen PFN. Keep adaptation as a separate controlled experiment.')
    if cfg['run']['variant']!='B2': raise ValueError('Training requires B2')
    if cfg['backbone']['name']=='debug_ridge' and not cfg['training']['allow_debug_backbone']:
        raise ValueError('debug_ridge is NOT a PFN; explicit debug config required')
    selection=o['select_on'] or names
    if len(set(selection)) != len(selection): raise ValueError('Repeated validation source')
    if not set(selection).issubset(names):
        raise ValueError('Checkpoint selection may only use SOURCE validation datasets; never a held-out target')
    if o['exclude_station'] and any(SPECS[n].station==o['exclude_station'] for n in names):
        raise ValueError('A declared held-out station occurs among training sources')
    if min(o['updates'],o['val_every'])<1 or o['patience']<0 or o['val_origins']<0:
        raise ValueError('Invalid training budget')
    seed_all(cfg['run']['seed'],cfg['run']['deterministic'])
    device=torch.device(cfg['run']['device'])
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    L,H=cfg['data']['lookback'],cfg['data']['horizon']
    tables={n:read_table(n,o['data_root'],L,H,time_feature_mode=cfg['module'].get('time_feature_mode','relative'),
                           calendar_timezone=cfg['data'].get('calendar_timezone')) for n in names}
    cfg['data']=deepcopy(tables[names[0]].cfg)
    cfg['evaluation']['allow_test']=False
    pools={n:train_pool(t,o['train_fraction']) for n,t in tables.items()}
    run=Path(cfg['run']['output_dir'])
    if (run/'config.json').exists() and not resume:
        raise FileExistsError(f'Existing run {run}; choose another --run or --resume its last.pt')
    saved=None
    if resume:
        if Path(resume).resolve().parent!=run.resolve():raise ValueError('Resume in the same run directory')
        for f in ['initial.pt','best.pt','history.csv','config.json','protocol.json']:
            if not (run/f).exists():raise FileNotFoundError(f'Missing resume artifact: {f}')
        saved=checkpoints.read(resume)
        if saved.get('suite_format')!=checkpoints.FORMAT:raise ValueError('Cannot resume legacy run with multi-dataset trainer')
        a=deepcopy(saved['options']);b=deepcopy(o)
        a.pop('updates');b.pop('updates')
        if a!=b or saved['config']!=cfg:raise ValueError('Resume changes protocol/config; only --updates can increase')
        if o['updates']<=saved['step']:raise ValueError('--updates must exceed saved step')
        checkpoints.verify_sources(saved,o['data_root'])
    run.mkdir(parents=True,exist_ok=True)
    atomic_json(run/'config.json',cfg)
    atomic_json(run/'environment.json',environment_info())
    protocol=dict(**o,selection_datasets=list(selection),selection_metric='macro average of SOURCE validation standardized MSE',
                  dataset_sampling='balanced update cycles, one dataset per batch; no sequence concatenation',
                  source_station_groups={n:SPECS[n].station for n in names},
                  test_used_for_training_or_selection=False,
                  limitations=['ETTh1/ETTm1 share a station; ETTh2/ETTm2 share a station.',
                               'Temporal-prefix fractions change season coverage as well as data amount.',
                               'More overlapping windows are not independent samples.'])
    audits={n:audit_indices(t) for n,t in tables.items()}
    for n in names:
        audits[n]['optimization_prefix_end']=pools[n][3]
        audits[n]['available_training_windows']=len(pools[n][1])
        audits[n]['loss_std_from_allowed_prefix']=pools[n][2].tolist()
    atomic_json(run/'split_audit.json',audits)
    model=TemporalPFN(cfg).to(device)
    initialization = deepcopy(saved.get('initialization')) if saved else None
    if init_from is not None:
        initialization = checkpoints.initialize_from_synthetic(model, init_from)
    protocol['initialization'] = deepcopy(initialization)
    atomic_json(run/'protocol.json',protocol)
    atomic_json(run/'backbone.json',model.backbone.identity())
    optimizer=torch.optim.AdamW(model.optimizer_groups(),weight_decay=cfg['training']['weight_decay'])
    if saved:
        checkpoints.check_identity(model.backbone,saved['backbone_identity'])
        model.feature_generator.load_state_dict(saved['feature_state'],strict=True)
        if saved['backbone_state'] is not None:model.backbone.load_state_dict(saved['backbone_state'],strict=True)
        if state_digest(model.backbone)!=saved['backbone_current_digest']:raise RuntimeError('Resume backbone mismatch')
        optimizer.load_state_dict(saved['optimizer']);restore_rng(saved['rng'])
    frozen_hash=state_digest(model.backbone)
    coverage={n:set((saved or {}).get('coverage',{}).get(n,[])) for n in names}
    count={n:0 for n in names}
    if saved:
        for s in range(1,saved['step']+1):count[_choose_source(s,names,cfg['run']['seed'])]+=1
    step=saved['step'] if saved else 0
    best=saved['best_metric'] if saved else float('inf')
    best_step=saved.get('best_step',0) if saved else 0
    bad=saved['bad_epochs'] if saved else 0

    def validation():
        scores={n:evaluate(model,tables[n],n,cfg,split='val',stride=1,
                            max_origins=o['val_origins']) for n in selection}
        value=float(np.mean([scores[n]['mse'] for n in selection]))
        atomic_json(run/'validation'/f'step_{step:07d}.json',
                    dict(step=step,macro_mse=value,selection_datasets=list(selection),scores=scores))
        return value,scores

    def checkpoint(name,phase='trained'):
        checkpoints.save(run/name,model,cfg,tables,o,step=step,best=best,bad_checks=bad,
                         optimizer=optimizer,phase=phase,best_step=best_step,
                         coverage={n:sorted(v) for n,v in coverage.items()},
                         initialization=initialization)

    if not saved:
        if cfg['training']['require_preflight']:
            # The original audit uses train episodes only, not any held-out target dataset.
            preflight(model,tables[names[0]],cfg,run/'preflight.json')
        best,_=validation();checkpoint('initial.pt','initial');checkpoint('best.pt','initial')
    fields=['step','train_mse','val_macro_mse','best_val_mse','best_step','grad_norm','elapsed_seconds']
    fields += [f'train_mse_{n}' for n in names]+[f'updates_{n}' for n in names]+[f'val_mse_{n}' for n in selection]
    loss_lists={n:[] for n in names};start=time.perf_counter()
    with (run/'history.csv').open('a' if saved else 'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        if not saved:writer.writeheader()
        for step in range(step+1,o['updates']+1):
            model.train();name=_choose_source(step,names,cfg['run']['seed'])
            ds,pool,std,_=pools[name]
            g=torch.Generator().manual_seed(cfg['run']['seed']+1000003*step)
            ix=pool[torch.randint(len(pool),(cfg['training']['batch_size'],),generator=g)]
            coverage[name].update(ds.origins[int(k)] for k in ix)
            batch=collate_episodes([ds[int(k)] for k in ix]).to(device)
            optimizer.zero_grad(set_to_none=True)
            pred=model(batch.inputs);loss=((pred-batch.target)/std.to(device)).square().mean()
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
            loss.backward()
            params=[p for p in model.parameters() if p.requires_grad]
            gn=float(torch.nn.utils.clip_grad_norm_(params,cfg['training']['clip_grad_norm'],error_if_nonfinite=True))
            optimizer.step();count[name]+=1;loss_lists[name].append(float(loss.detach()))
            if step%cfg['training']['log_every']==0:
                print(json.dumps(dict(step=step,dataset=name,train_mse=float(loss.detach()),grad_norm=gn)),flush=True)
            if step%o['val_every'] and step!=o['updates']:continue
            if state_digest(model.backbone)!=frozen_hash:raise RuntimeError('Frozen backbone changed')
            value,scores=validation()
            if value<best-cfg['training']['min_delta']:
                best=value;best_step=step;bad=0;checkpoint('best.pt')
            else:bad+=1
            checkpoint('last.pt')
            row=dict(step=step,train_mse=float(np.mean([v for vs in loss_lists.values() for v in vs])),
                     val_macro_mse=value,best_val_mse=best,best_step=best_step,grad_norm=gn,
                     elapsed_seconds=time.perf_counter()-start)
            row.update({f'train_mse_{n}':float(np.mean(loss_lists[n])) if loss_lists[n] else '' for n in names})
            row.update({f'updates_{n}':count[n] for n in names})
            row.update({f'val_mse_{n}':scores[n]['mse'] for n in selection})
            writer.writerow(row);f.flush();print(json.dumps(row),flush=True)
            loss_lists={n:[] for n in names}
            if o['patience'] and bad>=o['patience']:break
    selected=checkpoints.read(run/'best.pt')
    atomic_json(run/'training_summary.json',dict(completed_updates=step,source_updates=count,
                unique_origins_seen={n:len(v) for n,v in coverage.items()},
                available_origins={n:len(pools[n][1]) for n in names},
                best_step=selected['step'],best_phase=selected['phase'],best_val_mse=selected['best_metric'],
                source_names=names,selection_datasets=list(selection),frozen_state_unchanged=True,
                initialization=deepcopy(initialization),
                matched_update_budget=step==o['updates'],test_evaluated=False,
                debug_only=model.backbone.debug_only))
    return run


def evaluate_checkpoint(path, targets, *, device=None,data_root=None,split='test',allow_test=False,
                        stride=1,lookback=None,horizon=None,variants=('B0','B1','B2'),out='runs/ett_eval',
                        require_unseen_station=False,save_predictions=True):
    if split=='test' and not allow_test:raise PermissionError('Use --allow-test only after source-validation choices are fixed')
    saved=checkpoints.read(path);sources=checkpoints.source_names(saved)
    for n in targets:
        _,unseen=provenance(sources,n)
        if require_unseen_station and not unseen:
            raise ValueError(f'{n} is NOT an unseen station relative to {sources}; ETTh/ETTm pairs cannot be independent holdouts')
    model,saved,cfg=checkpoints.load(path,device,data_root)
    cfg['evaluation']['save_predictions']=save_predictions
    root=data_root or Path(saved['config']['data']['csv_path']).parent
    L=lookback or cfg['data']['lookback'];H=horizon or cfg['data']['horizon']
    tables={n:read_table(n,root,L,H,time_feature_mode=cfg['module'].get('time_feature_mode','relative'),
                           calendar_timezone=cfg['data'].get('calendar_timezone')) for n in targets}
    before=state_digest(model)
    if 'B1' in variants:
        initial_path=Path(path).parent/'initial.pt'
        initial=checkpoints.read(initial_path);checkpoints.verify_sources(initial,data_root)
        if initial['phase']!='initial' or initial['step']!=0:raise ValueError('B1 requires the real saved initial.pt')
        if checkpoints.source_names(initial)!=sources:raise RuntimeError('B1 source mismatch')
        if initial['config']['module']!=saved['config']['module']:raise RuntimeError('B1 module mismatch')
        if initial['backbone_current_digest']!=saved['backbone_current_digest']:
            raise RuntimeError('B1/B2 do not use the same frozen backbone; this suite is not an adaptation-policy comparison')
    if 'B0' in variants:
        if saved['config']['policy']['mode']!='frozen':
            raise ValueError('B0/B1/B2 comparison here requires the same frozen backbone')
        # Preserve seeded backbone feature construction; no new checkpoint or task adaptation.
        seed_all(cfg['run']['seed'],cfg['run']['deterministic'])
        b0cfg=deepcopy(cfg);b0cfg['run']['variant']='B0';b0cfg['policy']['mode']='frozen'
        b0=TemporalPFN(b0cfg).to(cfg['run']['device']);b0.eval()
        checkpoints.check_identity(b0.backbone,saved['backbone_identity'])
        if state_digest(b0.backbone)!=saved['backbone_current_digest']:raise RuntimeError('B0 backbone mismatch')
    results=[]
    for variant in variants:
        if variant not in ['B0','B1','B2']:raise ValueError(variant)
        if variant=='B0':current=b0;phase='time_only';sel_step=None
        else:
            state=initial if variant=='B1' else saved
            model.feature_generator.load_state_dict(state['feature_state'],strict=True);model.eval()
            current=model;phase=state['phase'];sel_step=state['step']
        for name,table in tables.items():
            regime,unseen=provenance(sources,name)
            # The target TRAIN stats are ONLY passed to metrics, never to model.forward.
            meta=dict(variant=variant,phase=phase,seed=cfg['run']['seed'],source_datasets=sources,
                      regime=regime,target_station_unseen_by_new_module=unseen,
                      target_used_for_gradient_updates=name in sources,
                      selection_datasets=saved.get('options',{}).get('select_on') or sources,
                      selected_step=sel_step,selected_epoch=saved['epoch'],
                      checkpoint_path=str(path),checkpoint_sha256=sha256_file(path),
                      backbone=current.backbone.identity(),debug_only=current.backbone.debug_only,
                      zero_shot_qualification='Unseen by NEW-MODULE training/selection only; original PFN pretraining overlap is not certified.')
            dest=Path(out)/name/f'{variant}_{split}'
            results.append(evaluate(current,table,name,cfg,split=split,stride=stride,
                                    allow_test=allow_test,out=dest,metadata=meta))
        if variant=='B0':
            for name,table in tables.items():
                for naive in ['persistence','seasonal_day']:
                    if naive=='seasonal_day' and L<int(round(24/SPECS[name].step_hours)):continue
                    results.append(evaluate(None,table,name,cfg,split=split,stride=stride,allow_test=allow_test,
                        out=Path(out)/name/f'{naive}_{split}',naive=naive,
                        metadata=dict(variant=naive,source_datasets=[],phase='naive',seed=cfg['run']['seed'],debug_only=False)))
    model.feature_generator.load_state_dict(saved['feature_state'],strict=True)
    if state_digest(model)!=before:raise RuntimeError('Evaluation modified model parameters or buffers')
    atomic_json(Path(out)/'evaluation_protocol.json',dict(checkpoint=str(path),source_datasets=sources,
                targets=targets,split=split,stride=stride,lookback=L,horizon=H,
                variants=list(variants),model_state_unchanged=True,
                target_train_statistics_used_for_metrics_only=True))
    print(f'Saved {len(results)} evaluations under {out}',flush=True)
    return results


def summarize(root,out):
    rows=[]
    for p in sorted(Path(root).rglob('metrics.json')):
        m=json.loads(p.read_text())
        if 'dataset' not in m:continue
        fields=['dataset','station','variant','regime','split','seed','lookback','horizon','lookback_hours',
                'horizon_hours','stride','n_origins','mse','mae','phase','selected_step','debug_only']
        r={k:m.get(k) for k in fields}
        r['source_datasets']='+'.join(m.get('source_datasets',[]));r['path']=str(p);rows.append(r)
    if not rows:raise FileNotFoundError('No ETT extension metrics found')
    p=Path(out);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return p
