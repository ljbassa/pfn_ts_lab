import json
import time
import torch
from torch.utils.data import DataLoader
from ..data.episodes import EpisodeDataset,collate_episodes
from .metrics import calculate,write_evaluation


def evaluate(model,table,split,cfg,outdir=None,metadata=None,naive=None):
    if split=='test' and not cfg['evaluation']['allow_test']:
        raise PermissionError('Test evaluation requires explicit --allow-test. Training never evaluates test.')
    ds=EpisodeDataset(table,split,stride=cfg['evaluation']['stride'])
    loader=DataLoader(ds,batch_size=cfg['evaluation']['batch_size'],shuffle=False,
                      num_workers=0,collate_fn=collate_episodes)
    device=torch.device(cfg['run']['device'])
    was_training=model.training if model is not None else False
    if model is not None: model.eval()
    preds=[];truths=[];origins=[]
    log_interval=float(cfg['evaluation'].get('log_every_seconds',0))
    started=last_log=time.monotonic()
    completed=0
    try:
        with torch.no_grad():
            for raw in loader:
                b=raw.to(device)
                if naive=='persistence':
                    pred=b.inputs.z_context[:,-1:,:].expand(-1,ds.H,-1)
                elif naive=='seasonal24':
                    if ds.L<24: raise ValueError('seasonal24 needs at least 24 observations')
                    idx=torch.arange(ds.H,device=device)%24
                    pred=b.inputs.z_context[:,-24:,:][:,idx,:]
                else:
                    pred=model(b.inputs)
                if pred.shape!=b.target.shape or not torch.isfinite(pred).all():
                    raise RuntimeError('Invalid forecast shape or nonfinite forecast')
                preds.append(pred.cpu());truths.append(b.target.cpu());origins.append(b.origins.cpu())
                completed+=pred.shape[0]
                now=time.monotonic()
                if log_interval>0 and (now-last_log>=log_interval or completed==len(ds)):
                    elapsed=now-started
                    print(json.dumps(dict(event='evaluation_progress',
                        dataset=(metadata or {}).get('dataset'),
                        variant=(metadata or {}).get('variant'),split=split,
                        completed_origins=completed,total_origins=len(ds),
                        elapsed_seconds=round(elapsed,1),
                        estimated_remaining_seconds=round(elapsed*(len(ds)-completed)/completed,1))),flush=True)
                    last_log=now
    finally:
        if model is not None: model.train(was_training)
    pred=torch.cat(preds);truth=torch.cat(truths);origin=torch.cat(origins)
    info={'split':split,'stride':cfg['evaluation']['stride'],'lookback':ds.L,
          'metric_scale':'train-split std, population ddof=0',
          'rolling_origin':True,'future_truth_used_during_forecast':False,
          **(metadata or {})}
    if outdir is not None:
        return write_evaluation(outdir,pred,truth,origin,table,info,cfg['evaluation']['save_predictions'])
    return {**calculate(pred,truth,table.train_std),**info}
