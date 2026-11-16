"""Additive CLI. Does not alter the legacy pfn-ts commands or old run directories."""
from pathlib import Path
import argparse
import json
from ..config import load_config
from .data import SPECS, prepare, read_table, data_config
from .runner import train, evaluate_checkpoint, summarize, audit_indices


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    s=sub.add_parser('prepare');s.add_argument('--datasets',nargs='+',choices=SPECS,default=list(SPECS))
    s.add_argument('--data-root',default='assets/data');s.add_argument('--revision')
    s=sub.add_parser('audit');s.add_argument('--datasets',nargs='+',choices=SPECS,default=list(SPECS))
    s.add_argument('--data-root',default='assets/data');s.add_argument('--lookback',type=int,default=96);s.add_argument('--horizon',type=int,default=96)
    s=sub.add_parser('train')
    s.add_argument('--config',default='configs/experiment/etth1_basic.yaml')
    s.add_argument('--sources',nargs='+',choices=SPECS,required=True)
    s.add_argument('--select-on',nargs='+',choices=SPECS,help='Only source validation allowed; default macro over all sources')
    s.add_argument('--exclude-station',choices=['station1','station2'])
    s.add_argument('--run',required=True);s.add_argument('--data-root',default='assets/data')
    s.add_argument('--device',default='cuda:0');s.add_argument('--seed',type=int,default=0)
    s.add_argument('--updates',type=int,default=1536)
    s.add_argument('--val-every',type=int,default=256)
    s.add_argument('--val-origins',type=int,default=240,help='0=full stride-1 source validation; positive=deterministic spread-out subset')
    s.add_argument('--patience',type=int,default=0,help='0=fixed update budget; positive=early stopping checks')
    s.add_argument('--train-fraction',type=float,default=1.0,help='Available chronological prefix of each SOURCE train split')
    s.add_argument('--lookback',type=int,default=96);s.add_argument('--horizon',type=int,default=96)
    s.add_argument('--set',action='append',default=[])
    start=s.add_mutually_exclusive_group()
    start.add_argument('--resume',help='Continue this ETT run with its optimizer and RNG state')
    start.add_argument('--init-from',help='Initialize a new ETT run from synthetic-only weights; reset optimizer and step')
    s=sub.add_parser('evaluate')
    s.add_argument('--checkpoint',required=True);s.add_argument('--datasets',nargs='+',choices=SPECS,required=True)
    s.add_argument('--variants',nargs='+',choices=['B0','B1','B2'],default=['B0','B1','B2'])
    s.add_argument('--split',choices=['val','test'],default='test');s.add_argument('--allow-test',action='store_true')
    s.add_argument('--require-unseen-station',action='store_true')
    s.add_argument('--device',default='cuda:0');s.add_argument('--data-root',default=None)
    s.add_argument('--lookback',type=int);s.add_argument('--horizon',type=int);s.add_argument('--stride',type=int,default=1)
    s.add_argument('--no-save-predictions',action='store_true');s.add_argument('--out',required=True)
    s=sub.add_parser('summarize');s.add_argument('--root',default='runs/ett_extension')
    s.add_argument('--out',default='runs/ett_extension/summary.csv')
    a=p.parse_args()
    if a.command=='prepare':prepare(a.datasets,a.data_root,a.revision);return
    if a.command=='audit':
        reports={n:audit_indices(read_table(n,a.data_root,a.lookback,a.horizon)) for n in a.datasets}
        print(json.dumps(reports,indent=2));return
    if a.command=='summarize':print(summarize(a.root,a.out));return
    if a.command=='evaluate':
        evaluate_checkpoint(a.checkpoint,a.datasets,device=a.device,data_root=a.data_root,split=a.split,
            allow_test=a.allow_test,stride=a.stride,lookback=a.lookback,horizon=a.horizon,
            variants=a.variants,out=a.out,require_unseen_station=a.require_unseen_station,
            save_predictions=not a.no_save_predictions);return
    cfg=load_config(a.config,a.set)
    cfg['run'].update(variant='B2',seed=a.seed,device=a.device,output_dir=a.run)
    timezone=cfg['data'].get('calendar_timezone')
    cfg['data']=data_config(a.sources[0],a.data_root,a.lookback,a.horizon)
    if timezone is not None:
        cfg['data']['calendar_timezone']=timezone
    opts=dict(sources=a.sources,select_on=a.select_on,exclude_station=a.exclude_station,
              data_root=a.data_root,updates=a.updates,val_every=a.val_every,val_origins=a.val_origins,
              patience=a.patience,train_fraction=a.train_fraction)
    print(train(cfg,opts,resume=a.resume,init_from=a.init_from))

if __name__=='__main__':main()
