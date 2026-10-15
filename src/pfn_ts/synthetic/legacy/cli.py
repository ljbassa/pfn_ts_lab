from dataclasses import fields
from pathlib import Path
import argparse
from .bank import PriorConfig,generate_bank,import_coreg_arrow,SyntheticBank
from .runner import train,evaluate_continuation


def main():
    p=argparse.ArgumentParser(description='TimePFN-inspired synthetic data; existing frozen PFN-TS model unchanged')
    sub=p.add_subparsers(dest='command',required=True)
    s=sub.add_parser('generate');s.add_argument('--out',required=True)
    s.add_argument('--train-count',type=int,default=2048);s.add_argument('--val-count',type=int,default=128)
    s.add_argument('--seed',type=int,default=3101);s.add_argument('--workers',type=int,default=1)
    for f in fields(PriorConfig):s.add_argument('--'+f.name.replace('_','-'),type=type(f.default),default=f.default)
    s=sub.add_parser('import-arrow');s.add_argument('--files',nargs='+',required=True);s.add_argument('--out',required=True)
    s.add_argument('--length',type=int,default=1024);s.add_argument('--channels',type=int,default=7)
    s.add_argument('--val-count',type=int,default=128);s.add_argument('--max-series',type=int,default=2048)
    s.add_argument('--seed',type=int,default=3101);s.add_argument('--step-hours',type=float,default=1.)
    s=sub.add_parser('audit-bank');s.add_argument('--bank',required=True)
    s=sub.add_parser('train')
    s.add_argument('--init-from',required=True);s.add_argument('--mode',choices=['real','mixed','synthetic'],required=True)
    s.add_argument('--sources',nargs='*',default=[])
    s.add_argument('--bank');s.add_argument('--run',required=True)
    s.add_argument('--selection',choices=['real','synthetic'],default='real')
    s.add_argument('--select-on',nargs='+');s.add_argument('--synthetic-fraction',type=float,default=.5)
    s.add_argument('--device',default='cuda:0');s.add_argument('--data-root',default='assets/data')
    s.add_argument('--seed',type=int,default=0);s.add_argument('--updates',type=int,default=4096)
    s.add_argument('--lr',type=float,default=1e-4);s.add_argument('--val-every',type=int,default=256)
    s.add_argument('--val-origins',type=int,default=240);s.add_argument('--synthetic-val-episodes',type=int,default=32)
    s.add_argument('--noise',type=float,default=.1);s.add_argument('--resume')
    s=sub.add_parser('evaluate');s.add_argument('--checkpoint',required=True);s.add_argument('--datasets',nargs='+',required=True)
    s.add_argument('--device',default='cuda:0');s.add_argument('--data-root',default='assets/data')
    s.add_argument('--split',choices=['val','test'],default='val');s.add_argument('--allow-test',action='store_true')
    s.add_argument('--stride',type=int,default=1);s.add_argument('--out',required=True)
    a=vars(p.parse_args());cmd=a.pop('command')
    if cmd=='generate':
        cfg=PriorConfig(**{f.name:a.pop(f.name) for f in fields(PriorConfig)})
        print(generate_bank(cfg=cfg,**a))
    elif cmd=='import-arrow':print(import_coreg_arrow(**a))
    elif cmd=='audit-bank':
        bank=SyntheticBank(a['bank']);print(bank.manifest);print({k:v.shape for k,v in bank.arrays.items()})
    elif cmd=='train':print(train(a))
    else:
        a['path']=a.pop('checkpoint');a['targets']=a.pop('datasets')
        evaluate_continuation(**a)

if __name__=='__main__':main()
