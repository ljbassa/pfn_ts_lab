#!/usr/bin/env python3
"""Stream fixed-size Chronos-2-style tables; never loads or trains a model."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS',
            'NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import json
from pathlib import Path
import resource
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import yaml
from pfn_ts.synthetic.chronos2_style import validate_config,sample_system,generate_raw,make_episode
from pfn_ts.synthetic.chronos2_style.rng import fingerprint

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/prior/chronos2_style_v1.yaml')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--length',type=int)
    parser.add_argument('--channels',type=int)
    parser.add_argument('--context-length',type=int,default=96)
    parser.add_argument('--prediction-length',type=int,default=96)
    parser.add_argument('--num-tables',type=int,default=1)
    parser.add_argument('--batch-size',type=int,default=1)
    parser.add_argument('--master-seed',type=int)
    parser.add_argument('--split',choices=['train','val','test'],default='train')
    args=parser.parse_args()
    if len(os.sched_getaffinity(0))>8:
        parser.error('Use taskset with at most eight CPU cores')
    cfg=yaml.safe_load(args.config.read_text())
    cfg=cfg.get('prior',cfg)
    for key in ('length','channels','master_seed'):
        value=getattr(args,key)
        if value is not None: cfg[key]=value
    cfg=validate_config(cfg)
    if min(args.context_length,args.prediction_length,args.num_tables,args.batch_size)<1:
        parser.error('L,H,num_tables,batch_size must be positive')
    if args.context_length+args.prediction_length>cfg['length']:
        parser.error('L+H must fit N; no implicit shortening')
    args.out.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter()
    with (args.out/'systems.jsonl').open('x') as stream:
        for start in range(0,args.num_tables,args.batch_size):
            batch=[]
            for system_id in range(start,min(start+args.batch_size,args.num_tables)):
                tick=time.perf_counter()
                system=sample_system(cfg,cfg['master_seed'],args.split,system_id)
                values,meta=generate_raw(system)
                episode=make_episode(values,start=0,context_length=args.context_length,
                                     prediction_length=args.prediction_length)
                assert episode['target'].shape==(args.prediction_length,cfg['channels'])
                batch.append(values)
                meta.update(seconds=time.perf_counter()-tick)
                stream.write(json.dumps(meta,allow_nan=False)+'\n')
            stream.flush()
            np.save(args.out/f'tables_{start:08d}.npy',np.stack(batch),allow_pickle=False)
            print(json.dumps(dict(completed=min(start+args.batch_size,args.num_tables),num_tables=args.num_tables)),flush=True)
    report=dict(format='chronos2-style-offline-corpus-v1',config=cfg,config_hash=fingerprint(cfg),
        shape=[args.num_tables,cfg['length'],cfg['channels']],batch_size=args.batch_size,
        context_length=args.context_length,prediction_length=args.prediction_length,
        split=args.split,all_channels_are_targets=True,seconds=time.perf_counter()-started,
        peak_process_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        official_distribution_reproduction=False,numpy_version=np.__version__,
        numpy_configuration=np.__config__.show(mode='dicts'),CPU_affinity=sorted(os.sched_getaffinity(0)))
    (args.out/'manifest.json').write_text(json.dumps(report,indent=2,default=str)+'\n')
    print(json.dumps(dict(status='complete',manifest=str(args.out/'manifest.json'))))

if __name__=='__main__': main()
