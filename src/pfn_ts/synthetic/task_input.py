"""Counter-seeded training input. No benchmark observations in the trainer."""
from itertools import count, islice
from collections import Counter
from pathlib import Path
from pfn_ts.engine.repro import sha256_file
import json
import warnings
import numpy as np
import pandas as pd
import torch
from pfn_ts.data.episodes import EpisodeBatch, ForecastInputs
from pfn_ts.benchmarks.predictor import _time_data, _calendar_metadata
from pfn_ts.synthetic.corpus import CorpusBank
from pfn_ts.synthetic.conditional_v2 import draw_system, advance_system, active_mix

def rng(*keys):
    return np.random.default_rng([20261216,*keys])

def schedule(tasks):
    queues={s:[] for s in tasks}
    previous = None
    for block in count():
        for j,s in enumerate(rng(0,block).permutation(list(tasks)*4)):
            i=12*block+j
            if not queues[s]:
                queues[s]=rng(1,i).permutation(len(tasks[s])).tolist()
            if len(queues[s])>1 and previous==(s,queues[s][-1]):
                queues[s][-1],queues[s][-2]=queues[s][-2],queues[s][-1]
            previous=(s,queues[s].pop())
            row=tasks[s][previous[1]]
            L=int(rng(2,i).choice([8,16,32,64])) if i%10==rng(3,i//10).integers(10) else 96
            yield dict(row,L=L)

def panel(tasks):
    for j,rows in enumerate(tasks.values()):
        # Stratify over horizon, ensuring the longest task is included.
        order=sorted(rows,key=lambda r:r['H'])
        for i,k in enumerate(np.linspace(0,len(rows)-1,16,dtype=int)):
            yield dict(order[k],L=[8,16,32,64][(i+j)%4] if i in (2,9) else 96)

def calendar(task,g):
    L,H=task['L'],task['H']
    freq=task['freq']
    start=pd.Timestamp('2000-01-01')+pd.Timedelta(seconds=int(g.integers(36*365*86400)))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',FutureWarning)
        offset=pd.tseries.frequencies.to_offset(freq)
        start=start.floor(offset) if isinstance(offset,pd.offsets.Tick) else start.normalize()
        if task['suite']=='fev':
            timestamps=pd.date_range(start,periods=L+H,freq=freq)
        else:
            timestamps=None
            start=pd.Period(start,freq=freq)
        tc,tq,dates,hours=_time_data(L,L,H,freq,start,timestamps)
        fc,fq=_calendar_metadata('continuous_calendar14',dates,L,L,hours)
    return torch.from_numpy(np.concatenate([tc,tq])),torch.cat([fc[0],fq[0]])


def independent_index(g,slot,channels,n):
    # Both short banks use the very same independent Arrow rows, stride 20.
    # Reserve a disjoint 160-row block per slot, then one quarter for C40.
    span=channels//20
    blocks=np.arange(slot*8,n-span+1,32*8)
    start=int(g.choice(blocks))
    return start+int(g.integers(min(8//span,(n-1-start)//span+1)))*span


def check_sources(rows):
    seen=set()
    for row in rows:
        key=row['base']
        if key[0]=='long':
            ids={('long',i) for i in key[1]}
        elif key[1]=='independent':
            ids={('independent',key[2]*20+i) for i in range(key[0])}
        else:
            ids={('correlated',key[0],key[2])}
        if ids & seen:
            raise RuntimeError('Repeated source trajectory in optimizer update')
        seen.update(ids)


class Samples:
    def __init__(self,root,events,validation=False):
        self.val=validation
        split='validation' if validation else 'train'
        self.banks={c:CorpusBank(f'assets/synthetic/timepfn{tag}_{split}',verify=False)
                    for c,tag in [(40,'40'),(160,'')]}
        self.pool=np.load(root/f'{split}.npy',mmap_mode='r')
        self.events=events
        self.families=list(active_mix(events))

    def base(self,g,slot,C,long):
        # Disjoint slot partitions prevent collisions across both ranks and all microbatches.
        independent=g.random()<.5
        if long:
            n=C if independent else int(np.clip(round(g.weibull(1.5)*3.5+1),2,C))
            ids=g.choice(len(self.pool)//32,n,replace=False)*32+slot
            x=self.pool[ids].T
            if not independent:
                x=x@g.dirichlet(np.full(n,g.uniform(.1,5)),size=C).T
            return x.astype(float),['long',ids.tolist()]
        bank=self.banks[40 if C<=40 else 160]
        stride=bank.channels//20
        if independent and bank.family_inventory['independent']['trajectories']>=32*stride:
            family='independent'
        else:
            family,stride='correlated',1
        n=bank.family_inventory[family]['trajectories']
        idx=(independent_index(g,slot,bank.channels,n) if family=='independent'
             else int(g.choice(np.arange(slot,n,32))))
        cols=g.choice(bank.channels,C,replace=False)
        return bank.trajectory(family,idx)[:,cols].astype(float),[bank.channels,family,idx,cols.tolist()]

    def episode(self,task,i,slot,kind,family):
        L,H,C=task['L'],task['H'],task['C']
        g=rng(4,int(self.val),i,slot)
        width=C if kind=='raw' else max(C,7)
        for attempt in range(2048):
            source_slot=int(rng(8,int(self.val),i//4).permutation(32)[slot])
            x,key=self.base(g,source_slot,width,H>336)
            noise=x*g.normal(0,.1,x.shape)
            starts=np.arange(0 if kind=='raw' else 320,len(x)-L-H+1)
            visible=g.permutation(width)[:C]
            record=dict(base=key,kind=kind,visible=visible.tolist(),slot=slot)
            if kind=='raw':
                y=x+noise
            else:
                identity=dict(validation=self.val,i=i,slot=slot,attempt=attempt)
                system=draw_system(dict(self.events,family=family),identity,x,range(width),
                                   'holdout' if self.val else 'train')
                r=advance_system(x,system,noise,global_hold=self.events['global_hold'],
                                 global_hold_identity=i*32+slot)
                y=r['observed']
                delta=y-(r['normal']+noise)
                tol=np.asarray(system.reference_scale)*(.01 if system.family=='transient_shock' else 1e-8)
                hit=(np.abs(delta[:,visible])>tol[visible]).any(1)
                sums=np.r_[0,hit.cumsum()]
                active=sums[starts+L+H]>sums[starts+L]
                if kind=='active':
                    starts=starts[active]
                    if not len(starts):
                        continue
                record.update(system=system.system_id,family=system.family)
            start=int(g.choice(starts))
            if kind!='raw':
                record['visible_active']=bool(hit[start+L:start+L+H].any())
            record['start']=start
            return torch.tensor(y[start:start+L+H,visible],dtype=torch.float32),record
        raise RuntimeError((task,i,slot,kind,family))

    def batch(self,task,i,rank):
        family=None
        if not self.val:
            offset=(i//4)*8
            families=rng(5,i//4).permutation([self.families[j%5] for j in range(offset,offset+8)])
            family=str(families[2*(i%4)+rank])
        rows=[]; values=[]; times=[]; features=[]; targets=[]
        L,C=task['L'],task['C']
        for j,kind in enumerate(['raw','raw','natural','natural' if self.val else 'active']):
            slot=(i%4)*8+rank*4+j
            x,row=self.episode(task,i,slot,kind,family if kind=='active' else None)
            t,f=calendar(task,rng(6,int(self.val),i,slot))
            ids=list(range(C)) if self.val else rng(7,i,slot).choice(C,min(C,8),replace=False).tolist()
            row['targets']=ids
            values.append(x); rows.append(row); times.append(t); features.append(f); targets.append(ids)
        x,t,f=map(torch.stack,(values,times,features))
        history=x[:,:L].contiguous()
        inputs=ForecastInputs(history,t[:,:L],t[:,L:],f[:,:L],f[:,L:])
        return EpisodeBatch(inputs,x[:,L:],torch.full((4,),L)),torch.tensor(targets),rows

class TaskInputPlan:
    """Change only the input stream at a committed joint update."""
    def __init__(self, root, cfg, rank, gather, spec):
        self.rank, self.gather = rank, gather
        self.start = spec['start_update']
        self.migration = root / 'alignment.json'
        self.data = Samples(root, cfg['conditional_events'])
        self.tasks = json.loads((root/'tasks.json').read_text())
        self.identity = dict(spec, manifest=sha256_file(root/'tasks.json'),
                             long_gp=sha256_file(root/'train.npy'),
                             short_banks=[b.digest for b in self.data.banks.values()],
                             sampler=sha256_file(Path(__file__)))

    def state_dict(self):
        return dict(rank=self.rank, task_input=self.identity, completed=self.completed)

    def load_state_dict(self, state, update):
        self.completed = update
        if update == self.start and 'task_input' not in state:
            if state['rank'] != self.rank or state['quota']['completed_updates'] != update:
                raise ValueError('Input switch requires matching committed rank state')
        elif state != self.state_dict():
            # Accept only an explicitly pinned sampler upgrade at its saved cursor.
            migration=json.loads(self.migration.read_text())
            previous=dict(self.identity,sampler=migration['previous_sampler'])
            if (update != migration['update'] or self.identity['sampler'] != migration['new_sampler']
                    or state != dict(rank=self.rank,task_input=previous,completed=update)):
                raise ValueError('Training stream or checkpoint cursor changed')
        self.stream = islice(schedule(self.tasks), 4*(update-self.start), None)

    def batches(self, update):
        if update != self.completed:
            raise ValueError('Task sequence is out of sync')
        for j in range(4):
            task = next(self.stream)
            i = (update-self.start)*4+j
            batch, self.target_ids, rows = self.data.batch(task, i, self.rank)
            for row in rows:
                row.update(task=task, lookback=task['L'], horizon=task['H'], channels=task['C'])
            yield batch, self.gather(rows)
        self.completed += 1

    def check_quota(self, update, batches):
        rows = [r for pair in batches for local in pair for r in local]
        quota = Counter(r['kind'] for r in rows)
        if (quota != dict(raw=16,natural=8,active=8)
                or len({r['slot'] for r in rows}) != 32
                or len({r['system'] for r in rows if 'system' in r}) != 16
                or any(not r['visible_active'] for r in rows if r['kind']=='active')):
            raise RuntimeError('Invalid training input mix')
        return dict(quota)
