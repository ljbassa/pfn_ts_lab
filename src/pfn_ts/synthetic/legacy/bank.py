"""Independent implementation of a SMALL TimePFN-inspired KernelSynth + LMC prior.

Not the authors' complete generator or a reproduction of their training corpus.
See README_SYNTHETIC.md for distribution and budget differences. No PFN code/weights
are copied here. Each full simulated multivariate trajectory belongs to one split.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
import concurrent.futures
import hashlib
import json
import numpy as np
import torch
from ...data.episodes import ForecastInputs, EpisodeBatch, collate_episodes
from ...data.calendar import DEFAULT_CALENDAR_START, synthetic_time_features
from ...data.continuous_calendar import calendar_phases, pseudo_timestamps, assemble14
from ...engine.repro import atomic_json, sha256_file

BANK_FORMAT = 'pfn-ts-lmc-bank-v1'

@dataclass(frozen=True)
class PriorConfig:
    length: int = 512
    channels: int = 7
    max_kernels: int = 5
    independent_fraction: float = 0.2
    weibull_shape: float = 1.5
    latent_scale: float = 3.5
    dirichlet_min: float = 0.1
    dirichlet_max: float = 5.0
    step_hours: float = 1.0

    def validate(self):
        if self.length < 4 or self.channels < 1 or self.max_kernels < 1:
            raise ValueError('Invalid length/channels/max_kernels')
        if not 0 <= self.independent_fraction <= 1:
            raise ValueError('independent_fraction must be in [0,1]')
        if min(self.weibull_shape,self.latent_scale,self.dirichlet_min,self.step_hours) <= 0:
            raise ValueError('Prior parameters must be positive')
        if self.dirichlet_max < self.dirichlet_min:
            raise ValueError('Invalid Dirichlet range')


def kernel_bank(length):
    # Same kernel families/parameter list visible in the official kernel-synth.py.
    periods=[24,48,96,168,336,672,7,14,30,60,365,730,4,26,52,4,6,12,4,40,10]
    return ([('periodic',p/length) for p in periods]
            + [('linear',s) for s in [0.,1.,10.]]
            + [('rbf',s) for s in [.1,1.,10.]]
            + [('rq',a) for a in [.1,1.,10.]]
            + [('white',s) for s in [.1,1.]] + [('constant',1.)])


def covariance(kind, value, t):
    diff=t[:,None]-t[None,:]
    if kind=='periodic': return np.exp(-2*np.sin(np.pi*diff/value)**2)
    if kind=='linear': return t[:,None]*t[None,:]+value**2
    if kind=='rbf': return np.exp(-.5*(diff/value)**2)
    if kind=='rq': return (1+diff**2/(2*value))**(-value)
    if kind=='white': return np.eye(len(t))*value
    if kind=='constant': return np.ones((len(t),len(t)))*value
    raise ValueError(kind)


def sample_gp(rng, cfg):
    t=np.linspace(0.,1.,cfg.length); bank=kernel_bank(cfg.length)
    picks=rng.integers(0,len(bank),size=int(rng.integers(1,cfg.max_kernels+1)))
    k=covariance(*bank[int(picks[0])],t); expr=[list(bank[int(picks[0])])]
    for index in picks[1:]:
        other=covariance(*bank[int(index)],t); multiply=bool(rng.integers(2))
        k=k*other if multiply else k+other
        expr.append(['*' if multiply else '+',*bank[int(index)]])
    # PRIOR covariance normalization, not normalization with realized future labels.
    # This differs from the raw-amplitude distribution of the original generator.
    k=(k+k.T)*.5
    k=k/max(float(np.trace(k)/cfg.length),1e-12)
    for jitter in [1e-8,1e-7,1e-6,1e-5]:
        try:
            chol=np.linalg.cholesky(k+np.eye(cfg.length)*jitter)
            return chol@rng.standard_normal(cfg.length),expr,jitter
        except np.linalg.LinAlgError:
            pass
    raise np.linalg.LinAlgError('GP covariance not PSD within documented jitter bounds')


def sample_trajectory(seed, split_id, index, cfg):
    cfg.validate()
    rng=np.random.default_rng(np.random.SeedSequence([int(seed),int(split_id),int(index)]))
    independent=bool(rng.random()<cfg.independent_fraction)
    n=cfg.channels if independent else int(np.clip(
        np.ceil(rng.weibull(cfg.weibull_shape)*cfg.latent_scale),min(2,cfg.channels),cfg.channels))
    latent=[]; expressions=[]; jitters=[]
    for _ in range(n):
        z,expr,jitter=sample_gp(rng,cfg)
        latent.append(z); expressions.append(expr);jitters.append(jitter)
    latent=np.stack(latent,axis=1)
    d=None if independent else float(rng.uniform(cfg.dirichlet_min,cfg.dirichlet_max))
    a=np.eye(cfg.channels) if independent else rng.dirichlet(np.full(n,d),size=cfg.channels)
    values=np.asarray(latent@a.T,dtype=np.float32)
    if not np.isfinite(values).all(): raise FloatingPointError('Nonfinite generated trajectory')
    return values,dict(id=f'{seed}:{split_id}:{index}',independent=independent,n_latents=n,
                       concentration=d,kernels=expressions,jitter=jitters)


def _job(args): return sample_trajectory(*args)


def generate_bank(out, *, train_count=2048,val_count=128,seed=3101,workers=1,cfg=None):
    cfg=cfg or PriorConfig();cfg.validate();out=Path(out)
    if min(train_count,val_count,workers)<1: raise ValueError('Counts/workers must be positive')
    if out.exists(): raise FileExistsError(f'Use a NEW bank path: {out}')
    out.mkdir(parents=True)
    manifest=dict(format=BANK_FORMAT,generator='independent TimePFN-inspired LMC pilot',
        exact_timepfn_reproduction=False,prior=asdict(cfg),seed=int(seed),files={},
        split_unit='full trajectory and all of its channels; never overlapping windows',
        citations=['arXiv:2502.16294v1, Algorithm 1',
                   'egetaga/TimePFN: synthetic_data_generation/kernel-synth.py'],
        changes=['unit mean marginal PRIOR covariance; Cholesky+jitter',
                 'pilot Weibull/Dirichlet parameters (not verified author defaults)',
                 'user-selected channel count, length and corpus size',
                 'no independent-first curriculum; online episode noise is a trainer option'])
    for split_id,(split,count) in enumerate([('train',train_count),('val',val_count)]):
        target=out/f'{split}.npy'
        arr=np.lib.format.open_memmap(target,mode='w+',dtype=np.float32,
                                     shape=(count,cfg.length,cfg.channels))
        args=((seed,split_id,i,cfg) for i in range(count))
        pool=None
        if workers>1:
            pool=concurrent.futures.ProcessPoolExecutor(max_workers=workers)
            iterator=pool.map(_job,args,chunksize=1)
        else: iterator=map(_job,args)
        try:
            with (out/f'{split}_meta.jsonl').open('w') as log:
                for i,(z,meta) in enumerate(iterator):
                    arr[i]=z;log.write(json.dumps(meta)+'\n')
                    if (i+1)%64==0 or i==count-1:print(f'{split}: {i+1}/{count}',flush=True)
        finally:
            if pool:pool.shutdown()
        arr.flush();del arr
        manifest['files'][split]=dict(path=target.name,sha256=sha256_file(target),
                                     shape=[count,cfg.length,cfg.channels])
    atomic_json(out/'manifest.json',manifest)
    return out


class SyntheticBank:
    def __init__(self,root,verify=True,calendar_start=DEFAULT_CALENDAR_START,
                 time_feature_mode='continuous_calendar14'):
        if time_feature_mode not in ('relative','running_calendar','continuous_calendar14'):
            raise ValueError('Unknown time feature mode')
        self.time_feature_mode=time_feature_mode
        self.root=Path(root);self.manifest=json.loads((self.root/'manifest.json').read_text())
        if self.manifest.get('format')!=BANK_FORMAT:raise ValueError('Unsupported synthetic bank format')
        self.digest=sha256_file(self.root/'manifest.json')
        self.arrays={}
        for split in ['train','val']:
            item=self.manifest['files'][split];path=self.root/item['path']
            if path.parent.resolve()!=self.root.resolve():raise ValueError('Unsafe bank filename')
            if verify and sha256_file(path)!=item['sha256']:raise RuntimeError(f'Bank checksum mismatch: {split}')
            arr=np.load(path,mmap_mode='r',allow_pickle=False)
            if list(arr.shape)!=item['shape'] or arr.ndim!=3:raise ValueError('Expected [simulation,T,C]')
            self.arrays[split]=arr
        if self.arrays['train'].shape[1:]!=self.arrays['val'].shape[1:]:raise ValueError('Bank shape mismatch')
        self.step_hours=float(self.manifest['prior']['step_hours'])
        if self.step_hours<=0:raise ValueError('Invalid timestep')
        self.calendar_start=calendar_start
        timeline=torch.arange(self.arrays['train'].shape[1],dtype=torch.float64)*self.step_hours
        self.time_features=(calendar_phases(pseudo_timestamps(timeline,calendar_start=calendar_start))
                            if time_feature_mode=='continuous_calendar14' else
                            synthetic_time_features(timeline,calendar_start=calendar_start))

    @property
    def channels(self):return self.arrays['train'].shape[-1]

    def episode(self,split,L,H,seed,channels=None,noise=0.0):
        if split not in self.arrays:raise ValueError(split)
        if L<2 or H<1 or L+H>self.arrays[split].shape[1]:raise ValueError('L+H exceeds one trajectory')
        if noise<0:raise ValueError('noise must be nonnegative')
        arr=self.arrays[split];rng=np.random.default_rng(int(seed))
        i=int(rng.integers(len(arr)));start=int(rng.integers(arr.shape[1]-L-H+1))
        c=channels or arr.shape[2]
        if not 1<=c<=arr.shape[2]:raise ValueError('Cannot request more channels than bank contains')
        ci=np.arange(c) if c==arr.shape[2] else np.sort(rng.choice(arr.shape[2],c,replace=False))
        z=np.asarray(arr[i,start:start+L+H][:,ci],dtype=np.float32).copy()
        if not np.isfinite(z).all():raise ValueError('Nonfinite bank values; do not impute using future values')
        if noise:z*=rng.normal(1.,noise,size=z.shape).astype(np.float32)
        times=torch.arange(start,start+L+H,dtype=torch.float64)*self.step_hours
        time_features=self.time_features[start:start+L+H]
        if self.time_feature_mode=='continuous_calendar14':
            time_features=assemble14(time_features,times[:L],times[L:])
        return EpisodeBatch(ForecastInputs(torch.from_numpy(z[:L].copy()),times[:L],times[L:],
                                          time_features[:L].clone(),time_features[L:].clone()),
                            torch.from_numpy(z[L:].copy()),torch.tensor(i*(arr.shape[1]+1)+start))

    def batch(self,split,L,H,seed,batch_size=1,channels=None,noise=0.0):
        return collate_episodes([self.episode(split,L,H,seed+7919*k,channels,noise)
                                for k in range(batch_size)])


def import_coreg_arrow(files,out,*,length=1024,channels=7,val_count=128,
                       max_series=2048,seed=3101,step_hours=1.0):
    """Import OFFICIAL coregionalization Arrow target rows, NOT univariate Arrow rows.
    One Arrow row = one flattened [C,T] simulation, as in Dataset_GaussianPCoregionalization.
    Files from independent invocations remain distinct trajectories. Splits are by rows.
    """
    import pyarrow.dataset as ds
    out=Path(out)
    if out.exists():raise FileExistsError(out)
    if min(length,channels,val_count,max_series)<=0 or val_count>=max_series:
        raise ValueError('Invalid import shape or split size')
    paths=[Path(p) for p in files]
    if len(set(p.resolve() for p in paths))!=len(paths):raise ValueError('Duplicate input files')
    arrays=[];seen=set()
    for p in paths:
        dataset=ds.dataset(str(p),format='arrow')
        for batch in dataset.scanner(columns=['target'],batch_size=32).to_batches():
            for obj in batch.column(0).to_pylist():
                raw=np.asarray(obj,dtype=np.float32)
                if raw.ndim!=1 or raw.size%length:raise ValueError('Expected flattened channel-major target')
                nc=raw.size//length
                if nc<channels:raise ValueError('This is not a sufficiently multivariate coregionalization row')
                if not np.isfinite(raw).all():raise ValueError('NaN/Inf in upstream row: no silent future-aware fill')
                sig=hashlib.sha256(raw.tobytes()).hexdigest()
                if sig in seen:raise ValueError('Duplicate full trajectory across Arrow rows/files')
                seen.add(sig)
                rng=np.random.default_rng(np.random.SeedSequence([seed,len(arrays)]))
                ix=np.sort(rng.choice(nc,channels,replace=False))
                arrays.append(raw.reshape(nc,length)[ix].T.copy())
                if len(arrays)>=max_series:break
            if len(arrays)>=max_series:break
        if len(arrays)>=max_series:break
    if len(arrays)<=val_count:raise ValueError('Not enough simulations for disjoint train/val')
    z=np.stack(arrays);order=np.random.default_rng(seed).permutation(len(z))
    out.mkdir(parents=True);meta={}
    for split,index in [('val',order[:val_count]),('train',order[val_count:])]:
        path=out/f'{split}.npy';np.save(path,z[index],allow_pickle=False)
        meta[split]=dict(path=path.name,shape=list(z[index].shape),sha256=sha256_file(path))
    atomic_json(out/'manifest.json',dict(format=BANK_FORMAT,generator='official-coreg-Arrow import',
        exact_timepfn_reproduction=False,prior=dict(length=length,channels=channels,step_hours=step_hours),
        seed=seed,files=meta,upstream_files=[dict(path=str(p),sha256=sha256_file(p)) for p in paths],
        changes=['channel subset and trajectory split; NOT the complete author training protocol'],
        split_unit='full simulation before extracting any windows'))
    return out
