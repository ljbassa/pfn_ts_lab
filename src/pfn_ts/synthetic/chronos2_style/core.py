"""Length-independent system sampling, raw generation and strict episode boundary."""
from copy import deepcopy
import numpy as np
from .config import validate_config, integer, BASES, BRANCHES
from .rng import component_rng, fingerprint, jsonable, lineage

def _choose(weights, rng):
    names = list(weights)
    probabilities = np.asarray([weights[n] for n in names],dtype=np.float64)
    return str(rng.choice(names,p=probabilities/probabilities.sum()))

def sample_system(config=None, master_seed=None, split='train', system_id=0):
    from .bases import sample_base
    from .couplings import sample_coupling
    cfg = validate_config(config)
    seed = cfg['master_seed'] if master_seed is None else integer(master_seed,'master_seed',0)
    key = lineage(seed,split,system_id)
    branch = _choose(cfg['branch_weights'], component_rng(key,'branch'))
    C,K = cfg['channels'],min(cfg['channels'],cfg['latent_count'])
    if C == 1:
        coupling = dict(branch='univariate',channels=1,used_driver_count=1)
    else:
        coupling = sample_coupling(cfg,branch,C,K,component_rng(key,f'{branch}/params'))
    bases = []
    for i in range(coupling['used_driver_count']):
        family = _choose(cfg['base_weights'],component_rng(key,f'base/{i}/family'))
        bases.append(sample_base(family,component_rng(key,f'base/{i}/params')))
    return jsonable(dict(format='chronos2-style-system-v1',config=cfg,config_hash=fingerprint(cfg),
        lineage=key,lineage_id=fingerprint(key),selected_branch=branch,
        effective_branch=coupling['branch'],coupling=coupling,bases=bases))

def calibrate_driver(values, burn_in, mode):
    x = np.asarray(values,dtype=np.float64)
    if mode == 'none':
        return x.copy(),dict(mode=mode,mean=0.,std=1.)
    if mode != 'burn_in' or burn_in < 32 or burn_in > len(x):
        raise ValueError('Invalid burn-in calibration')
    mean = float(x[:burn_in].mean())
    std = max(float(x[:burn_in].std(ddof=0)),1e-6)
    return (x-mean)/std,dict(mode=mode,mean=mean,std=std,prefix=burn_in)

def generate_raw(system, length=None):
    from .bases import generate_base
    from .couplings import apply_coupling
    cfg = validate_config(system['config'])
    if fingerprint(cfg) != system['config_hash']:
        raise ValueError('System config was changed after parameter sampling')
    key = system['lineage']
    if fingerprint(key) != system['lineage_id']:
        raise ValueError('System lineage changed')
    N = cfg['length'] if length is None else integer(length,'length',2)
    M,B,C = N+cfg['burn_in'],cfg['burn_in'],cfg['channels']
    drivers, diagnostics, scales = [], [], []
    try:
        for i,params in enumerate(system['bases']):
            values, diagnostic = generate_base(params,M,component_rng(key,f'base/{i}/noise'))
            if np.asarray(values).shape != (M,) or not np.isfinite(values).all():
                raise FloatingPointError(f'Invalid driver {i}')
            values, scale = calibrate_driver(values,B,cfg['driver_calibration'])
            drivers.append(values);diagnostics.append(diagnostic);scales.append(scale)
        U = np.stack(drivers,axis=1)
        with np.errstate(over='raise',invalid='raise',divide='raise'):
            Y = U.copy() if C == 1 else apply_coupling(U,system['coupling'])
            if Y.shape != (M,C) or not np.isfinite(Y).all():
                raise FloatingPointError('Invalid coupled output')
            measurement = component_rng(key,'measurement').normal(scale=cfg['measurement_noise_std'],size=(M,C))
            values = (Y+measurement)[B:].astype(np.float32)
        if values.shape != (N,C) or not np.isfinite(values).all():
            raise FloatingPointError('Invalid float32 trajectory')
    except (FloatingPointError,np.linalg.LinAlgError) as exc:
        raise FloatingPointError(f'Chronos2 generation failed: lineage={key}, config={cfg}, cause={exc}') from exc
    meta = jsonable(dict(prior_name='chronos2_style',prior_version=cfg['version'],
        backend=cfg['backend'],official_distribution_reproduction=False,
        config_hash=system['config_hash'],lineage=key,lineage_id=system['lineage_id'],
        resolved_prior_config=cfg,selected_branch=system['selected_branch'],
        effective_branch=system['effective_branch'],coupling=system['coupling'],
        bases=system['bases'],base_diagnostics=diagnostics,calibration=scales,
        returned_length=N,internal_length=M,channels=C,burn_in=B,
        measurement_noise_std=cfg['measurement_noise_std'],numpy_version=np.__version__,
        time_grid='integer sample steps; period units are steps',
        hidden_parameters_passed_to_model=False,finite_check=True,
        per_channel_variance=np.var(values.astype(np.float64),axis=0)))
    return values,meta

def make_episode(Z, *, start, context_length, prediction_length):
    values = np.asarray(Z)
    if values.ndim != 2 or values.shape[1] < 1 or not np.isfinite(values).all():
        raise ValueError('Z must be a finite [N,C] array')
    start = integer(start,'start',0)
    L = integer(context_length,'context_length',1)
    H = integer(prediction_length,'prediction_length',1)
    if start+L+H > len(values):
        raise ValueError('Episode exceeds full trajectory; no implicit shortening')
    return dict(inputs=dict(z_context=values[start:start+L].copy(),
        t_context=np.arange(start,start+L,dtype=np.float64),
        t_query=np.arange(start+L,start+L+H,dtype=np.float64)),
        target=values[start+L:start+L+H].copy())
