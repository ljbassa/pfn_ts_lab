"""Explicit local reference settings, not the undisclosed Amazon prior law."""
from copy import deepcopy
import math
from numbers import Integral, Real

BASES = ('ar', 'ets', 'tsi', 'kernel_synth_style')
BRANCHES = ('instantaneous_linear', 'instantaneous_mlp', 'sequential_tcm', 'sequential_rnn')
VERSION = 'chronos2_style_v1'
FAST_VERSION = 'chronos2_style_fast_proxy_v1'
DEFAULTS = dict(name='chronos2_style', version=VERSION, backend='numpy_reference',
    length=1024, channels=40, burn_in=256, latent_count=8,
    driver_calibration='burn_in', measurement_noise_std=.02, master_seed=0,
    base_weights=dict.fromkeys(BASES, 1.),
    branch_weights=dict(zip(BRANCHES, (5., 5., 7., 7.))),
    tcm=dict(max_lag=24, endogenous_l1_budget=.9, max_exogenous=4),
    rnn=dict(residual_gain=.5), failure_policy='error')

def integer(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)

def real(value, name, minimum=None):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f'{name} must be finite real')
    value = float(value)
    if minimum is not None and value < minimum:
        raise ValueError(f'{name} must be >= {minimum}')
    return value

def _weights(value, names, name):
    if not isinstance(value, dict) or set(value)-set(names):
        raise ValueError(f'Invalid {name} keys')
    result = {k: real(value.get(k, 0.), f'{name}.{k}', 0.) for k in names}
    if not math.isfinite(sum(result.values())) or sum(result.values()) <= 0:
        raise ValueError(f'{name} sum must be finite and positive')
    return result

def validate_config(value=None):
    if value is None:
        value = {}
    if not isinstance(value, dict) or set(value)-set(DEFAULTS):
        raise ValueError(f'Unknown Chronos2 core configuration keys: {set(value)-set(DEFAULTS) if isinstance(value,dict) else value}')
    cfg = {**deepcopy(DEFAULTS), **deepcopy(value)}
    if cfg['name'] != 'chronos2_style' or cfg['version'] not in (VERSION, FAST_VERSION):
        raise ValueError('Unsupported Chronos2 prior name/version')
    if cfg['backend'] != 'numpy_reference' or cfg['failure_policy'] != 'error':
        raise ValueError('Only numpy_reference/error is implemented; optional backends are disabled')
    for key, minimum in [('length',2),('channels',1),('burn_in',0),('latent_count',1),('master_seed',0)]:
        cfg[key] = integer(cfg[key], key, minimum)
    for group in ('tcm','rnn'):
        supplied = cfg[group]
        if not isinstance(supplied, dict) or set(supplied)-set(DEFAULTS[group]):
            raise ValueError(f'Invalid {group} fields')
        cfg[group] = {**DEFAULTS[group], **supplied}
    cfg['tcm']['max_lag'] = integer(cfg['tcm']['max_lag'], 'tcm.max_lag', 1)
    cfg['tcm']['max_exogenous'] = integer(cfg['tcm']['max_exogenous'], 'tcm.max_exogenous', 1)
    rho = real(cfg['tcm']['endogenous_l1_budget'], 'tcm.endogenous_l1_budget')
    if not 0 < rho < 1:
        raise ValueError('tcm.endogenous_l1_budget must be in (0,1)')
    cfg['tcm']['endogenous_l1_budget'] = rho
    cfg['rnn']['residual_gain'] = real(cfg['rnn']['residual_gain'], 'rnn.residual_gain', 0.)
    cfg['measurement_noise_std'] = real(cfg['measurement_noise_std'], 'measurement_noise_std', 0.)
    if cfg['driver_calibration'] not in ('burn_in','none'):
        raise ValueError('driver_calibration must be burn_in or none')
    if cfg['burn_in'] < cfg['tcm']['max_lag']:
        raise ValueError('burn_in must be >= max_lag')
    if cfg['driver_calibration'] == 'burn_in' and cfg['burn_in'] < 32:
        raise ValueError('burn-in calibration requires burn_in >= 32')
    cfg['base_weights'] = _weights(cfg['base_weights'], BASES, 'base_weights')
    cfg['branch_weights'] = _weights(cfg['branch_weights'], BRANCHES, 'branch_weights')
    if cfg['version'] == FAST_VERSION and cfg['base_weights']['kernel_synth_style'] != 0:
        raise ValueError('The explicit fast proxy excludes GP; set its GP weight to zero')
    return cfg
