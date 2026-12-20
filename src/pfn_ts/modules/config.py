"""Backward-compatible feature-generator options shared by both config loaders."""
from copy import deepcopy
import math

from .temporal import temporal_config


def module_defaults(config):
    config = temporal_config(deepcopy(config))
    for key, value in dict(frontend='attention', channel_attention=True,
                           conv_kernel_sizes=[3, 7, 15], history_top_k=3,
                           history_ridge=1e-4, history_readout='per_time').items():
        config.setdefault(key, value)
    return config


def validate_module(config):
    c = module_defaults(config)
    if c['frontend'] not in ('attention', 'history_conv'):
        raise ValueError('module.frontend must be attention or history_conv')
    if type(c['channel_attention']) is not bool:
        raise ValueError('module.channel_attention must be boolean')
    if c.get('history_readout', 'per_time') not in ('per_time', 'shared_last_mean'):
        raise ValueError('module.history_readout must be per_time or shared_last_mean')
    for key in ('d_model', 'n_heads', 'n_layers', 'features_per_variable', 'history_top_k'):
        if type(c[key]) is not int or c[key] < 1:
            raise ValueError(f'module.{key} must be a positive integer')
    kernels = c['conv_kernel_sizes']
    if (not isinstance(kernels, list) or not kernels or
            any(type(k) is not int or k < 1 or k % 2 == 0 for k in kernels)):
        raise ValueError('module.conv_kernel_sizes must contain positive odd integers')
    if not math.isfinite(c['history_ridge']) or c['history_ridge'] <= 0:
        raise ValueError('module.history_ridge must be finite and positive')


def validate_history_length(config, lengths):
    if config.get('frontend', 'attention') == 'history_conv' and min(lengths) < 4:
        raise ValueError('history_conv requires at least four observed timestamps')
