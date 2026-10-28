"""Configuration for the fresh experiment, independent of the real-data schema."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import math
import yaml

from ..config import merge

PROTOCOL = 'pfn-ts-synthetic-fresh-full160-v1'


def _read(path, stack=()):
    path = Path(path).resolve()
    if path in stack:
        raise ValueError(f'Circular YAML include: {stack + (path,)}')
    own = yaml.safe_load(path.read_text()) or {}
    if not isinstance(own, dict):
        raise ValueError(f'Expected YAML mapping: {path}')
    result = {}
    for rel in own.pop('includes', []):
        result = merge(result, _read(path.parent / rel, stack + (path,)))
    return merge(result, own)


def apply_overrides(config, overrides=()):
    result = deepcopy(config)
    for override in overrides:
        key, sep, value = override.partition('=')
        if not sep:
            raise ValueError(f'Override must be key=value: {override}')
        node = result
        parts = key.split('.')
        for part in parts[:-1]:
            if not isinstance(node.get(part), dict):
                raise KeyError(f'Unknown override path: {key}')
            node = node[part]
        if parts[-1] not in node:
            raise KeyError(f'Unknown config key: {key}')
        node[parts[-1]] = yaml.safe_load(value)
    return result


def normalize_config(config):
    """Only the old `updates` alias is accepted; epochs have no fresh meaning."""
    config = deepcopy(config)
    config['run'].setdefault('target_devices', [])
    training = config['training']
    if 'epochs' in training or 'steps_per_epoch' in training:
        raise ValueError('Fresh training uses optimizer max_updates; remove epoch/steps_per_epoch keys')
    if 'updates' in training:
        old = training.pop('updates')
        if 'max_updates' in training and training['max_updates'] != old:
            raise ValueError('updates and max_updates disagree')
        training['max_updates'] = old
    return config


def load_config(path, overrides=None):
    raw = _read(path)
    raw['run'].setdefault('target_devices', [])
    result = normalize_config(apply_overrides(raw, overrides or ()))
    validate_config(result)
    return result


def validate_config(config):
    for key in ['data', 'module', 'backbone', 'policy', 'run', 'training', 'validation', 'evaluation']:
        if not isinstance(config.get(key), dict):
            raise ValueError(f'Missing fresh config group: {key}')
    if config.get('protocol') != PROTOCOL:
        raise ValueError('Not the fresh synthetic protocol')
    if any(config.get(key) for key in ['parent', 'init_from', 'init-from']):
        raise ValueError('Fresh training accepts no parent/init-from checkpoint')
    d, t, v = config['data'], config['training'], config['validation']
    if any(key in d for key in ['csv_path', 'columns', 'train_end', 'val_end', 'test_end']):
        raise ValueError('Synthetic training and real evaluation schemas must remain separate')
    if config['policy']['mode'] != 'frozen':
        raise ValueError('Fresh protocol freezes the raw pretrained PFN')
    if config['run']['variant'] != 'B2':
        raise ValueError('Fresh training initializes and trains the B2 feature generator')
    devices = config['run'].get('target_devices', [])
    if not isinstance(devices, list):
        raise ValueError('run.target_devices must be a list')
    if devices:
        import torch
        try:
            parsed = [torch.device(value) for value in devices]
        except (TypeError, RuntimeError) as exc:
            raise ValueError('Invalid target devices') from exc
        if len(parsed) != 2 or parsed[0] != torch.device(config['run']['device']):
            raise ValueError('Exactly two target devices required; first must match run.device')
        cpu_debug = all(device.type == 'cpu' for device in parsed) and config.get('debug_smoke', False)
        if not cpu_debug and (any(device.type != 'cuda' or device.index is None for device in parsed)
                              or parsed[0] == parsed[1]):
            raise ValueError('Target devices must be two distinct explicit CUDA devices')
    profile = config.get('profile_name', 'full160')
    if profile == 'full160':
        if (d['lookback'], d['horizon'], d['channels']) != (96, 96, 160):
            raise ValueError('Full profile requires L=96, H=96, C=160')
        if config['module']['features_per_variable'] != 4 or len(config['module']['periods_hours']) != 4:
            raise ValueError('Full profile requires p=4 and d_psi=9 (P_train=649)')
    elif profile != 'debug_smoke' or not config.get('debug_smoke', False):
        raise ValueError('Any reduced fixture must be explicitly labeled debug_smoke')
    if not d.get('train_corpus'):
        raise ValueError('An explicit training corpus is required')
    if config['backbone']['task_chunk_size'] < 1:
        raise ValueError('backbone.task_chunk_size must be positive')
    if (config['backbone']['name'] == 'limix' and
            config['backbone']['task_chunk_size'] > d['lookback']):
        raise ValueError('Conservative native LimiX validation guard: backbone.task_chunk_size '
                         'must not exceed lookback; legacy label masks use the task-batch axis')
    if d.get('max_series') is not None or d.get('max_channels') is not None:
        raise ValueError('Fresh profile prohibits corpus caps and channel subsampling')
    for key in ['lookback', 'horizon', 'channels']:
        if not isinstance(d[key], int) or d[key] < 1:
            raise ValueError(f'data.{key} must be a positive integer')
    stride = d['crop_stride']
    strides = stride.values() if isinstance(stride, dict) else [stride]
    if isinstance(stride, dict) and set(stride) != {'correlated', 'independent'}:
        raise ValueError('Per-family crop_stride needs correlated and independent entries')
    if any(not isinstance(value, int) or value < 1 for value in strides):
        raise ValueError('Crop strides must be positive integers')
    if not math.isfinite(d['time_step_hours']) or d['time_step_hours'] <= 0:
        raise ValueError('Synthetic time-step mapping must be fixed and positive')
    if (d.get('independent_first_updates') is not None and
            (not isinstance(d['independent_first_updates'], int) or d['independent_first_updates'] < 0)):
        raise ValueError('independent_first_updates cannot be negative')
    for key in ['max_updates', 'val_every', 'save_last_every', 'grad_accum_steps', 'batch_size', 'target_chunk_size', 'log_every']:
        if not isinstance(t[key], int) or t[key] < 1:
            raise ValueError(f'training.{key} must be a positive integer')
    if t.get('precision', 'fp32') != 'fp32':
        raise ValueError('This protocol currently supports validated FP32 only')
    if t.get('scheduler', {}).get('name', 'none') != 'none':
        raise ValueError('No LR scheduler is implemented; resume never resets one silently')
    for key in ['lr', 'clip_grad_norm']:
        if not math.isfinite(t[key]) or t[key] <= 0:
            raise ValueError(f'training.{key} must be finite and positive')
    if not math.isfinite(t['weight_decay']) or t['weight_decay'] < 0:
        raise ValueError('weight_decay must be finite and nonnegative')
    es = t['early_stopping']
    if not isinstance(es['enabled'], bool):
        raise ValueError('early_stopping.enabled must be boolean')
    if es['patience_validations'] < 1 or not math.isfinite(es['min_delta']) or es['min_delta'] < 0:
        raise ValueError('Invalid early stopping patience/min_delta')
    if v['mode'] not in ['synthetic', 'real', 'both', 'none']:
        raise ValueError('Unknown validation mode')
    if v['direction'] != 'min':
        raise ValueError('Only minimum-MSE checkpoint selection is implemented')
    strict = config.get('strict_synthetic', True)
    if not isinstance(strict, bool):
        raise ValueError('strict_synthetic must be boolean')
    if strict and (v['mode'] in ['real', 'both'] or v.get('real_datasets')):
        raise ValueError('Strict synthetic training cannot open real validation data; explicit opt-out required')
    if v['mode'] == 'none':
        if v['selection_source'] not in [None, 'none'] or es['enabled']:
            raise ValueError('validation=none disables selection and early stopping')
    else:
        allowed = ['synthetic', 'real'] if v['mode'] == 'both' else [v['mode']]
        if v['selection_source'] not in allowed:
            raise ValueError('Selection source must be an explicitly computed validation metric')
        expected = {'synthetic': 'context_normalized_mse', 'real': 'target_train_standardized_mse'}[v['selection_source']]
        if v['metric'] != expected:
            raise ValueError(f'Selection from {v["selection_source"]} requires explicit validation.metric={expected}')
    if v['mode'] in ['synthetic', 'both']:
        if not d.get('validation_corpus'):
            raise ValueError('Synthetic selection requires an independent validation corpus')
        if v['channels'] != d['channels']:
            raise ValueError('Default selection uses all training channels')
        if v['num_episodes'] < 2 or v.get('noise_mode') != 'fixed':
            raise ValueError('Synthetic validation needs fixed episodes and noise')
    for label, noise in [('data.noise', d['noise']), ('validation.noise', v['noise'])]:
        if not math.isfinite(noise) or noise < 0:
            raise ValueError(f'{label} must be finite and nonnegative')
    if not isinstance(v['batch_size'], int) or v['batch_size'] < 1:
        raise ValueError('validation.batch_size must be a positive integer')
    if not isinstance(v['real_stride'], int) or v['real_stride'] < 1:
        raise ValueError('validation.real_stride must be a positive integer')
    if not isinstance(v['real_max_origins'], int) or v['real_max_origins'] < 0:
        raise ValueError('validation.real_max_origins must be a nonnegative integer')
    if v['mode'] in ['real', 'both']:
        if not v.get('real_datasets') or any(x not in ['ETTh1', 'ETTh2'] for x in v['real_datasets']):
            raise ValueError('Explicit ETTh1/ETTh2 validation datasets are required')
        if v.get('real_split', 'val') != 'val':
            raise ValueError('Training selection never reads test results')
    if config['module']['d_model'] < 1 or config['module']['n_heads'] < 1:
        raise ValueError('Module dimensions and head count must be positive')
    if config['module']['d_model'] % config['module']['n_heads']:
        raise ValueError('d_model must be divisible by n_heads')
    if any(p <= 0 for p in config['module']['periods_hours']) or config['module']['time_scale_hours'] <= 0:
        raise ValueError('Time scales must be positive and horizon independent')
    if not math.isfinite(config['module']['context_std_eps']) or config['module']['context_std_eps'] <= 0:
        raise ValueError('module.context_std_eps must be finite and positive')
    if config['evaluation']['batch_size'] < 1 or config['evaluation']['stride'] < 1:
        raise ValueError('Invalid evaluation batch size/stride')


# Consistent spelling for callers that use the legacy config interface.
validate = validate_config
