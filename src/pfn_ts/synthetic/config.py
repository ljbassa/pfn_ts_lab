"""Configuration for the fresh experiment, independent of the real-data schema."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from datetime import datetime
import json
import math
import yaml

from ..config import merge, validate_calendar_timezone
from ..data.calendar import DEFAULT_CALENDAR_START
from ..modules.time import time_feature_dim, validate_time_feature_config
from ..modules.temporal import temporal_config
from .lengths import resolve_length_pairs

PROTOCOL = 'pfn-ts-synthetic-fresh-full160-v1'


def _read(path, stack=()):
    path = Path(path).resolve()
    if path in stack:
        raise ValueError(f'Circular YAML include: {stack + (path,)}')
    # Saved run configs are JSON; YAML 1.1 treats JSON's 1e-05 as a string.
    text = path.read_text()
    own = (json.loads(text) if path.suffix.lower() == '.json' else yaml.safe_load(text)) or {}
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


def _config_defaults(config):
    """Fill overrideable defaults without consuming the legacy update alias."""
    config = deepcopy(config)
    if 'module' in config:
        config['module'] = temporal_config(config['module'])
    if 'prior' in config:
        if isinstance(config['prior'], dict) and config['prior'].get('name') == 'chronos2_style':
            from .chronos2_corpus import validate_prior_selection
        else:
            from .apollopfn_corpus import validate_prior_selection
        config['prior'] = validate_prior_selection(config['prior'])
    if config.get('conditional_events') is not None:
        from .conditional_events import validate_conditional_config
        config['conditional_events'] = validate_conditional_config(config['conditional_events'])
    if config.get('narrow_shift') is not None:
        from .narrow_shift import validate_narrow_shift_config
        config['narrow_shift'] = validate_narrow_shift_config(config['narrow_shift'])
    if config.get('calendar_coherent') is not None:
        from .calendar_coherent import validate_calendar_coherent_config
        config['calendar_coherent'] = validate_calendar_coherent_config(config['calendar_coherent'])
    if 'training_target_projection' in config:
        from .conditional_mean_targets import validate_training_target_projection
        config['training_target_projection'] = validate_training_target_projection(config['training_target_projection'])
    config.setdefault('run', {}).setdefault('target_devices', [])
    data = config.setdefault('data', {})
    data.setdefault('channel_mix', [])
    data.setdefault('length_mode', 'fixed')
    data.setdefault('length_pairs', [])
    data.setdefault('shape_schedule', 'independent')
    data.setdefault('calendar_start', DEFAULT_CALENDAR_START)
    data.setdefault('calendar_timezone', None)
    from .calendar_shift import validate_calendar_shift
    data['calendar_shift'] = validate_calendar_shift(data.get('calendar_shift'))
    config.setdefault('policy', {}).setdefault('feature_mode', 'trainable')
    backbone = config.setdefault('backbone', {})
    for key, value in dict(mlp_hidden_dims=[64, 64], mlp_dropout=0.0,
                           output_mode='multi_output').items():
        backbone.setdefault(key, value)
    training = config['training']
    scheduler = training.setdefault('scheduler', {'name': 'none'})
    if not isinstance(scheduler, dict):
        raise ValueError('training.scheduler must be a mapping')
    for key, value in dict(name='none', start_update=0, end_update=None, min_lr=0.0).items():
        scheduler.setdefault(key, value)
    return config


def normalize_config(config):
    """Fill backward-compatible defaults and normalize the legacy update alias."""
    config = _config_defaults(config)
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
    result = normalize_config(apply_overrides(_config_defaults(_read(path)), overrides or ()))
    validate_config(result)
    return result


def validate_config(config):
    for key in ['data', 'module', 'backbone', 'policy', 'run', 'training', 'validation', 'evaluation']:
        if not isinstance(config.get(key), dict):
            raise ValueError(f'Missing fresh config group: {key}')
    if config.get('protocol') != PROTOCOL:
        raise ValueError('Not the fresh synthetic protocol')
    if any(config.get(key) for key in ['parent', 'init_from', 'init-from']):
        raise ValueError('Pass checkpoint initialization through --init-from, not YAML parent/init_from')
    d, t, v = config['data'], config['training'], config['validation']
    if 'prior' in config:
        if isinstance(config['prior'], dict) and config['prior'].get('name') == 'chronos2_style':
            from .chronos2_corpus import validate_compatibility
        else:
            from .apollopfn_corpus import validate_compatibility
        validate_compatibility(config)
    if 'training_target_projection' in config:
        from .conditional_mean_targets import validate_projection_compatibility
        validate_projection_compatibility(config)
    narrow_enabled = bool((config.get('narrow_shift') or {}).get('enabled', False))
    if narrow_enabled:
        if (d.get('length_mode', 'fixed') != 'fixed' or d.get('lookback') != 96
                or d.get('horizon') != 96 or d.get('channel_mix') != [7]
                or (config.get('conditional_events') or {}).get('family') != 'permanent_shift'):
            raise ValueError('Narrow shift experiment requires fixed96->96, channel_mix=[7], permanent_shift')
    if config.get('conditional_events') is not None:
        from .conditional_events import validate_conditional_config
        validate_conditional_config(config['conditional_events'])
        if (config.get('events') or {}).get('enabled'):
            raise ValueError('conditional_events cannot be stacked with events.enabled')
        if min(d.get('channel_mix') or [d['channels']]) < 2:
            raise ValueError('Conditional experiments require >=2 visible channels')
        if config['conditional_events'].get('version') == 'conditional_v2' and min(d.get('channel_mix') or [d['channels']]) < 3:
            raise ValueError('Conditional v2 requires >=3 visible channels')
        if config['conditional_events'].get('version') == 'conditional_v2' and v['mode'] != 'none' and not (v.get('event_panel') or {}).get('enabled'):
            raise ValueError('Conditional v2 validation requires the immutable event_panel')
    if v.get('conditional_v2_panel') is not None and v['mode'] != 'none' and not (v.get('event_panel') or {}).get('enabled'):
        raise ValueError('A common conditional_v2_panel requires event_panel.enabled')
    if t.get('loss_name', 'normalized_mse') not in ('normalized_mse', 'asinh_mse', 'asinh_pinball50'):
        raise ValueError('training.loss_name must be normalized_mse, asinh_mse or asinh_pinball50')
    keep_every = t.get('keep_checkpoints_every')
    if keep_every is not None and (type(keep_every) is not int or keep_every < 1):
        raise ValueError('training.keep_checkpoints_every must be a positive integer or omitted')
    validate_calendar_timezone(d.get('calendar_timezone'))
    validate_time_feature_config(config['module'])
    calendar_start = d.get('calendar_start', DEFAULT_CALENDAR_START)
    if not isinstance(calendar_start, str):
        raise ValueError('data.calendar_start must be an ISO calendar timestamp string')
    try:
        datetime.fromisoformat(calendar_start)
    except ValueError as exc:
        raise ValueError('data.calendar_start must be a valid ISO calendar timestamp') from exc
    for key in ['lookback', 'horizon', 'channels']:
        if type(d[key]) is not int or d[key] < 1:
            raise ValueError(f'data.{key} must be a positive integer')
    length_pairs = resolve_length_pairs(d)
    calendar_coherent = config.get('calendar_coherent') or {}
    if calendar_coherent.get('enabled'):
        from .calendar_coherent import validate_calendar_coherent_config
        calendar_coherent = validate_calendar_coherent_config(calendar_coherent)
        if (config.get('conditional_events') is not None or narrow_enabled
                or (config.get('events') or {}).get('enabled')
                or (config.get('seasonal_residual') or {}).get('enabled')
                or (v.get('event_panel') or {}).get('enabled')
                or v.get('conditional_v2_panel') is not None):
            raise ValueError('Calendar-coherent experiments require a separate event-free, PFN-only configuration')
        if config['module'].get('time_feature_mode') != 'continuous_calendar14':
            raise ValueError('Calendar-coherent experiments require continuous_calendar14')
        if min(L for L, _ in length_pairs) < calendar_coherent['prefix_steps']:
            raise ValueError('Calendar-coherent context must cover the calibration prefix')
        if t.get('loss_name', 'normalized_mse') != 'normalized_mse':
            raise ValueError('Calendar-coherent pilots retain the existing normalized MSE')
    variable_lengths = d.get('length_mode', 'fixed') != 'fixed'
    schedule = d.get('shape_schedule', 'independent')
    if schedule not in ('independent', 'balanced_cartesian', 'balanced_cartesian_update'):
        raise ValueError('Unknown data.shape_schedule')
    from .calendar_shift import validate_calendar_shift
    calendar_shift = validate_calendar_shift(d.get('calendar_shift'))
    if calendar_shift['enabled'] and config['module'].get('time_feature_mode') != 'continuous_calendar14':
        raise ValueError('Calendar shifting requires continuous_calendar14 time features')
    if any(key in d for key in ['csv_path', 'columns', 'train_end', 'val_end', 'test_end']):
        raise ValueError('Synthetic training and real evaluation schemas must remain separate')
    policy = config['policy']
    if policy['mode'] not in ['frozen', 'head', 'last_blocks', 'full']:
        raise ValueError('policy.mode must be frozen, head, last_blocks or full')
    if policy.get('feature_mode', 'trainable') not in ['trainable', 'frozen']:
        raise ValueError('policy.feature_mode must be trainable or frozen')
    if policy.get('feature_mode', 'trainable') == 'frozen' and policy['mode'] == 'frozen':
        raise ValueError('No trainable model parameters: features and backbone are both frozen')
    if not math.isfinite(policy['pfn_lr']) or policy['pfn_lr'] <= 0:
        raise ValueError('policy.pfn_lr must be finite and positive')
    if policy['mode'] == 'last_blocks' and (type(policy['last_n_blocks']) is not int or
                                            policy['last_n_blocks'] < 1):
        raise ValueError('policy.last_n_blocks must be a positive integer')
    if config['run']['variant'] != 'B2':
        raise ValueError('Synthetic training uses the B2 feature-generator architecture')
    devices = config['run'].get('target_devices', [])
    if not isinstance(devices, list):
        raise ValueError('run.target_devices must be a list')
    if devices:
        import torch
        try:
            parsed = [torch.device(value) for value in devices]
        except (TypeError, RuntimeError) as exc:
            raise ValueError('Invalid target devices') from exc
        if parsed[0] != torch.device(config['run']['device']):
            raise ValueError('First target device must match run.device')
        if len(parsed) == 1:
            if parsed[0].type != 'cpu' and (parsed[0].type != 'cuda' or parsed[0].index is None):
                raise ValueError('A target device must be an explicit CUDA device or CPU')
        else:
            if policy['mode'] != 'frozen' or policy.get('feature_mode', 'trainable') != 'trainable':
                raise ValueError('Target parallelism requires a frozen PFN and trainable temporal features')
            cpu_debug = (all(device.type == 'cpu' for device in parsed)
                         and config.get('debug_smoke', False)
                         and config['backbone']['name'] == 'debug_ridge')
            if not cpu_debug and (any(device.type != 'cuda' or device.index is None for device in parsed)
                                  or len(set(parsed)) != len(parsed)):
                raise ValueError('Target devices must be distinct explicit CUDA devices')
            if not cpu_debug and config['backbone']['name'] != 'limix':
                raise ValueError('Target parallelism supports frozen LimiX; debug_ridge is CPU debug only')
    profile = config.get('profile_name', 'full160')
    channel_mix = d.get('channel_mix', [])
    if not isinstance(channel_mix, list):
        raise ValueError('data.channel_mix must be a list')
    if channel_mix:
        if (any(type(c) is not int or not 1 <= c <= d['channels'] for c in channel_mix)
                or len(set(channel_mix)) != len(channel_mix)):
            raise ValueError('channel_mix requires distinct positive channel counts within the source corpus')
        if profile not in ('mixed_channels', 'mixed_channels40', 'debug_smoke'):
            raise ValueError('Channel subsets require the explicit mixed_channels profile')
        if t['grad_accum_steps'] % len(channel_mix):
            raise ValueError('Mixed training requires grad_accum_steps to be a multiple of len(channel_mix)')
    if schedule in ('balanced_cartesian', 'balanced_cartesian_update'):
        if (not variable_lengths or len(length_pairs) != len(channel_mix) or len(channel_mix) < 2
                or len({L for L, _ in length_pairs}) != len(length_pairs)):
            raise ValueError('balanced_cartesian requires equally many distinct context lengths and channel counts')
    full_profiles = {f'full{channels}': channels for channels in (20, 40, 80, 160)}
    if profile in full_profiles:
        channels = full_profiles[profile]
        if (d['channels'] != channels or
                (not variable_lengths and (d['lookback'], d['horizon']) != (96, 96))):
            raise ValueError(f'{profile} profile requires C={channels} and L=96, H=96 '
                             'unless an explicit nonfixed data.length_mode is selected')
        time_dim = time_feature_dim(config['module'])
        if (config['module']['features_per_variable'] != 4 or
                (config['module'].get('time_feature_mode','relative') == 'relative' and time_dim != 9)):
            raise ValueError(f'Full profile requires p=4; d_psi=9 for relative, '
                             f'19 for running_calendar or 14 for continuous_calendar14 '
                             f'(P_train={time_dim + 4 * channels})')
    elif profile in ('mixed_channels', 'mixed_channels40'):
        source_channels = 40 if profile == 'mixed_channels40' else 160
        if (not channel_mix or d['channels'] != source_channels or
                (not variable_lengths and (d['lookback'], d['horizon']) != (96, 96))):
            raise ValueError(f'{profile} requires a C{source_channels} source and explicit channel_mix; '
                             'L=96/H=96 unless an explicit nonfixed data.length_mode is selected')
        if (config['module']['features_per_variable'] != 4 or
                (config['module'].get('time_feature_mode','relative') == 'relative' and
                 time_feature_dim(config['module']) != 9)):
            raise ValueError('mixed_channels uses p=4; d_psi=9 for relative, '
                             '19 for running_calendar or 14 for continuous_calendar14')
    elif profile != 'debug_smoke' or not config.get('debug_smoke', False):
        raise ValueError('Any reduced fixture must be explicitly labeled debug_smoke')
    if not d.get('train_corpus'):
        raise ValueError('An explicit training corpus is required')
    if config['backbone']['task_chunk_size'] < 1:
        raise ValueError('backbone.task_chunk_size must be positive')
    if (config['backbone']['name'] == 'limix' and
            config['backbone']['task_chunk_size'] > min(context for context, _ in length_pairs)):
        raise ValueError('Conservative native LimiX validation guard: backbone.task_chunk_size '
                         'must not exceed the minimum active context length; '
                         'legacy label masks use the task-batch axis')
    if d.get('max_series') is not None or d.get('max_channels') is not None:
        raise ValueError('Fresh profile prohibits corpus caps and channel subsampling')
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
    for key in ['lr', 'clip_grad_norm']:
        if not math.isfinite(t[key]) or t[key] <= 0:
            raise ValueError(f'training.{key} must be finite and positive')
    scheduler = t.get('scheduler', {'name': 'none'})
    if not isinstance(scheduler, dict) or scheduler.get('name', 'none') not in ('none', 'cosine'):
        raise ValueError('training.scheduler.name must be none or cosine')
    if scheduler.get('name') == 'cosine':
        start, end, minimum = (scheduler.get(key) for key in ('start_update', 'end_update', 'min_lr'))
        if type(start) is not int or type(end) is not int or start < 0 or end <= start:
            raise ValueError('Cosine requires 0 <= start_update < end_update')
        if (not isinstance(minimum, (int, float)) or not math.isfinite(minimum) or
                not 0 <= minimum <= t['lr']):
            raise ValueError('Cosine min_lr must be finite and between 0 and training.lr')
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
        allowed_metrics = {'synthetic': ('context_normalized_mse', 'asinh_mse'),
                           'real': ('target_train_standardized_mse',)}[v['selection_source']]
        if v['metric'] not in allowed_metrics:
            raise ValueError(f'Selection from {v["selection_source"]} requires validation.metric in {allowed_metrics}')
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
    if not math.isfinite(config['module']['context_std_eps']) or config['module']['context_std_eps'] <= 0:
        raise ValueError('module.context_std_eps must be finite and positive')
    if config['evaluation']['batch_size'] < 1 or config['evaluation']['stride'] < 1:
        raise ValueError('Invalid evaluation batch size/stride')


# Consistent spelling for callers that use the legacy config interface.
validate = validate_config
