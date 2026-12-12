"""Small composable YAML loader: no hidden Hydra working-directory changes."""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
from typing import Any
import json
import yaml
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .modules.time import validate_time_feature_config
from .modules.temporal import temporal_config


def validate_calendar_timezone(timezone) -> None:
    if timezone is None:
        return
    if not isinstance(timezone, str):
        raise ValueError('data.calendar_timezone must be a timezone name or null')
    try:
        ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError('data.calendar_timezone must name a valid timezone') from exc


def merge(base: dict, update: dict) -> dict:
    out = deepcopy(base)
    for k, v in update.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else deepcopy(v)
    return out


def with_defaults(config: dict) -> dict:
    """Normalize optional additions when reading both old and new run configs."""
    cfg=deepcopy(config)
    if 'module' in cfg:
        cfg['module']=temporal_config(cfg['module'])
    cfg.get('data',{}).setdefault('calendar_timezone',None)
    cfg.get('policy',{}).setdefault('feature_mode','trainable')
    backbone=cfg.get('backbone',{})
    for key,value in {'output_mode':'multi_output','mlp_hidden_dims':[64,64],
                      'mlp_dropout':0.0}.items():
        backbone.setdefault(key,value)
    return cfg


def load_config(path: str | Path, overrides: list[str] | None = None, _stack: tuple = ()) -> dict:
    path = Path(path).resolve()
    if path in _stack:
        raise ValueError(f"Circular YAML include: {_stack + (path,)}")
    with path.open() as f:
        own = yaml.safe_load(f) or {}
    if not isinstance(own, dict):
        raise ValueError(f"Expected mapping in {path}")
    cfg = {}
    for rel in own.pop('includes', []):
        cfg = merge(cfg, load_config(path.parent / rel, _stack=_stack + (path,)))
    cfg = merge(cfg, own)
    if not _stack:
        # Defaults keep historical config files valid and make the new settings
        # available to strict key=value overrides without changing old YAMLs.
        cfg=with_defaults(cfg)
    for item in overrides or []:
        key, sep, text = item.partition('=')
        if not sep:
            raise ValueError(f"Override must be key=value: {item}")
        node = cfg
        parts = key.split('.')
        for part in parts[:-1]:
            if part not in node or not isinstance(node[part], dict):
                raise KeyError(f"Unknown override path: {key}")
            node = node[part]
        if parts[-1] not in node:
            raise KeyError(f"Unknown config key: {key}; refusing a silent typo")
        node[parts[-1]] = yaml.safe_load(text)
    if not _stack:
        validate(cfg)
    return cfg


def validate(c: dict) -> None:
    for key in ['data', 'module', 'backbone', 'policy', 'training', 'evaluation', 'run']:
        if key not in c:
            raise ValueError(f"Missing config group: {key}")
    d = c['data']
    validate_calendar_timezone(d.get('calendar_timezone'))
    if not 0 < d['train_end'] < d['val_end'] < d['test_end']:
        raise ValueError('Expected 0 < train_end < val_end < test_end')
    if d['lookback'] < 2 or d['horizon'] < 1:
        raise ValueError('Need lookback >= 2, horizon >= 1')
    if d['lookback'] + d['horizon'] > d['train_end']:
        raise ValueError('No train episode fits in the train split')
    if c['policy']['mode'] not in ['frozen', 'head', 'last_blocks', 'full']:
        raise ValueError('Unknown adaptation policy')
    if c['policy'].get('feature_mode','trainable') not in ['trainable','frozen']:
        raise ValueError('policy.feature_mode must be trainable or frozen')
    if c['backbone'].get('output_mode','multi_output') not in ['multi_output','scalar']:
        raise ValueError('backbone.output_mode must be multi_output or scalar')
    if c['policy']['mode']=='last_blocks' and c['policy']['last_n_blocks']<1:
        raise ValueError('last_n_blocks must be positive')
    if c['backbone']['name']=='mlp':
        widths=c['backbone'].get('mlp_hidden_dims',[64,64])
        if not isinstance(widths,list) or any(isinstance(w,bool) or not isinstance(w,int) or w<1 for w in widths):
            raise ValueError('backbone.mlp_hidden_dims must be a list of positive integers (or [])')
        if not 0<=c['backbone'].get('mlp_dropout',0.0)<1:
            raise ValueError('backbone.mlp_dropout must be in [0,1)')
    if c['run']['variant'] not in ['B0', 'B1', 'B2']:
        raise ValueError('variant must be B0, B1 or B2')
    if c['run']['variant'] in ['B0','B1'] and c['policy']['mode'] != 'frozen':
        raise ValueError('B0/B1 in this protocol are frozen baselines')
    if c['backbone']['task_chunk_size'] < 1:
        raise ValueError('task_chunk_size must be positive')
    if c['training']['epochs'] < 1 or c['training']['steps_per_epoch'] < 1:
        raise ValueError('epochs and steps_per_epoch must be positive')
    if c['training']['batch_size'] < 1 or c['evaluation']['stride'] < 1:
        raise ValueError('Invalid batch size / evaluation stride')
    if c['training']['num_workers'] != 0:
        raise ValueError('This basic explicit episode sampler supports num_workers=0 only')
    if c['training']['metric'] != 'mse':
        raise ValueError('The initial trainer implements the MSE objective only')
    if c['evaluation']['batch_size'] < 1 or c['training']['patience'] < 1:
        raise ValueError('evaluation batch_size and patience must be positive')
    if c['module']['n_heads'] < 1 or c['module']['d_model'] < 1:
        raise ValueError('Hidden dimension / head count must be positive')
    if c['module']['d_model'] % c['module']['n_heads']:
        raise ValueError('d_model must be divisible by n_heads')
    validate_time_feature_config(c['module'])
    temporal_config(c['module'])


def canonical(c: dict) -> str:
    return json.dumps(c, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
