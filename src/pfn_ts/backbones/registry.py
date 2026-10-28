"""Only this factory knows backbone implementations; trainer/modules remain agnostic."""
import importlib
from torch import nn
from .base import PredictionBackbone


def build_backbone(cfg):
    name=cfg['name']
    if name=='limix':
        from .limix import LimiXBackbone
        obj=LimiXBackbone(cfg)
    elif name=='debug_ridge':
        from .debug_ridge import DebugRidgeBackbone
        obj=DebugRidgeBackbone()
    elif name=='mlp':
        from .mlp import SharedMLPBackbone
        obj=SharedMLPBackbone(cfg['lookback'],cfg.get('mlp_hidden_dims',[64,64]),
                              cfg.get('mlp_dropout',0.0))
    elif name=='plugin':
        path=cfg['factory']
        if not path or ':' not in path: raise ValueError('factory must be module:function')
        mod,func=path.split(':',1)
        obj=getattr(importlib.import_module(mod),func)(**cfg.get('factory_kwargs',{}))
        if isinstance(obj,nn.Module) and not isinstance(obj,PredictionBackbone):
            from .plugin import MultiOutputModuleAdapter,ScalarModuleAdapter
            output_mode=cfg.get('output_mode','multi_output')
            if output_mode=='multi_output': obj=MultiOutputModuleAdapter(obj)
            elif output_mode=='scalar': obj=ScalarModuleAdapter(obj)
            else: raise ValueError('backbone.output_mode must be multi_output or scalar')
    else:
        raise ValueError(f'Unsupported backbone {name}. A native TabPFN/TabICL adapter must be implemented, not silently emulated.')
    if not isinstance(obj,PredictionBackbone):
        raise TypeError('Backbone factory must return a torch.nn.Module')
    obj.task_chunk_size=int(cfg.get('task_chunk_size',1))
    obj.checkpoint_tasks=bool(cfg.get('checkpoint_tasks',False))
    return obj
