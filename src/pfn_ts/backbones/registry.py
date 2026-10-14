"""Only this factory knows backbone implementations; trainer/modules remain agnostic."""
import importlib
from .base import ScalarBackbone


def build_backbone(cfg):
    name=cfg['name']
    if name=='limix':
        from .limix import LimiXBackbone
        obj=LimiXBackbone(cfg)
    elif name=='debug_ridge':
        from .debug_ridge import DebugRidgeBackbone
        obj=DebugRidgeBackbone()
    elif name=='plugin':
        path=cfg['factory']
        if not path or ':' not in path: raise ValueError('factory must be module:function')
        mod,func=path.split(':',1)
        obj=getattr(importlib.import_module(mod),func)(**cfg['factory_kwargs'])
    else:
        raise ValueError(f'Unsupported backbone {name}. A native TabPFN/TabICL adapter must be implemented, not silently emulated.')
    if not isinstance(obj,ScalarBackbone): raise TypeError('Adapter must subclass ScalarBackbone')
    return obj
