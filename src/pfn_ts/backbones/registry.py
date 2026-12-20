"""Only this factory knows backbone implementations; trainer/modules remain agnostic."""
import importlib
from torch import nn
from .base import PredictionBackbone


# Reproducible scalar PFNs can be reconstructed from their original checkpoint
# when frozen. Keep imports lazy so each adapter's dependencies are optional.
NATIVE_PFNS = {
    'limix': ('.limix', 'LimiXBackbone'),
    'causilo15': ('.causilo', 'CausiloBackbone'),
}


def runtime_backbone_config(cfg, feature_generator):
    """Pass execution hints to the adapter without changing a saved config."""
    options = dict(cfg['backbone'])
    if (options['name'] == 'limix' and cfg['run']['variant'] != 'B0' and
            cfg['module'].get('time_feature_mode', 'relative') in
            ('running_calendar', 'continuous_calendar14')):
        # Calendar metadata is fixed input, not an adaptable frontend output.
        options['fixed_input_features'] = feature_generator.time.out_dim
    if options['name'] == 'mlp':
        options.setdefault('lookback', cfg['data']['lookback'])
    return options


def build_backbone(cfg):
    name=cfg['name']
    if name in NATIVE_PFNS:
        module, adapter = NATIVE_PFNS[name]
        obj = getattr(importlib.import_module(module, __package__), adapter)(cfg)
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
