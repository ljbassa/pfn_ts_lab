from pathlib import Path
import random
import numpy as np
import torch
from ..backbones.registry import NATIVE_PFNS
from .repro import atomic_json,state_digest


BACKBONE_IDENTITY_KEYS = ('adapter', 'checkpoint_sha256', 'config_sha256', 'code_revision',
                          'source_sha256', 'feature_seed')


def capture_rng(cuda_device=None):
    state=np.random.get_state()
    cuda=[] if not torch.cuda.is_available() else (
        torch.cuda.get_rng_state_all() if cuda_device is None else
        [torch.cuda.get_rng_state(cuda_device)] if torch.device(cuda_device).type=='cuda' else [])
    return {'torch':torch.get_rng_state(),'cuda':cuda,
            'python':random.getstate(),
            'numpy':[state[0],state[1].tolist(),state[2],state[3],state[4]]}


def restore_rng(state,cuda_device=None):
    torch.set_rng_state(state['torch'])
    if state['cuda'] and torch.cuda.is_available():
        # Resume may expose fewer GPUs than the checkpoint did. Restore logical
        # devices that still exist; extra current devices retain their seeded RNG.
        if cuda_device is None:
            torch.cuda.set_rng_state_all(state['cuda'][:torch.cuda.device_count()])
        elif torch.device(cuda_device).type=='cuda':
            torch.cuda.set_rng_state(state['cuda'][0],cuda_device)
    random.setstate(state['python'])
    n=state['numpy'];np.random.set_state((n[0],np.array(n[1],dtype=np.uint32),n[2],n[3],n[4]))


def cpu_state(module):
    return {k:v.detach().cpu().clone() for k,v in module.state_dict().items()}


def needs_backbone_state(model, cfg):
    """Only an unchanged, reproducible pretrained/debug backend can be omitted."""
    name = cfg['backbone']['name']
    return (cfg['policy']['mode'] != 'frozen' or
            (name not in NATIVE_PFNS and name != 'debug_ridge') or
            getattr(model, '_persist_backbone_state', False))


def save_checkpoint(path,model,cfg,table,*,epoch,step,best_metric,bad_epochs,optimizer=None,phase='trained'):
    state={'format_version':1,'config':cfg,'feature_state':cpu_state(model.feature_generator),
           'backbone_state':cpu_state(model.backbone) if needs_backbone_state(model,cfg) else None,
           'backbone_identity':model.backbone.identity(),'backbone_current_digest':state_digest(model.backbone),
           'data_manifest':table.manifest(),'epoch':epoch,'step':step,'best_metric':best_metric,
           'bad_epochs':bad_epochs,'phase':phase,'rng':capture_rng(),
           'optimizer':optimizer.state_dict() if optimizer is not None else None}
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');torch.save(state,temp);temp.replace(path)


def read_checkpoint(path):
    data=torch.load(path,map_location='cpu',weights_only=True)
    if data.get('format_version')!=1: raise ValueError('Unsupported run checkpoint format')
    return data


def restore_model(model,data,table):
    if data['data_manifest']['file_sha256']!=table.file_sha256:
        raise RuntimeError('Dataset bytes changed since checkpoint creation')
    current_manifest=table.manifest()
    for field in ['columns','splits','train_metric_mean','train_metric_std']:
        if data['data_manifest'].get(field)!=current_manifest.get(field):
            raise RuntimeError(f'Dataset interpretation changed: {field}')
    current=model.backbone.identity()
    for k in BACKBONE_IDENTITY_KEYS:
        if data['backbone_identity'].get(k)!=current.get(k):
            raise RuntimeError(f'Backbone identity changed: {k}')
    model.feature_generator.load_state_dict(data['feature_state'],strict=True)
    if data['backbone_state'] is not None:
        model.backbone.load_state_dict(data['backbone_state'],strict=True)
        model._persist_backbone_state=True
    if state_digest(model.backbone)!=data['backbone_current_digest']:
        raise RuntimeError('Backbone parameter/state hash does not match the saved run')
