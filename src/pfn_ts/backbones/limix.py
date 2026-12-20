"""Differentiable official LimiX scalar-MSE core adapter.

Single core pass; no sklearn preprocessing, ensembling, retrieval or imputation.
A version-matched official source checkout is produced by bootstrap_limix.py.
No missing architecture keys are invented; checkpoint loading is always strict.
"""
from __future__ import annotations
from contextlib import contextmanager
from copy import deepcopy
import importlib
import inspect
import json
from pathlib import Path
import sys
import torch
from torch import nn
from .limix_lora import install_lora, validate_lora
from .base import ScalarBackbone,check_contract
from .flash_compat import install_torch_flash_api
from ..engine.repro import sha256_file,python_source_digest


def import_upstream(source_root):
    root=Path(source_root).resolve()
    # The upstream project uses top-level 'model'/'utils' packages.
    # Refuse collisions rather than inadvertently importing a different research repo.
    for name in ['model','utils']:
        loaded=sys.modules.get(name)
        if loaded is not None:
            loc=getattr(loaded,'__file__',None)
            # Namespace packages (including legacy LimiX's model/) have no
            # __file__. Check every package search path as well as any file.
            locations=([loc] if loc is not None else [])+list(getattr(loaded,'__path__',[]))
            if not locations or any(not Path(p).resolve().is_relative_to(root) for p in locations):
                raise RuntimeError(f"Conflicting module '{name}' already imported from {locations or None}. Use a clean process/environment.")
    if str(root) not in sys.path: sys.path.insert(0,str(root))
    install_torch_flash_api()
    importlib.invalidate_caches()
    if (root/'model/v1_0/loading.py').is_file():
        return importlib.import_module('model.v1_0.loading')
    if (root/'utils/loading.py').is_file():
        return importlib.import_module('utils.loading')
    raise RuntimeError('This checkout has no supported official LimiX loader')


def load_native(source_root,checkpoint_path):
    # Downloaded checkpoint hash is checked by manifest. Safe tensor/dict deserialization first.
    ckpt=torch.load(checkpoint_path,map_location='cpu',weights_only=True)
    if not isinstance(ckpt,dict) or not isinstance(ckpt.get('config'),dict) or 'state_dict' not in ckpt:
        raise RuntimeError('Expected the official LimiX checkpoint with config and state_dict')
    ckpt['config'] = deepcopy(ckpt['config'])
    ckpt['config']['device'] = 'cpu'
    ckpt['config']['dtype'] = torch.float32
    loader=import_upstream(source_root)
    if hasattr(loader,'load_from_checkpoint'):
        fun=loader.load_from_checkpoint
        keys=inspect.signature(fun).parameters
        kw={}
        if 'mask_prediction' in keys: kw['mask_prediction']=False
        if 'deterministic' in keys: kw['deterministic']=True
        core,cfg=fun(deepcopy(ckpt),**kw)
    else:
        fun=loader.load_model
        keys=inspect.signature(fun).parameters
        kw={}
        if 'mask_prediction' in keys: kw['mask_prediction']=False
        if 'deterministic' in keys: kw['deterministic']=True
        # The legacy official loader returns only the model, unlike
        # load_from_checkpoint, which also returns its configuration.
        core=fun(str(checkpoint_path),**kw)
        cfg=ckpt['config']
    core.load_state_dict(ckpt['state_dict'],strict=True)
    if not hasattr(core,'reg_y_decoder'):
        raise RuntimeError('The checkpoint has no regression decoder')
    if int(cfg.get('num_buckets',0))>1:
        raise NotImplementedError('This first adapter is for LimiX-16M scalar MSE, not a guessed bucket expectation')
    if any(isinstance(m,nn.modules.batchnorm._BatchNorm) for m in core.modules()):
        raise RuntimeError('BatchNorm would mutate buffers in the safe training forward; unsupported checkpoint')
    # Disable inference-only auto-batching, which may perform in-place writes.
    for name,mod in list(sys.modules.items()):
        if name.startswith(('model.','utils.')) and hasattr(mod,'AutobatchConfig'):
            mod.AutobatchConfig.ENABLE_AUTOBATCH=False
    return core.float(),cfg


class LimiXBackbone(ScalarBackbone):
    def __init__(self,cfg,*,source_override=None,checkpoint_override=None):
        super().__init__()
        self.lora_cfg = deepcopy(cfg.get('lora'))
        self._lora_adapters = None
        self.freeze_original = cfg.get('freeze_original_weights', False)
        if self.lora_cfg is not None:
            if self.freeze_original is not True:
                raise ValueError('LiMiX LoRA requires frozen original weights')
            validate_lora(self.lora_cfg)
        self.fixed_input_features=cfg.get('fixed_input_features',0)
        if type(self.fixed_input_features) is not int or self.fixed_input_features<0:
            raise ValueError('fixed_input_features must be a nonnegative integer')
        self.feature_seed=int(cfg.get('feature_seed',12345))
        if source_override:
            self.manifest={'source_root':str(Path(source_override).resolve()),
                           'checkpoint_path':str(Path(checkpoint_override).resolve()),
                           'code_revision':'probe','checkpoint_sha256':sha256_file(checkpoint_override)}
        else:
            manifest_path=Path(cfg['manifest'])
            if not manifest_path.is_file():
                raise FileNotFoundError(f'{manifest_path} is missing. Run python scripts/bootstrap_limix.py.')
            self.manifest=json.loads(manifest_path.read_text())
            if sha256_file(self.manifest['checkpoint_path'])!=self.manifest['checkpoint_sha256']:
                raise RuntimeError('Pretrained checkpoint hash mismatch')
            if python_source_digest(self.manifest['source_root'])!=self.manifest['source_sha256']:
                raise RuntimeError('Upstream source changed after verification. Re-bootstrap into a clean directory.')
        self.core,self.model_config=load_native(self.manifest['source_root'],self.manifest['checkpoint_path'])
        # Legacy cores use 'cls'/'reg'; newer cores use full task names.
        task_default=inspect.signature(self.core.forward).parameters['task_type'].default
        if task_default=='cls': self._regression_task_type='reg'
        elif task_default=='Classification': self._regression_task_type='Regression'
        else: raise RuntimeError(f'Unsupported official task_type default: {task_default!r}')
        self._set_safe_forward_mode()

    def _set_safe_forward_mode(self):
        # Some official revisions use in-place inference residuals in eval mode.
        # Select the ordinary differentiable training arithmetic, BUT disable all dropout
        # and keep requires_grad controlled solely by adaptation policy.
        self.core.train(True)
        for m in self.core.modules():
            if isinstance(m,nn.Dropout): m.p=0.
            for name in ['dropout','dropout_p','dropout_prob']:
                if isinstance(getattr(m,name,None),(int,float)): setattr(m,name,0.)
            # No retrieval-only/inference auto-batch path in either training or evaluation.
        # This changes execution mode, not pretrained parameter values.

    def train(self,mode=True):
        super().train(mode)
        self._set_safe_forward_mode()
        return self

    @contextmanager
    def _fixed_feature_rng(self,device):
        devices=[] if device.type!='cuda' else [device.index if device.index is not None else torch.cuda.current_device()]
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(self.feature_seed)
            for idx in devices: torch.cuda.default_generators[idx].manual_seed(self.feature_seed)
            yield

    def check_task_batch(self, task_batch, lookback):
        # Legacy native cores mask labels along the task-batch axis. Keep each
        # internal chunk within L so every observed context label is preserved.
        if self._regression_task_type == 'reg' and task_batch > lookback:
            raise ValueError('Legacy native LimiX masks labels along the task-batch axis: '
                             'target_chunk_size/task_chunk_size must not exceed observed lookback. '
                             'Use smaller target chunks; all channels/features/targets remain included.')

    def forward_scalar(self,xc,yc,xq):
        check_contract(xc,yc,xq)
        self._set_safe_forward_mode()
        B,L,P=xc.shape;H=xq.shape[1]
        if self.fixed_input_features:
            if self.fixed_input_features>=P:
                raise ValueError('fixed_input_features must be smaller than the input feature count')
            # Native sqrt(variance) has a singular derivative for constant
            # metadata columns. They are known, nonlearned inputs: stop only
            # their artificial common-X leaf gradient, preserving every value
            # and all gradients into the learned feature suffix.
            count=self.fixed_input_features
            xc=torch.cat([xc[...,:count].detach(),xc[...,count:]],dim=-1)
            xq=torch.cat([xq[...,:count].detach(),xq[...,count:]],dim=-1)
        x=torch.cat([xc,xq],1).contiguous()
        # Never accept query labels. The only query Y is an explicit unknown placeholder.
        y=torch.cat([yc,yc.new_full((B,H),float('nan'))],1).contiguous()
        with self._fixed_feature_rng(x.device):
            result=self.core(x=x,y=y,eval_pos=L,task_type=self._regression_task_type)
        if isinstance(result,torch.Tensor):
            out=result
        elif isinstance(result,dict) and 'reg_output' in result:
            out=result['reg_output']
        else:
            raise RuntimeError(f'Unexpected official core output type {type(result)}')
        if isinstance(out,(list,tuple)):
            if len(out)!=1: raise RuntimeError('Unexpected multiple regression heads')
            out=out[0]
        if out.shape==(B,H,1): out=out.squeeze(-1)
        if out.shape!=(B,H):
            raise RuntimeError(f'Expected scalar MSE predictions {(B,H)}, got {tuple(out.shape)}')
        if not torch.isfinite(out).all(): raise FloatingPointError('LimiX returned non-finite predictions')
        if torch.is_grad_enabled() and (xc.requires_grad or xq.requires_grad) and not out.requires_grad:
            raise RuntimeError('Upstream forward detached X. Training is stopped, not silently skipped.')
        return out

    def adaptation_modules(self,mode,last_n):
        if mode=='frozen': return []
        if mode == 'lora':
            if self.lora_cfg is None:
                raise ValueError('Missing backbone.lora configuration')
            if self._lora_adapters is None:
                self._lora_adapters = install_lora(self.core, self.lora_cfg)
            return self._lora_adapters
        if self.freeze_original:
            raise ValueError('Cannot unfreeze original LiMiX parameters')
        if mode=='full': return [self.core]
        if mode in ('attention', 'sample_attention'):
            # LiMiX calls attention over the sample axis sequence attention.
            layers = self.core.transformer_encoder.layers
            selected = [layer.sequence_attentions for layer in layers]
            if mode == 'attention':
                selected.extend(layer.feature_attentions for layer in layers)
            if not selected or any(len(group) == 0 for group in selected):
                raise ValueError('Incomplete LiMiX attention stack')
            return selected
        head=self.core.reg_y_decoder
        if mode=='head': return [head]
        if mode=='last_blocks':
            stack=self.core.transformer_encoder
            layers=getattr(stack,'layers',None)
            if layers is None or last_n<1 or last_n>len(layers):
                raise ValueError('Cannot locate requested final Transformer blocks')
            return [head,*list(layers)[-last_n:]]
        return super().adaptation_modules(mode,last_n)

    def identity(self):
        identity={'adapter':'LimiXBackbone','debug_only':False,
                'code_revision':self.manifest['code_revision'],
                'checkpoint_sha256':self.manifest['checkpoint_sha256'],
                'source_sha256':self.manifest.get('source_sha256'),
                'execution':'FP32 single regression core; Torch SDPA; dropout off; no ensembles/retrieval',
                'feature_seed':self.feature_seed}
        if self.fixed_input_features:
            identity['fixed_input_features']=self.fixed_input_features
        if self._lora_adapters is not None:
            identity['lora'] = deepcopy(self.lora_cfg)
        return identity
