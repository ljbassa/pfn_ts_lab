"""Forecast module deliberately has no future-target argument."""
from __future__ import annotations
import torch
from torch import nn
from .data.episodes import ForecastInputs
from .modules.temporal import TemporalFeatureGenerator,TimeOnlyFeatureGenerator
from .modules.config import module_defaults, validate_module
from .modules.history_conv import HistoryConvFeatureGenerator
from .modules.normalization import context_stats
from .modules.seasonal import fit_seasonal_baseline
from .backbones.registry import build_backbone, runtime_backbone_config


class TemporalPFN(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.cfg=cfg
        self.variant=cfg['run']['variant']
        module = module_defaults(cfg['module'])
        validate_module(module)
        if self.variant == 'B0':
            self.feature_generator = TimeOnlyFeatureGenerator(module)
        elif module['frontend'] == 'history_conv':
            self.feature_generator = HistoryConvFeatureGenerator(module)
        else:
            self.feature_generator = TemporalFeatureGenerator(module)
        self.backbone=build_backbone(runtime_backbone_config(cfg, self.feature_generator))
        self.set_backbone_policy(cfg['policy']['mode'])
        self.feature_mode=cfg['policy'].get('feature_mode','trainable')
        if self.feature_mode not in {'trainable','frozen'}:
            raise ValueError('policy.feature_mode must be trainable or frozen')
        if self.variant=='B1' or self.feature_mode=='frozen':
            for p in self.feature_generator.parameters(): p.requires_grad_(False)
        self.chunk=int(cfg['backbone']['task_chunk_size'])
        self.checkpoint_tasks=bool(cfg['backbone']['checkpoint_tasks'])
        self.train(self.training)

    @property
    def chunk(self):
        """Compatibility alias for existing diagnostics; execution lives in the backend."""
        return self.backbone.task_chunk_size

    @chunk.setter
    def chunk(self,value):
        self.backbone.task_chunk_size=int(value)

    @property
    def checkpoint_tasks(self):
        return self.backbone.checkpoint_tasks

    @checkpoint_tasks.setter
    def checkpoint_tasks(self,value):
        self.backbone.checkpoint_tasks=bool(value)

    def train(self,mode=True):
        super().train(mode)
        if self.backbone.adaptation_mode=='frozen': self.backbone.eval()
        if self.variant in ['B0','B1'] or self.feature_mode=='frozen': self.feature_generator.eval()
        return self

    def set_backbone_policy(self, mode):
        self.backbone.configure_policy(mode, self.cfg['policy']['last_n_blocks'])
        self.backbone.train(self.training)

    def make_features(self,inputs):
        stats=context_stats(inputs.z_context,self.cfg['module']['context_std_eps'])
        z=stats.normalize(inputs.z_context)
        feats=self.feature_generator(z,inputs.t_context,inputs.t_query,
            time_features_context=getattr(inputs,'time_features_context',None),
            time_features_query=getattr(inputs,'time_features_query',None))
        return feats,z,stats

    def predict_normalized(self,feats,z):
        """PFN, MLP and plugins receive identical inputs and return [B,H,C]."""
        B,_,C=z.shape;H=feats.x_query.shape[1]
        pred=self.backbone.predict(feats.x_context,z,feats.x_query)
        self._check_prediction(pred,(B,H,C))
        return pred

    def pfn_targets(self,z,inputs):
        """Context PFN labels and a query baseline; frontend already received z.

        Disabled returns the exact original tensor and avoids the solver entirely.
        """
        cfg=self.cfg.get('seasonal_residual',{})
        if not cfg.get('enabled',False):
            return z,None
        baseline_context,baseline_query,debug=fit_seasonal_baseline(
            z.detach(),inputs.t_context,inputs.t_query,cfg)
        self.last_seasonal_debug=debug
        return z-baseline_context,baseline_query

    @staticmethod
    def _check_prediction(pred,shape):
        if not isinstance(pred,torch.Tensor) or tuple(pred.shape)!=shape:
            actual=tuple(pred.shape) if isinstance(pred,torch.Tensor) else type(pred).__name__
            raise ValueError(f'Expected backbone output {shape}, got {actual}')
        if not torch.isfinite(pred).all():
            raise FloatingPointError('Backbone returned NaN/Inf predictions')

    def forward(self,inputs: ForecastInputs):
        feats,z,stats=self.make_features(inputs)
        labels,baseline=self.pfn_targets(z,inputs)
        pred=self.predict_normalized(feats,labels)
        if baseline is not None: pred=pred+baseline
        return stats.denormalize(pred)

    def optimizer_groups(self):
        new=[p for p in self.feature_generator.parameters() if p.requires_grad]
        old=[p for p in self.backbone.parameters() if p.requires_grad]
        groups=[]
        if new: groups.append({'params':new,'lr':self.cfg['training']['lr'],
                               'initial_lr':self.cfg['training']['lr'],'name':'new_modules'})
        if old: groups.append({'params':old,'lr':self.cfg['policy']['pfn_lr'],
                               'initial_lr':self.cfg['policy']['pfn_lr'],'name':'backbone'})
        return groups
