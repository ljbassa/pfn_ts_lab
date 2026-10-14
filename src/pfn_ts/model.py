"""Forecast module deliberately has no future-target argument."""
from __future__ import annotations
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from .data.episodes import ForecastInputs
from .modules.temporal import TemporalFeatureGenerator,TimeOnlyFeatureGenerator
from .modules.normalization import context_stats
from .backbones.registry import build_backbone


class TemporalPFN(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.cfg=cfg
        self.variant=cfg['run']['variant']
        self.feature_generator=(TimeOnlyFeatureGenerator(cfg['module']) if self.variant=='B0'
                                else TemporalFeatureGenerator(cfg['module']))
        self.backbone=build_backbone(cfg['backbone'])
        self.backbone.configure_policy(cfg['policy']['mode'],cfg['policy']['last_n_blocks'])
        if self.variant=='B1':
            for p in self.feature_generator.parameters(): p.requires_grad_(False)
        self.chunk=int(cfg['backbone']['task_chunk_size'])
        self.checkpoint_tasks=bool(cfg['backbone']['checkpoint_tasks'])

    def train(self,mode=True):
        super().train(mode)
        if self.cfg['policy']['mode']=='frozen': self.backbone.eval()
        if self.variant in ['B0','B1']: self.feature_generator.eval()
        return self

    def make_features(self,inputs):
        stats=context_stats(inputs.z_context,self.cfg['module']['context_std_eps'])
        z=stats.normalize(inputs.z_context)
        feats=self.feature_generator(z,inputs.t_context,inputs.t_query)
        return feats,z,stats

    def forward(self,inputs: ForecastInputs):
        feats,z,stats=self.make_features(inputs)
        B,L,C=z.shape;H=inputs.t_query.shape[1]
        ids=torch.arange(B*C,device=z.device)
        ytasks=z.transpose(1,2).reshape(B*C,L)
        outputs=[]
        for start in range(0,B*C,self.chunk):
            ix=ids[start:start+self.chunk]
            batch_index=ix//C
            xc=feats.x_context.index_select(0,batch_index)
            xq=feats.x_query.index_select(0,batch_index)
            yc=ytasks.index_select(0,ix)
            need_grad=torch.is_grad_enabled() and (xc.requires_grad or any(p.requires_grad for p in self.backbone.parameters()))
            if need_grad and self.checkpoint_tasks:
                # Non-reentrant checkpoint retains the small generated X, recomputing PFN
                # internals in backward. Chunking alone would NOT free saved activations.
                pred=checkpoint(self.backbone,xc,yc,xq,use_reentrant=False,preserve_rng_state=True)
            else:
                pred=self.backbone(xc,yc,xq)
            outputs.append(pred)
        norm_pred=torch.cat(outputs,0).reshape(B,C,H).transpose(1,2)
        return stats.denormalize(norm_pred)

    def optimizer_groups(self):
        new=[p for p in self.feature_generator.parameters() if p.requires_grad]
        old=[p for p in self.backbone.parameters() if p.requires_grad]
        groups=[]
        if new: groups.append({'params':new,'lr':self.cfg['training']['lr'],'name':'new_modules'})
        if old: groups.append({'params':old,'lr':self.cfg['policy']['pfn_lr'],'name':'backbone'})
        return groups
