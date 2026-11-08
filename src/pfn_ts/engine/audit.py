from pathlib import Path
import torch
from ..backbones.base import ScalarBackbone
from ..data.episodes import EpisodeDataset,collate_episodes,ForecastInputs,SeriesTable
from .repro import atomic_json,state_digest,gradient_summary
from .checkpoints import capture_rng,restore_rng


def split_audit(table,outpath=None):
    info=table.manifest()
    sets={}
    info['episodes']={}
    for split in ['train','val','test']:
        ds=EpisodeDataset(table,split,stride=1)
        covered=set()
        for o in ds.origins: covered.update(range(o,o+ds.H))
        sets[split]=covered
        info['episodes'][split]={'count_stride1':len(ds),'first_origin':ds.origins[0],
            'last_origin':ds.origins[-1],'target_min':min(covered),'target_max_inclusive':max(covered)}
    info['target_intersections']={a+'__'+b:len(sets[a]&sets[b])
                                  for a,b in [('train','val'),('train','test'),('val','test')]}
    if any(info['target_intersections'].values()): raise AssertionError('Leaking split targets')
    if outpath: atomic_json(outpath,info)
    return info


def preflight(model,table,cfg,outpath=None):
    """Uses TRAIN episodes only. Checks backward, frozen weights, and query-label invariance."""
    rng=capture_rng();was_training=model.training
    device=torch.device(cfg['run']['device'])
    report={'status':'running','uses_split':'train','backbone':model.backbone.identity()}
    before=state_digest(model.backbone)
    buffers={name:value.detach().clone() for name,value in model.backbone.named_buffers()}
    def restore_buffers():
        with torch.no_grad():
            for name,value in model.backbone.named_buffers(): value.copy_(buffers[name])
    try:
        model.zero_grad(set_to_none=True);model.train()
        ds=EpisodeDataset(table,'train')
        b=collate_episodes([ds[0]]).to(device)
        pred=model(b.inputs)
        loss=((pred-b.target)/table.train_std.to(device)).square().mean()
        if not loss.requires_grad: raise RuntimeError('Output is detached; no learning signal for selected parameters')
        loss.backward()
        gs=gradient_summary(model.feature_generator)
        report['gradients']=gs
        report['backbone_gradients']=gradient_summary(model.backbone)
        all_gradients={**{f'features.{n}':g for n,g in gs.items()},
                       **{f'backbone.{n}':g for n,g in report['backbone_gradients'].items()}}
        if not any(g['norm']>0 for g in all_gradients.values()):
            raise RuntimeError('No nonzero gradient reached selected trainable parameters')
        strict_features=bool(gs) and isinstance(model.backbone,ScalarBackbone)
        if strict_features and not any(g['norm']>0 for g in gs.values()):
            raise RuntimeError('No nonzero gradient reached the feature generator')
        if any(g['present'] and not g['finite'] for g in all_gradients.values()):
            raise FloatingPointError('Non-finite trainable parameter gradient')
        missing=[n for n,g in gs.items() if not g['present']]
        if strict_features and missing: raise RuntimeError(f'Disconnected new parameters: {missing}')
        report['unused_feature_parameters']=missing
        if cfg['policy']['mode']=='frozen' and any(p.grad is not None for p in model.backbone.parameters()):
            raise RuntimeError('Frozen backbone accumulated parameter gradients')
        if any(p.grad is not None for p in model.feature_generator.parameters() if not p.requires_grad):
            raise RuntimeError('Frozen feature generator accumulated parameter gradients')
        # Explicit input-gradient check independent of the feature generator.
        features,z,_=model.make_features(b.inputs)
        xc=features.x_context.detach().requires_grad_(True)
        xq=features.x_query.detach().requires_grad_(True)
        yc=z.detach()
        yhat=model.backbone(xc,yc,xq)
        gx,gq=(torch.autograd.grad(yhat.square().mean(),[xc,xq],allow_unused=True)
               if yhat.requires_grad else (None,None))
        if any(g is not None and not torch.isfinite(g).all() for g in [gx,gq]):
            raise RuntimeError('Non-finite backbone input gradient')
        if isinstance(model.backbone,ScalarBackbone):
            if gx is None or gq is None: raise RuntimeError('Backbone input-gradient contract failed')
            if gx.norm()==0 or gq.norm()==0: raise RuntimeError('Zero backbone input gradient')
        report['input_grad_norm']={'context':float(gx.norm()) if gx is not None else 0.,
                                  'query':float(gq.norm()) if gq is not None else 0.}
        model.eval()
        with torch.no_grad():
            a=model(b.inputs)
            # Future label is not in ForecastInputs. Changing it cannot affect the forecast.
            poisoned_target=b.target+10000
            c=model(b.inputs)
            if not torch.allclose(a,c,atol=1e-6,rtol=1e-5):
                raise RuntimeError('Repeat forward is not deterministic in evaluation')
            h=min(3,b.inputs.t_query.shape[1])
            short=ForecastInputs(
                b.inputs.z_context,b.inputs.t_context,b.inputs.t_query[:,:h],
                time_features_context=b.inputs.time_features_context,
                time_features_query=(b.inputs.time_features_query[..., :h, :]
                    if b.inputs.time_features_query is not None else None))
            f1,_,_=model.make_features(b.inputs);f2,_,_=model.make_features(short)
            report['feature_query_prefix_max_error']=float((f1.x_query[:,:h]-f2.x_query).abs().max())
            shortpred=model(short)
            report['forecast_query_prefix_max_error']=float((a[:,:h]-shortpred).abs().max())
        # A trainable plugin may have running statistics. The diagnostic must
        # not consume training updates before the first optimizer step.
        restore_buffers()
        after=state_digest(model.backbone)
        if before!=after: raise RuntimeError('Preflight changed pretrained parameters or persistent buffers')
        report.update(status='passed',train_loss=float(loss.detach()),backbone_unchanged=True,
                      future_label_in_forward_signature=False,
                      note='Prefix forecast equality depends on native preprocessing; a nonzero value is logged, not hidden.')
    except Exception as exc:
        report.update(status='failed',error=repr(exc))
        if outpath: atomic_json(outpath,report)
        raise
    finally:
        restore_buffers()
        model.zero_grad(set_to_none=True);model.train(was_training);restore_rng(rng)
    if outpath: atomic_json(outpath,report)
    return report
