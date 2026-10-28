"""Separate-process integration probe used to select an OFFICIAL compatible source revision."""
import argparse
import json
import traceback
from pathlib import Path
import torch
from .limix import LimiXBackbone
from ..engine.repro import state_digest


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--checkpoint',required=True)
    p.add_argument('--device',default='cuda:0');p.add_argument('--out',required=True);a=p.parse_args()
    report={}
    try:
        model=LimiXBackbone({'feature_seed':12345},source_override=a.source,checkpoint_override=a.checkpoint).to(a.device)
        model.configure_policy('frozen')
        before=state_digest(model)
        torch.manual_seed(87)
        xc=torch.randn(1,16,7,device=a.device,requires_grad=True)
        xq=torch.randn(1,8,7,device=a.device,requires_grad=True)
        yc=torch.randn(1,16,2,device=a.device)
        pred=model(xc,yc,xq)
        if pred.shape!=(1,8,2): raise RuntimeError(f'Invalid multi-output shape: {tuple(pred.shape)}')
        gx,gq=torch.autograd.grad(pred.square().mean(),[xc,xq])
        if not torch.isfinite(gx).all() or not torch.isfinite(gq).all() or gx.norm()==0 or gq.norm()==0:
            raise RuntimeError('Invalid input gradient')
        if state_digest(model)!=before: raise RuntimeError('Forward/backward changed frozen state')
        with torch.no_grad():
            p2=model(xc,yc,xq)
        if not torch.allclose(pred.detach(),p2,atol=1e-5,rtol=1e-4):
            raise RuntimeError('Numerical forward differs between grad-enabled and no-grad calls')
        report={'status':'passed','prediction_shape':list(pred.shape),'context_gradient_norm':float(gx.norm()),
                'query_gradient_norm':float(gq.norm()),'n_parameters':sum(p.numel() for p in model.parameters()),
                'backbone_unchanged':True,'device':a.device,'torch':str(torch.__version__)}
    except Exception as e:
        report={'status':'failed','error':repr(e),'traceback':traceback.format_exc()}
    Path(a.out).parent.mkdir(parents=True,exist_ok=True)
    Path(a.out).write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    raise SystemExit(0 if report['status']=='passed' else 1)

if __name__=='__main__': main()
