"""Regression tests for backend replacement, transfer, and independent freezing."""
from copy import deepcopy
import sys
import types

import pytest
import torch
from torch import nn

from pfn_ts.backbones.base import MultiOutputBackbone, ScalarBackbone
from pfn_ts.backbones.mlp import SharedMLPBackbone
from pfn_ts.backbones.registry import build_backbone
from pfn_ts.data.episodes import ForecastInputs
from pfn_ts.data.episodes import SeriesTable
from pfn_ts.engine.audit import preflight
from pfn_ts.engine.repro import state_digest
from pfn_ts.model import TemporalPFN


def _inputs(cfg, channels=3, batch=2):
    L,H=cfg['data']['lookback'],cfg['data']['horizon']
    return ForecastInputs(torch.randn(batch,L,channels),
                          torch.arange(L).float().expand(batch,L),
                          torch.arange(L,L+H).float().expand(batch,H))


def _mlp_config(cfg):
    result=deepcopy(cfg)
    result['backbone'].update(name='mlp',mlp_hidden_dims=[12,8],mlp_dropout=0.2)
    result['policy'].update(mode='full',feature_mode='trainable',pfn_lr=1e-3)
    return result


@pytest.mark.parametrize('name',['debug_ridge','mlp'])
@pytest.mark.parametrize('feature_mode,backend_mode',[
    ('trainable','frozen'),('frozen','full'),('trainable','full'),('frozen','frozen')])
def test_independent_freezing_updates_only_selected_parts(cfg,name,feature_mode,backend_mode):
    cfg=_mlp_config(cfg)
    cfg['backbone']['name']=name
    cfg['policy'].update(feature_mode=feature_mode,mode=backend_mode)
    model=TemporalPFN(cfg).train()
    before_features=state_digest(model.feature_generator)
    before_backend=state_digest(model.backbone)
    pred=model(_inputs(cfg))
    groups=model.optimizer_groups()
    expected=(['new_modules'] if feature_mode=='trainable' else [])+(['backbone'] if backend_mode=='full' else [])
    assert [group['name'] for group in groups]==expected
    if groups:
        optim=torch.optim.Adam(groups)
        pred.square().mean().backward()
        optim.step()
    else:
        assert not pred.requires_grad
    assert (state_digest(model.feature_generator)!=before_features)==(feature_mode=='trainable')
    assert (state_digest(model.backbone)!=before_backend)==(backend_mode=='full')
    if feature_mode=='frozen':
        assert not model.feature_generator.training
        assert all(p.grad is None for p in model.feature_generator.parameters())
    if backend_mode=='frozen':
        assert not model.backbone.training
        assert all(p.grad is None for p in model.backbone.parameters())


def test_mlp_shared_parameters_support_new_variable_counts_and_query_prefixes(cfg):
    model=TemporalPFN(_mlp_config(cfg)).eval()
    count=sum(p.numel() for p in model.parameters())
    for channels in [3,7,40]:
        inputs=_inputs(cfg,channels)
        full=model(inputs)
        assert full.shape==(2,cfg['data']['horizon'],channels)
        prefix=model(ForecastInputs(inputs.z_context,inputs.t_context,inputs.t_query[:,:2]))
        torch.testing.assert_close(full[:,:2],prefix)
        permutation=torch.randperm(inputs.t_query.shape[1])
        permuted=model(ForecastInputs(inputs.z_context,inputs.t_context,inputs.t_query[:,permutation]))
        torch.testing.assert_close(full[:,permutation],permuted)
    assert sum(p.numel() for p in model.parameters())==count


def test_mlp_linear_baseline_and_head_policy(cfg):
    cfg=_mlp_config(cfg)
    cfg['backbone']['mlp_hidden_dims']=[]
    cfg['policy']['mode']='head'
    model=TemporalPFN(cfg)
    assert len(model.backbone.hidden)==0
    assert model(_inputs(cfg)).shape==(2,6,3)
    assert isinstance(model.backbone.head,nn.Linear)


def test_partial_mlp_policy_keeps_frozen_dropout_in_eval(cfg):
    cfg=_mlp_config(cfg)
    cfg['policy']['mode']='last_blocks'
    model=TemporalPFN(cfg).train()
    assert not model.backbone.hidden[0].training
    assert model.backbone.hidden[1].training
    assert all(not p.requires_grad for p in model.backbone.hidden[0].parameters())
    assert all(p.requires_grad for p in model.backbone.hidden[1].parameters())
    model.eval()
    assert all(not module.training for module in model.modules())


class PlainMultiOutput(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale=nn.Parameter(torch.tensor(0.5))
        self.calls=0

    def forward(self,xc,yc,xq):
        self.calls+=1
        return yc[:,-1:, :]+self.scale*xq.mean(-1,keepdim=True)


def test_plain_module_plugin_uses_one_multi_output_call(cfg,monkeypatch):
    factory=types.ModuleType('_prediction_module_factory')
    factory.build=PlainMultiOutput
    monkeypatch.setitem(sys.modules,factory.__name__,factory)
    cfg=_mlp_config(cfg)
    cfg['backbone'].update(name='plugin',factory=f'{factory.__name__}:build',factory_kwargs={})
    model=TemporalPFN(cfg)
    assert isinstance(model.backbone,MultiOutputBackbone)
    out=model(_inputs(cfg))
    assert out.shape==(2,6,3)
    assert model.backbone.module.calls==1
    out.square().mean().backward()
    assert model.backbone.module.scale.grad is not None
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.feature_generator.parameters())


def test_plain_scalar_module_remains_available(monkeypatch):
    class PlainScalar(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale=nn.Parameter(torch.tensor(0.5))
            self.seen_labels=[]

        def forward(self,xc,yc,xq):
            assert yc.ndim==2
            self.seen_labels.append(yc.detach().clone())
            return yc.mean(-1,keepdim=True)+self.scale*(xq.mean(-1)+xc.mean((1,2))[:,None])
    factory=types.ModuleType('_scalar_module_factory')
    factory.build=PlainScalar
    monkeypatch.setitem(sys.modules,factory.__name__,factory)
    adapter=build_backbone({'name':'plugin','factory':f'{factory.__name__}:build',
                           'output_mode':'scalar','task_chunk_size':2})
    assert isinstance(adapter,ScalarBackbone)
    assert isinstance(adapter,MultiOutputBackbone)
    xc=torch.arange(24,dtype=torch.float32).reshape(2,4,3).requires_grad_()
    yc=torch.arange(24,dtype=torch.float32).reshape(2,4,3).requires_grad_()
    xq=torch.arange(12,dtype=torch.float32).reshape(2,2,3).requires_grad_()
    result=adapter(xc,yc,xq)
    expected=yc.mean(1)[:,None,:]+0.5*(xq.mean(-1)+xc.mean((1,2))[:,None])[...,None]
    torch.testing.assert_close(result,expected)
    # B=2, C=3: flatten in (batch, channel) order, then restore [B,H,C].
    assert [len(labels) for labels in adapter.module.seen_labels]==[2,2,2]
    torch.testing.assert_close(torch.cat(adapter.module.seen_labels),yc.transpose(1,2).reshape(6,4))
    observed_grads=torch.autograd.grad(result.square().mean(),[xc,yc,xq,adapter.module.scale])
    expected_grads=torch.autograd.grad(expected.square().mean(),[xc,yc,xq])
    for observed,reference in zip(observed_grads[:3],expected_grads):
        torch.testing.assert_close(observed,reference)
    assert observed_grads[-1].abs()>0
    assert set(adapter.state_dict())=={'module.scale'}


@pytest.mark.parametrize('name',['debug_ridge','mlp'])
def test_factory_backends_share_public_tensor_contract(name):
    backend=build_backbone({'name':name,'lookback':4,'mlp_hidden_dims':[],
                            'task_chunk_size':2,'checkpoint_tasks':False})
    assert isinstance(backend,MultiOutputBackbone)
    xc=torch.randn(2,4,5,requires_grad=True)
    yc=torch.randn(2,4,3)
    xq=torch.randn(2,2,5,requires_grad=True)
    prediction=backend(xc,yc,xq)
    assert prediction.shape==(2,2,3)
    gradients=torch.autograd.grad(prediction.square().mean(),[xc,xq])
    assert all(torch.isfinite(gradient).all() and gradient.norm()>0 for gradient in gradients)
    with pytest.raises(ValueError,match=r'yc\[B,L,C\]'):
        backend(xc,yc[...,0],xq)


@pytest.mark.parametrize('train_inputs,backend_mode',[(True,'frozen'),(False,'full'),(True,'full')])
def test_scalar_checkpoint_preserves_dropout_rng_and_selected_parameter_gradients(train_inputs,backend_mode):
    class DropoutScalar(ScalarBackbone):
        def __init__(self):
            super().__init__()
            self.projection=nn.Linear(3,1)
            self.dropout=nn.Dropout(0.25)
            self.calls=0

        def forward_scalar(self,xc,yc,xq):
            self.calls+=1
            query=self.dropout(self.projection(xq)).squeeze(-1)
            context=self.dropout(self.projection(xc)).squeeze(-1)
            return query+(context*yc).mean(-1,keepdim=True)

    torch.manual_seed(211)
    reference=DropoutScalar()
    reference.task_chunk_size=4  # B*C=6 deliberately has an incomplete final chunk.
    reference.configure_policy(backend_mode)
    recomputed=deepcopy(reference)
    recomputed.checkpoint_tasks=True
    inputs=[torch.randn(*shape,requires_grad=train_inputs) for shape in [(2,4,3),(2,4,3),(2,2,3)]]
    copied_inputs=[tensor.detach().clone().requires_grad_(train_inputs) for tensor in inputs]
    rng=torch.random.get_rng_state()
    expected=reference(*inputs)
    expected.square().mean().backward()
    expected_rng=torch.random.get_rng_state()
    torch.random.set_rng_state(rng)
    actual=recomputed(*copied_inputs)
    actual.square().mean().backward()
    torch.testing.assert_close(actual,expected)
    assert torch.equal(torch.random.get_rng_state(),expected_rng)
    assert reference.calls==2 and recomputed.calls>reference.calls
    for actual_input,expected_input in zip(copied_inputs,inputs):
        if train_inputs:
            torch.testing.assert_close(actual_input.grad,expected_input.grad)
        else:
            assert actual_input.grad is None and expected_input.grad is None
    for actual_parameter,expected_parameter in zip(recomputed.parameters(),reference.parameters()):
        if backend_mode=='full':
            torch.testing.assert_close(actual_parameter.grad,expected_parameter.grad)
        else:
            assert actual_parameter.grad is None and expected_parameter.grad is None


def test_scalar_core_wrong_shape_is_rejected_inside_multi_output_adapter():
    class BrokenScalar(ScalarBackbone):
        def forward_scalar(self,xc,yc,xq):
            return xq.mean(-1,keepdim=True)

    with pytest.raises(ValueError,match='Expected scalar core output'):
        BrokenScalar()(torch.randn(2,4,3),torch.randn(2,4,3),torch.randn(2,2,3))


@pytest.mark.parametrize('mode',['head','last_blocks'])
def test_scalar_adapter_can_select_itself_for_partial_policy(cfg,mode):
    cfg['policy']['mode']=mode
    model=TemporalPFN(cfg).train()
    assert model.backbone.training
    assert model.backbone.log_alpha.requires_grad


def test_old_scalar_state_dict_loads_strictly_under_new_policy(cfg):
    frozen=TemporalPFN(cfg)
    state=frozen.state_dict()
    assert 'backbone.log_alpha' in state
    assert not any(key.startswith('backbone.module.') for key in state)
    updated=deepcopy(cfg)
    updated['policy'].update(mode='full',feature_mode='frozen')
    adapted=TemporalPFN(updated)
    adapted.load_state_dict(state,strict=True)
    assert state_digest(frozen)==state_digest(adapted)
    inputs=_inputs(cfg)
    with torch.no_grad():
        # Changing parameter trainability produces tiny FP32 feature roundoff
        # differences; the ridge solve can amplify those differences.
        torch.testing.assert_close(frozen.eval()(inputs),adapted.eval()(inputs),atol=1e-3,rtol=1e-3)


def test_mlp_checkpoint_recomputation_preserves_gradients(cfg):
    cfg=_mlp_config(cfg)
    cfg['backbone']['mlp_dropout']=0.0
    first=TemporalPFN(cfg)
    checkpoint_cfg=deepcopy(cfg)
    checkpoint_cfg['backbone']['checkpoint_tasks']=True
    second=TemporalPFN(checkpoint_cfg)
    second.load_state_dict(first.state_dict())
    inputs=_inputs(cfg)
    a,b=first(inputs),second(inputs)
    torch.testing.assert_close(a,b)
    a.square().mean().backward()
    b.square().mean().backward()
    for (name,pa),(other,pb) in zip(first.named_parameters(),second.named_parameters()):
        assert name==other
        torch.testing.assert_close(pa.grad,pb.grad)


def test_wrong_multi_output_shape_fails_at_module_boundary(cfg,monkeypatch):
    class BrokenMultiOutput(MultiOutputBackbone):
        def forward(self,xc,yc,xq):
            return xq.mean(-1)
    monkeypatch.setattr('pfn_ts.model.build_backbone',lambda cfg: BrokenMultiOutput())
    model=TemporalPFN(cfg)
    with pytest.raises(ValueError,match='Expected backbone output'):
        model(_inputs(cfg))


def test_mlp_rejects_different_lookback():
    model=SharedMLPBackbone(8,[])
    with pytest.raises(ValueError,match='lookback=8'):
        model(torch.randn(1,9,4),torch.randn(1,9,3),torch.randn(1,2,4))


@pytest.mark.parametrize('name,feature_mode,backend_mode',[
    ('mlp','trainable','frozen'),('mlp','frozen','full'),
    ('mlp','trainable','full'),('debug_ridge','frozen','full')])
def test_preflight_supports_selected_trainable_parts(cfg,name,feature_mode,backend_mode):
    cfg=_mlp_config(cfg)
    cfg['backbone']['name']=name
    cfg['policy'].update(feature_mode=feature_mode,mode=backend_mode)
    model=TemporalPFN(cfg)
    result=preflight(model,SeriesTable.read(cfg['data']),cfg)
    assert result['status']=='passed'
    assert result['backbone_unchanged']


def test_plugin_training_supports_mutable_buffers(cfg,monkeypatch):
    from pfn_ts.engine.trainer import train

    class BatchNormModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm=nn.BatchNorm1d(1)
        def forward(self,xc,yc,xq):
            offset=self.norm(xq.mean(-1).flatten()[:,None]).reshape(*xq.shape[:2],1)
            return yc[:,-1:]+offset

    factory=types.ModuleType('_batchnorm_module_factory')
    factory.build=BatchNormModule
    monkeypatch.setitem(sys.modules,factory.__name__,factory)
    cfg=_mlp_config(cfg)
    cfg['backbone'].update(name='plugin',factory=f'{factory.__name__}:build',factory_kwargs={})
    cfg['policy']['feature_mode']='frozen'
    cfg['training'].update(epochs=1,steps_per_epoch=1,require_preflight=True)
    model=TemporalPFN(cfg)
    before=state_digest(model.backbone)
    result=preflight(model,SeriesTable.read(cfg['data']),cfg)
    assert result['status']=='passed'
    assert state_digest(model.backbone)==before
    output=train(cfg)
    assert (output/'last.pt').is_file()


def test_generic_resume_accepts_legacy_config_defaults(cfg):
    from pfn_ts.engine.trainer import train
    from pfn_ts.engine.checkpoints import read_checkpoint

    cfg['training']['epochs']=1
    run=train(cfg)
    saved=read_checkpoint(run/'last.pt')
    saved['config']['policy'].pop('feature_mode')
    for key in ['output_mode','mlp_hidden_dims','mlp_dropout']:
        saved['config']['backbone'].pop(key)
    for group in saved['optimizer']['param_groups']:
        group.pop('initial_lr',None)
    torch.save(saved,run/'last.pt')
    cfg['training']['epochs']=2
    train(cfg,resume=run/'last.pt')
    assert read_checkpoint(run/'last.pt')['epoch']==1
    # Only absent defaults are equivalent; resume cannot change trainable parts.
    cfg['training']['epochs']=3
    cfg['policy']['feature_mode']='frozen'
    with pytest.raises(ValueError,match='Resume config mismatch'):
        train(cfg,resume=run/'last.pt')
