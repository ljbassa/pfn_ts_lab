from copy import deepcopy
import torch
from pfn_ts.data.episodes import SeriesTable,EpisodeDataset,collate_episodes,ForecastInputs
from pfn_ts.model import TemporalPFN
from pfn_ts.engine.repro import state_digest
from pfn_ts.engine.audit import preflight


def inputs(cfg): return collate_episodes([EpisodeDataset(SeriesTable.read(cfg['data']),'train')[0]]).inputs


def test_shape_and_variable_count(cfg):
    m=TemporalPFN(cfg).eval();x=inputs(cfg)
    assert m(x).shape==(1,6,3)
    count=sum(p.numel() for p in m.feature_generator.parameters())
    wider=ForecastInputs(torch.cat([x.z_context,x.z_context],-1),x.t_context,x.t_query)
    assert m(wider).shape==(1,6,6)
    assert count==sum(p.numel() for p in m.feature_generator.parameters())


def test_prefix_and_query_permutation(cfg):
    m=TemporalPFN(cfg).eval();x=inputs(cfg)
    a=m(x)
    b=m(ForecastInputs(x.z_context,x.t_context,x.t_query[:,:2]))
    torch.testing.assert_close(a[:,:2],b,atol=1e-4,rtol=1e-4)
    permutation=torch.tensor([5,0,3,1,4,2])
    c=m(ForecastInputs(x.z_context,x.t_context,x.t_query[:,permutation]))
    torch.testing.assert_close(a[:,permutation],c,atol=1e-4,rtol=1e-4)


def test_frozen_gradient_and_update(cfg):
    m=TemporalPFN(cfg);x=inputs(cfg)
    old=state_digest(m.backbone);new=state_digest(m.feature_generator)
    optim=torch.optim.Adam(m.optimizer_groups(),lr=1e-3)
    loss=m(x).square().mean();loss.backward()
    assert all(p.grad is None for p in m.backbone.parameters())
    assert sum(float(p.grad.norm()) for p in m.feature_generator.parameters() if p.grad is not None)>0
    optim.step()
    assert state_digest(m.backbone)==old
    assert state_digest(m.feature_generator)!=new


def test_task_chunking_preserves_values_and_gradients(cfg):
    torch.manual_seed(44);a=TemporalPFN(cfg)
    other=deepcopy(cfg);other['backbone']['task_chunk_size']=1
    other['backbone']['checkpoint_tasks']=True
    b=TemporalPFN(other);b.load_state_dict(a.state_dict())
    x=inputs(cfg);pa=a(x);pb=b(x)
    torch.testing.assert_close(pa,pb,atol=1e-4,rtol=1e-4)
    pa.square().mean().backward();pb.square().mean().backward()
    for (na,va),(nb,vb) in zip(a.feature_generator.named_parameters(),b.feature_generator.named_parameters()):
        assert na==nb
        torch.testing.assert_close(va.grad,vb.grad,atol=1e-3,rtol=1e-3)


def test_target_batch_order(cfg):
    table=SeriesTable.read(cfg['data']);ds=EpisodeDataset(table,'train')
    x=collate_episodes([ds[0],ds[3]]).inputs
    m=TemporalPFN(cfg).eval();full=m(x)
    f,z,s=m.make_features(x)
    manual=[]
    for b in range(2):
        row=[]
        for j in range(3):
            p=m.backbone.forward_scalar(f.x_context[b:b+1],z[b:b+1,:,j],f.x_query[b:b+1])
            row.append(p[0]*s.std[b,0,j]+s.mean[b,0,j])
        manual.append(torch.stack(row,-1))
    torch.testing.assert_close(full,torch.stack(manual),atol=1e-4,rtol=1e-4)


def test_preflight(cfg,tmp_path):
    table=SeriesTable.read(cfg['data']);m=TemporalPFN(cfg)
    result=preflight(m,table,cfg,tmp_path/'preflight.json')
    assert result['status']=='passed' and result['backbone_unchanged']
    assert result['input_grad_norm']['query']>0


def test_full_policy_updates_backbone(cfg):
    cfg=deepcopy(cfg);cfg['policy']['mode']='full'
    m=TemporalPFN(cfg);old=state_digest(m.backbone)
    optim=torch.optim.Adam(m.optimizer_groups())
    m(inputs(cfg)).square().mean().backward();optim.step()
    assert state_digest(m.backbone)!=old


def test_b0_b1_have_no_trainable_weights(cfg):
    for variant in ['B0','B1']:
        c=deepcopy(cfg);c['run']['variant']=variant
        m=TemporalPFN(c)
        assert not any(p.requires_grad for p in m.parameters())
