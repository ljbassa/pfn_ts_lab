import torch
from pfn_ts.backbones.flash_compat import dense_attention,qkvpacked,kvpacked,varlen_kv,varlen_qkv


def test_dense_matches_manual_and_gradient():
    torch.manual_seed(12)
    q=torch.randn(2,3,4,5,requires_grad=True)
    k=torch.randn(2,6,2,5,requires_grad=True);v=torch.randn(2,6,2,5,requires_grad=True)
    out=dense_attention(q,k,v)
    kk=k.repeat_interleave(2,dim=2).transpose(1,2);vv=v.repeat_interleave(2,dim=2).transpose(1,2)
    manual=(torch.softmax(q.transpose(1,2)@kk.transpose(-1,-2)/5**.5,-1)@vv).transpose(1,2)
    torch.testing.assert_close(out,manual)
    out.square().mean().backward()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in [q,k,v])


def test_packed_and_variable_lengths():
    torch.manual_seed(4)
    qkv=torch.randn(2,4,3,2,3,requires_grad=True)
    expected=qkvpacked(qkv)
    cu=torch.tensor([0,4,8],dtype=torch.int32)
    actual=varlen_qkv(qkv.reshape(8,3,2,3),cu,4)
    torch.testing.assert_close(expected.reshape(8,2,3),actual)
    q=torch.randn(2,3,2,3);kv=torch.randn(2,4,2,2,3)
    a=kvpacked(q,kv)
    b=varlen_kv(q.reshape(6,2,3),kv.reshape(8,2,2,3),torch.tensor([0,3,6]),cu,3,4)
    torch.testing.assert_close(a.reshape(6,2,3),b)


def test_bottom_right_causal():
    q=torch.zeros(1,2,1,1);k=torch.zeros(1,4,1,1)
    v=torch.arange(4.).view(1,4,1,1)
    o=dense_attention(q,k,v,causal=True)
    torch.testing.assert_close(o.flatten(),torch.tensor([1.,1.5]))


def test_unsupported_options_fail_explicitly():
    import pytest
    q=torch.randn(1,3,1,4)
    with pytest.raises(NotImplementedError):
        dense_attention(q,q,q,block_table=torch.tensor([0]))
    with pytest.raises(NotImplementedError):
        dense_attention(q,q,q,softcap=1.)
    with pytest.raises(NotImplementedError):
        dense_attention(q,q,q,return_attn_probs=True)
