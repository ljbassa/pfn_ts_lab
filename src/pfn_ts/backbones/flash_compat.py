"""Minimal differentiable FlashAttention API implemented with PyTorch SDPA.

For legacy official LimiX files that unconditionally import flash_attn.
This replaces attention KERNELS only, never weights or model outputs with mocks.
Unsupported options fail explicitly. Deliberately favors correctness over speed.
No third-party FlashAttention source is included.
"""
from __future__ import annotations
import importlib.machinery
import sys
import types
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend


def dense_attention(q,k,v,dropout_p=0.,softmax_scale=None,causal=False,
                    window_size=(-1,-1),alibi_slopes=None,deterministic=False,
                    return_attn_probs=False,softcap=0.,**kwargs):
    if window_size not in [(-1,-1),None] or alibi_slopes is not None or softcap not in [0.,None]:
        raise NotImplementedError('Windowed/alibi/softcap attention is not supported by this compatibility kernel')
    if return_attn_probs:
        raise NotImplementedError('Attention-map retrieval is disabled in the training adapter')
    if kwargs.get('block_table') is not None:
        raise NotImplementedError('Paged KV attention is unsupported')
    if any(k not in ['block_table'] for k in kwargs):
        raise NotImplementedError(f'Unsupported FlashAttention kwargs: {kwargs.keys()}')
    if q.shape[2] % k.shape[2]:
        raise ValueError('Query heads must be divisible by KV heads')
    if q.shape[2]!=k.shape[2]:
        factor=q.shape[2]//k.shape[2]
        k=k.repeat_interleave(factor,dim=2);v=v.repeat_interleave(factor,dim=2)
    # [B,S,H,D] -> [B,H,S,D]
    qq,kk,vv=(x.transpose(1,2) for x in (q,k,v))
    mask=None
    if causal:
        # FlashAttention uses bottom-right-aligned causal masks for unequal lengths.
        sq,sk=q.shape[1],k.shape[1]
        mask=torch.arange(sk,device=q.device)[None,:] <= torch.arange(sq,device=q.device)[:,None]+sk-sq
    with sdpa_kernel(SDPBackend.MATH):
        out=F.scaled_dot_product_attention(qq,kk,vv,attn_mask=mask,
                                           dropout_p=float(dropout_p),scale=softmax_scale)
    return out.transpose(1,2).contiguous()


def qkvpacked(qkv,dropout_p=0.,softmax_scale=None,causal=False,**kwargs):
    return dense_attention(*qkv.unbind(dim=2),dropout_p=dropout_p,softmax_scale=softmax_scale,causal=causal,**kwargs)


def kvpacked(q,kv,dropout_p=0.,softmax_scale=None,causal=False,**kwargs):
    k,v=kv.unbind(dim=2)
    return dense_attention(q,k,v,dropout_p=dropout_p,softmax_scale=softmax_scale,causal=causal,**kwargs)


def varlen_kv(q,kv,cu_seqlens_q,cu_seqlens_k,max_seqlen_q,max_seqlen_k,dropout_p=0.,softmax_scale=None,causal=False,**kwargs):
    qs=cu_seqlens_q.detach().cpu().tolist();ks=cu_seqlens_k.detach().cpu().tolist()
    if len(qs)!=len(ks): raise ValueError('Inconsistent variable-length batches')
    outs=[]
    for i in range(len(qs)-1):
        one_q=q[qs[i]:qs[i+1]][None]
        one_kv=kv[ks[i]:ks[i+1]][None]
        outs.append(kvpacked(one_q,one_kv,dropout_p,softmax_scale,causal,**kwargs).squeeze(0))
    return torch.cat(outs,dim=0)


def varlen_qkv(qkv,cu_seqlens,max_seqlen,dropout_p=0.,softmax_scale=None,causal=False,**kwargs):
    qs=cu_seqlens.detach().cpu().tolist()
    return torch.cat([qkvpacked(qkv[qs[i]:qs[i+1]][None],dropout_p,softmax_scale,causal,**kwargs).squeeze(0)
                      for i in range(len(qs)-1)],dim=0)


def install_torch_flash_api():
    """Called before importing upstream LimiX, in its dedicated environment."""
    funcs={'flash_attn_func':dense_attention,
           'flash_attn_qkvpacked_func':qkvpacked,
           'flash_attn_kvpacked_func':kvpacked,
           'flash_attn_varlen_kvpacked_func':varlen_kv,
           'flash_attn_varlen_qkvpacked_func':varlen_qkv}
    for name in ['flash_attn','flash_attn.flash_attn_interface']:
        module=types.ModuleType(name)
        module.__spec__=importlib.machinery.ModuleSpec(name,loader=None,is_package=name=='flash_attn')
        if name=='flash_attn': module.__path__=[]
        for fname,fn in funcs.items(): setattr(module,fname,fn)
        module.__version__='pfn_ts_torch_compat'
        sys.modules[name]=module
    sys.modules['flash_attn'].flash_attn_interface=sys.modules['flash_attn.flash_attn_interface']
