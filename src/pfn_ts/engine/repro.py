from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import platform
import numpy as np
import torch


def seed_all(seed, deterministic=False):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(deterministic)


def sha256_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def state_digest(module, names=None):
    h=hashlib.sha256()
    state=module.state_dict()
    if names is None: names=state.keys()
    for name in sorted(names):
        t=state[name].detach().cpu().contiguous()
        h.update(name.encode());h.update(str(t.dtype).encode());h.update(str(tuple(t.shape)).encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def python_source_digest(root):
    root=Path(root);h=hashlib.sha256()
    for f in sorted(root.rglob('*.py')):
        if '.git' in f.parts or '__pycache__' in f.parts: continue
        h.update(str(f.relative_to(root)).encode());h.update(f.read_bytes())
    return h.hexdigest()


def atomic_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    tmp.replace(path)


def environment_info():
    return {'python':platform.python_version(),'torch':str(torch.__version__),
            'cuda_runtime':torch.version.cuda,'cuda_available':torch.cuda.is_available(),
            'gpus':[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            'source_sha256':python_source_digest(Path(__file__).parents[1]),
            'platform':platform.platform()}


def gradient_summary(module):
    result={}
    for name,p in module.named_parameters():
        if not p.requires_grad: continue
        result[name]={'present':p.grad is not None,
                      'finite':bool(torch.isfinite(p.grad).all()) if p.grad is not None else False,
                      'norm':float(p.grad.norm()) if p.grad is not None else 0.}
    return result
