"""TimePFN kernel bank, rescaled periods, independent GP draws per composite.
Long-only extension, not an official corpus. Separate train/validation pools.
"""
from pathlib import Path
from functools import reduce
import numpy as np
import sys
sys.path.insert(0,'vendor/timepfn_pinned/synthetic_data_generation')
from LMC_Synth import KERNEL_BANK, random_binary_map, ExpSineSquared
from scipy.linalg import cholesky

for k in KERNEL_BANK:
    if isinstance(k, ExpSineSquared):
        k.periodicity *= .5
x = np.linspace(0,1,2048)[:, None]
for split,seed,count in [('validation',81002,64),('train',81001,256)]:
    path = Path(sys.argv[1])/f'{split}.npy'
    if path.exists():
        continue
    np.random.seed(seed)
    blocks=[]
    for i in range(count):
        kernel=reduce(random_binary_map,np.random.choice(KERNEL_BANK,np.random.randint(1,6)))
        cov=kernel(x)
        cov.flat[::2049]+=max(1.,cov.diagonal().max())*1e-9
        L=cholesky(cov,lower=True,overwrite_a=True)
        blocks.append((L@np.random.randn(2048,64)).T.astype('float32'))
        if i%16==0:
            print(split,i,flush=True)
    a=np.concatenate(blocks)
    assert np.isfinite(a).all()
    tmp=path.with_suffix('.tmp.npy')
    np.save(tmp,a)
    tmp.replace(path)
