"""Stable keyed streams: canonical JSON / SHA256 / little-endian uint32 / PCG64."""
import hashlib
import json
import numpy as np
from .config import integer

SEED_SCHEME = 'chronos2_style_seed_v1'
SPLITS = ('train','val','test')

def jsonable(value):
    if isinstance(value, dict):
        return {str(k):jsonable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value,np.ndarray):
        return value.tolist()
    if isinstance(value,np.generic):
        return value.item()
    return value

def canonical_bytes(value):
    return json.dumps(jsonable(value),sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf-8')

def fingerprint(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()

def lineage(master_seed, split, system_id):
    if split not in SPLITS:
        raise ValueError('split must be train, val or test')
    return dict(seed_scheme_version=SEED_SCHEME,
        master_seed=integer(master_seed,'master_seed',0), split=split,
        system_id=integer(system_id,'system_id',0))

def component_rng(key, component):
    if not isinstance(component,str) or not component:
        raise ValueError('component must be a nonempty string')
    # Explicit JSON mapping and field names are part of the seed version.
    payload = {'root':key,'component':component}
    digest = hashlib.sha256(canonical_bytes(payload)).digest()
    words = np.frombuffer(digest[:16],dtype='<u4').copy()
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(words)))
