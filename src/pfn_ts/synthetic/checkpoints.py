"""Fresh synthetic lineage and atomic resume state; never load a real-run parent."""
from copy import deepcopy
from pathlib import Path
import os
import torch

from . import SUITE, FORMAT_VERSION, PROTOCOL_VERSION
from ..engine.checkpoints import cpu_state, capture_rng
from ..engine.repro import state_digest
from ..model import TemporalPFN


def read(path):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if (saved.get('format_version') != FORMAT_VERSION or
            saved.get('fresh_suite') != SUITE or
            saved.get('protocol_version') != PROTOCOL_VERSION):
        raise ValueError('Not a fresh synthetic checkpoint. Legacy real/continuation checkpoints '
                         'remain supported by their original commands, not this fresh entry point.')
    provenance = saved.get('provenance', {})
    if provenance.get('strict_synthetic') or saved.get('config', {}).get('strict_synthetic'):
        for key in ('real_gradient_exposure', 'real_selection_exposure', 'real_monitoring_exposure'):
            if provenance.get(key):
                raise ValueError(f'Strict resume cannot inherit {key}')
        if saved.get('ancestry') or saved.get('parent_path'):
            raise ValueError('Strict fresh checkpoint cannot have a real-trained ancestor')
    if saved.get('backbone_state') is not None:
        raise ValueError('Fresh profile requires the original frozen pretrained PFN')
    return saved


def verify_identity(model, saved):
    current = model.backbone.identity()
    for key in ('adapter', 'checkpoint_sha256', 'code_revision', 'source_sha256', 'feature_seed'):
        if current.get(key) != saved['backbone_identity'].get(key):
            raise RuntimeError(f'Pretrained PFN identity changed: {key}')
    if state_digest(model.backbone) != saved['backbone_current_digest']:
        raise RuntimeError('Frozen pretrained PFN state changed')


def load_model(path, device=None):
    saved = read(path)
    cfg = deepcopy(saved['config'])
    if device is not None:
        cfg['run']['device'] = str(device)
    # Only the raw PFN manifest is loaded here. No ETT CSV, source-table validation,
    # input normalization statistics or real-trained module is requested.
    model = TemporalPFN(cfg).to(cfg['run']['device'])
    verify_identity(model, saved)
    model.feature_generator.load_state_dict(saved['feature_state'], strict=True)
    model._fresh_real_validation_manifest = saved.get('real_validation_manifest', {})
    model.eval()
    return model, saved, cfg


def save(path, model, cfg, *, global_update, phase, optimizer, scheduler,
         sampler_state, selection, corpus_identity, provenance, throughput,
         runtime_seconds, stop_reason=None):
    state = dict(
        format_version=FORMAT_VERSION, fresh_suite=SUITE, protocol_version=PROTOCOL_VERSION,
        config=deepcopy(cfg), feature_state=cpu_state(model.feature_generator),
        backbone_state=None, backbone_identity=model.backbone.identity(),
        backbone_current_digest=state_digest(model.backbone),
        global_update=int(global_update), step=int(global_update), phase=phase,
        optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict() if scheduler else None,
        scaler=None, precision='fp32', rng=capture_rng(), sampler_state=sampler_state,
        selection=deepcopy(selection), provenance=deepcopy(provenance), ancestry=[],
        throughput=deepcopy(throughput), runtime_seconds=float(runtime_seconds),
        stop_reason=stop_reason, **deepcopy(corpus_identity))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(state, tmp)
    os.replace(tmp, path)
    return state
