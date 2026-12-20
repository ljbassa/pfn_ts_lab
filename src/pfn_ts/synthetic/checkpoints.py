"""Synthetic resume and explicit, selective weight initialization."""
from copy import deepcopy
from pathlib import Path
import hashlib
import os
import torch

from . import SUITE, FORMAT_VERSION, PROTOCOL_VERSION
from ..engine.checkpoints import BACKBONE_IDENTITY_KEYS, cpu_state, capture_rng, needs_backbone_state
from ..engine.repro import state_digest
from ..model import TemporalPFN
from ..modules.temporal import temporal_config


def read(path):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    return _validate_saved(saved)


def _validate_saved(saved):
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
    return saved


def read_initialization(path):
    """Read model weights only; no source CSV or optimizer is needed for transfer."""
    # last.pt may be atomically replaced by an ongoing source run. Read and hash
    # the same open file so provenance always identifies the actual loaded bytes.
    with open(path, 'rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        stream.seek(0)
        saved = torch.load(stream, map_location='cpu', weights_only=True)
    saved['_initialization_sha256'] = digest
    if saved.get('fresh_suite') == SUITE:
        return _validate_saved(saved)
    legacy = saved.get('format_version') == 1 and saved.get('suite_format') is None
    multi = (saved.get('format_version') == 2 and
             saved.get('suite_format') == 'pfn-ts-ett-multi-v1')
    if not (legacy or multi) or not all(key in saved for key in (
            'config', 'feature_state', 'backbone_identity', 'backbone_current_digest')):
        raise ValueError('Expected a PFN-TS run checkpoint for --init-from')
    return saved


def restore_weights(model, saved, parts='both'):
    """Keep the target trainability policy; load selected weights strictly."""
    if parts not in ('both', 'features', 'backbone'):
        raise ValueError('load_parts must be both, features or backbone')
    if parts in ('both', 'features'):
        target_mode = model.cfg['module'].get('time_feature_mode', 'relative')
        source_mode = saved['config']['module'].get('time_feature_mode', 'relative')
        if target_mode != source_mode:
            raise ValueError(
                f'Time-feature schema changed from {source_mode} to {target_mode}; '
                'start a new run with a freshly initialized temporal frontend. '
                'Evaluate or resume the old checkpoint using its saved time-feature mode.')
        if temporal_config(model.cfg['module']) != temporal_config(saved['config']['module']):
            raise ValueError('Feature-generator configuration differs from initialization checkpoint')
        model.feature_generator.load_state_dict(saved['feature_state'], strict=True)
    if parts in ('both', 'backbone'):
        # Check source identity before loading, then verify actual restored bytes.
        current = model.backbone.identity()
        # Benchmark inference constructs the original frozen graph. Materialize
        # the adapter tensors for a joint checkpoint without changing its policy.
        lora = saved['backbone_identity'].get('lora')
        if lora and 'lora' not in current and model.cfg['backbone'].get('lora') == lora:
            previous = model.backbone.adaptation_mode
            model.set_backbone_policy('lora')
            model.set_backbone_policy(previous)
            current = model.backbone.identity()
        for key, value in saved['backbone_identity'].items():
            if current.get(key) != value:
                raise RuntimeError(f'Prediction-module identity changed: {key}; '
                                   'use --load-parts features when replacing the backend')
        if saved.get('backbone_state') is not None:
            model.backbone.load_state_dict(saved['backbone_state'], strict=True)
            # A previously tuned PFN still needs its state saved if now frozen.
            model._persist_backbone_state = True
        verify_identity(model, saved)


def verify_identity(model, saved):
    current = model.backbone.identity()
    for key in BACKBONE_IDENTITY_KEYS:
        if current.get(key) != saved['backbone_identity'].get(key):
            raise RuntimeError(f'Pretrained PFN identity changed: {key}')
    if state_digest(model.backbone) != saved['backbone_current_digest']:
        raise RuntimeError('Prediction-module state does not match the saved checkpoint')


def load_model(path, device=None):
    saved = read(path)
    cfg = deepcopy(saved['config'])
    if device is not None:
        cfg['run']['device'] = str(device)
    # Construction loads the original PFN manifest when required. The selected
    # trained state is restored below; loading never requests a real-data CSV.
    model = TemporalPFN(cfg).to(cfg['run']['device'])
    if cfg.get('episode_parallel') and saved['phase'] == 'joint':
        model.set_backbone_policy(cfg['episode_parallel'].get('joint_policy', 'full'))
    restore_weights(model, saved)
    model._fresh_real_validation_manifest = saved.get('real_validation_manifest', {})
    model.eval()
    return model, saved, cfg


def save(path, model, cfg, *, global_update, phase, optimizer, scheduler,
         sampler_state, selection, corpus_identity, provenance, throughput,
         runtime_seconds, stop_reason=None, rng_state=None):
    # The configured policy is the initial policy for scheduled unfreezing.
    save_backbone = phase == 'joint' or needs_backbone_state(model, cfg)
    state = dict(
        format_version=FORMAT_VERSION, fresh_suite=SUITE, protocol_version=PROTOCOL_VERSION,
        config=deepcopy(cfg), feature_state=cpu_state(model.feature_generator),
        backbone_state=cpu_state(model.backbone) if save_backbone else None,
        backbone_identity=model.backbone.identity(),
        backbone_current_digest=state_digest(model.backbone),
        global_update=int(global_update), step=int(global_update), phase=phase,
        optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict() if scheduler else None,
        scaler=None, precision='fp32', rng=capture_rng() if rng_state is None else rng_state,
        sampler_state=sampler_state,
        selection=deepcopy(selection), provenance=deepcopy(provenance),
        ancestry=deepcopy(provenance.get('ancestry', [])),
        throughput=deepcopy(throughput), runtime_seconds=float(runtime_seconds),
        stop_reason=stop_reason, **deepcopy(corpus_identity))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(state, tmp)
    os.replace(tmp, path)
    return state
