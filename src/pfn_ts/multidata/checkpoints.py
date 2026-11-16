"""Loading v1 runs and new pooled runs without silently ignoring source provenance."""
from pathlib import Path
from copy import deepcopy
import torch
from ..model import TemporalPFN
from ..engine.checkpoints import cpu_state, capture_rng, needs_backbone_state
from ..engine.repro import state_digest, seed_all
from .data import verify_old_source, SPECS

FORMAT = 'pfn-ts-ett-multi-v1'

def read(path):
    s = torch.load(path, map_location='cpu', weights_only=True)
    legacy = s.get('format_version') == 1 and s.get('suite_format') is None
    multi = s.get('format_version') == 2 and s.get('suite_format') == FORMAT
    if not (legacy or multi):
        raise ValueError('Unsupported checkpoint')
    return s

def source_names(saved):
    if saved.get('suite_format') == FORMAT:
        return list(saved['source_manifests'])
    name = Path(saved['config']['data']['csv_path']).stem
    if name not in SPECS:
        raise ValueError(f'Old checkpoint is not a known ETT dataset: {name}')
    return [name]

def verify_sources(saved, data_root=None):
    if saved.get('suite_format') == FORMAT:
        for name, item in saved['source_manifests'].items():
            verify_old_source(item['manifest'], item['data_config'], data_root)
    else:
        verify_old_source(saved['data_manifest'], saved['config']['data'], data_root)

def check_identity(backbone, expected):
    now = backbone.identity()
    for k in ['adapter','checkpoint_sha256','code_revision','source_sha256','feature_seed']:
        if now.get(k) != expected.get(k):
            raise RuntimeError(f'Backbone identity mismatch: {k}')


def initialize_from_synthetic(model, path):
    """Transfer synthetic weights into a new supervised run, without resume state.

    Real-trained ancestry needs a separate exposure-aware transfer protocol; the
    ETT source/held-out-station labels in this suite assume a synthetic parent.
    """
    from ..synthetic import SUITE
    from ..synthetic.checkpoints import read_initialization, restore_weights

    saved = read_initialization(path)
    if saved.get('fresh_suite') != SUITE:
        raise ValueError('--init-from requires a synthetic checkpoint; use --resume for an ETT run')
    for record in (saved.get('config', {}), saved.get('provenance', {})):
        for key in ('real_gradient_exposure', 'real_selection_exposure', 'real_monitoring_exposure'):
            if record.get(key):
                raise ValueError(f'Synthetic initialization has inherited {key}; '
                                 'this ETT transfer path requires a synthetic-only parent')
    restore_weights(model, saved, parts='both')
    return dict(kind='synthetic_weights_only', source_path=str(Path(path).resolve()),
                source_sha256=saved['_initialization_sha256'],
                source_step=int(saved.get('global_update', saved.get('step', 0))),
                source_phase=saved.get('phase'),
                source_backbone_digest=saved['backbone_current_digest'],
                source_provenance=deepcopy(saved.get('provenance', {})),
                source_ancestry=deepcopy(saved.get('ancestry', [])),
                optimizer_state_imported=False, rng_state_imported=False)

def load(path, device=None, data_root=None):
    saved = read(path); verify_sources(saved, data_root)
    cfg = deepcopy(saved['config'])
    if device: cfg['run']['device'] = device
    seed_all(cfg['run']['seed'], cfg['run']['deterministic'])
    model = TemporalPFN(cfg).to(cfg['run']['device'])
    check_identity(model.backbone, saved['backbone_identity'])
    model.feature_generator.load_state_dict(saved['feature_state'], strict=True)
    if saved['backbone_state'] is not None:
        model.backbone.load_state_dict(saved['backbone_state'], strict=True)
        model._persist_backbone_state = True
    if state_digest(model.backbone) != saved['backbone_current_digest']:
        raise RuntimeError('Restored backbone hash differs from checkpoint')
    model.eval()
    return model, saved, cfg

def save(path, model, cfg, tables, options, *, step, best, bad_checks, optimizer,
         phase='trained', best_step=0, coverage=None, initialization=None):
    s = dict(format_version=2, suite_format=FORMAT, config=deepcopy(cfg),
             feature_state=cpu_state(model.feature_generator),
             backbone_state=cpu_state(model.backbone) if needs_backbone_state(model,cfg) else None,
             backbone_identity=model.backbone.identity(),
             backbone_current_digest=state_digest(model.backbone),
             source_manifests={n:{'data_config':t.cfg, 'manifest':t.manifest()} for n,t in tables.items()},
             options=deepcopy(options), step=step, epoch=step//max(1,options['val_every'])-1,
             best_metric=best, bad_epochs=bad_checks, best_step=best_step, phase=phase,
             rng=capture_rng(), optimizer=optimizer.state_dict(), coverage=coverage or {},
             initialization=deepcopy(initialization))
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.pt.tmp');torch.save(s,tmp);tmp.replace(p)
