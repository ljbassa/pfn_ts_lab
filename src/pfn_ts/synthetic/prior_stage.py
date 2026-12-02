"""Explicit, auditable prior changes without relaxing ordinary strict resume.

The conversion retains an optimizer boundary, rather than pretending a prior
change is an ordinary resume or a fresh weight initialization.  The deployment
caller archives the original files and writes the returned checkpoint.
"""
from copy import deepcopy
import json
from pathlib import Path
import re

from .config import normalize_config, validate_config
from .conditional_v2 import validate_v2_config
from .global_hold import DEFAULT_GLOBAL_HOLD
from .validation import SelectionController


KIND = 'conditional_global_hold'
IDENTITY_KEYS = ('train_corpus_sha256', 'validation_corpus_sha256',
                 'fixed_validation_sha256', 'training_schema',
                 'real_validation_manifest', 'real_validation_sha256')


def _sha256(value, name):
    if not isinstance(value, str) or re.fullmatch('[0-9a-f]{64}', value) is None:
        raise ValueError(f'{name} must be a lowercase SHA256 digest')
    return value


def _manifest_without_source_root(path):
    payload = json.loads(Path(path).read_text())
    if not isinstance(payload, dict):
        raise ValueError('LimiX manifest must be a mapping')
    payload.pop('source_root', None)
    return payload


def _validate_config_transition(old, new):
    previous, current = normalize_config(old), normalize_config(new)
    validate_config(previous)
    validate_config(current)
    old_prior = previous.get('conditional_events')
    new_prior = current.get('conditional_events')
    if (not isinstance(old_prior, dict) or old_prior.get('version') != 'conditional_v2'
            or old_prior.get('global_hold') is not None or old_prior.get('family') is not None
            or old_prior.get('sampling') != 'stratified'):
        raise ValueError('Prior stage requires the original mixed conditional v2 prior')
    expected_prior = deepcopy(old_prior)
    expected_prior['global_hold'] = {**deepcopy(DEFAULT_GLOBAL_HOLD), 'enabled': True}
    expected_prior = validate_v2_config(expected_prior)
    if new_prior != expected_prior:
        raise ValueError('Only the requested global hold [4,64] prior extension is allowed')
    current['conditional_events'] = deepcopy(old_prior)
    old_panel = previous['validation'].get('conditional_v2_panel')
    new_panel = current['validation'].get('conditional_v2_panel')
    if old_panel is not None:
        if old_panel != old_prior or new_panel != expected_prior:
            raise ValueError('Only a panel matching the prior may transition with it')
        current['validation']['conditional_v2_panel'] = deepcopy(old_panel)
    elif new_panel is not None:
        raise ValueError('A new conditional panel override is not an allowed prior change')
    for key in ('device', 'target_devices'):
        current['run'][key] = deepcopy(previous['run'].get(key))
    # Extending an update budget and changing device placement are ordinary
    # permitted execution changes; all gradient and architecture settings stay.
    current['training']['max_updates'] = previous['training']['max_updates']
    if current['backbone'].get('manifest') != previous['backbone'].get('manifest'):
        if (current['backbone']['name'] != 'limix'
                or _manifest_without_source_root(current['backbone']['manifest'])
                != _manifest_without_source_root(previous['backbone']['manifest'])):
            raise ValueError('Source relocation changed the pretrained LimiX manifest')
        current['backbone']['manifest'] = previous['backbone']['manifest']
    prior_study = previous.get('conditional_study')
    new_study = current.get('conditional_study')
    if isinstance(prior_study, dict) and isinstance(new_study, dict):
        if new_study.get('source_sha256') != prior_study.get('source_sha256'):
            _sha256(new_study.get('source_sha256'), 'New source_sha256')
            new_study['source_sha256'] = prior_study.get('source_sha256')
    if current != previous:
        raise ValueError('Prior stage changes unrelated training/config settings')
    return normalize_config(new)


def prepare_global_hold_stage(saved, new_cfg, new_identity, parent_sha256,
                              manifest_path):
    """Return a validated transition checkpoint, preserving training state.

    ``new_identity`` is obtained from the newly generated immutable validation
    panel.  The caller must archive the parent before publishing this result.
    No parent field or tensor is modified.
    """
    _sha256(parent_sha256, 'Parent checkpoint SHA256')
    if not isinstance(manifest_path, (str, Path)) or not str(manifest_path):
        raise ValueError('An archive transition manifest path is required')
    cfg = _validate_config_transition(saved['config'], new_cfg)
    update = saved['global_update']
    if (type(update) is not int or update < 0
            or saved.get('step') != update
            or cfg['training']['max_updates'] <= update):
        raise ValueError('Transition needs a committed update below max_updates')
    if cfg['validation']['mode'] == 'none':
        raise ValueError('Prior stage requires new-panel baseline validation')
    if set(new_identity) != set(IDENTITY_KEYS):
        raise ValueError('Unexpected or missing corpus/validation identity fields')
    for key in IDENTITY_KEYS:
        if key != 'fixed_validation_sha256' and new_identity[key] != saved.get(key):
            raise ValueError(f'Prior stage changed corpus/schema identity: {key}')
    new_digest = _sha256(new_identity['fixed_validation_sha256'], 'New validation SHA256')
    if new_digest == saved.get('fixed_validation_sha256'):
        raise ValueError('The added event requires a new immutable validation panel')
    converted = deepcopy(saved)
    record = dict(kind=KIND, global_update=update, parent_sha256=parent_sha256,
        parent_fixed_validation_sha256=saved.get('fixed_validation_sha256'),
        new_fixed_validation_sha256=new_digest,
        stage_start_total_episodes=saved['throughput']['episodes'],
        conditional_events=deepcopy(cfg['conditional_events']),
        requires_validation_before_training=True,
        manifest_path=str(Path(manifest_path).resolve()),
        preserved=['model', 'optimizer', 'scheduler', 'global_update', 'rng',
                   'source_sampler', 'cumulative_throughput', 'pairing_lineage'],
        reset=['stage_event_statistics', 'stage_quota_cursor', 'checkpoint_selection'])
    converted['config'] = cfg
    converted.update(deepcopy(new_identity))
    converted['selection'] = SelectionController(
        cfg['training']['early_stopping'], True).state
    converted['throughput']['event_statistics'] = dict(
        episodes=0, families={}, counts={}, full_flat_channels=0, channels=0)
    converted['provenance'].setdefault('execution_transitions', []).append(record)
    converted['provenance'].setdefault('conditional_prior', {})['config'] = deepcopy(
        cfg['conditional_events'])
    converted['stop_reason'] = 'pending_prior_stage_validation'
    return converted


def pending_prior_stage_validation(saved, cfg=None, identity=None):
    """Validate the durable latest prior-stage record and return its pending flag.

    A pending record may survive an interrupted baseline validation, but may
    never survive an optimizer update or a change to its declared panel/prior.
    """
    records = saved.get('provenance', {}).get('execution_transitions', [])
    if not isinstance(records, list) or any(not isinstance(item, dict) for item in records):
        raise ValueError('Malformed execution transition records')
    records = [item for item in records if item.get('kind') == KIND]
    if not records:
        return False
    record = records[-1]
    flag = record.get('requires_validation_before_training')
    if type(flag) is not bool:
        raise ValueError('Prior stage is missing its durable validation marker')
    cfg = normalize_config(saved['config'] if cfg is None else cfg)
    identity = saved if identity is None else identity
    expected_extension = {**DEFAULT_GLOBAL_HOLD, 'enabled': True}
    if cfg.get('conditional_events', {}).get('global_hold') != expected_extension:
        raise ValueError('Prior stage marker requires the declared global hold extension')
    _sha256(record.get('parent_sha256'), 'Prior stage parent SHA256')
    _sha256(record.get('new_fixed_validation_sha256'), 'Prior stage validation SHA256')
    if (record.get('conditional_events') != cfg.get('conditional_events')
            or record.get('new_fixed_validation_sha256') != identity.get('fixed_validation_sha256')
            or not record.get('manifest_path')):
        raise ValueError('Prior stage record does not match the resumed prior/panel')
    stage_update = record.get('global_update')
    if type(stage_update) is not int or stage_update > saved['global_update']:
        raise ValueError('Prior stage update is invalid')
    if flag:
        selection = saved.get('selection', {})
        if (saved['global_update'] != stage_update
                or selection.get('best_metric') is not None
                or selection.get('last_validation_update') is not None
                or selection.get('validation_count') != 0
                or saved['throughput'].get('episodes') != record.get('stage_start_total_episodes')
                or saved['throughput'].get('event_statistics', {}).get('episodes') != 0):
            raise ValueError('Pending prior stage already advanced or selected a checkpoint')
    return flag
