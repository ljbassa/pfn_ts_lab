"""Fresh, all-channel synthetic training with exact optimizer-update semantics."""
from copy import deepcopy
from contextlib import ExitStack
from pathlib import Path
import csv
import hashlib
import json
import math
import os
import shutil
import tempfile
import time
import torch

from . import SUITE, PROTOCOL_VERSION
from .config import normalize_config, validate_config
from . import checkpoints
from .corpus import CorpusBank, ExhaustiveSampler, FixedValidation, validate_disjoint
from .mixed import MixedChannelSampler, MixedFixedValidation
from .lengths import LengthMixtureSampler, LengthFixedValidation, resolve_length_pairs
from .optimization import full_target_backward, profile_full_update
from .schedules import restore_scheduler
from .validation import evaluate_validation, SelectionController, real_validation_identity
from .prior_stage import pending_prior_stage_validation, KIND as PRIOR_STAGE_KIND
from ..backbones.registry import NATIVE_PFNS
from ..data.calendar import DEFAULT_CALENDAR_START, synthetic_time_features
from ..data.continuous_calendar import calendar_phases, pseudo_timestamps, assemble14
from ..modules.time import time_feature_dim
from ..data.episodes import ForecastInputs, EpisodeBatch
from ..engine.checkpoints import capture_rng, restore_rng, cpu_state
from ..engine.repro import atomic_json, seed_all, state_digest, environment_info, gradient_summary
from ..model import TemporalPFN


def _config(config, run=None, device=None):
    cfg = normalize_config(config)
    cfg.setdefault('strict_synthetic', True)
    if run is not None:
        cfg['run']['output_dir'] = str(Path(run))
    if device is not None:
        cfg['run']['device'] = str(device)
    validate_config(cfg)
    return cfg


def _banks(cfg, run):
    # Post-training validation can load checkpoints predating length mixtures.
    cfg = normalize_config(cfg)
    allow_smoke = cfg.get('profile_name') == 'debug_smoke' and cfg.get('debug_smoke', False)
    d, v = cfg['data'], cfg['validation']
    apollo = (cfg.get('prior') or {}).get('name') == 'apollopfn_like'
    chronos = (cfg.get('prior') or {}).get('name') == 'chronos2_style'
    calendar_start = d.get('calendar_start', DEFAULT_CALENDAR_START)
    time_mode = cfg['module'].get('time_feature_mode', 'relative')
    panel_options = v.get('event_panel') or {}
    panel_enabled = bool(panel_options.get('enabled', False))
    conditional = cfg.get('conditional_events')
    conditional_v2 = conditional is not None and conditional.get('version') == 'conditional_v2'
    narrow_shift = cfg.get('narrow_shift') or {}
    narrow_enabled = bool(narrow_shift.get('enabled', False))
    calendar_coherent = cfg.get('calendar_coherent') or {}
    calendar_enabled = bool(calendar_coherent.get('enabled', False))
    panel_v2_override = v.get('conditional_v2_panel')
    bank_type = CorpusBank
    if apollo:
        from .apollopfn_corpus import ApolloPFNCorpusBank
        bank_type = ApolloPFNCorpusBank
    if chronos:
        from .chronos2_corpus import Chronos2StyleCorpusBank
        bank_type = Chronos2StyleCorpusBank
    if conditional is not None:
        from .conditional_corpus import ConditionalCorpusBank
        bank_type = ConditionalCorpusBank
        if conditional_v2:
            from .conditional_v2_corpus import ConditionalV2CorpusBank
            bank_type = ConditionalV2CorpusBank
            if narrow_enabled:
                from .narrow_shift import NarrowWitnessedShiftCorpusBank
                bank_type = NarrowWitnessedShiftCorpusBank
    if calendar_enabled:
        from .calendar_coherent import CalendarCoherentCorpusBank
        bank_type = CalendarCoherentCorpusBank
    train_event_args = {'events': cfg.get('events')} if cfg.get('events') else {}
    if apollo:
        train_event_args = dict(prior=cfg['prior'], split='train',
            diagnostics_path=run / 'prior_diagnostics' / 'train_systems.jsonl')
    if chronos:
        train_event_args = dict(prior=cfg['prior'], split='train', step_hours=d['time_step_hours'],
            diagnostics_path=run / 'prior_diagnostics' / 'train_systems.jsonl')
    if conditional is not None:
        train_event_args['conditional_events'] = conditional
    if narrow_enabled:
        train_event_args['narrow_shift'] = narrow_shift
    if calendar_enabled:
        train_event_args['calendar_coherent'] = calendar_coherent
    train_bank_type = bank_type
    if (cfg.get('training_target_projection') or {}).get('enabled'):
        from .conditional_mean_targets import (CalendarARConditionalMeanTargetBank,
            validate_projection_compatibility)
        validate_projection_compatibility(cfg)
        train_bank_type = CalendarARConditionalMeanTargetBank
        train_event_args['training_target_projection'] = cfg['training_target_projection']
    train_bank = train_bank_type(d['train_corpus'], strict=True, allow_smoke=allow_smoke,
                            calendar_start=calendar_start, time_feature_mode=time_mode,
                            calendar_shift=d.get('calendar_shift'), **train_event_args)
    if train_bank.manifest['purpose'] != 'train':
        raise ValueError('A validation corpus cannot serve as training data')
    if not allow_smoke and train_bank.manifest['usage_profile'] != 'full':
        raise ValueError('Full training requires a full training corpus, not a small validation/smoke bank')
    pairs = resolve_length_pairs(d)
    required_length = max(L + H for L, H in pairs)
    if train_bank.channels != d['channels']:
        raise ValueError('Training corpus must contain all configured channels')
    if train_bank.length < required_length:
        raise ValueError(f'Training corpus length={train_bank.length} is too short for length pairs '
                         f'{pairs}; need at least {required_length} frames. '
                         'Choose a longer corpus or shorter context/horizon pairs.')
    if train_bank.schema['step_hours'] != d['time_step_hours']:
        raise ValueError('Generator-to-TimeFeatures time mapping changed')
    fixed = None
    val_bank = None
    if v['mode'] in ('synthetic', 'both'):
        panel_event_config = None
        if panel_enabled:
            panel_event_config = deepcopy(cfg.get('events') or {})
            panel_event_config.update(enabled=True, seed=int(panel_options.get('seed', 910101)))
        val_kwargs = {'events': panel_event_config} if panel_enabled else {}
        if apollo:
            val_kwargs = dict(prior=cfg['prior'], split='validation',
                diagnostics_path=run / 'prior_diagnostics' / 'validation_systems.jsonl')
        if chronos:
            val_kwargs = dict(prior=cfg['prior'], split='validation', step_hours=d['time_step_hours'],
                diagnostics_path=run / 'prior_diagnostics' / 'validation_systems.jsonl')
        if calendar_enabled:
            val_kwargs['calendar_coherent'] = calendar_coherent
        if conditional is not None:
            # All controls select checkpoints on one identical conditional panel.
            # Its seed/method do not depend on the training event mode.
            panel_event_config = deepcopy(conditional)
            panel_event_config.update(event_mode='conditional_v2' if conditional_v2 else 'conditional', seed=int(panel_options.get('seed', 910101)))
            if conditional_v2:
                panel_event_config.update(split='holdout', normal_carrier=True)
            val_kwargs = {'conditional_events': panel_event_config}
            if narrow_enabled:
                val_kwargs['narrow_shift'] = dict(narrow_shift, render_mode='event')
        val_bank_type = bank_type
        if panel_v2_override is not None:
            from .conditional_v2 import validate_v2_config
            from .conditional_v2_corpus import ConditionalV2CorpusBank
            panel_event_config = validate_v2_config(panel_v2_override)
            panel_event_config.update(split='holdout',normal_carrier=True,
                seed=int(panel_options.get('seed',910101)))
            val_kwargs = {'conditional_events':panel_event_config}
            val_bank_type = ConditionalV2CorpusBank
        val_bank = val_bank_type(d['validation_corpus'], strict=True, allow_smoke=allow_smoke,
                              calendar_start=calendar_start, time_feature_mode=time_mode,
                              calendar_shift=d.get('calendar_shift'),
                              **val_kwargs)
        if apollo:
            from .apollopfn_corpus import validate_disjoint as validate_apollo_disjoint
            validate_apollo_disjoint(train_bank, val_bank)
        elif chronos:
            from .chronos2_corpus import validate_disjoint as validate_chronos_disjoint
            validate_chronos_disjoint(train_bank, val_bank)
        else:
            validate_disjoint(train_bank, val_bank)
        if val_bank.channels != d['channels'] or val_bank.schema['step_hours'] != d['time_step_hours']:
            raise ValueError('Synthetic validation schema/time mapping must match the training profile')
        if val_bank.length < required_length:
            raise ValueError(f'Validation corpus length={val_bank.length} is too short; '
                             f'need at least {required_length} frames for length pairs {pairs}')
        path = Path(v.get('episodes_path') or (run / 'validation_episodes.json'))
        base_path = path.with_name(path.stem + '.base' + path.suffix) if panel_enabled or calendar_enabled else path
        mixture = {'channel_mix': d['channel_mix']} if d.get('channel_mix') else {}
        if d['length_mode'] != 'fixed':
            fixed = LengthFixedValidation.create(val_bank, base_path, pairs,
                        v['num_episodes'], v['fixed_seed'],
                        stride=d['crop_stride'], noise=v['noise'], **mixture)
        else:
            fixed_type = MixedFixedValidation if d.get('channel_mix') else FixedValidation
            fixed = fixed_type.create(val_bank, base_path, d['lookback'], d['horizon'],
                                      v['num_episodes'], v['fixed_seed'],
                                      stride=d['crop_stride'], noise=v['noise'], **mixture)
        if panel_enabled:
            if conditional is not None or panel_v2_override is not None:
                from .conditional_validation import FixedConditionalPanel
                if conditional_v2 or panel_v2_override is not None:
                    from .conditional_v2_validation import FixedConditionalV2Panel
                    FixedConditionalPanel = FixedConditionalV2Panel
                if cfg.get('episode_parallel'):
                    from .conditional_v2_validation import FixedEpisodePriorPanel
                    raw_bank = CorpusBank(d['validation_corpus'], verify=False, strict=True,
                        calendar_start=calendar_start, time_feature_mode=time_mode,
                        calendar_shift=d.get('calendar_shift'))
                    fixed = FixedEpisodePriorPanel.create(val_bank, fixed, path, panel_event_config, raw_bank)
                else:
                    fixed = FixedConditionalPanel.create(val_bank, fixed, path, panel_event_config)
            else:
                from .event_validation import FixedEventPanel
                fixed = FixedEventPanel.create(val_bank, fixed, path, panel_event_config)
        if calendar_enabled:
            from .calendar_coherent import FixedCalendarCoherentPanel
            fixed = FixedCalendarCoherentPanel.create(val_bank, fixed, path)
    identity = dict(train_corpus_sha256=train_bank.digest,
                    validation_corpus_sha256=val_bank.digest if val_bank else None,
                    fixed_validation_sha256=fixed.digest if fixed else None,
                    training_schema=dict(channels=d['channels'], lookback=d['lookback'],
                                         horizon=d['horizon'], time_step_hours=d['time_step_hours']))
    if apollo or chronos:
        identity['training_schema']['prior'] = deepcopy(train_bank.schema['prior'])
    if chronos:
        identity['training_schema'].update(target_mode='all_channels', known_future_channels=[])
    if time_mode in ('running_calendar', 'continuous_calendar14'):
        identity['training_schema'].update(time_feature_mode=time_mode,
                                          time_feature_count=time_feature_dim(cfg['module']),
                                          calendar_start=calendar_start)
    if d.get('channel_mix'):
        identity['training_schema'].update(source_channels=d['channels'], channel_mix=d['channel_mix'],
                                          channel_sampling='random subsets without replacement per episode',
                                          loss_weighting='equal channel-count groups; equal episodes within each group')
    if d['length_mode'] != 'fixed':
        identity['training_schema'].update(length_mode=d['length_mode'],
                                          length_pairs=[list(pair) for pair in pairs],
                                          loss_weighting='equal length pairs over shuffled microbatch cycles; '
                                                         'mean context-normalized MSE per microbatch')
    if d.get('shape_schedule', 'independent') != 'independent':
        identity['training_schema']['shape_schedule'] = d['shape_schedule']
    if train_bank.calendar_shift_identity is not None:
        identity['training_schema']['calendar_shift'] = deepcopy(train_bank.calendar_shift_identity)
    if calendar_enabled:
        identity['training_schema']['calendar_coherent'] = deepcopy(train_bank.schema['calendar_coherent'])
    if (cfg.get('training_target_projection') or {}).get('enabled'):
        identity['training_schema']['training_target_projection'] = deepcopy(train_bank.schema['training_target_projection'])
    if v['mode'] in ('real', 'both'):
        real_manifest, real_digest = real_validation_identity(cfg)
        identity.update(real_validation_manifest=real_manifest, real_validation_sha256=real_digest)
    else:
        identity.update(real_validation_manifest={}, real_validation_sha256=None)
    return train_bank, val_bank, fixed, identity


def _provenance(cfg, train_bank, val_bank):
    v = cfg['validation']
    real = list(v['real_datasets']) if v['mode'] in ('real', 'both') else []
    provenance = dict(strict_synthetic=cfg['strict_synthetic'],
                fresh_random_feature_initialization=True,
                real_gradient_exposure=[],
                real_selection_exposure=real if v['selection_source'] == 'real' else [],
                real_monitoring_exposure=real,
                architecture_search_disclosure=cfg.get('architecture_search_disclosure', 'Unspecified'),
                pretrained_pfn_pretraining=dict(manifest=cfg['backbone'].get('manifest'),
                                                corpus_overlap_independently_verified=False),
                synthetic_gradient_origin=train_bank.manifest['origin'],
                synthetic_gradient_manifest=deepcopy(train_bank.manifest),
                synthetic_selection_manifest=deepcopy(val_bank.manifest) if val_bank else None,
                selection_source=v['selection_source'] if v['mode'] != 'none' else None,
                early_stopping_metric=v['selection_source'] if cfg['training']['early_stopping']['enabled'] else None,
                lr_adaptation_metric=None,
                timepfn_prior_used=True, complete_timepfn_training_reproduction=False,
                debug_only=cfg.get('debug_smoke', False))
    if (cfg.get('prior') or {}).get('name') == 'apollopfn_like':
        provenance.update(timepfn_prior_used=False, apollopfn_like_prior=deepcopy(train_bank.manifest),
            original_timepfn_corpus_files_unchanged=True,
            original_timepfn_trajectories_used_for_this_run=False,
            generator_metadata_given_to_model=False,
            trajectory_diagnostics='prior_diagnostics/{train,validation}_{systems,episodes}.jsonl')
    if (cfg.get('prior') or {}).get('name') == 'chronos2_style':
        provenance.update(timepfn_prior_used=False, chronos2_style_prior=deepcopy(train_bank.manifest),
            original_timepfn_and_apollo_corpus_files_unchanged=True,
            official_chronos2_distribution_reproduction=False,
            generator_metadata_given_to_model=False, target_mode='all_channels', known_future_channels=[],
            trajectory_diagnostics='prior_diagnostics/{train,validation}_{systems,episodes}.jsonl')
    if cfg['module'].get('time_feature_mode', 'relative') in ('running_calendar', 'continuous_calendar14'):
        provenance['synthetic_calendar'] = dict(
            calendar_start=cfg['data'].get('calendar_start', DEFAULT_CALENDAR_START),
            running_index_origin='full synthetic trajectory, preserved across crops',
            elapsed_time_unit='hours')
        if cfg['module'].get('time_feature_mode') == 'continuous_calendar14':
            provenance['synthetic_calendar'].update(
                running_index_origin='current context/query window; min-max normalized',
                running_time_normalization='combined observed and known query times, never target values')
        if train_bank.calendar_shift_identity is not None:
            provenance['synthetic_calendar'].update(
                episode_calendar_shift=deepcopy(train_bank.calendar_shift_identity),
                target_values_and_generation_unchanged=True,
                calendar_conditioned_target_generation=False)
    if cfg.get('conditional_events') is not None:
        provenance['conditional_prior'] = dict(config=deepcopy(cfg['conditional_events']),
            base_storage_unchanged=True, accepted_base_selection='bounded rejection within requested regime',
            control_selection='off/legacy_random/conditional share candidate selection and full-trajectory noise',
            sampler_exposure_scope='requested source windows; actual accepted base lineage is in pairing/event audit')
        if cfg['conditional_events'].get('version') == 'conditional_v2':
            provenance['conditional_prior'].update(
                accepted_base_selection='bounded post-generation forecast strata, within requested regime',
                control_selection='v2 and randomization-only share system draws; v1 retains its separate distribution',
                system_scope='one fixed mechanism per regime/system_index/visible channel group',
                split_policy=cfg['conditional_events']['split_policy'])
    if (cfg.get('narrow_shift') or {}).get('enabled'):
        provenance['narrow_shift_study'] = dict(config=deepcopy(cfg['narrow_shift']),
            scope='separate opt-in fixed96/C7 witnessed permanent-shift experiment',
            sampling='oracle admits observed-past witnesses and observed causes for future shifts',
            future_state_used_for_admission_and_metrics_only=True,
            oracle_metadata_given_to_model=False, broad_prior_unchanged=True,
            validation_render_mode='event for both event and carrier-only training arms')
    if (cfg.get('calendar_coherent') or {}).get('enabled'):
        provenance['calendar_coherent_prior'] = deepcopy(train_bank.schema['calendar_coherent'])
        provenance['calendar_coherent_prior'].update(
            base_storage_unchanged=True, original_stratum_bit_exact=True,
            gradient_targets='separate original GP and calendar-coherent synthetic views',
            parameters_or_scale_fit_from_future_targets=False)
        provenance['synthetic_calendar'].update(target_values_and_generation_unchanged=False,
            calendar_conditioned_target_generation=True)
    if (cfg.get('training_target_projection') or {}).get('enabled'):
        provenance['training_target_projection'] = deepcopy(train_bank.schema['training_target_projection'])
        provenance['training_target_projection'].update(
            future_AR_innovations_integrated_out=True,
            latent_phi_and_context_end_AR_state_used_for_labels_only=True,
            raw_expected_MSE_gradient_preserved_at_fixed_theta=True,
            clipping_and_Adam_expected_update_preservation_claimed=False,
            sampled_synthetic_validation_unchanged=True)
    return provenance


def _resume_config(cfg, allow_lr_change=False, retune_task_chunks=False):
    c = normalize_config(cfg)
    c['training'].pop('max_updates')
    if retune_task_chunks:
        c['training'].pop('target_chunk_size')
        c['backbone'].pop('task_chunk_size')
    if allow_lr_change:
        c['training'].pop('lr')
        c['training'].pop('scheduler')
    elif c['training']['scheduler']['name'] == 'none':
        # Old checkpoints contain only {"name": "none"}.
        c['training']['scheduler'] = {'name': 'none'}
    c['run'].pop('device', None)
    c['run'].pop('target_devices', None)
    c['run']['output_dir'] = str(Path(c['run']['output_dir']).resolve())
    return c


def _task_chunk_transition(saved, cfg):
    """Limit opt-in execution changes to the deterministic, frozen native PFN."""
    if (cfg['backbone']['name'] != 'limix' or cfg['policy']['mode'] != 'frozen'
            or cfg['module']['dropout'] != 0):
        raise ValueError('--retune-task-chunks requires frozen native LimiX and module.dropout=0')
    previous = dict(target_chunk_size=saved['config']['training']['target_chunk_size'],
                    task_chunk_size=saved['config']['backbone']['task_chunk_size'])
    current = dict(target_chunk_size=cfg['training']['target_chunk_size'],
                   task_chunk_size=cfg['backbone']['task_chunk_size'])
    if previous == current:
        raise ValueError('--retune-task-chunks requires an actual task chunk size change')
    if any(type(value) is not int or not 1 <= value <= min(L for L, _ in resolve_length_pairs(cfg['data']))
           for value in current.values()):
        raise ValueError('Retuned task chunk sizes must be positive integers no larger than lookback')
    return dict(kind='task_chunks', global_update=saved['global_update'],
                previous=previous, current=current,
                numerical_equivalence='same targets and mean loss; FP32 rounding may differ')


def _validate_task_chunk_model(model):
    from ..backbones.limix import LimiXBackbone
    if (type(model.backbone) is not LimiXBackbone
            or any(parameter.requires_grad for parameter in model.backbone.parameters())):
        raise ValueError('--retune-task-chunks requires the frozen native LimiX adapter')


def _archive_execution_transition(run, update, record):
    """Atomically preserve the checkpoint/config before changing task batching."""
    parent = run / 'execution_transitions'
    destination = parent / f'update_{update:07d}'
    sequence = 1
    while destination.exists():
        if json.loads((destination / 'transition.json').read_text()) == record:
            return
        # A failed first update may require smaller chunks at the same update.
        # Keep every prior snapshot, while retries of the same record stay idempotent.
        sequence += 1
        destination = parent / f'update_{update:07d}_{sequence:02d}'
    parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.transition-', dir=parent))
    try:
        for name in ('last.pt', 'best.pt', 'config.json', 'protocol.json',
                     'training_summary.json', 'history.csv'):
            if (run / name).is_file():
                shutil.copy2(run / name, temporary / name)
        atomic_json(temporary / 'transition.json', record)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def _archive_schedule_transition(run, update, record):
    """Keep the pre-decay model and results before extending this same run."""
    parent = run / 'schedule_transitions'
    destination = parent / f'update_{update:07d}'
    if destination.exists():
        if json.loads((destination / 'transition.json').read_text()) != record:
            raise ValueError(f'A different LR transition is already archived at {destination}')
        return
    parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.transition-', dir=parent))
    try:
        for name in ('last.pt', 'best.pt', 'config.json', 'protocol.json',
                     'training_summary.json', 'history.csv'):
            if (run / name).is_file():
                shutil.copy2(run / name, temporary / name)
        atomic_json(temporary / 'transition.json', record)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def _upgrade_history(history, fields, *, resume_update=None):
    """Align history with the checkpoint, preserving any uncommitted rows."""
    with history.open(newline='') as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames
        if header not in (fields, [key for key in fields if key not in ('lr', 'next_lr')]):
            raise ValueError('Unexpected training history header; cannot safely append')
        rows = list(reader)
    retained = rows if resume_update is None else [
        row for row in rows if int(row['global_update']) <= resume_update]
    if len(retained) != len(rows):
        # A process may stop after logging an update but before saving last.pt.
        # Keep the exact original file before replaying those updates on resume.
        archives = history.parent / 'history_archives'
        archives.mkdir(exist_ok=True)
        descriptor, backup = tempfile.mkstemp(
            prefix=f'before_resume_{resume_update:07d}_', suffix='.csv', dir=archives)
        os.close(descriptor)
        try:
            shutil.copy2(history, backup)
        except BaseException:
            Path(backup).unlink(missing_ok=True)
            raise
    elif header == fields:
        return
    temporary = history.with_suffix('.csv.tmp')
    try:
        with temporary.open('w', newline='') as output:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            writer.writerows(retained)
        os.replace(temporary, history)
    finally:
        temporary.unlink(missing_ok=True)


def train(config, run, resume=None, max_runtime_hours=None, *,
          start_cosine_decay=False, cosine_min_lr=None, init_from=None, load_parts='both',
          initialize_only=False, retune_task_chunks=False):
    invocation_started = time.perf_counter()
    if initialize_only and (resume is not None or init_from is None):
        raise ValueError('initialize_only requires --init-from in a new run, without --resume')
    if max_runtime_hours is not None and (
            not math.isfinite(max_runtime_hours) or max_runtime_hours <= 0):
        raise ValueError('max_runtime_hours must be finite and positive')
    budget_seconds = None if max_runtime_hours is None else max_runtime_hours * 3600.0
    if start_cosine_decay and resume is None:
        raise ValueError('--start-cosine-decay requires --resume')
    if retune_task_chunks and resume is None:
        raise ValueError('--retune-task-chunks requires --resume')
    if cosine_min_lr is not None and not start_cosine_decay:
        raise ValueError('--cosine-min-lr requires --start-cosine-decay')
    cfg = _config(config, run)
    if cfg.get('episode_parallel'):
        raise ValueError('Launch this episode-parallel config with scripts/train_episode_parallel.py under torchrun')
    run = Path(run)
    if resume is not None and init_from is not None:
        raise ValueError('--resume and --init-from are mutually exclusive')
    if load_parts not in ('both', 'features', 'backbone'):
        raise ValueError('load_parts must be both, features or backbone')
    if init_from is None and load_parts != 'both':
        raise ValueError('--load-parts requires --init-from')
    if resume is None and run.exists() and any(run.iterdir()):
        raise FileExistsError(f'Use a new run or explicitly resume last.pt: {run}')
    parent = checkpoints.read_initialization(init_from) if init_from is not None else None
    if parent is not None and cfg['strict_synthetic']:
        if parent.get('fresh_suite') != SUITE or any(parent.get('provenance', {}).get(k) for k in
                ('real_gradient_exposure', 'real_selection_exposure', 'real_monitoring_exposure')):
            raise ValueError('Strict synthetic initialization cannot inherit real-data exposure; '
                             'set strict_synthetic=false explicitly for a real-trained parent')
    saved = None
    transition = None
    chunk_transition = None
    pending_prior_stage = False
    if resume is not None:
        if Path(resume).resolve().parent != run.resolve() or Path(resume).name != 'last.pt':
            raise ValueError('Resume only last.pt in the SAME run directory')
        saved = checkpoints.read(resume)
        if cfg['strict_synthetic'] and any(saved['provenance'].get(k) for k in
                ('real_gradient_exposure', 'real_selection_exposure', 'real_monitoring_exposure')):
            raise ValueError('Strict resume cannot inherit real exposure')
        if start_cosine_decay:
            if saved['config']['training'].get('scheduler', {}).get('name', 'none') != 'none':
                raise ValueError('Cosine decay already started; omit --start-cosine-decay to resume')
            cfg['training']['scheduler'] = dict(
                name='cosine', start_update=saved['global_update'],
                end_update=cfg['training']['max_updates'],
                min_lr=1e-5 if cosine_min_lr is None else cosine_min_lr)
            validate_config(cfg)
            transition = dict(
                global_update=saved['global_update'],
                previous_lr=saved['config']['training']['lr'],
                lr=cfg['training']['lr'],
                previous_scheduler=deepcopy(saved['config']['training'].get('scheduler', {'name': 'none'})),
                scheduler=deepcopy(cfg['training']['scheduler']))
        if (_resume_config(saved['config'], start_cosine_decay, retune_task_chunks)
                != _resume_config(cfg, start_cosine_decay, retune_task_chunks)):
            raise ValueError('Resume changes protocol/config; only max_updates and device placement may change '
                             '(LR/scheduler additionally allowed with --start-cosine-decay; '
                             'task chunk sizes with --retune-task-chunks)')
        if retune_task_chunks:
            chunk_transition = _task_chunk_transition(saved, cfg)
        if cfg['training']['max_updates'] <= saved['global_update']:
            pending_final_validation = (
                cfg['training']['max_updates'] == saved['global_update']
                and cfg['validation']['mode'] != 'none'
                and saved['selection']['last_validation_update'] != saved['global_update'])
            if not pending_final_validation:
                raise ValueError('max_updates must exceed the last completed optimizer update')
        for name in ('initial.pt', 'config.json', 'history.csv'):
            if not (run / name).is_file():
                raise FileNotFoundError(f'Missing same-run artifact: {name}')
        pending_prior_stage = pending_prior_stage_validation(saved, cfg)
        if (cfg['validation']['mode'] != 'none' and not (run / 'best.pt').exists()
                and not pending_prior_stage):
            raise FileNotFoundError('Missing validation-selected best.pt')
    # Guards run before any corpus/model or real-loader construction.
    train_bank, val_bank, fixed, identity = _banks(cfg, run)
    if saved:
        for key, value in identity.items():
            if saved.get(key) != value:
                raise ValueError(f'Resume changed corpus/validation/schema identity: {key}')
        pending_prior_stage_validation(saved, cfg, identity)
    seed_all(cfg['run']['seed'], cfg['run']['deterministic'])
    model = TemporalPFN(cfg).to(cfg['run']['device'])
    print(json.dumps(dict(event='temporal_attention_config',
        temporal_rope=cfg['module']['temporal_rope'],
        temporal_rope_base=cfg['module']['temporal_rope_base'],
        temporal_rope_positions='context token indices 0..L-1 shared across columns',
        temporal_time_embedding=cfg['module']['temporal_time_embedding'],
        time_feature_mode=cfg['module'].get('time_feature_mode', 'relative'),
        cross_attention_time_query=True, pfn_time_features=True,
        initialization='resume' if saved else 'init_from' if parent else 'fresh',
        target_devices=cfg['run']['target_devices'])), flush=True)
    model._fresh_real_validation_manifest = identity['real_validation_manifest']
    if model.backbone.debug_only and not (cfg['training']['allow_debug_backbone'] and cfg.get('debug_smoke')):
        raise ValueError('debug_ridge is not a PFN; requires explicitly labeled debug_smoke')
    if saved:
        checkpoints.restore_weights(model, saved)
    elif parent is not None:
        checkpoints.restore_weights(model, parent, load_parts)
    model.train()
    if chunk_transition:
        _validate_task_chunk_model(model)
    backbone_trainable = any(p.requires_grad for p in model.backbone.parameters())
    features_trainable = any(p.requires_grad for p in model.feature_generator.parameters())
    backbone_before = state_digest(model.backbone)
    features_before = state_digest(model.feature_generator)
    groups = model.optimizer_groups()
    if not groups:
        raise ValueError('Training requires at least one trainable module')
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg['training']['weight_decay'])
    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    d, t, v = cfg['data'], cfg['training'], cfg['validation']
    pairs = resolve_length_pairs(d)
    mixture = {'channel_mix': d['channel_mix']} if d.get('channel_mix') else {}
    if d['length_mode'] != 'fixed':
        sampler = LengthMixtureSampler(train_bank, pairs, d['crop_stride'],
                          cfg['run']['seed'], d.get('independent_first_updates'),
                          shape_schedule=d.get('shape_schedule', 'independent'), **mixture)
    else:
        sampler_type = MixedChannelSampler if d.get('channel_mix') else ExhaustiveSampler
        sampler = sampler_type(train_bank, d['lookback'], d['horizon'], d['crop_stride'],
                               cfg['run']['seed'], d.get('independent_first_updates'), **mixture)
    control = SelectionController(t['early_stopping'], v['mode'] != 'none',
                                  saved['selection'] if saved else None)
    provenance = _provenance(cfg, train_bank, val_bank)
    provenance['training_policy'] = deepcopy(cfg['policy'])
    provenance['prediction_module'] = model.backbone.identity()
    if d['length_mode'] != 'fixed':
        provenance['length_mixture'] = dict(
            mode=d['length_mode'], pairs=[list(pair) for pair in pairs],
            sampling='one shape per microbatch; shuffled balanced length cycles',
            loss_weighting='mean context-normalized MSE per microbatch; accumulation mean',
            validation_episodes_per_length_and_channel=v['num_episodes'])
        if d.get('shape_schedule') == 'balanced_cartesian':
            provenance['length_mixture'].update(
                shape_schedule=d['shape_schedule'],
                sampling='one homogeneous (L,H,C) per microbatch; every L and C once per cycle; '
                         'every (L,C) once per supercycle',
                cycles_per_supercycle=len(pairs),
                validation_total_episodes=v['num_episodes'] * len(pairs) * len(d['channel_mix']))
    if d.get('channel_mix'):
        provenance['channel_mixture'] = dict(
            source_channels=d['channels'], channel_counts=d['channel_mix'],
            sampling='shuffled balanced cycles; independent random subsets per episode',
            loss_weighting='equal channel-count groups; mean normalized MSE within each group',
            validation_episodes_per_channel_count=v['num_episodes'],
            source_corpus_rows_capped=False)
    if saved:
        for key in ('initialization', 'ancestry', 'fresh_random_feature_initialization',
                    'real_gradient_exposure', 'real_selection_exposure', 'real_monitoring_exposure',
                    'execution_transitions'):
            if key in saved['provenance']:
                provenance[key] = deepcopy(saved['provenance'][key])
    elif parent is not None:
        record = dict(path=str(Path(init_from).resolve()), sha256=parent['_initialization_sha256'],
                      load_parts=load_parts, source_update=parent.get('global_update', parent.get('step')),
                      source_suite=parent.get('fresh_suite', parent.get('suite_format', 'legacy')))
        provenance['initialization'] = record
        provenance['ancestry'] = deepcopy(parent.get('ancestry', [])) + [record]
        provenance['fresh_random_feature_initialization'] = load_parts == 'backbone'
        inherited = parent.get('provenance', {})
        for key in ('real_gradient_exposure', 'real_selection_exposure', 'real_monitoring_exposure'):
            previous = inherited.get(key, [])
            if parent.get('fresh_suite') != SUITE:
                previous = previous or list(parent.get('source_manifests', {})) or ['legacy_real_checkpoint']
            provenance[key] = list(dict.fromkeys([*previous, *provenance[key]]))
    update = saved['global_update'] if saved else 0
    totals = deepcopy(saved['throughput']) if saved else dict(
        optimizer_updates=0, microbatches=0, episodes=0, target_tasks=0,
        forecast_values=0, peak_gpu_memory_bytes=0)
    if saved and train_bank.events['enabled']:
        prior_event_stats = saved['throughput'].get('event_statistics')
        if prior_event_stats is not None:
            train_bank._event_stats = {key: deepcopy(prior_event_stats[key]) for key in
                                       ('episodes', 'families', 'counts', 'full_flat_channels', 'channels')}
            if 'v2_sampling' in prior_event_stats:
                train_bank._event_stats['v2_sampling'] = deepcopy(prior_event_stats['v2_sampling'])
            if 'v2_quota_cursor' in prior_event_stats:
                train_bank._event_stats['v2_quota_cursor'] = deepcopy(prior_event_stats['v2_quota_cursor'])
    baseline_enabled = bool((cfg.get('seasonal_residual') or {}).get('enabled', False))
    baseline_stats = (deepcopy(saved['throughput'].get('baseline_statistics')) if saved else None)
    if baseline_enabled and baseline_stats is None:
        baseline_stats = dict(episodes=0, episodes_with_active_periods=0, solve_failures=0,
                              constant_residual_channels=0, residual_channels=0,
                              active_period_counts={})
    # A digest chain can be resumed without serializing a hashlib object.
    # Entries include the exact crop/noise/shape/channel selection in order.
    pairing_enabled = bool((v.get('event_panel') or {}).get('enabled', False))
    pairing = (deepcopy(saved['throughput'].get('pairing_lineage')) if saved else None)
    if pairing_enabled and pairing is None:
        pairing = dict(algorithm='sha256-chain-canonical-json-v1', episodes=0,
                       base_crop_sha256='00' * 32,
                       event_realization_sha256=('00' * 32 if train_bank.events['enabled'] else None))

    def advance_digest(previous, entry):
        payload = json.dumps(entry, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        return hashlib.sha256(bytes.fromhex(previous) + payload).hexdigest()
    previous_seconds = saved['runtime_seconds'] if saved else 0.0
    if saved:
        optimizer.load_state_dict(saved['optimizer'])
        # Historical optimizers have no initial_lr; keep the policy's base rates.
        for group, configured in zip(optimizer.param_groups, groups):
            if start_cosine_decay:
                group['initial_lr'] = configured['lr']
            else:
                group.setdefault('initial_lr', configured['lr'])
        sampler.load_state_dict(saved['sampler_state'])
        restore_rng(saved['rng'])
        if saved['provenance'].get('lr_schedule_transitions'):
            provenance['lr_schedule_transitions'] = deepcopy(saved['provenance']['lr_schedule_transitions'])
    scheduler = restore_scheduler(
        optimizer, t, update, state=saved.get('scheduler') if saved else None,
        starting=saved is None or start_cosine_decay)
    run.mkdir(parents=True, exist_ok=True)
    if chunk_transition:
        _archive_execution_transition(run, update, chunk_transition)
        provenance.setdefault('execution_transitions', []).append(chunk_transition)
    if transition:
        _archive_schedule_transition(run, update, transition)
        provenance.setdefault('lr_schedule_transitions', []).append(transition)
    fields = ['global_update', 'loss', 'grad_norm', 'selection_metric', 'best_metric',
              'best_update', 'validation_count', 'seconds', 'target_tasks', 'feature_width',
              'lr', 'next_lr']
    if d.get('channel_mix'):
        fields += ['channel_counts', 'feature_width_min', 'feature_width_max']
    if d['length_mode'] != 'fixed':
        fields += ['length_pairs', 'forecast_values']
    history = run / 'history.csv'
    if saved:
        _upgrade_history(history, fields, resume_update=update)
    atomic_json(run / 'config.json', cfg)
    atomic_json(run / 'protocol.json', dict(protocol=SUITE, version=PROTOCOL_VERSION,
                optimizer_update_definition='one successful optimizer.step after all microbatches and all targets',
                input_schema=identity['training_schema'],
                target_coverage=(f'all selected C targets per microbatch; uncapped C{d["channels"]} source corpus'
                                 if d.get('channel_mix') else 'all C targets each microbatch'),
                loss=(f"{t['loss_name']} on final context-normalized predictions; mean over all targets; accumulation mean"
                      if t.get('loss_name', 'normalized_mse') != 'normalized_mse' else
                      'balanced length cycles; each microbatch mean context-normalized MSE; accumulation mean'
                      if d['length_mode'] != 'fixed' else
                      'equal channel-count groups; each microbatch mean context-normalized MSE'
                      if d.get('channel_mix') else 'sum context-scaled squared errors / (B*H*C); accumulation mean'),
                feature_width='d_psi + C * features_per_variable; no feature clipping',
                checkpoint_selection=v['selection_source'], checkpoint_selection_metric=v['metric'], validation_mode=v['mode'],
                train_corpus_identity=identity, train_corpus_retained_entirely=train_bank.manifest.get(
                    'validation_mode') != 'holdout_from_corpus',
                target_execution=dict(devices=cfg['run']['target_devices'],
                    accumulation='original target chunk order; no worker-local reduction'),
                scheduler_policy=dict(schedule=deepcopy(t['scheduler']),
                    step_unit='completed optimizer update; optimizer LR is for the next update',
                    extension='fixed endpoints, clamp at min_lr; no implicit restart'),
                precision='fp32', provenance=provenance))
    atomic_json(run / 'environment.json', environment_info())
    started = time.perf_counter()

    def save(name, phase='trained', reason=None):
        event_report = train_bank.event_statistics() if train_bank.events['enabled'] else None
        throughput = {**totals, 'corpus_exposure': sampler.exposure_report()}
        if event_report is not None:
            throughput['event_statistics'] = event_report
        if baseline_enabled:
            throughput['baseline_statistics'] = deepcopy(baseline_stats)
        if pairing_enabled:
            throughput['pairing_lineage'] = deepcopy(pairing)
        saved_path = checkpoints.save(run / name, model, cfg, global_update=update, phase=phase,
            optimizer=optimizer, scheduler=scheduler, sampler_state=sampler.state_dict(),
            selection=control.state, corpus_identity=identity, provenance=provenance,
            throughput=throughput,
            runtime_seconds=previous_seconds + time.perf_counter() - started, stop_reason=reason)
        if event_report is not None:
            atomic_json(run / 'event_stats.json', dict(global_update=update, statistics=event_report,
                scope='actual selected model channels after the mixed-channel selection'))
        if baseline_enabled:
            atomic_json(run / 'baseline_stats.json', dict(global_update=update, statistics=baseline_stats,
                note='training microbatches only; a solver error raises and rolls back the update'))
        if pairing_enabled:
            atomic_json(run / 'pairing_lineage.json', dict(global_update=update, **pairing))
        return saved_path

    def validate():
        nonlocal pending_prior_stage
        previous_selection = deepcopy(control.state)
        previous_pending = pending_prior_stage
        stage_record = next((item for item in reversed(
            provenance.get('execution_transitions', []))
            if item.get('kind') == PRIOR_STAGE_KIND), None)
        try:
            metrics = evaluate_validation(model, cfg, fixed)
            if (cfg.get('narrow_shift') or {}).get('enabled'):
                from .narrow_shift_validation import observe_narrow_selection
                best_changed, stopped = observe_narrow_selection(control, metrics, update,
                    relative_tolerance=cfg['narrow_shift'].get('clean_relative_tolerance', .02))
            else:
                best_changed, stopped = control.observe(metrics['selection_metric'], update)
            if pending_prior_stage:
                # The best checkpoint itself must contain the committed marker.
                # Any failure below restores it before the exception handler saves.
                stage_record['requires_validation_before_training'] = False
                pending_prior_stage = False
            atomic_json(run / 'validation' / f'update_{update:07d}.json',
                        dict(global_update=update, **metrics, selection=control.state))
            if best_changed:
                save('best.pt', 'initial' if update == 0 else 'trained')
            return metrics, stopped
        except BaseException:
            control.state = previous_selection
            pending_prior_stage = previous_pending
            if previous_pending:
                stage_record['requires_validation_before_training'] = True
            raise

    if saved is None:
        if v['mode'] != 'none':
            validate()
        save('initial.pt', 'initial')
        save('last.pt', 'initial')
    elif transition or chunk_transition:
        # Persist the new stage even if this invocation stops before another update.
        save('last.pt', 'initial' if update == 0 else 'trained')
    stop_reason = 'max_updates'
    with ExitStack() as stack, history.open('a' if saved else 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if not saved:
            writer.writeheader()
            stream.flush()
        if initialize_only:
            atomic_json(run / 'status.json', dict(status='initialized', global_update=0,
                        optimizer_updates=0, test_evaluated=False,
                        next_action='evaluate initial.pt, then train --resume last.pt'))
            return run
        atomic_json(run / 'status.json', dict(status='running', global_update=update,
                                              test_evaluated=False))
        backward = lambda batch, **kwargs: full_target_backward(model, batch, **kwargs)
        if len(cfg['run']['target_devices']) > 1:
            from .parallel import TargetParallelExecutor
            executor = stack.enter_context(TargetParallelExecutor(model, cfg['run']['target_devices']))
            backward = executor.backward
        try:
            # An interrupt during validation leaves a committed optimizer update
            # but no selection result. Finish that due validation before another
            # update can change its weights; do not invent a missing loss row.
            if (saved is not None and v['mode'] != 'none'
                    and control.state['last_validation_update'] != update
                    and (pending_prior_stage or update % t['val_every'] == 0
                         or update >= t['max_updates'])):
                print(json.dumps(dict(event='resume_pending_validation',
                                      global_update=update)), flush=True)
                _, stopped = validate()
                if stopped:
                    stop_reason = 'early_stopping'
                save('last.pt', 'initial' if update == 0 else 'trained',
                     stop_reason if stopped else None)
            while update < t['max_updates'] and stop_reason != 'early_stopping':
                # Budget includes this invocation's initialization and validation.
                # Finish every accumulation microbatch before stopping at a boundary.
                if budget_seconds is not None and time.perf_counter() - invocation_started >= budget_seconds:
                    stop_reason = 'runtime_budget'
                    break
                # Retry/restart after an interrupted microbatch begins at this boundary.
                boundary_sampler = deepcopy(sampler.state_dict())
                boundary_rng = capture_rng()
                boundary_weights = cpu_state(model.feature_generator)
                boundary_backbone = cpu_state(model.backbone) if backbone_trainable else None
                boundary_optimizer = deepcopy(optimizer.state_dict())
                boundary_scheduler = deepcopy(scheduler.state_dict()) if scheduler else None
                boundary_update = update
                boundary_totals = deepcopy(totals)
                boundary_event_stats = deepcopy(train_bank._event_stats)
                boundary_baseline_stats = deepcopy(baseline_stats)
                boundary_pairing = deepcopy(pairing)
                optimizer.zero_grad(set_to_none=True)
                losses = []
                task_count = 0
                micro_count = 0
                channel_counts = []
                length_pairs = []
                forecast_values = 0
                feature_widths = []
                used_lr = optimizer.param_groups[0]['lr']
                try:
                    for _ in range(t['grad_accum_steps']):
                        batch = sampler.batch(t['batch_size'], update, noise=d['noise']).to(cfg['run']['device'])
                        B, L, C = batch.inputs.z_context.shape
                        H = batch.target.shape[1]
                        allowed_channels = d.get('channel_mix') or [d['channels']]
                        if (L, H) not in pairs or C not in allowed_channels:
                            raise ValueError('Synthetic sampler changed the full-channel training schema')
                        loss, stats = backward(batch,
                            target_chunk_size=t['target_chunk_size'], loss_divisor=t['grad_accum_steps'])
                        if pairing_enabled:
                            refs = sampler.last_refs
                            records = getattr(train_bank, 'last_event_records', [])
                            if train_bank.events['enabled'] and len(records) != len(refs):
                                raise RuntimeError('Event realization metadata is missing for a training episode')
                            for index, ref in enumerate(refs):
                                identity_ref = deepcopy(ref)
                                identity_ref.update(lookback=L, horizon=H, channels=C)
                                if cfg.get('conditional_events') is not None:
                                    metadata = records[index]['metadata']
                                    identity_ref.update(accepted_base=metadata['base_lineage_id'],
                                        clean_base_sha256=metadata['clean_base_sha256'],
                                        derived_trajectory_id=metadata['trajectory_id'])
                                pairing['base_crop_sha256'] = advance_digest(pairing['base_crop_sha256'], identity_ref)
                                if train_bank.events['enabled']:
                                    pairing['event_realization_sha256'] = advance_digest(
                                        pairing['event_realization_sha256'],
                                        dict(ref=identity_ref, event=records[index]))
                                pairing['episodes'] += 1
                        if baseline_enabled:
                            detail = getattr(model, 'last_seasonal_debug', None)
                            if detail is None:
                                raise RuntimeError('Enabled seasonal baseline did not produce training diagnostics')
                            for key in ('episodes', 'episodes_with_active_periods', 'solve_failures',
                                        'constant_residual_channels', 'residual_channels'):
                                baseline_stats[key] += int(detail[key])
                            for periods in detail['active_periods_hours']:
                                for period in periods:
                                    key = str(float(period))
                                    counts = baseline_stats['active_period_counts']
                                    counts[key] = counts.get(key, 0) + 1
                        if not math.isfinite(loss):
                            raise FloatingPointError('Nonfinite training loss')
                        losses.append(loss)
                        task_count += B * C
                        forecast_values += B * H * C
                        length_pairs.append([L, H])
                        micro_count += 1
                        channel_counts.append(C)
                        feature_widths.append(stats['feature_count'])
                    if d.get('shape_schedule') == 'balanced_cartesian':
                        cycle_size = len(pairs)
                        for start in range(0, len(length_pairs), cycle_size):
                            if (sorted(map(tuple, length_pairs[start:start + cycle_size])) != sorted(pairs)
                                    or sorted(channel_counts[start:start + cycle_size]) != sorted(d['channel_mix'])):
                                raise ValueError('Accumulation cycle must include each configured L and C exactly once')
                    elif d.get('shape_schedule') == 'balanced_cartesian_update':
                        if len(set(map(tuple, length_pairs))) != 1 or len(set(channel_counts)) != 1:
                            raise ValueError('All accumulation microbatches must use the same (L,H,C)')
                    gradients = gradient_summary(model)
                    # Some PFNs also own unused classification heads. Unused
                    # parameters are valid; every gradient that exists must be finite.
                    if not any(x['present'] for x in gradients.values()) or any(
                            x['present'] and not x['finite'] for x in gradients.values()):
                        raise FloatingPointError('Missing/nonfinite trainable-model gradients')
                    norm = float(torch.nn.utils.clip_grad_norm_(trainable_parameters,
                                        t['clip_grad_norm'], error_if_nonfinite=True))
                    optimizer.step()
                    update += 1
                    if scheduler:
                        scheduler.step(update)
                    totals['optimizer_updates'] = update
                    totals['microbatches'] += micro_count
                    totals['episodes'] += t['batch_size'] * micro_count
                    totals['target_tasks'] += task_count
                    totals['forecast_values'] += forecast_values
                except BaseException:
                    # Adam can mutate some weights/moments before a device error
                    # or interrupt. Save only a completely committed update.
                    model.feature_generator.load_state_dict(boundary_weights, strict=True)
                    if boundary_backbone is not None:
                        model.backbone.load_state_dict(boundary_backbone, strict=True)
                    optimizer.load_state_dict(boundary_optimizer)
                    if scheduler:
                        scheduler.load_state_dict(boundary_scheduler)
                    sampler.load_state_dict(boundary_sampler)
                    train_bank._event_stats = boundary_event_stats
                    baseline_stats = boundary_baseline_stats
                    pairing = boundary_pairing
                    restore_rng(boundary_rng)
                    optimizer.zero_grad(set_to_none=True)
                    update = boundary_update
                    totals = boundary_totals
                    raise
                if torch.device(cfg['run']['device']).type == 'cuda':
                    totals['peak_gpu_memory_bytes'] = max(totals['peak_gpu_memory_bytes'],
                        int(torch.cuda.max_memory_allocated(torch.device(cfg['run']['device']))))
                metrics = None
                stopped = False
                if v['mode'] != 'none' and (update % t['val_every'] == 0 or update == t['max_updates']):
                    metrics, stopped = validate()
                row = dict(global_update=update, loss=sum(losses)/len(losses), grad_norm=norm,
                    selection_metric=metrics['selection_metric'] if metrics else '',
                    best_metric=control.state['best_metric'], best_update=control.state['best_update'],
                    validation_count=control.state['validation_count'],
                    seconds=previous_seconds + time.perf_counter()-started,
                    target_tasks=task_count, feature_width=max(feature_widths),
                    lr=used_lr, next_lr=optimizer.param_groups[0]['lr'])
                if d.get('channel_mix'):
                    row.update(channel_counts=json.dumps(channel_counts),
                               feature_width_min=min(feature_widths), feature_width_max=max(feature_widths))
                if d['length_mode'] != 'fixed':
                    row.update(length_pairs=json.dumps(length_pairs), forecast_values=forecast_values)
                writer.writerow(row)
                stream.flush()
                if update % t['log_every'] == 0 or metrics or update == t['max_updates']:
                    print(json.dumps(row), flush=True)
                if update % t['save_last_every'] == 0 or metrics or stopped or update == t['max_updates']:
                    save('last.pt')
                if t.get('keep_checkpoints_every') and update % t['keep_checkpoints_every'] == 0:
                    save(f'checkpoints/update_{update:07d}.pt')
                if not backbone_trainable and state_digest(model.backbone) != backbone_before:
                    raise RuntimeError('Frozen pretrained PFN state changed')
                if not features_trainable and state_digest(model.feature_generator) != features_before:
                    raise RuntimeError('Frozen feature-generator state changed')
                if stopped:
                    stop_reason = 'early_stopping'
                    break
        except BaseException as exc:
            reason = 'interrupted' if isinstance(exc, KeyboardInterrupt) else f'fatal:{type(exc).__name__}'
            save('last.pt', 'initial' if update == 0 else 'trained', reason)
            atomic_json(run / 'status.json', dict(status=reason, global_update=update,
                                                  error=str(exc), test_evaluated=False))
            raise
    # Only an unvalidated final update is checked; normal loop already did it.
    if v['mode'] != 'none' and control.state['last_validation_update'] != update:
        # A hard timeout can interrupt this final validation. Persist the latest
        # committed accumulation boundary first; resume can finish its validation.
        save('last.pt', 'initial' if update == 0 else 'trained', stop_reason)
        validate()
    final_state = save('last.pt', 'initial' if update == 0 else 'trained', stop_reason)
    atomic_json(run / 'training_summary.json', dict(global_update=update, stop_reason=stop_reason,
        selection=control.state, validation_mode=v['mode'], provenance=provenance,
        **identity, throughput=final_state['throughput'],
        runtime_seconds=previous_seconds + time.perf_counter() - started,
        max_runtime_hours=max_runtime_hours,
        invocation_runtime_seconds=time.perf_counter() - invocation_started,
        scheduler=scheduler.state_dict() if scheduler else None,
        next_lr=optimizer.param_groups[0]['lr'],
        frozen_state_unchanged=state_digest(model.backbone) == backbone_before,
        backbone_trainable=backbone_trainable, features_trainable=features_trainable,
        feature_state_unchanged=state_digest(model.feature_generator) == features_before,
        debug_only=model.backbone.debug_only, test_evaluated=False))
    atomic_json(run / 'status.json', dict(status=stop_reason, global_update=update,
                                          test_evaluated=False))
    return run


def validate_checkpoint(path, out, device=None):
    model, saved, cfg = checkpoints.load_model(path, device)
    _, _, fixed, identity = _banks(cfg, Path(path).parent)
    for key, value in identity.items():
        if saved.get(key) != value:
            raise ValueError(f'Validation corpus/manifest identity changed: {key}')
    metrics = evaluate_validation(model, cfg, fixed)
    atomic_json(out, dict(global_update=saved['global_update'], checkpoint=str(path), **metrics))
    return metrics


def profile(config, out, device=None):
    """Measure every configured shape; fixed training retains the original report."""
    cfg = _config(config, device=device)
    if cfg['data']['length_mode'] == 'fixed':
        return _profile_pair(cfg, out, device)
    pairs = resolve_length_pairs(cfg['data'])
    reports = {}
    for L, H in pairs:
        pair_path = Path(out).with_name(f'{Path(out).stem}_{L}-{H}{Path(out).suffix}')
        reports[f'{L}-{H}'] = _profile_pair(cfg, pair_path, device, pair=(L, H))
    result = dict(status='passed' if all(r['status'] == 'passed' for r in reports.values()) else 'not_run',
                  length_mode=cfg['data']['length_mode'], lengths=reports,
                  official_corpus_generated=False, full_training_run=False)
    atomic_json(out, result)
    return result


def _profile_pair(config, out, device=None, pair=None):
    """One diagnostic optimizer update; does not generate or claim an official corpus."""
    cfg = _config(config, device=device)
    if len(cfg['run']['target_devices']) > 1:
        raise ValueError('Use scripts/benchmark_target_parallel.py for paired target-parallel profiling')
    seed_all(cfg['run']['seed'], cfg['run']['deterministic'])
    dev = torch.device(cfg['run']['device'])
    if cfg['backbone']['name'] not in NATIVE_PFNS or dev.type != 'cuda':
        raise ValueError('The profile measurement requires a native PFN on CUDA; CPU debug is separate')
    if not torch.cuda.is_available():
        result = dict(status='not_run', reason='CUDA unavailable', official_corpus_generated=False)
        atomic_json(out, result)
        return result
    B = cfg['training']['batch_size']
    L, H, C = (cfg['data'][key] for key in ('lookback', 'horizon', 'channels'))
    if pair is not None:
        L, H = pair
    model = TemporalPFN(cfg).to(dev)
    model.train()
    z = torch.randn(B, L + H, C, device=dev)
    times = torch.arange(L+H, device=dev, dtype=torch.float64)[None].expand(B, -1)*cfg['data']['time_step_hours']
    cpu_times = torch.arange(L+H, dtype=torch.float64)*cfg['data']['time_step_hours']
    calendar_start = cfg['data'].get('calendar_start', DEFAULT_CALENDAR_START)
    if cfg['module'].get('time_feature_mode', 'relative') == 'continuous_calendar14':
        time_features = assemble14(calendar_phases(pseudo_timestamps(cpu_times, calendar_start=calendar_start)),
                                   cpu_times[:L], cpu_times[L:])
    else:
        time_features = synthetic_time_features(cpu_times, calendar_start=calendar_start)
    time_features = time_features.to(dev)[None].expand(B, -1, -1)
    batch = EpisodeBatch(ForecastInputs(
        z[:, :L], times[:, :L], times[:, L:],
        time_features_context=time_features[:, :L],
        time_features_query=time_features[:, L:]), z[:, L:],
                         torch.zeros(B, device=dev, dtype=torch.long))
    optimizer = torch.optim.AdamW(model.optimizer_groups(), weight_decay=cfg['training']['weight_decay'])
    try:
        report = profile_full_update(model, batch, target_chunk_size=cfg['training']['target_chunk_size'],
                                     optimizer=optimizer, grad_clip=cfg['training']['clip_grad_norm'],
                                     require_full_profile=(cfg.get('profile_name', 'full160') == 'full160'
                                                           and (L, H) == (96, 96)))
        report.update(status='passed', input_source='diagnostic random tensor, not an official corpus',
                      official_corpus_generated=False, full_training_run=False,
                      profile_name=cfg.get('profile_name', 'full160'),
                      measured_grad_accum_steps=1,
                      configured_grad_accum_steps=cfg['training']['grad_accum_steps'])
        # Same exact parameter state; changing C reconstructs no module or head.
        state_before = state_digest(model)
        shapes = {}
        model.eval()
        with torch.no_grad():
            for channels in sorted({min(C, channels) for channels in (7, 1, 16)}):
                inputs = ForecastInputs(
                    z[:, :L, :channels], times[:, :L], times[:, L:],
                    time_features_context=time_features[:, :L],
                    time_features_query=time_features[:, L:])
                prediction = model(inputs)
                if prediction.shape != (B, H, channels) or not torch.isfinite(prediction).all():
                    raise RuntimeError(f'Shape smoke failed at C={channels}')
                shapes[str(channels)] = list(prediction.shape)
        if state_digest(model) != state_before:
            raise RuntimeError('Shape smoke changed parameter state')
        report['same_state_shape_smoke'] = {str(C): [B,H,C], **shapes}
        report['generalization_accuracy_tested'] = False
    except (RuntimeError, MemoryError) as exc:
        report = dict(status='failed', error=str(exc), channels=C, lookback=L, horizon=H,
                      peak_gpu_memory_bytes=int(torch.cuda.max_memory_allocated(dev)),
                      input_source='diagnostic random tensor', official_corpus_generated=False)
        atomic_json(out, report)
        raise
    atomic_json(out, report)
    return report
