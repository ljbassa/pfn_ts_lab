"""Fresh, all-channel synthetic training with exact optimizer-update semantics."""
from copy import deepcopy
from contextlib import ExitStack
from pathlib import Path
import csv
import json
import math
import time
import torch

from . import SUITE, PROTOCOL_VERSION
from .config import normalize_config, validate_config
from . import checkpoints
from .corpus import CorpusBank, ExhaustiveSampler, FixedValidation, validate_disjoint
from .optimization import full_target_backward, profile_full_update
from .validation import evaluate_validation, SelectionController, real_validation_identity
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
    allow_smoke = cfg.get('profile_name') == 'debug_smoke' and cfg.get('debug_smoke', False)
    train_bank = CorpusBank(cfg['data']['train_corpus'], strict=True, allow_smoke=allow_smoke)
    d, v = cfg['data'], cfg['validation']
    if train_bank.manifest['purpose'] != 'train':
        raise ValueError('A validation corpus cannot serve as training data')
    if not allow_smoke and train_bank.manifest['usage_profile'] != 'full':
        raise ValueError('Full training requires a full training corpus, not a small validation/smoke bank')
    if train_bank.channels != d['channels'] or train_bank.length < d['lookback'] + d['horizon']:
        raise ValueError('Training corpus must contain all configured channels and a complete context/future crop')
    if train_bank.schema['step_hours'] != d['time_step_hours']:
        raise ValueError('Generator-to-TimeFeatures time mapping changed')
    fixed = None
    val_bank = None
    if v['mode'] in ('synthetic', 'both'):
        val_bank = CorpusBank(d['validation_corpus'], strict=True, allow_smoke=allow_smoke)
        validate_disjoint(train_bank, val_bank)
        if val_bank.channels != d['channels'] or val_bank.schema['step_hours'] != d['time_step_hours']:
            raise ValueError('Synthetic validation schema/time mapping must match the training profile')
        path = Path(v.get('episodes_path') or (run / 'validation_episodes.json'))
        fixed = FixedValidation.create(val_bank, path, d['lookback'], d['horizon'],
                                       v['num_episodes'], v['fixed_seed'],
                                       stride=d['crop_stride'], noise=v['noise'])
    identity = dict(train_corpus_sha256=train_bank.digest,
                    validation_corpus_sha256=val_bank.digest if val_bank else None,
                    fixed_validation_sha256=fixed.digest if fixed else None,
                    training_schema=dict(channels=d['channels'], lookback=d['lookback'],
                                         horizon=d['horizon'], time_step_hours=d['time_step_hours']))
    if v['mode'] in ('real', 'both'):
        real_manifest, real_digest = real_validation_identity(cfg)
        identity.update(real_validation_manifest=real_manifest, real_validation_sha256=real_digest)
    else:
        identity.update(real_validation_manifest={}, real_validation_sha256=None)
    return train_bank, val_bank, fixed, identity


def _provenance(cfg, train_bank, val_bank):
    v = cfg['validation']
    real = list(v['real_datasets']) if v['mode'] in ('real', 'both') else []
    return dict(strict_synthetic=cfg['strict_synthetic'],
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


def _resume_config(cfg):
    c = deepcopy(cfg)
    c['training'].pop('max_updates')
    c['run'].pop('device', None)
    c['run'].pop('target_devices', None)
    c['run']['output_dir'] = str(Path(c['run']['output_dir']).resolve())
    return c


def train(config, run, resume=None):
    cfg = _config(config, run)
    run = Path(run)
    if resume is None and run.exists() and any(run.iterdir()):
        raise FileExistsError(f'Use a new run or explicitly resume last.pt: {run}')
    saved = None
    if resume is not None:
        if Path(resume).resolve().parent != run.resolve() or Path(resume).name != 'last.pt':
            raise ValueError('Resume only last.pt in the SAME run directory')
        saved = checkpoints.read(resume)
        if cfg['strict_synthetic'] and any(saved['provenance'].get(k) for k in
                ('real_gradient_exposure', 'real_selection_exposure', 'real_monitoring_exposure')):
            raise ValueError('Strict resume cannot inherit real exposure')
        if _resume_config(saved['config']) != _resume_config(cfg):
            raise ValueError('Resume changes protocol/config; only max_updates and device placement may change')
        if cfg['training']['max_updates'] <= saved['global_update']:
            raise ValueError('max_updates must exceed the last completed optimizer update')
        for name in ('initial.pt', 'config.json', 'history.csv'):
            if not (run / name).is_file():
                raise FileNotFoundError(f'Missing same-run artifact: {name}')
        if cfg['validation']['mode'] != 'none' and not (run / 'best.pt').exists():
            raise FileNotFoundError('Missing validation-selected best.pt')
    # Guards run before any corpus/model or real-loader construction.
    train_bank, val_bank, fixed, identity = _banks(cfg, run)
    if saved:
        for key, value in identity.items():
            if saved.get(key) != value:
                raise ValueError(f'Resume changed corpus/validation/schema identity: {key}')
    seed_all(cfg['run']['seed'], cfg['run']['deterministic'])
    model = TemporalPFN(cfg).to(cfg['run']['device'])
    model._fresh_real_validation_manifest = identity['real_validation_manifest']
    if model.backbone.debug_only and not (cfg['training']['allow_debug_backbone'] and cfg.get('debug_smoke')):
        raise ValueError('debug_ridge is not a PFN; requires explicitly labeled debug_smoke')
    if any(p.requires_grad for p in model.backbone.parameters()):
        raise ValueError('Fresh synthetic PFN must remain frozen')
    model.train()
    frozen = state_digest(model.backbone)
    optimizer = torch.optim.AdamW(model.optimizer_groups(), weight_decay=cfg['training']['weight_decay'])
    scheduler = None  # Configuration rejects unimplemented schedulers/AMP.
    d, t, v = cfg['data'], cfg['training'], cfg['validation']
    sampler = ExhaustiveSampler(train_bank, d['lookback'], d['horizon'], d['crop_stride'],
                                cfg['run']['seed'], d.get('independent_first_updates'))
    control = SelectionController(t['early_stopping'], v['mode'] != 'none',
                                  saved['selection'] if saved else None)
    provenance = _provenance(cfg, train_bank, val_bank)
    update = saved['global_update'] if saved else 0
    totals = deepcopy(saved['throughput']) if saved else dict(
        optimizer_updates=0, microbatches=0, episodes=0, target_tasks=0,
        forecast_values=0, peak_gpu_memory_bytes=0)
    previous_seconds = saved['runtime_seconds'] if saved else 0.0
    if saved:
        checkpoints.verify_identity(model, saved)
        model.feature_generator.load_state_dict(saved['feature_state'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        sampler.load_state_dict(saved['sampler_state'])
        restore_rng(saved['rng'])
    run.mkdir(parents=True, exist_ok=True)
    atomic_json(run / 'config.json', cfg)
    atomic_json(run / 'protocol.json', dict(protocol=SUITE, version=PROTOCOL_VERSION,
                optimizer_update_definition='one successful optimizer.step after all microbatches and all targets',
                input_schema=identity['training_schema'], target_coverage='all C targets each microbatch',
                loss='sum context-scaled squared errors / (B*H*C); accumulation mean',
                feature_width='d_psi + C * features_per_variable; no feature clipping',
                checkpoint_selection=v['selection_source'], validation_mode=v['mode'],
                train_corpus_identity=identity, train_corpus_retained_entirely=train_bank.manifest.get(
                    'validation_mode') != 'holdout_from_corpus',
                scheduler_policy='none; max_updates extension preserves optimizer and sampler state',
                target_execution=dict(devices=cfg['run']['target_devices'],
                    accumulation='original target chunk order; no worker-local reduction'),
                precision='fp32', provenance=provenance))
    atomic_json(run / 'environment.json', environment_info())
    started = time.perf_counter()

    def save(name, phase='trained', reason=None):
        return checkpoints.save(run / name, model, cfg, global_update=update, phase=phase,
            optimizer=optimizer, scheduler=scheduler, sampler_state=sampler.state_dict(),
            selection=control.state, corpus_identity=identity, provenance=provenance,
            throughput={**totals, 'corpus_exposure': sampler.exposure_report()},
            runtime_seconds=previous_seconds + time.perf_counter() - started, stop_reason=reason)

    def validate():
        metrics = evaluate_validation(model, cfg, fixed)
        best_changed, stopped = control.observe(metrics['selection_metric'], update)
        atomic_json(run / 'validation' / f'update_{update:07d}.json',
                    dict(global_update=update, **metrics, selection=control.state))
        if best_changed:
            save('best.pt', 'initial' if update == 0 else 'trained')
        return metrics, stopped

    if saved is None:
        if v['mode'] != 'none':
            validate()
        save('initial.pt', 'initial')
        save('last.pt', 'initial')
    fields = ['global_update', 'loss', 'grad_norm', 'selection_metric', 'best_metric',
              'best_update', 'validation_count', 'seconds', 'target_tasks', 'feature_width']
    history = run / 'history.csv'
    stop_reason = 'max_updates'
    with ExitStack() as stack, history.open('a' if saved else 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if not saved:
            writer.writeheader()
            stream.flush()
        backward = lambda batch, **kwargs: full_target_backward(model, batch, **kwargs)
        if cfg['run']['target_devices']:
            from .parallel import TargetParallelExecutor
            executor = stack.enter_context(TargetParallelExecutor(model, cfg['run']['target_devices']))
            backward = executor.backward
        try:
            while update < t['max_updates']:
                # Retry/restart after an interrupted microbatch begins at this boundary.
                boundary_sampler = deepcopy(sampler.state_dict())
                boundary_rng = capture_rng()
                boundary_weights = cpu_state(model.feature_generator)
                boundary_optimizer = deepcopy(optimizer.state_dict())
                boundary_update = update
                boundary_totals = deepcopy(totals)
                optimizer.zero_grad(set_to_none=True)
                losses = []
                task_count = 0
                micro_count = 0
                try:
                    for _ in range(t['grad_accum_steps']):
                        batch = sampler.batch(t['batch_size'], update, noise=d['noise']).to(cfg['run']['device'])
                        B, L, C = batch.inputs.z_context.shape
                        if (L, batch.target.shape[1], C) != (d['lookback'], d['horizon'], d['channels']):
                            raise ValueError('Synthetic sampler changed the full-channel training schema')
                        loss, stats = backward(batch,
                            target_chunk_size=t['target_chunk_size'], loss_divisor=t['grad_accum_steps'])
                        if not math.isfinite(loss):
                            raise FloatingPointError('Nonfinite training loss')
                        losses.append(loss)
                        task_count += B * C
                        micro_count += 1
                    gradients = gradient_summary(model.feature_generator)
                    if any(not x['present'] or not x['finite'] for x in gradients.values()):
                        raise FloatingPointError('Missing/nonfinite fresh-module gradient')
                    norm = float(torch.nn.utils.clip_grad_norm_(model.feature_generator.parameters(),
                                        t['clip_grad_norm'], error_if_nonfinite=True))
                    optimizer.step()
                    update += 1
                    totals['optimizer_updates'] = update
                    totals['microbatches'] += micro_count
                    totals['episodes'] += t['batch_size'] * micro_count
                    totals['target_tasks'] += task_count
                    totals['forecast_values'] += task_count * d['horizon']
                except BaseException:
                    # Adam can mutate some weights/moments before a device error
                    # or interrupt. Save only a completely committed update.
                    model.feature_generator.load_state_dict(boundary_weights, strict=True)
                    optimizer.load_state_dict(boundary_optimizer)
                    sampler.load_state_dict(boundary_sampler)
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
                    target_tasks=task_count, feature_width=stats['feature_count'])
                writer.writerow(row)
                stream.flush()
                if update % t['log_every'] == 0 or metrics or update == t['max_updates']:
                    print(json.dumps(row), flush=True)
                if update % t['save_last_every'] == 0 or metrics or stopped or update == t['max_updates']:
                    save('last.pt')
                if state_digest(model.backbone) != frozen:
                    raise RuntimeError('Frozen pretrained PFN state changed')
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
        validate()
    save('last.pt', 'initial' if update == 0 else 'trained', stop_reason)
    atomic_json(run / 'training_summary.json', dict(global_update=update, stop_reason=stop_reason,
        selection=control.state, validation_mode=v['mode'], provenance=provenance,
        **identity, throughput={**totals, 'corpus_exposure': sampler.exposure_report()},
        runtime_seconds=previous_seconds + time.perf_counter() - started,
        frozen_state_unchanged=state_digest(model.backbone) == frozen,
        debug_only=model.backbone.debug_only, test_evaluated=False))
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
    """One diagnostic optimizer update; does not generate or claim an official corpus."""
    cfg = _config(config, device=device)
    if cfg['run']['target_devices']:
        raise ValueError('Use scripts/benchmark_target_parallel.py for paired target-parallel profiling')
    seed_all(cfg['run']['seed'], cfg['run']['deterministic'])
    dev = torch.device(cfg['run']['device'])
    if cfg['backbone']['name'] != 'limix' or dev.type != 'cuda':
        raise ValueError('The full160 measurement requires actual LimiX on CUDA; CPU debug is separate')
    if not torch.cuda.is_available():
        result = dict(status='not_run', reason='CUDA unavailable', official_corpus_generated=False)
        atomic_json(out, result)
        return result
    B, L, H, C = cfg['training']['batch_size'], 96, 96, 160
    model = TemporalPFN(cfg).to(dev)
    model.train()
    z = torch.randn(B, L + H, C, device=dev)
    times = torch.arange(L+H, device=dev, dtype=torch.float64)[None].expand(B, -1)*cfg['data']['time_step_hours']
    batch = EpisodeBatch(ForecastInputs(z[:, :L], times[:, :L], times[:, L:]), z[:, L:],
                         torch.zeros(B, device=dev, dtype=torch.long))
    optimizer = torch.optim.AdamW(model.optimizer_groups(), weight_decay=cfg['training']['weight_decay'])
    try:
        report = profile_full_update(model, batch, target_chunk_size=cfg['training']['target_chunk_size'],
                                     optimizer=optimizer, grad_clip=cfg['training']['clip_grad_norm'])
        report.update(status='passed', input_source='diagnostic random tensor, not an official corpus',
                      official_corpus_generated=False, full_training_run=False)
        # Same exact parameter state; changing C reconstructs no module or head.
        state_before = state_digest(model)
        shapes = {}
        model.eval()
        with torch.no_grad():
            for channels in (7, 1, 16):
                inputs = ForecastInputs(z[:, :L, :channels], times[:, :L], times[:, L:])
                prediction = model(inputs)
                if prediction.shape != (B, H, channels) or not torch.isfinite(prediction).all():
                    raise RuntimeError(f'Shape smoke failed at C={channels}')
                shapes[str(channels)] = list(prediction.shape)
        if state_digest(model) != state_before:
            raise RuntimeError('Shape smoke changed parameter state')
        report['same_state_shape_smoke'] = {'160': [B,H,C], **shapes}
        report['generalization_accuracy_tested'] = False
    except (RuntimeError, MemoryError) as exc:
        report = dict(status='failed', error=str(exc), channels=160, lookback=96, horizon=96,
                      peak_gpu_memory_bytes=int(torch.cuda.max_memory_allocated(dev)),
                      input_source='diagnostic random tensor', official_corpus_generated=False)
        atomic_json(out, report)
        raise
    atomic_json(out, report)
    return report
