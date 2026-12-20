"""Two-rank, FP32 episode data parallel training for the conditional-v2 mixture."""
from contextlib import ExitStack
from copy import copy, deepcopy
from datetime import timedelta
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

from ..backbones.registry import NATIVE_PFNS
from ..engine.checkpoints import capture_rng, restore_rng
from ..engine.repro import atomic_json, seed_all, state_digest
from ..model import TemporalPFN
from . import checkpoints
from .config import normalize_config
from .conditional_v2_corpus import ConditionalV2CorpusBank
from .corpus import CorpusBank
from .episode_prior import EpisodePlan
from .optimization import full_target_backward
from .runner import _banks, _config, _provenance
from .schedules import GroupWarmupCosineScheduler, WarmupCosine
from .validation import SelectionController, evaluate_validation


def _log(**row):
    print(json.dumps(row, allow_nan=False), flush=True)


def _digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _average_gradients(parameters, gather=None):
    # Include presence in the collective so a locally unused parameter still
    # receives its global gradient. Globally unused parameters remain grad=None.
    template = parameters[0]
    present = template.new_tensor([p.grad is not None for p in parameters])
    values = [p.grad.reshape(-1) if p.grad is not None else p.new_zeros(p.numel())
              for p in parameters]
    packed = torch.cat([present, *values])
    count = len(parameters)
    local_digest = _digest(packed[count:]) if gather else None
    # NCCL requires distinct GPUs. In shared-device mode reduce the same
    # FP32 gradient vector on CPU, then move it back before clipping.
    if dist.get_backend() == 'gloo':
        packed = packed.cpu()
    dist.all_reduce(packed, op=dist.ReduceOp.SUM)
    packed = packed.to(template.device)
    packed[count:].div_(dist.get_world_size())
    mask = packed[:count].cpu().tolist()
    offset = count
    for parameter, used in zip(parameters, mask):
        end = offset + parameter.numel()
        parameter.grad = packed[offset:end].view_as(parameter) if used else None
        offset = end
    if gather:
        audit = gather((local_digest, _digest(packed[count:])))
        if len({local for local, _ in audit}) != 2 or len({shared for _, shared in audit}) != 1:
            raise RuntimeError(f'Expected different local and identical averaged gradients: {audit}')
        return dict(different_local_gradients=True, identical_averaged_gradients=True)


def _phase_at(update, unfreeze_after):
    return 'joint' if unfreeze_after is not None and update > unfreeze_after else 'frontend_only'


def _smoke_panel(fixed):
    # Exercise every validation route once at the smallest shape. The training
    # smoke independently exercises the largest shape at full microbatch size.
    shape_keys = ('lookback', 'horizon', 'channels')
    shape = min(tuple(ref[key] for key in shape_keys) for ref in fixed.refs)
    strata = {}
    for ref in fixed.refs:
        if tuple(ref[key] for key in shape_keys) == shape:
            strata.setdefault(ref.get('event_family'), ref)
    subset = copy(fixed)
    subset.refs = list(strata.values())
    subset.manifest = {**fixed.manifest, 'episodes': subset.refs}
    return subset


def _restore_training(model, cfg, schedules, state, plan, device):
    phase = state['phase'] if state else 'frontend_only'
    update = state['global_update'] if state else 0
    if phase != _phase_at(update, cfg['episode_parallel']['unfreeze_after']):
        raise ValueError('Checkpoint trainable phase does not match its completed update count')
    joint_policy = cfg['episode_parallel'].get('joint_policy', 'full')
    model.set_backbone_policy(joint_policy if phase == 'joint' else 'frozen')
    model.train()
    optimizer = torch.optim.AdamW(model.optimizer_groups(), betas=(.9, .999), eps=1e-8,
                                  weight_decay=cfg['training']['weight_decay'])
    if state:
        if phase == 'joint' and state['backbone_state'] is None:
            raise ValueError('Joint checkpoint has no trained PFN weights')
        checkpoints.restore_weights(model, state)
        optimizer.load_state_dict(state['optimizer'])
        rank_state = state['sampler_state']['ranks'][plan.rank]
        plan.load_state_dict(rank_state['sampler'], update)
        restore_rng(rank_state['rng'], device)
    scheduler = GroupWarmupCosineScheduler(
        optimizer, schedules, update, saved=state['scheduler'] if state else None)
    return optimizer, scheduler, phase


def _episode_schedules(cfg):
    """Validate the episode protocol before any GPU, corpus, or run is opened."""
    options = cfg.get('episode_parallel')
    task_root = (options or {}).get('benchmark_input')
    schedule = 'independent' if task_root else 'balanced_cartesian'
    t, d, v = (cfg[key] for key in ('training', 'data', 'validation'))
    if (not options or not cfg['strict_synthetic'] or cfg['policy']['mode'] != 'frozen'
            or cfg['policy']['feature_mode'] != 'trainable' or cfg['backbone']['name'] not in NATIVE_PFNS
            or d['shape_schedule'] != schedule or d['independent_first_updates'] != 0
            or options.get('joint_policy', 'full') not in ('full', 'attention', 'sample_attention', 'lora')
            or t['batch_size'] != 4 or t['grad_accum_steps'] != 4 or t['early_stopping']['enabled']
            or cfg['conditional_events']['version'] != 'conditional_v2'
            or not cfg['conditional_events']['global_hold']['enabled'] or cfg['conditional_events']['family']
            or v['mode'] != 'synthetic' or v['selection_source'] != 'synthetic'
            or v['metric'] != 'context_normalized_mse' or t['loss_name'] != 'normalized_mse'):
        raise ValueError('Expected the two-rank conditional-v2 episode training configuration')
    if (options.get('joint_policy') == 'lora') != ('lora' in cfg['backbone']):
        raise ValueError('Set joint_policy=lora and backbone.lora together')
    unfreeze_after = options['unfreeze_after']
    if unfreeze_after is not None and cfg['backbone']['name'] != 'limix':
        raise ValueError('Scheduled unfreezing requires LiMiX. Set episode_parallel.unfreeze_after=null for a frozen PFN.')
    schedules = {name: WarmupCosine(**value) for name, value in options['lr_schedules'].items()}
    if set(schedules) != ({'new_modules'} if unfreeze_after is None else {'new_modules', 'backbone'}):
        raise ValueError('One schedule is required for each trainable parameter group')
    if unfreeze_after is not None and schedules['backbone'].start_update != unfreeze_after:
        raise ValueError('Backbone warmup must start when the selected layers unfreeze')
    return schedules


def train(config, run, validation_path, resume=None, *, share_gpu=False):
    cfg = _config(config, run.resolve())
    schedules = _episode_schedules(cfg)
    unfreeze_after = cfg['episode_parallel']['unfreeze_after']
    smoke = cfg['episode_parallel'].get('smoke', False)
    if resume and resume.resolve() != (run / 'last.pt').resolve():
        raise ValueError('Resume from last.pt in the same run directory')
    expected_gpus = 1 if share_gpu else 2
    if int(os.environ.get('WORLD_SIZE', '0')) != 2 or torch.cuda.device_count() != expected_gpus:
        raise ValueError(f'Launch with torchrun --nproc-per-node=2 and {expected_gpus} visible GPU(s)')
    rank = int(os.environ['RANK'])
    device = torch.device('cuda', 0 if share_gpu else int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    run = run.resolve()
    validation_path = validation_path.resolve()
    cfg['validation']['episodes_path'] = str(validation_path)
    timeout = timedelta(hours=2)
    if share_gpu:
        dist.init_process_group('gloo', timeout=timeout)
    else:
        dist.init_process_group('nccl', timeout=timeout, device_id=device)
    try:
        cpu_group = dist.group.WORLD if share_gpu else dist.new_group(backend='gloo', timeout=timeout)
        with ExitStack() as stack:
            _train(cfg, run, validation_path, resume, schedules, unfreeze_after,
                   smoke, rank, device, cpu_group, stack)
    finally:
        dist.destroy_process_group()


def _train(cfg, run, validation_path, resume, schedules, unfreeze_after,
           smoke, rank, device, cpu_group, stack):
    t, d, v = (cfg[key] for key in ('training', 'data', 'validation'))
    started = time.perf_counter()
    main = rank == 0
    task_root = cfg['episode_parallel'].get('benchmark_input')
    joint_policy = cfg['episode_parallel'].get('joint_policy', 'full')

    def gather(value):
        values = [None, None]
        dist.all_gather_object(values, value, group=cpu_group)
        return values

    if main:
        if resume is None:
            run.mkdir(parents=True, exist_ok=False)
        lock = stack.enter_context((run / '.train.lock').open('a'))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        atomic_json(run / 'status.json', dict(status='initializing', pid=os.getpid()))
        _log(status='initializing', run=str(run), device=str(device),
             validation_manifest=str(validation_path), smoke=smoke)
    state = checkpoints.read(resume) if resume else None
    if state and normalize_config(state['config']) != cfg:
        raise ValueError('Resume requires the original training configuration and validation manifest')
    update = state['global_update'] if state else 0
    if update > t['max_updates']:
        raise ValueError('Checkpoint already exceeds the update budget')
    if main:
        validation_path.parent.mkdir(parents=True, exist_ok=True)
        with validation_path.with_suffix('.lock').open('a') as panel_lock:
            fcntl.flock(panel_lock, fcntl.LOCK_EX)
            conditional, val_bank, fixed, identity = _banks(cfg, run)
        provenance = _provenance(cfg, conditional, val_bank)
        provenance['episode_parallel'] = deepcopy(cfg['episode_parallel'])
        if state and state.get('ancestry'):
            provenance['ancestry'] = deepcopy(state['ancestry'])
        if task_root:
            # The original Cartesian length/channel grid now describes validation only.
            identity['training_schema'] = dict(shape_schedule='benchmark_tasks',
                time_feature_mode='continuous_calendar14', target_mode='uniform_min_C_8',
                loss_weighting='mean over all H and selected targets, equal episode weights')
            provenance['conditional_prior'].update(system_scope='one per conditional episode',
                accepted_base_selection='unfiltered natural and visible-future active')
        _log(status='validation_manifest_ready', episodes=len(fixed.refs),
             raw_episodes=fixed.manifest['raw_episodes'], sha256=fixed.digest)
    else:
        conditional = None
        identity = None
    shared = [identity]
    dist.broadcast_object_list(shared, src=0, group=cpu_group)
    identity = shared[0]
    if state and any(state.get(key) != value for key, value in identity.items()):
        raise ValueError('Resume changed the training corpus or fixed validation identity')
    bank_options = dict(verify=False, strict=True, calendar_start=d['calendar_start'],
                        time_feature_mode=cfg['module']['time_feature_mode'],
                        calendar_shift=d['calendar_shift'])
    if conditional is None:
        conditional = ConditionalV2CorpusBank(d['train_corpus'], **bank_options,
                                              conditional_events=cfg['conditional_events'])
    raw = CorpusBank(d['train_corpus'], **bank_options)
    if raw.digest != conditional.digest or raw.digest != identity['train_corpus_sha256']:
        raise ValueError('Raw and SCM training banks must share the verified original corpus')
    input_spec = run / 'task_input' / 'switch.json'
    switched = input_spec.exists()
    first_input_step = 1
    if task_root:
        from .benchmark_prior import BenchmarkPlan
        if switched:
            raise ValueError('Cannot apply a second sampler to a benchmark-shaped run')
        plan = BenchmarkPlan(Path(task_root), cfg, rank, gather)
        if state and state.get('ancestry') and state['ancestry'][-1].get('update') == update:
            first_input_step = update + 1
        if main:
            provenance['task_input'] = plan.identity
            _log(status='task_input_ready', global_update=update, **plan.identity)
    elif switched:
        from .task_input import TaskInputPlan
        spec = json.loads(input_spec.read_text())
        if not state or state['phase'] != 'joint' or update < spec['start_update']:
            raise ValueError('Task input requires an existing joint checkpoint')
        plan = TaskInputPlan(input_spec.parent, cfg, rank, gather, spec)
        previous_input = state['sampler_state']['ranks'][rank]['sampler'].get('task_input')
        if previous_input != plan.identity:
            first_input_step = update + 1
        if main:
            provenance['task_input'] = plan.identity
            _log(status='task_input_ready', global_update=update, **plan.identity)
    else:
        plan = EpisodePlan(raw, conditional, cfg, rank, gather)
    seed_all(cfg['run']['seed'], cfg['run']['deterministic'])
    model = TemporalPFN(cfg).to(device)
    if dist.get_backend() == 'gloo':
        if len(set(gather(state_digest(model)))) != 1:
            raise RuntimeError('Shared-GPU ranks differ at initialization')
    else:
        for tensor in model.state_dict().values():
            dist.broadcast(tensor, src=0)
    # Frozen smoke tests need no second GPU copy of the entire pretrained PFN.
    # Joint runs keep references to originals, whose names change on parametrization.
    frozen_digest = state_digest(model.backbone) if smoke and unfreeze_after is None else None
    originals = list(model.backbone.parameters()) if smoke and unfreeze_after is not None else []
    pretrained = [p.detach().clone() for p in originals]
    seed_all(cfg['run']['seed'] + rank + 1, cfg['run']['deterministic'])
    optimizer, scheduler, phase = _restore_training(model, cfg, schedules, state, plan, device)
    control = SelectionController(t['early_stopping'], state=state['selection'] if state else None)
    previous_seconds = state['runtime_seconds'] if state else 0.
    lineage_offset = state['sampler_state']['lineage_bytes'] if state else 0
    totals = deepcopy(state['throughput']) if state else dict(optimizer_updates=0, episodes=0)
    last_saved = update if state else None
    if main:
        if not resume:
            atomic_json(run / 'config.json', cfg)
        lineage = stack.enter_context((run / 'episode_lineage.jsonl').open('r+b' if resume else 'xb'))
        if lineage.seek(0, os.SEEK_END) < lineage_offset:
            raise ValueError('Episode lineage is shorter than the committed checkpoint offset')
        lineage.truncate(lineage_offset)
        lineage.seek(lineage_offset)

    def save(name):
        nonlocal last_saved
        local_state = dict(sampler=plan.state_dict(), rng=capture_rng(device))
        rank_states = [None, None] if main else None
        dist.gather_object(local_state, rank_states, dst=0, group=cpu_group)
        if main:
            lineage.flush()
            checkpoints.save(run / name, model, cfg, global_update=update, phase=phase,
                optimizer=optimizer, scheduler=scheduler, selection=control.state,
                sampler_state=dict(ranks=rank_states, lineage_bytes=lineage.tell()),
                corpus_identity=identity, provenance=provenance, throughput=totals,
                runtime_seconds=previous_seconds + time.perf_counter() - started,
                rng_state=rank_states[0]['rng'])
        dist.barrier(group=cpu_group)
        if name == 'last.pt':
            last_saved = update

    def verify_restore():
        # Exercise the same loader as process restart, including actual disk
        # serialization of the two rank states and the phase-specific groups.
        nonlocal optimizer, scheduler, phase
        restored = checkpoints.read(run / 'last.pt')
        expected_model = state_digest(model)
        expected_scheduler = scheduler.state_dict()
        def adam_steps():
            return [(group['name'], [float(optimizer.state[p]['step']) for p in group['params']
                                     if p in optimizer.state]) for group in optimizer.param_groups]
        expected_adam = adam_steps()
        optimizer, scheduler, phase = _restore_training(model, cfg, schedules, restored, plan, device)
        if (state_digest(model) != expected_model or scheduler.state_dict() != expected_scheduler
                or adam_steps() != expected_adam or (restored['backbone_state'] is not None) != (phase == 'joint')
                or any(steps and min(steps) < 1 for _, steps in expected_adam)):
            raise RuntimeError('Model, optimizer phase or scheduler did not survive checkpoint restore')
        if main:
            _log(status='smoke_checkpoint_restored', global_update=update,
                 phase=phase, optimizer_groups=expected_scheduler['active_groups'])

    def validate():
        if main:
            panel = _smoke_panel(fixed) if smoke else fixed
            _log(status='validation_started', global_update=update, episodes=len(panel.refs))
            val_cfg = {**cfg, 'run': {**cfg['run'], 'device': str(device)}}
            metrics = evaluate_validation(model, val_cfg, panel)
            improved, _ = control.observe(metrics['selection_metric'], update)
            atomic_json(run / 'validation' / f'update_{update:07d}.json',
                        dict(global_update=update, **metrics, selection=control.state))
            _log(status='validation_completed', global_update=update,
                 selection_metric=metrics['selection_metric'], best_update=control.state['best_update'])
            report = [improved, control.state]
        else:
            report = [None, None]
        dist.broadcast_object_list(report, src=0, group=cpu_group)
        control.state = report[1]
        if report[0]:
            save('best.pt')
        save('last.pt')

    def due():
        return update > 0 and (update % t['val_every'] == 0 or update == t['max_updates'])

    if state is None:
        save('last.pt')
    if main:
        atomic_json(run / 'status.json', dict(status='training', global_update=update, phase=phase,
                                             pid=os.getpid(), validation_manifest_sha256=identity['fixed_validation_sha256']))
        _log(status='training_ready', global_update=update, phase=phase,
             backbone=cfg['backbone']['name'],
             trainable_backbone=sum(p.numel() for p in model.backbone.parameters() if p.requires_grad),
             joint_policy=joint_policy, unfreeze_after=unfreeze_after,
             ranks=2, physical_gpus=torch.cuda.device_count(), microbatch_per_rank=4, accumulation=4, target_chunk_size=t['target_chunk_size'])
    try:
        if due() and control.state['last_validation_update'] != update:
            validate()
        while update < t['max_updates']:
            transitioned = update == unfreeze_after and phase == 'frontend_only'
            if transitioned:
                front_state = optimizer.state[optimizer.param_groups[0]['params'][0]]
                model.set_backbone_policy(joint_policy)
                backbone_group = model.optimizer_groups()[-1]
                optimizer.add_param_group(backbone_group)
                scheduler.step(update)
                phase = 'joint'
                if optimizer.state[optimizer.param_groups[0]['params'][0]] is not front_state:
                    raise RuntimeError('Unfreezing replaced the frontend Adam state')
                if main:
                    _log(status='lora_enabled' if joint_policy == 'lora' else 'limix_unfrozen',
                         completed_updates=update,
                         joint_policy=joint_policy,
                         trainable_backbone=sum(p.numel() for p in backbone_group['params']),
                         lr={group['name']: group['lr'] for group in optimizer.param_groups})
            optimizer.zero_grad(set_to_none=True)
            loss_sum, lineage_batches = 0., []
            for batch, rows in plan.batches(update):
                lineage_batches.append(rows)
                loss, _ = full_target_backward(
                    model, batch.to(device), target_chunk_size=t['target_chunk_size'],
                    loss_divisor=t['grad_accum_steps'],
                    target_ids=getattr(plan, 'target_ids', None))
                loss_sum += loss
                if smoke and batch.target.shape[-1] == 40 and batch.inputs.z_context.shape[1] == 512:
                    _log(status='smoke_max_shape', rank=rank, phase=phase, lookback=512, horizon=96,
                         channels=40, peak_allocated_gib=round(torch.cuda.max_memory_allocated(device) / 2**30, 2))
            quota = plan.check_quota(update, lineage_batches)
            parameters = [p for p in model.parameters() if p.requires_grad]
            gradient_audit = _average_gradients(parameters, gather if smoke else None)
            norm = float(torch.nn.utils.clip_grad_norm_(parameters, t['clip_grad_norm'], error_if_nonfinite=True))
            loss_device = 'cpu' if dist.get_backend() == 'gloo' else device
            global_loss = torch.tensor(loss_sum / t['grad_accum_steps'], device=loss_device, dtype=torch.float64)
            dist.all_reduce(global_loss, op=dist.ReduceOp.SUM)
            used_lr = {group['name']: group['lr'] for group in optimizer.param_groups}
            optimizer.step()
            update += 1
            scheduler.step(update)
            totals['optimizer_updates'] = update
            totals['episodes'] += 32
            row = dict(global_update=update, phase=phase, joint_policy=joint_policy,
                       loss=float(global_loss / 2), grad_norm=norm,
                       lr=used_lr, quota=quota, shapes=[[rows[0][0][key]
                           for key in ('lookback', 'horizon', 'channels')] for rows in lineage_batches])
            if smoke:
                changed = (state_digest(model.backbone) != frozen_digest if frozen_digest is not None
                           else any(not torch.equal(a, b) for a, b in zip(originals, pretrained)))
                if changed != (phase == 'joint' and joint_policy != 'lora'):
                    raise RuntimeError('PFN weight change did not match the selected training phase')
                if joint_policy == 'lora' and phase == 'joint':
                    adapters = model.backbone._lora_adapters
                    if not all(torch.count_nonzero(m.B) for m in adapters):
                        raise RuntimeError('Inactive LoRA projection')
                    row['lora_updated'] = True
                # The frozen state was already compared against the synchronized initial weights.
                digests = gather(state_digest(model.feature_generator if frozen_digest is not None else model))
                if len(set(digests)) != 1:
                    raise RuntimeError('Model parameters differ across ranks after the optimizer update')
                row.update(gradient_audit, ranks_have_identical_weights=True,
                           pfn_weights_changed=changed, distinct_base_episodes=32,
                           distinct_systems=16 if task_root or switched else 24)
            if main:
                record = dict(**row, microbatches=lineage_batches)
                lineage.write((json.dumps(record, separators=(',', ':'), allow_nan=False) + '\n').encode())
                if update == first_input_step or update % t['log_every'] == 0 or transitioned or update == t['max_updates']:
                    _log(status='optimizer_update_completed', **row)
                    atomic_json(run / 'status.json', dict(status='training', pid=os.getpid(), **row))
            if (((task_root or switched) and update == first_input_step)
                    or update % t['save_last_every'] == 0 or transitioned or due()):
                save('last.pt')
                if smoke:
                    verify_restore()
            if due():
                validate()
        if main:
            atomic_json(run / 'status.json', dict(status='completed', global_update=update,
                                                 phase=phase, best_update=control.state['best_update']))
            _log(status='completed', global_update=update, phase=phase, smoke=smoke)
    except BaseException as exc:
        # Keep the last atomically committed update. A partially applied step,
        # transition, or lineage write never becomes a resume point.
        if main:
            atomic_json(run / 'status.json', dict(status='failed', last_checkpoint_update=last_saved,
                                                 error=str(exc)[:2000]))
        raise
