#!/usr/bin/env python3
"""Audit four versus six GPUs on one complete, unchanged shape/calendar cycle.

Reads an existing checkpoint, including AdamW, sampler, and RNG. All optimizer
updates happen in RAM. Only the requested diagnostic JSON is written. Executors
are closed between modes so their CUDA allocator reserves do not accumulate.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import os
from pathlib import Path
import statistics
import sys
import time
import traceback

for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from benchmark_target_parallel import _compare, _cpu_copy, _restore, _snapshot, _tensor_digest, _training_rng
from pfn_ts.engine.checkpoints import capture_rng, cpu_state, restore_rng
from pfn_ts.engine.repro import atomic_json, seed_all, sha256_file, state_digest
from pfn_ts.model import TemporalPFN
from pfn_ts.synthetic import checkpoints
from pfn_ts.synthetic.config import normalize_config, validate_config
from pfn_ts.synthetic.corpus import CorpusBank
from pfn_ts.synthetic.lengths import LengthMixtureSampler, resolve_length_pairs
from pfn_ts.synthetic.parallel import TargetParallelExecutor
from pfn_ts.synthetic.schedules import restore_scheduler


def _one_update(model, optimizer, scheduler, batches, executor, cfg, update, capture=True):
    """Measure frontend+PFN backward and clip/AdamW, excluding audit CPU copies."""
    primary = next(model.parameters()).device
    training = cfg['training']
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(primary)
    torch.cuda.synchronize(primary)
    wall_start = time.perf_counter()
    microbatches = []
    losses = []
    for batch in batches:
        start = time.perf_counter()
        loss, report = executor.backward(batch, target_chunk_size=training['target_chunk_size'],
                                         loss_divisor=training['grad_accum_steps'])
        torch.cuda.synchronize(primary)
        seconds = time.perf_counter() - start
        B, L, C = batch.inputs.z_context.shape
        microbatches.append(dict(B=B, L=L, H=batch.target.shape[1], C=C, seconds=seconds,
            active_devices=report['active_devices'], chunks_per_device=report['chunks_per_device'],
            input_grad_finite=report['input_grad_finite'], worker_memory=report.get('worker_memory', [])))
        losses.append(loss)
    raw_gradients = None
    if capture:
        raw_gradients = {name: parameter.grad.detach().cpu().clone()
                         for name, parameter in model.feature_generator.named_parameters()
                         if parameter.requires_grad and parameter.grad is not None}
        expected = {name for name, parameter in model.feature_generator.named_parameters()
                    if parameter.requires_grad}
        if set(raw_gradients) != expected:
            raise RuntimeError('Missing feature-generator gradients')
    torch.cuda.synchronize(primary)
    start = time.perf_counter()
    used_lrs = [group['lr'] for group in optimizer.param_groups]
    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.feature_generator.parameters(),
        training['clip_grad_norm'], error_if_nonfinite=True))
    optimizer.step()
    if scheduler:
        scheduler.step(update + 1)
    torch.cuda.synchronize(primary)
    optimization_seconds = time.perf_counter() - start
    wall_seconds = time.perf_counter() - wall_start
    result = dict(seconds=sum(m['seconds'] for m in microbatches) + optimization_seconds,
        wall_seconds_including_raw_gradient_audit=wall_seconds, losses=losses, grad_norm=grad_norm,
        used_lrs=used_lrs, next_lrs=[group['lr'] for group in optimizer.param_groups],
        microbatches=microbatches, optimization_seconds=optimization_seconds,
        primary_peak_allocated_bytes=torch.cuda.max_memory_allocated(primary),
        primary_peak_reserved_bytes=torch.cuda.max_memory_reserved(primary))
    if capture:
        result.update(raw_gradients=raw_gradients,
            clipped_gradients={name: parameter.grad.detach().cpu().clone()
                               for name, parameter in model.feature_generator.named_parameters()
                               if parameter.requires_grad},
            snapshot=_snapshot(model, optimizer, scheduler))
    return result


def _public(outcome):
    return {key: value for key, value in outcome.items()
            if key not in ('raw_gradients', 'clipped_gradients', 'snapshot')}


def _checks(left, right, primary):
    checks = {key: _compare(left[key], right[key]) for key in
              ('losses', 'grad_norm', 'used_lrs', 'next_lrs', 'raw_gradients', 'clipped_gradients')}
    for key in ('feature_state', 'optimizer', 'scheduler'):
        checks[key] = _compare(left['snapshot'][key], right['snapshot'][key])
    checks['training_rng'] = _compare(_training_rng(left['snapshot']['rng'], primary),
                                      _training_rng(right['snapshot']['rng'], primary))
    return checks


def benchmark(args, report):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    reference = [torch.device(x) for x in args.reference_devices]
    candidate = [torch.device(x) for x in args.candidate_devices]
    if len(reference) != 4 or len(candidate) != 6 or candidate[:4] != reference:
        raise ValueError('Require four reference GPUs and six candidate GPUs, with the same first four GPUs')
    if any(device.type != 'cuda' or device.index is None for device in candidate) or len(set(candidate)) != 6:
        raise ValueError('Supply six distinct explicit CUDA devices')
    if args.rounds < 1 or args.warmup_updates < 1:
        raise ValueError('At least one round and one excluded warmup update are required')
    primary = reference[0]
    saved = checkpoints.read_initialization(args.checkpoint)
    cfg = normalize_config(saved['config'])
    cfg['run']['device'] = str(primary)
    cfg['run']['target_devices'] = [str(x) for x in reference]
    validate_config(cfg)
    data, training = cfg['data'], cfg['training']
    pairs = resolve_length_pairs(data)
    if (data.get('shape_schedule') != 'balanced_cartesian' or len(pairs) != 4
            or len(data.get('channel_mix', [])) != 4 or training['grad_accum_steps'] != 4):
        raise ValueError('Requires the current four-length/four-channel balanced Cartesian accumulation4 experiment')
    if training['target_chunk_size'] != 2 or cfg['backbone']['task_chunk_size'] != 2:
        raise ValueError('This audit preserves the current target/backbone chunk2 setting')
    if (cfg['policy']['mode'] != 'frozen' or cfg['policy'].get('feature_mode', 'trainable') != 'trainable'
            or cfg['backbone']['name'] != 'limix' or not cfg['run']['deterministic']):
        raise ValueError('Requires frozen actual LimiX, trainable features, and deterministic arithmetic')
    torch.cuda.set_device(primary)
    seed_all(cfg['run']['seed'], True)
    report.update(source_checkpoint=dict(path=str(args.checkpoint.resolve()),
        sha256=saved['_initialization_sha256'], global_update=saved['global_update']),
        configuration=cfg, cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        cpu_affinity=sorted(os.sched_getaffinity(0)), torch_threads=torch.get_num_threads(),
        sampling='four homogeneous microbatches/update; four updates cover each of16(L,C)shapes once',
        timing_scope='frontend+PFN backward for all four microbatches, gradient clipping and AdamW/scheduler; '
                     'excludes executor/model/corpus startup, batch transfer, gradient/state CPU audit copies and comparison',
        executors='sequential lifecycle per mode, never concurrently open', rounds=[])
    atomic_json(args.out, report)
    bank = CorpusBank(data['train_corpus'], strict=True, allow_smoke=False,
        calendar_start=data['calendar_start'], time_feature_mode=cfg['module']['time_feature_mode'],
        calendar_shift=data.get('calendar_shift'))
    if (bank.digest != saved['train_corpus_sha256'] or bank.channels != data['channels']
            or bank.schema['step_hours'] != data['time_step_hours']):
        raise ValueError('Source corpus identity/shape/time mapping differs from checkpoint')
    sampler = LengthMixtureSampler(bank, pairs, data['crop_stride'], cfg['run']['seed'],
        data.get('independent_first_updates'), channel_mix=data['channel_mix'],
        shape_schedule=data['shape_schedule'])
    sampler.load_state_dict(saved['sampler_state'])
    aligned_prefix = []
    # An interrupted training run can stop inside a Latin supercycle. Move ONLY
    # this in-memory diagnostic sampler to its next boundary, never the run.
    while sampler.order and sampler.block_cursor != len(pairs):
        update_refs = []
        for _ in range(training['grad_accum_steps']):
            sampler.batch(training['batch_size'], saved['global_update'] + len(aligned_prefix), noise=data['noise'])
            update_refs.append(deepcopy(sampler.last_refs))
        aligned_prefix.append(update_refs)
    frozen, identities = [], []
    for update in range(4):
        batches, refs = [], []
        for _ in range(training['grad_accum_steps']):
            batch = sampler.batch(training['batch_size'], saved['global_update'] + len(aligned_prefix) + update,
                                  noise=data['noise'])
            batches.append(batch)
            tensors = {name: getattr(batch.inputs, name) for name in
                ('z_context', 't_context', 't_query', 'time_features_context', 'time_features_query')}
            tensors.update(target=batch.target, origins=batch.origins)
            refs.append(dict(refs=deepcopy(sampler.last_refs), context_shape=list(batch.inputs.z_context.shape),
                target_shape=list(batch.target.shape), sha256=_tensor_digest(tensors)))
        frozen.append(batches)
        identities.append(refs)
    observed = [(b.inputs.z_context.shape[1], b.target.shape[1], b.target.shape[-1])
                for batches in frozen for b in batches]
    expected = {(L, H, C) for L, H in pairs for C in data['channel_mix']}
    if len(observed) != 16 or len(set(observed)) != 16 or set(observed) != expected:
        raise ValueError('Frozen sample does not cover the complete16-shape Cartesian cycle')
    report.update(frozen_batches=identities, diagnostic_sampler_alignment_skipped_updates=len(aligned_prefix),
                  diagnostic_sampler_alignment_skipped_refs=aligned_prefix,
                  source_corpus_sha256=bank.digest, calendar_shift=bank.calendar_shift_identity)
    model = TemporalPFN(cfg).to(primary)
    checkpoints.restore_weights(model, saved)
    model.train()
    optimizer = torch.optim.AdamW(model.optimizer_groups(), weight_decay=training['weight_decay'])
    optimizer.load_state_dict(deepcopy(saved['optimizer']))
    scheduler = restore_scheduler(optimizer, training, saved['global_update'], state=saved['scheduler'])
    restore_rng(saved['rng'])
    boundary = _snapshot(model, optimizer, scheduler)
    before = state_digest(model.backbone)
    report['frozen_backbone_digest_before'] = before
    device_sets = {'four': reference, 'six': candidate}
    overall_started = time.perf_counter()
    for round_index in range(args.rounds):
        order = ['four', 'six'] if round_index % 2 == 0 else ['six', 'four']
        outcomes = {}
        public_round = dict(round=round_index+1, order=order, modes={}, checks=[])
        for mode in order:
            _restore(model, optimizer, boundary, scheduler)
            torch.cuda.empty_cache()
            startup = time.perf_counter()
            print(f'Creating {mode}-GPU executor for round{round_index+1}', flush=True)
            with TargetParallelExecutor(model, device_sets[mode]) as executor:
                startup_seconds = time.perf_counter() - startup
                print(f'{mode}-GPU startup complete: {startup_seconds:.3f}s', flush=True)
                # Warm the same shapes/weights in each executor. Restore the full
                # checkpoint boundary afterward so warmup never alters measurement.
                warmup_start = time.perf_counter()
                for update in range(args.warmup_updates):
                    batches = [batch.to(primary) for batch in frozen[update % 4]]
                    _one_update(model, optimizer, scheduler, batches, executor, cfg,
                                saved['global_update'] + update, capture=False)
                    del batches
                warmup_seconds = time.perf_counter() - warmup_start
                _restore(model, optimizer, boundary, scheduler)
                outcomes[mode] = []
                for update, cpu_batches in enumerate(frozen):
                    batches = [batch.to(primary) for batch in cpu_batches]
                    result = _one_update(model, optimizer, scheduler, batches, executor, cfg,
                                         saved['global_update'] + update)
                    outcomes[mode].append(result)
                    print(f'round{round_index+1} {mode} update{update+1}: {result["seconds"]:.3f}s '
                          f'loss={sum(result["losses"])/len(result["losses"]):.8f}', flush=True)
                    del batches
                public_round['modes'][mode] = dict(startup_seconds=startup_seconds,
                    warmup_seconds=warmup_seconds, updates=[_public(x) for x in outcomes[mode]],
                    cycle_seconds=sum(x['seconds'] for x in outcomes[mode]))
            torch.cuda.synchronize(primary)
            torch.cuda.empty_cache()
        for i, (left, right) in enumerate(zip(outcomes['four'], outcomes['six'])):
            checks = _checks(left, right, primary)
            public_round['checks'].append(dict(update=i+1, exact=all(x['exact'] for x in checks.values()), checks=checks))
        public_round['exact'] = all(x['exact'] for x in public_round['checks'])
        public_round['speedup'] = (public_round['modes']['four']['cycle_seconds'] /
                                    public_round['modes']['six']['cycle_seconds'])
        report['rounds'].append(public_round)
        atomic_json(args.out, report)
        print(f'round{round_index+1}: exact={public_round["exact"]} speedup={public_round["speedup"]:.4f}', flush=True)
        if not public_round['exact']:
            raise RuntimeError('Four-versus-six GPU exact training comparison failed')
        del outcomes
        if args.max_seconds and time.perf_counter() - overall_started >= args.max_seconds:
            report['remaining_rounds_skipped_for_time_budget'] = args.rounds - len(report['rounds'])
            break
    report['frozen_backbone_digest_after'] = state_digest(model.backbone)
    report['frozen_backbone_unchanged'] = before == report['frozen_backbone_digest_after']
    for mode in ('four', 'six'):
        cycles = [r['modes'][mode]['cycle_seconds'] for r in report['rounds']]
        report[f'{mode}_cycle_seconds'] = cycles
        report[f'{mode}_median_cycle_seconds'] = statistics.median(cycles)
    report['speedup'] = report['four_median_cycle_seconds'] / report['six_median_cycle_seconds']
    by_shape = []
    for L, H, C in sorted(expected):
        item = dict(L=L, H=H, C=C)
        for mode in ('four', 'six'):
            times = [m['seconds'] for r in report['rounds'] for u in r['modes'][mode]['updates']
                     for m in u['microbatches'] if (m['L'], m['H'], m['C']) == (L, H, C)]
            item[f'{mode}_median_seconds'] = statistics.median(times)
        item['speedup'] = item['four_median_seconds'] / item['six_median_seconds']
        by_shape.append(item)
    report['per_shape'] = by_shape
    report['candidate_faster'] = report['speedup'] > args.minimum_speedup
    report['exact_training'] = all(r['exact'] for r in report['rounds'])
    report['source_checkpoint_unchanged'] = sha256_file(args.checkpoint) == saved['_initialization_sha256']
    report['ready_to_use_six'] = (report['candidate_faster'] and report['exact_training']
        and report['frozen_backbone_unchanged'] and report['source_checkpoint_unchanged'])
    report['status'] = 'passed' if report['ready_to_use_six'] else 'keep_four'
    report['finished_at'] = datetime.now(timezone.utc).isoformat()
    atomic_json(args.out, report)
    print(f'FINAL speedup={report["speedup"]:.4f} ready_to_use_six={report["ready_to_use_six"]}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reference-devices', nargs='+', default=['cuda:0', 'cuda:1', 'cuda:2', 'cuda:3'])
    parser.add_argument('--candidate-devices', nargs='+', default=['cuda:0', 'cuda:1', 'cuda:2', 'cuda:3', 'cuda:4', 'cuda:5'])
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--warmup-updates', type=int, default=1)
    parser.add_argument('--minimum-speedup', type=float, default=1.)
    parser.add_argument('--max-seconds', type=float, default=120., help='Stop after a complete round if its elapsed budget is exhausted;0 disables.')
    args = parser.parse_args()
    report = dict(status='running', started_at=datetime.now(timezone.utc).isoformat(),
                  checkpoint_written=False, real_training_run_modified=False)
    try:
        benchmark(args, report)
    except BaseException as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc(),
                      ready_to_use_six=False, finished_at=datetime.now(timezone.utc).isoformat())
        atomic_json(args.out, report)
        raise


if __name__ == '__main__':
    main()
