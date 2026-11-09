"""Read-only, paired full/subset-channel evaluation of one synthetic run."""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from . import checkpoints
from .config import normalize_config
from .corpus import CorpusBank, FixedValidation
from .evaluator import _check_initial
from ..data.calendar import DEFAULT_CALENDAR_START
from ..data.episodes import EpisodeBatch, ForecastInputs
from ..engine.repro import atomic_json, sha256_file, state_digest


def _snapshot(source, destination):
    """Opening once makes a live checkpoint's atomic replacement harmless."""
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f'Checkpoint snapshot already exists: {destination}')
    temporary = destination.with_suffix(destination.suffix + '.tmp')
    digest = hashlib.sha256()
    with source.open('rb') as reader, temporary.open('xb') as writer:
        before = os.fstat(reader.fileno())
        while block := reader.read(1024 * 1024):
            writer.write(block)
            digest.update(block)
        after = os.fstat(reader.fileno())
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError(f'Source was modified in place while snapshotting: {source}')
    temporary.replace(destination)
    return digest.hexdigest()


def _episode_indices(refs, max_episodes):
    """Deterministic proportional subsampling, with both families represented."""
    families = ('independent', 'correlated')
    groups = {family: [i for i, ref in enumerate(refs) if ref['family'] == family]
              for family in families}
    if not all(groups.values()) or sum(map(len, groups.values())) != len(refs):
        raise ValueError('Fixed validation must contain independent and correlated episodes')
    if max_episodes == 0 or max_episodes >= len(refs):
        return list(range(len(refs)))
    if max_episodes < 2:
        raise ValueError('--max-episodes must be 0 (all), or at least 2 to cover both families')
    nind = min(len(groups['independent']), max(1, min(max_episodes - 1,
               round(max_episodes * len(groups['independent']) / len(refs)))))
    ncorr = min(len(groups['correlated']), max_episodes - nind)
    nind = max_episodes - ncorr
    result = []
    for family, count in zip(families, (nind, ncorr)):
        positions = np.linspace(0, len(groups[family]) - 1, count, dtype=int)
        result.extend(groups[family][int(position)] for position in positions)
    return sorted(result)


def _subset_batch(batch, channels):
    indices = torch.tensor(channels, device=batch.target.device, dtype=torch.long)
    return EpisodeBatch(
        ForecastInputs(batch.inputs.z_context.index_select(-1, indices),
                       batch.inputs.t_context, batch.inputs.t_query,
                       time_features_context=batch.inputs.time_features_context,
                       time_features_query=batch.inputs.time_features_query),
        batch.target.index_select(-1, indices), batch.origins)


def _metrics(prediction, batch, eps):
    if prediction.shape != batch.target.shape or not torch.isfinite(prediction).all():
        raise FloatingPointError('Nonfinite or incorrectly shaped diagnostic prediction')
    # Identical scaling to synthetic.validation.context_normalized_mse.
    scale = batch.inputs.z_context.double().std(1, correction=0).float().clamp_min(eps)[:, None]
    error = (prediction - batch.target) / scale
    result = {'context_normalized_mse': float(error.square().mean()),
              'context_normalized_mae': float(error.abs().mean())}
    if not all(math.isfinite(value) for value in result.values()):
        raise FloatingPointError('Nonfinite diagnostic metric')
    return result


def _write_csv(path, rows):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _summaries(rows, initial_label, full_same, reduced):
    groups = defaultdict(list)
    for row in rows:
        for family in ('overall', row['family']):
            groups[row['checkpoint'], row['condition'], family].append(row)
    summary = []
    for (label, condition, family), items in groups.items():
        summary.append(dict(
            checkpoint=label, global_update=items[0]['global_update'], phase=items[0]['phase'],
            condition=condition, family=family, episodes=len(items),
            context_normalized_mse=float(np.mean([r['context_normalized_mse'] for r in items])),
            context_normalized_mae=float(np.mean([r['context_normalized_mae'] for r in items]))))
    lookup = {(r['checkpoint'], r['condition'], r['family']): r for r in summary}
    paired, learning = [], []
    for row in summary:
        label, condition, family = row['checkpoint'], row['condition'], row['family']
        if condition == reduced:
            reference = lookup[label, full_same, family]
            paired.append(dict(
                checkpoint=label, family=family, episodes=row['episodes'],
                mse_reduced_minus_full_same_targets=(
                    row['context_normalized_mse'] - reference['context_normalized_mse']),
                mae_reduced_minus_full_same_targets=(
                    row['context_normalized_mae'] - reference['context_normalized_mae'])))
        if label != initial_label:
            initial = lookup[initial_label, condition, family]
            before, after = initial['context_normalized_mse'], row['context_normalized_mse']
            learning.append(dict(
                checkpoint=label, global_update=row['global_update'], condition=condition,
                family=family, episodes=row['episodes'], initial_checkpoint=initial_label,
                initial_mse=before, trained_mse=after, mse_change=after - before,
                mse_improvement_percent=100 * (before - after) / before if before else None,
                initial_mae=initial['context_normalized_mae'],
                trained_mae=row['context_normalized_mae'],
                mae_change=row['context_normalized_mae'] - initial['context_normalized_mae']))
    return summary, paired, learning


def _cuda_budget(device, fraction):
    device = torch.device(device)
    if not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError('--cuda-memory-fraction must be in (0, 1]')
    if device.type != 'cuda':
        return None
    if not torch.cuda.is_available():
        raise RuntimeError('No CUDA GPU is visible; choose a visible device or --device cpu')
    device = torch.device('cuda', device.index if device.index is not None else torch.cuda.current_device())
    torch.cuda.set_per_process_memory_fraction(fraction, device)
    free, total = torch.cuda.mem_get_info(device)
    budget = int(total * fraction)
    reserve = 8 * 1024 ** 3
    if free < budget + reserve:
        raise RuntimeError(
            f'Insufficient free GPU memory for a concurrent diagnostic: '
            f'{free / 1024**3:.1f} GiB free, {budget / 1024**3:.1f} GiB budget '
            f'plus 8 GiB reserve required. Run after training or reduce the fraction.')
    torch.cuda.reset_peak_memory_stats(device)
    return dict(device=str(device), allocator_fraction=fraction, allocator_limit_bytes=budget,
                free_bytes_before=free, total_bytes=total, reserve_bytes=reserve,
                limitation='PyTorch allocator cap; CUDA context/vendor allocations are outside this cap')


def evaluate_channels(checkpoints_paths, *, out, device='cuda:0', subset_channels=7,
                      channel_seed=910007, task_chunk_size=1, max_episodes=0,
                      cuda_memory_fraction=0.10):
    """Compare this run's initial/trained states on identical fixed noisy crops.

    This function opens only checkpoint files, the existing validation manifest,
    the validation corpus and the original pretrained backbone. It does not
    create training data, optimize parameters or save back to source checkpoints.
    """
    started = time.monotonic()
    sources = [Path(path).resolve() for path in checkpoints_paths]
    if len(sources) < 2 or len(set(sources)) != len(sources):
        raise ValueError('Provide distinct checkpoints including this run\'s initial.pt and a trained state')
    if subset_channels < 1 or task_chunk_size < 1 or max_episodes < 0 or channel_seed < 0:
        raise ValueError('Channels/chunk must be positive; episode limit and channel seed nonnegative')
    output = Path(out).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Choose a new empty --out directory: {output}')
    for source in sources:
        if checkpoints.read(source)['config']['data'].get('length_mode', 'fixed') != 'fixed':
            raise ValueError('diagnose-channels requires fixed length training; '
                             'use validate for checkpoints trained with length mixtures')
    output.mkdir(parents=True, exist_ok=True)

    # Make immutable copies before any model/GPU allocation. Training uses atomic
    # file replacement, so each copy observes one complete checkpoint version.
    inventory, states = [], []
    for index, source in enumerate(sources):
        destination = output / 'checkpoints' / f'{index:02d}_{source.name}'
        digest = _snapshot(source, destination)
        saved = checkpoints.read(destination)
        if saved['config']['data'].get('length_mode', 'fixed') != 'fixed':
            raise ValueError('diagnose-channels requires fixed length training; '
                             'use validate for checkpoints trained with length mixtures')
        step = int(saved['global_update'])
        label = f'{index:02d}_{source.stem}_u{step}'
        inventory.append(dict(label=label, source=str(source), snapshot=str(destination),
                              sha256=digest, global_update=step, phase=saved['phase']))
        states.append(saved)
    initial_indices = [i for i, saved in enumerate(states)
                       if saved.get('phase') == 'initial' and saved.get('global_update') == 0]
    if len(initial_indices) != 1 or not any(s['global_update'] > 0 for s in states):
        raise ValueError('Need exactly one phase=initial/update=0 and at least one trained checkpoint')
    initial_index = initial_indices[0]
    initial = states[initial_index]
    cfg = normalize_config(initial['config'])
    run = Path(cfg['run']['output_dir']).resolve()
    for saved in states:
        _check_initial(initial, saved)
        if Path(saved['config']['run']['output_dir']).resolve() != run:
            raise ValueError('All checkpoints must belong to the same run directory')
        if saved.get('training_schema') != initial.get('training_schema'):
            raise ValueError('Checkpoint training schema changed')
        if normalize_config(saved['config'])['data'] != cfg['data']:
            raise ValueError('Checkpoint synthetic data settings changed')
    channels = int(cfg['data']['channels'])
    if not subset_channels < channels:
        raise ValueError('Subset channel count must be smaller than the original input channel count')
    if cfg['backbone']['name'] == 'limix' and task_chunk_size > cfg['data']['lookback']:
        raise ValueError('Conservative native LimiX validation guard: task chunk size '
                         'must not exceed the context length')
    full, full_same, reduced = (f'Syn-Val-{channels}', f'Full-{channels}-same-{subset_channels}',
                                f'Syn-Val-{subset_channels}')
    manifest_source = Path(cfg['validation'].get('episodes_path') or run / 'validation_episodes.json')
    manifest_copy = output / 'checkpoints' / 'validation_episodes.json'
    manifest_digest = _snapshot(manifest_source, manifest_copy)
    if manifest_digest != initial.get('fixed_validation_sha256'):
        raise ValueError('Fixed validation manifest does not match the checkpoint')
    allow_smoke = cfg.get('profile_name') == 'debug_smoke' and cfg.get('debug_smoke', False)
    bank = CorpusBank(cfg['data']['validation_corpus'], strict=True, allow_smoke=allow_smoke,
                      calendar_start=cfg['data'].get('calendar_start', DEFAULT_CALENDAR_START),
                      time_feature_mode=cfg['module'].get('time_feature_mode','relative'))
    if bank.manifest['purpose'] != 'validation' or bank.digest != initial.get('validation_corpus_sha256'):
        raise ValueError('Validation corpus identity/purpose does not match the checkpoint')
    fixed = FixedValidation(bank, manifest_copy)
    if (bank.channels != channels or fixed.manifest['channels'] != channels or
            (fixed.L, fixed.H) != (cfg['data']['lookback'], cfg['data']['horizon']) or
            bank.step_hours != cfg['data']['time_step_hours']):
        raise ValueError('Fixed validation shape/time mapping differs from the checkpoint')
    indices = _episode_indices(fixed.refs, max_episodes)
    selections = []
    for index in indices:
        rng = np.random.default_rng(np.random.SeedSequence([channel_seed, index]))
        selected = sorted(int(c) for c in rng.choice(channels, subset_channels, replace=False))
        selections.append(dict(original_episode_index=index, ref=deepcopy(fixed.refs[index]),
                               channels=selected))
    atomic_json(output / 'channel_selections.json', dict(
        channel_seed=channel_seed, full_channels=channels, subset_channels=subset_channels,
        fixed_manifest_sha256=fixed.digest, original_episodes=len(fixed.refs),
        episodes=selections, selection='fixed per episode; sorted channel indices; independent of checkpoint'))
    # Discard CPU optimizer/sampler states before allocating a model.
    del states, saved, initial
    gc.collect()
    memory = _cuda_budget(device, float(cuda_memory_fraction))
    rows = []
    for metadata in inventory:
        model_started = time.monotonic()
        model, saved, model_cfg = checkpoints.load_model(metadata['snapshot'], device=device)
        model.chunk = int(task_chunk_size)
        model.eval()
        before = state_digest(model)
        eps = model_cfg['module']['context_std_eps']
        print(f"[diagnose-channels] {metadata['label']}: {len(indices)} fixed episodes; "
              f"full={channels}, subset={subset_channels}, chunk={task_chunk_size}", flush=True)
        with torch.no_grad():
            for count, selection in enumerate(selections, 1):
                index, selected = selection['original_episode_index'], selection['channels']
                # Generate full noisy trajectory ONCE, then slice it. Both inputs
                # share exact timestamps, contexts, targets and noise on selected channels.
                raw = bank.batch([fixed.refs[index]], fixed.L, fixed.H, fixed.manifest['noise'])
                batch = raw.to(device)
                subset = _subset_batch(batch, selected)
                prediction = model(batch.inputs)
                scores = [(full, _metrics(prediction, batch, eps)),
                          (full_same, _metrics(prediction[..., selected], subset, eps)),
                          (reduced, _metrics(model(subset.inputs), subset, eps))]
                for condition, metrics in scores:
                    rows.append(dict(
                        checkpoint=metadata['label'], global_update=metadata['global_update'],
                        phase=metadata['phase'], episode_index=index,
                        family=fixed.refs[index]['family'], condition=condition, **metrics))
                del prediction, subset, batch, raw
                if count == 1 or count % 32 == 0 or count == len(indices):
                    print(f"[diagnose-channels] {metadata['label']}: {count}/{len(indices)} "
                          f"episodes, {time.monotonic() - model_started:.1f}s", flush=True)
        if state_digest(model) != before:
            raise RuntimeError('Diagnostic modified model parameters or buffers')
        if sha256_file(metadata['snapshot']) != metadata['sha256']:
            raise RuntimeError('Checkpoint snapshot changed during evaluation')
        metadata.update(model_state_unchanged=True, runtime_seconds=time.monotonic() - model_started)
        del model, saved, model_cfg
        gc.collect()
        if torch.device(device).type == 'cuda':
            torch.cuda.empty_cache()

    summary, paired, learning = _summaries(
        rows, inventory[initial_index]['label'], full_same, reduced)
    _write_csv(output / 'per_episode.csv', rows)
    _write_csv(output / 'summary.csv', summary)
    if memory is not None:
        memory.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    report = dict(
        protocol='paired-synthetic-channel-diagnostic-v1', checkpoints=inventory,
        source_run=str(run), validation_corpus=str(bank.root), validation_corpus_sha256=bank.digest,
        fixed_validation_sha256=fixed.digest,
        selections_sha256=sha256_file(output / 'channel_selections.json'),
        full_channels=channels, subset_channels=subset_channels, channel_seed=channel_seed,
        lookback=fixed.L, horizon=fixed.H, episodes=len(indices), original_episodes=len(fixed.refs),
        family_counts=dict(Counter(fixed.refs[i]['family'] for i in indices)),
        task_chunk_size=task_chunk_size, device=str(device), cuda_memory=memory,
        weighting='uniform episodes/forecast elements within each condition; equal H and target count',
        metric=('error=(prediction-target)/max(observed-context population std, epsilon); '
                'MSE=mean(error**2), MAE=mean(abs(error))'),
        summary=summary, paired_deltas=paired, learning_effects=learning,
        training_data_opened=False, real_data_opened=False, optimizer_steps=0,
        source_checkpoints_written=False, model_state_unchanged=True,
        qualification=('Reduced minus full input on identical selected targets combines information removal '
                       'and input-size effects; it does not alone demonstrate an architecture defect. '
                       'A single trained checkpoint versus initial measures net learning, not a temporal plateau. '
                       'A max-episodes subset is a probe, not the complete fixed validation score.'),
        runtime_seconds=time.monotonic() - started)
    atomic_json(output / 'report.json', report)
    return report
