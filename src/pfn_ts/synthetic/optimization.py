"""Exact full-target gradients with one retained temporal-generator graph.

This module is exclusive to the fresh synthetic protocol.  A target chunk always
sees the entire common X; chunks partition scalar regression tasks, never input
channels.  Frozen PFN parameters still permit differentiation with respect to X.
The caller owns zero_grad, gradient accumulation, clipping and optimizer.step.
"""
from __future__ import annotations

import math
import time
from collections.abc import Sequence

import torch
from torch import Tensor

from ..data.episodes import EpisodeBatch, ForecastInputs
from ..engine.repro import gradient_summary, state_digest


def _check_training_contract(model, batch: EpisodeBatch) -> tuple[int, int, int]:
    if not torch.is_grad_enabled():
        raise RuntimeError('Full-target backward requires autograd, not no_grad/inference_mode')
    if any(parameter.requires_grad for parameter in model.backbone.parameters()):
        raise ValueError('Fresh full-target VJP requires a frozen pretrained PFN')
    if not any(parameter.requires_grad for parameter in model.feature_generator.parameters()):
        raise ValueError('Fresh full-target VJP requires trainable temporal modules')
    context = batch.inputs.z_context
    if context.ndim != 3:
        raise ValueError('Expected observed context [B,L,C]')
    b, _, c = context.shape
    h = batch.inputs.t_query.shape[1]
    if min(b, c, h) < 1 or batch.target.shape != (b, h, c):
        raise ValueError('Expected future metric/loss targets [B,H,C] matching observed channels')
    if not torch.isfinite(batch.target).all():
        raise FloatingPointError('Future loss targets contain NaN/Inf')
    return b, h, c


def _target_tables(batch, normalized_context, stats):
    # Statistics are exclusively from the observed context.  Future values never
    # enter feature generation, PFN context labels, or the query prediction path.
    b, l, c = normalized_context.shape
    labels = normalized_context.detach().transpose(1, 2).reshape(b * c, l)
    truth = stats.normalize(batch.target.detach()).detach().transpose(1, 2).reshape(b * c, -1)
    return labels, truth


def _check_native_task_batch(model, task_batch: int, lookback: int) -> None:
    # The legacy official core writes y['data'][eval_pos:] along the batch
    # dimension.  Its adapter already inserts NaN query labels correctly, so
    # task batches <=L preserve every observed label.  Refuse unsafe sizes in
    # this new path rather than patching a core used by running experiments.
    if getattr(model.backbone, '_regression_task_type', None) == 'reg' and task_batch > lookback:
        raise ValueError('Legacy native LimiX masks labels along the task-batch axis: '
                         'target_chunk_size must not exceed observed lookback. '
                         'Use smaller target chunks; all channels/features/targets remain included.')


def full_target_backward(model, batch: EpisodeBatch, *, target_chunk_size: int,
                         loss_divisor: float = 1.0) -> tuple[float, dict]:
    """Backward every target's equal-weight context-normalized squared error.

    Returned loss is the unscaled sum(error**2)/(B*H*C).  ``loss_divisor``
    scales gradients only, allowing the runner to weight accumulation microbatches.
    With unequal microbatch sizes, set divisor=total_elements/microbatch_elements;
    equal-size microbatches use divisor=grad_accum_steps.  No optimizer step occurs.

    PFN graphs are released after each chunk backward.  Only the feature-generator
    graph and two X-gradient buffers survive until the final generator VJP.
    """
    b, h, c = _check_training_contract(model, batch)
    if isinstance(target_chunk_size, bool) or int(target_chunk_size) != target_chunk_size or target_chunk_size < 1:
        raise ValueError('target_chunk_size must be a positive integer')
    if not math.isfinite(loss_divisor) or loss_divisor <= 0:
        raise ValueError('loss_divisor must be positive and finite')
    _check_native_task_batch(model, min(b * c, int(target_chunk_size)), batch.inputs.z_context.shape[1])
    features, normalized_context, stats = model.make_features(batch.inputs)
    originals = (features.x_context, features.x_query)
    if not all(value.requires_grad for value in originals):
        raise RuntimeError('Temporal Xc/Xq detached before the two-stage VJP')
    leaves = tuple(value.detach().requires_grad_(True) for value in originals)
    context_labels, target_truth = _target_tables(batch, normalized_context, stats)
    denominator = b * h * c
    squared_error_sum = batch.target.new_zeros(())
    task_count = b * c
    chunks = 0
    for start in range(0, task_count, int(target_chunk_size)):
        stop = min(task_count, start + int(target_chunk_size))
        task_ids = torch.arange(start, stop, device=normalized_context.device)
        episode_ids = torch.div(task_ids, c, rounding_mode='floor')
        # Every target task keeps P=d_psi+C*p input features, including C=160.
        xc = leaves[0].index_select(0, episode_ids)
        xq = leaves[1].index_select(0, episode_ids)
        prediction = model.backbone(xc, context_labels[start:stop], xq)
        if prediction.shape != target_truth[start:stop].shape:
            raise RuntimeError('Scalar PFN output shape violates target-task contract')
        chunk_sum = (prediction - target_truth[start:stop]).square().sum()
        if not torch.isfinite(chunk_sum):
            raise FloatingPointError(f'Non-finite full-target loss at task range [{start},{stop})')
        squared_error_sum.add_(chunk_sum.detach())
        (chunk_sum / (denominator * loss_divisor)).backward()
        # Do not collect predictions or losses with live PFN activation graphs.
        del prediction, chunk_sum, xc, xq, task_ids, episode_ids
        chunks += 1
    if any(leaf.grad is None for leaf in leaves):
        raise RuntimeError('Frozen PFN blocked the required Xc/Xq input gradient')
    input_gradients = tuple(leaf.grad for leaf in leaves)
    if not all(torch.isfinite(value).all() for value in input_gradients):
        raise FloatingPointError('Non-finite common-X gradients')
    torch.autograd.backward(originals, input_gradients)
    modules = gradient_summary(model.feature_generator)
    if any(not entry['present'] or not entry['finite'] for entry in modules.values()):
        raise FloatingPointError('Missing/non-finite trainable temporal-module gradient')
    return float(squared_error_sum / denominator), {
        'objective': 'context_normalized_mse',
        'loss_divisor': float(loss_divisor),
        'batch_size': b, 'horizon': h, 'channels': c,
        'feature_count': int(originals[0].shape[-1]),
        'target_chunk_size': int(target_chunk_size), 'target_chunks': chunks,
        'target_tasks': task_count, 'target_elements': denominator,
        'targets_per_episode': c, 'target_coverage': f'{c}/{c}',
        'input_grad_norm': {
            'context': float(input_gradients[0].norm()),
            'query': float(input_gradients[1].norm()),
        },
        'input_grad_finite': True,
        'module_gradients': modules,
        'backbone_parameter_gradients_absent': all(p.grad is None for p in model.backbone.parameters()),
        'execution': 'two-stage VJP; generator once; PFN graph released per target chunk',
        'debug_only': bool(model.backbone.debug_only),
    }


def monolithic_full_loss(model, batch: EpisodeBatch) -> Tensor:
    """Small-fixture reference; retains the full PFN graph and is not a trainer."""
    b, _, c = _check_training_contract(model, batch)
    _check_native_task_batch(model, b * c, batch.inputs.z_context.shape[1])
    features, normalized_context, stats = model.make_features(batch.inputs)
    labels, truth = _target_tables(batch, normalized_context, stats)
    episode_ids = torch.arange(b, device=normalized_context.device).repeat_interleave(c)
    prediction = model.backbone(features.x_context.index_select(0, episode_ids),
                                labels, features.x_query.index_select(0, episode_ids))
    return (prediction - truth).square().mean()


@torch.no_grad()
def audit_target_chunk_invariance(model, inputs: ForecastInputs, *,
                                  chunk_sizes: Sequence[int] = (1, 7, 16),
                                  atol: float = 1e-5, rtol: float = 1e-4) -> dict:
    """Check the native PFN's task-batch randomness without changing run RNG.

    Features are generated once in eval mode.  Each chunk-size variant receives
    the same starting RNG state.  LimiX's existing fixed-feature RNG samples a
    [feature_groups, embedding_dim/4] matrix, independent of target batch size.
    This audit verifies actual outputs rather than assuming that property.
    """
    device = inputs.z_context.device
    cuda_devices = [] if device.type != 'cuda' else [device.index if device.index is not None else torch.cuda.current_device()]
    training = model.training
    try:
        model.eval()
        with torch.random.fork_rng(devices=cuda_devices):
            features, z, _ = model.make_features(inputs)
            b, l, c = z.shape
            total = b * c
            labels = z.transpose(1, 2).reshape(total, l)
            cpu_rng = torch.random.get_rng_state()
            cuda_rng = {idx: torch.cuda.get_rng_state(idx) for idx in cuda_devices}
            reference = None
            maximum_error = 0.0
            checked = []
            # The legacy core has a separate batch-axis label-masking limit,
            # unrelated to P.  Compare valid native task batches only.
            reference_chunk = min(total, l, max(chunk_sizes, default=1)) if getattr(model.backbone, '_regression_task_type', None) == 'reg' else total
            for chunk in (reference_chunk, *chunk_sizes):
                if isinstance(chunk, bool) or int(chunk) != chunk or chunk < 1:
                    raise ValueError('Audit chunk sizes must be positive integers')
                _check_native_task_batch(model, min(total, chunk), l)
                torch.random.set_rng_state(cpu_rng)
                for idx, state in cuda_rng.items():
                    torch.cuda.set_rng_state(state, idx)
                outputs = []
                for start in range(0, total, chunk):
                    stop = min(total, start + chunk)
                    ids = torch.arange(start, stop, device=device) // c
                    outputs.append(model.backbone(features.x_context.index_select(0, ids),
                                                  labels[start:stop], features.x_query.index_select(0, ids)))
                prediction = torch.cat(outputs, 0)
                if reference is None:
                    reference = prediction
                else:
                    torch.testing.assert_close(prediction, reference, atol=atol, rtol=rtol)
                    maximum_error = max(maximum_error, float((prediction - reference).abs().max()))
                checked.append(int(chunk))
            return {'status': 'passed', 'chunk_sizes': checked,
                    'max_absolute_prediction_difference': maximum_error,
                    'feature_count': int(features.x_context.shape[-1]),
                    'debug_only': bool(model.backbone.debug_only),
                    'native_feature_seed': getattr(model.backbone, 'feature_seed', None)}
    finally:
        model.train(training)


def profile_full_update(model, batch: EpisodeBatch, *, target_chunk_size: int,
                        optimizer, grad_clip: float | None = None,
                        require_full_profile: bool = True) -> dict:
    """Measure exactly one full-target FP32 optimizer update; never invoked on import.

    A CPU/debug measurement is explicitly marked and cannot count as actual
    C=160 LimiX GPU verification.  Caller must arrange an available GPU first.
    """
    b, l, c = batch.inputs.z_context.shape
    h = batch.inputs.t_query.shape[1]
    if require_full_profile and (l, h, c) != (96, 96, 160):
        raise ValueError('Full profile requires L=96/H=96/C=160 without channel subsampling')
    if batch.inputs.z_context.dtype != torch.float32 or any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError('First full profile requires FP32, without AMP')
    if grad_clip is not None and (not math.isfinite(grad_clip) or grad_clip <= 0):
        raise ValueError('grad_clip must be positive and finite')
    device = batch.inputs.z_context.device
    cuda = device.type == 'cuda'
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    frozen_before = state_digest(model.backbone)
    generator_before = state_digest(model.feature_generator)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    if cuda:
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    loss, report = full_target_backward(model, batch, target_chunk_size=target_chunk_size)
    if grad_clip is not None:
        norm = torch.nn.utils.clip_grad_norm_(model.feature_generator.parameters(), grad_clip,
                                             error_if_nonfinite=True)
        report['gradient_norm_before_clipping'] = float(norm)
    optimizer.step()
    if cuda:
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started
    frozen_after = state_digest(model.backbone)
    if frozen_after != frozen_before:
        raise RuntimeError('Frozen pretrained PFN state changed in the profile update')
    report.update({
        'status': 'passed', 'completed_optimizer_updates': 1, 'loss': loss,
        'lookback': l, 'device': str(device), 'dtype': 'float32', 'amp': False,
        'runtime_seconds': seconds,
        'target_tasks_per_second': b * c / seconds,
        'target_elements_per_second': b * h * c / seconds,
        'episodes_per_second': b / seconds,
        'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated(device) if cuda else None,
        'peak_gpu_reserved_bytes': torch.cuda.max_memory_reserved(device) if cuda else None,
        'frozen_state_digest_before': frozen_before,
        'frozen_state_digest_after': frozen_after,
        'frozen_state_unchanged': True,
        'trainable_state_changed': state_digest(model.feature_generator) != generator_before,
        'actual_limix_full160_gpu_update': (
            cuda and not model.backbone.debug_only and
            model.backbone.identity().get('adapter') == 'LimiXBackbone' and
            (l, h, c) == (96, 96, 160)),
        'pretrained_pfn_identity': model.backbone.identity(),
        'native_precision_note': (
            'FP32 parameters and inputs; AMP disabled. The unchanged legacy native '
            'LimiX mixed_y_embedding uses an explicit FP16 label-embedding intermediate.'
            if getattr(model.backbone, '_regression_task_type', None) == 'reg'
            else 'FP32 parameters and inputs; AMP disabled.'),
        'measurement_scope': 'one optimizer update including all target chunks and clipping; excludes model/data initialization',
    })
    return report
