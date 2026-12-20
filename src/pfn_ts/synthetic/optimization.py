"""Exact full-target gradients for independently adaptable front/back modules.

This module is exclusive to the fresh synthetic protocol.  A target chunk always
sees the entire common X; chunks partition scalar regression tasks, never input
channels.  Frozen PFN parameters still permit differentiation with respect to X;
trainable PFN parameters accumulate their own gradients in the same chunk pass.
The caller owns zero_grad, gradient accumulation, clipping and optimizer.step.
"""
from __future__ import annotations

import math
import time
from collections.abc import Sequence

import torch
from torch import Tensor

from ..backbones.base import ScalarBackbone
from ..data.episodes import EpisodeBatch, ForecastInputs
from ..engine.repro import gradient_summary, state_digest


def _check_training_contract(model, batch: EpisodeBatch) -> tuple[int, int, int]:
    if not torch.is_grad_enabled():
        raise RuntimeError('Full-target backward requires autograd, not no_grad/inference_mode')
    if not any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError('Full-target backward requires at least one trainable model parameter')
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


def _target_truth(batch, stats, baseline_query=None):
    # Statistics are exclusively from the observed context.  Future values never
    # enter feature generation, PFN context labels, or the query prediction path.
    b, _, c = batch.target.shape
    truth = stats.normalize(batch.target.detach()).detach()
    if baseline_query is not None:
        truth = truth - baseline_query
    truth = truth.transpose(1, 2).reshape(b * c, -1)
    return truth


_LOSS_NAMES = ('normalized_mse', 'asinh_mse', 'asinh_pinball50')


def training_loss_name(model):
    """Resolve the objective before any prediction or worker is launched."""
    name = model.cfg.get('training', {}).get('loss_name', 'normalized_mse')
    if name not in _LOSS_NAMES:
        raise ValueError(f'Unknown training.loss_name {name!r}; expected one of {_LOSS_NAMES}')
    return name


def _loss_sum(prediction, truth, loss_name, baseline=None):
    """Sum loss over tasks: truth is original normalized target, not residual.

    PFN prediction may be a residual, in which case the context-only baseline
    is reconstructed before applying a nonlinear loss. The MSE formulation is
    deliberately unchanged for bitwise compatibility with existing runs.
    """
    if loss_name == 'normalized_mse':
        if baseline is not None:
            truth = truth - baseline
        return (prediction - truth).square().sum()
    if baseline is not None:
        prediction = prediction + baseline
    difference = torch.asinh(prediction) - torch.asinh(truth)
    if loss_name == 'asinh_mse':
        return difference.square().sum()
    if loss_name == 'asinh_pinball50':
        return (0.5 * difference.abs()).sum()
    raise ValueError(f'Unknown training.loss_name {loss_name!r}')


def _objective_label(loss_name):
    return 'context_normalized_mse' if loss_name == 'normalized_mse' else loss_name


def _gradient_reports(model, *, strict_temporal: bool) -> tuple[dict, dict]:
    modules = gradient_summary(model.feature_generator)
    backbone = gradient_summary(model.backbone)
    if strict_temporal and any(not entry['present'] for entry in modules.values()):
        raise FloatingPointError('Missing/non-finite trainable temporal-module gradient')
    entries = [*modules.values(), *backbone.values()]
    if not any(entry['present'] for entry in entries):
        raise RuntimeError('The prediction has no gradient path to any trainable model parameter')
    # Native PFNs may contain a classification head unused for regression, and
    # arbitrary multi-output modules may use only some generated inputs.  Absent
    # gradients are reported, while every gradient that exists must be finite.
    if any(entry['present'] and not entry['finite'] for entry in entries):
        raise FloatingPointError('Non-finite trainable model gradient')
    return modules, backbone


def _gradient_norm(value) -> float:
    return float(value.norm()) if value is not None else 0.0


def _multi_output_backward(model, batch, features, normalized_context, stats, *,
                           target_chunk_size: int, loss_divisor: float,
                           baseline_query=None, loss_name='normalized_mse') -> tuple[float, dict]:
    b, h, c = batch.target.shape
    originals = (features.x_context, features.x_query)
    for value in originals:
        if value.requires_grad:
            value.retain_grad()
    prediction = model.predict_normalized(features, normalized_context.detach())
    if prediction.shape != batch.target.shape:
        raise RuntimeError('Multi-output backend must return normalized predictions [B,H,C]')
    truth = stats.normalize(batch.target.detach()).detach()
    loss = _loss_sum(prediction, truth, loss_name, baseline_query) / (b * h * c)
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite multi-output full-target loss')
    if not loss.requires_grad:
        raise RuntimeError('The prediction has no gradient path to any trainable model parameter')
    (loss / loss_divisor).backward()
    modules, backbone = _gradient_reports(model, strict_temporal=False)
    input_gradients = tuple(value.grad if value.requires_grad else None for value in originals)
    if any(value is not None and not torch.isfinite(value).all() for value in input_gradients):
        raise FloatingPointError('Non-finite common-X gradients')
    return float(loss.detach()), {
        'objective': _objective_label(loss_name), 'loss_divisor': float(loss_divisor),
        'batch_size': b, 'horizon': h, 'channels': c,
        'feature_count': int(features.x_context.shape[-1]),
        'target_chunk_size': int(target_chunk_size), 'target_chunks': 1,
        'target_chunking_applied': False, 'output_mode': 'multi_output',
        'scalar_task_core': False,
        'target_tasks': b * c, 'target_elements': b * h * c,
        'targets_per_episode': c, 'target_coverage': f'{c}/{c}',
        'input_grad_norm': {'context': _gradient_norm(input_gradients[0]),
                            'query': _gradient_norm(input_gradients[1])},
        'input_grad_finite': True, 'module_gradients': modules,
        'backbone_gradients': backbone,
        'backbone_parameter_gradients_absent': all(p.grad is None for p in model.backbone.parameters()),
        'execution': 'single multi-output forward/backward over all channels',
        'debug_only': bool(model.backbone.debug_only),
    }


def full_target_backward(model, batch: EpisodeBatch, *, target_chunk_size: int,
                         loss_divisor: float = 1.0, target_ids=None) -> tuple[float, dict]:
    """Backward the configured equal-weight loss over all normalized targets.

    Default is MSE; transformed losses apply to final reconstructed predictions
    and targets after context normalization. The returned value is the element
    mean before ``loss_divisor``. ``loss_divisor``
    scales gradients only, allowing the runner to weight accumulation microbatches.
    With unequal microbatch sizes, set divisor=total_elements/microbatch_elements;
    equal-size microbatches use divisor=grad_accum_steps.  No optimizer step occurs.

    Scalar PFN graphs are released after each chunk backward.  Only the feature-
    generator graph and two X-gradient buffers survive until its final VJP, when
    the front is trainable.  Other modules use a single full backward.  Both expose
    the same multi-output prediction contract; scalar task calls stay in the backend.
    """
    b, h, c = _check_training_contract(model, batch)
    loss_name = training_loss_name(model)
    if isinstance(target_chunk_size, bool) or int(target_chunk_size) != target_chunk_size or target_chunk_size < 1:
        raise ValueError('target_chunk_size must be a positive integer')
    if not math.isfinite(loss_divisor) or loss_divisor <= 0:
        raise ValueError('loss_divisor must be positive and finite')
    scalar_tasks = isinstance(model.backbone, ScalarBackbone)
    if scalar_tasks:
        model.backbone.check_task_batch(min(b * c, int(target_chunk_size)),
                                       batch.inputs.z_context.shape[1])
    features, normalized_context, stats = model.make_features(batch.inputs)
    labels, baseline_query = model.pfn_targets(normalized_context, batch.inputs)
    if not scalar_tasks:
        return _multi_output_backward(model, batch, features, labels, stats,
                                      target_chunk_size=target_chunk_size, loss_divisor=loss_divisor,
                                      baseline_query=baseline_query, loss_name=loss_name)
    originals = (features.x_context, features.x_query)
    train_features = any(parameter.requires_grad for parameter in model.feature_generator.parameters())
    if train_features and not all(value.requires_grad for value in originals):
        raise RuntimeError('Temporal Xc/Xq detached before the two-stage VJP')
    leaves = tuple(value.detach().requires_grad_(train_features) for value in originals)
    target_truth = _target_truth(batch, stats)
    baseline_tasks = (baseline_query.transpose(1, 2).reshape(b * c, h)
                      if baseline_query is not None else None)
    input_channels = c
    if target_ids is not None:
        # Gather labels and normalized truth only after building features with all C.
        ids = target_ids.to(labels.device)
        if ids.ndim != 2 or ids.size(0) != b or not 1 <= ids.size(1) <= c:
            raise ValueError('Expected nonempty target indices per episode')
        labels = labels.gather(2, ids[:, None, :].expand(-1, labels.size(1), -1))
        flat = (ids + torch.arange(b,device=ids.device)[:, None]*c).flatten()
        target_truth = target_truth.index_select(0, flat)
        if baseline_tasks is not None:
            baseline_tasks = baseline_tasks.index_select(0, flat)
        c = ids.size(1)
        volume = input_channels * (h + labels.size(1))
        target_chunk_size = min(target_chunk_size, 1 if volume > 18000 else 2 if volume > 9000 else 4)
    denominator = b * h * c
    squared_error_sum = batch.target.new_zeros(())
    task_count = b * c
    chunks = 0
    # The backbone receives the same full 3D inputs as an ordinary forward and
    # owns scalar task packing/calls.  Backward per yielded chunk frees its PFN
    # graph before the next chunk; every task retains all P=d_psi+C*p features.
    for start, stop, prediction in model.backbone.iter_task_predictions(
            leaves[0], labels.detach(), leaves[1],
            task_chunk_size=int(target_chunk_size), checkpoint_tasks=False):
        if prediction.shape != target_truth[start:stop].shape:
            raise RuntimeError('Scalar PFN output shape violates target-task contract')
        chunk_sum = _loss_sum(prediction, target_truth[start:stop], loss_name,
                              None if baseline_tasks is None else baseline_tasks[start:stop])
        if not torch.isfinite(chunk_sum):
            raise FloatingPointError(f'Non-finite full-target loss at task range [{start},{stop})')
        squared_error_sum.add_(chunk_sum.detach())
        (chunk_sum / (denominator * loss_divisor)).backward()
        # Do not collect predictions or losses with live PFN activation graphs.
        del prediction, chunk_sum
        chunks += 1
    input_gradients = tuple(leaf.grad for leaf in leaves)
    if train_features:
        if any(value is None for value in input_gradients):
            raise RuntimeError('Scalar PFN blocked the required Xc/Xq input gradient')
        if not all(torch.isfinite(value).all() for value in input_gradients):
            raise FloatingPointError('Non-finite common-X gradients')
        torch.autograd.backward(originals, input_gradients)
    modules, backbone = _gradient_reports(model, strict_temporal=True)
    return float(squared_error_sum / denominator), {
        'objective': _objective_label(loss_name),
        'loss_divisor': float(loss_divisor),
        'batch_size': b, 'horizon': h, 'channels': input_channels,
        'feature_count': int(originals[0].shape[-1]),
        'target_chunk_size': int(target_chunk_size), 'target_chunks': chunks,
        'target_chunking_applied': True, 'output_mode': 'multi_output',
        'scalar_task_core': True,
        'target_tasks': task_count, 'target_elements': denominator,
        'targets_per_episode': c, 'target_coverage': f'{c}/{input_channels}',
        'input_grad_norm': {
            'context': _gradient_norm(input_gradients[0]),
            'query': _gradient_norm(input_gradients[1]),
        },
        'input_grad_finite': True,
        'module_gradients': modules,
        'backbone_gradients': backbone,
        'backbone_parameter_gradients_absent': all(p.grad is None for p in model.backbone.parameters()),
        'execution': ('two-stage VJP; generator once; PFN graph released per target chunk'
                      if train_features else 'frozen generator; PFN backward per target chunk'),
        'debug_only': bool(model.backbone.debug_only),
    }


def monolithic_full_loss(model, batch: EpisodeBatch) -> Tensor:
    """Small-fixture reference; retains the full PFN graph and is not a trainer."""
    b, _, c = _check_training_contract(model, batch)
    loss_name = training_loss_name(model)
    scalar_tasks = isinstance(model.backbone, ScalarBackbone)
    if scalar_tasks:
        model.backbone.check_task_batch(b * c, batch.inputs.z_context.shape[1])
    features, normalized_context, stats = model.make_features(batch.inputs)
    labels, baseline_query = model.pfn_targets(normalized_context, batch.inputs)
    if not scalar_tasks:
        prediction = model.predict_normalized(features, labels.detach())
        truth = stats.normalize(batch.target.detach()).detach()
        return _loss_sum(prediction, truth, loss_name, baseline_query) / truth.numel()
    truth = _target_truth(batch, stats)
    baseline_tasks = (baseline_query.transpose(1, 2).reshape(b * c, -1)
                      if baseline_query is not None else None)
    prediction = torch.cat([prediction for _, _, prediction in model.backbone.iter_task_predictions(
        features.x_context, labels.detach(), features.x_query,
        task_chunk_size=b * c, checkpoint_tasks=False)], dim=0)
    return _loss_sum(prediction, truth, loss_name, baseline_tasks) / truth.numel()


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
    if not isinstance(model.backbone, ScalarBackbone):
        return {'status': 'not_applicable', 'chunk_sizes': [],
                'reason': 'Backend has no internal scalar task decomposition; target task chunking is unused',
                'debug_only': bool(model.backbone.debug_only)}
    device = inputs.z_context.device
    cuda_devices = [] if device.type != 'cuda' else [device.index if device.index is not None else torch.cuda.current_device()]
    training = model.training
    try:
        model.eval()
        with torch.random.fork_rng(devices=cuda_devices):
            features, z, _ = model.make_features(inputs)
            z, _ = model.pfn_targets(z, inputs)
            b, l, c = z.shape
            total = b * c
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
                model.backbone.check_task_batch(min(total, chunk), l)
                torch.random.set_rng_state(cpu_rng)
                for idx, state in cuda_rng.items():
                    torch.cuda.set_rng_state(state, idx)
                outputs = [prediction for _, _, prediction in model.backbone.iter_task_predictions(
                    features.x_context, z, features.x_query,
                    task_chunk_size=int(chunk), checkpoint_tasks=False)]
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
    frozen_names = [name for name, parameter in model.named_parameters() if not parameter.requires_grad]
    trainable_names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    # Frozen modules run in eval mode, so their buffers must also stay fixed.
    for prefix, module in [('backbone', model.backbone), ('feature_generator', model.feature_generator)]:
        if not any(parameter.requires_grad for parameter in module.parameters()):
            frozen_names.extend(f'{prefix}.{name}' for name, _ in module.named_buffers())
    frozen_before = state_digest(model, frozen_names)
    trainable_before = state_digest(model, trainable_names)
    backbone_before = state_digest(model.backbone)
    generator_before = state_digest(model.feature_generator)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    if cuda:
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    loss, report = full_target_backward(model, batch, target_chunk_size=target_chunk_size)
    if grad_clip is not None:
        norm = torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), grad_clip,
                                             error_if_nonfinite=True)
        report['gradient_norm_before_clipping'] = float(norm)
    optimizer.step()
    if cuda:
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started
    frozen_after = state_digest(model, frozen_names)
    if frozen_after != frozen_before:
        raise RuntimeError('Frozen model parameters/buffers changed in the profile update')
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
        'trainable_state_changed': state_digest(model, trainable_names) != trainable_before,
        'feature_generator_state_changed': state_digest(model.feature_generator) != generator_before,
        'backbone_state_changed': state_digest(model.backbone) != backbone_before,
        'actual_limix_gpu_update': (
            cuda and not model.backbone.debug_only and
            model.backbone.identity().get('adapter') == 'LimiXBackbone'),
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
