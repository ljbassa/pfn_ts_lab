"""Target parallelism with the single-device floating-point accumulation order.

Only frozen PFN tasks run on the second device. The original temporal graph,
sampler, optimizer, validation and checkpoints remain on the primary device.
Each worker chunk returns its own common-X gradients: reducing a worker's
chunks first would change FP32 addition order and the training trajectory.
"""
from __future__ import annotations

from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
import math
import multiprocessing as mp
import os
import time
import traceback

import torch

from ..backbones.registry import build_backbone
from ..backbones.base import ScalarBackbone
from .optimization import (_check_training_contract, _target_truth,
                           _gradient_reports, full_target_backward)


def _array(tensor):
    return tensor.detach().cpu().contiguous().numpy().copy()


def _worker(connection, backbone_config, state, device_name, settings):
    """Spawned process: no parent CUDA context or global RNG is shared."""
    try:
        device = torch.device(device_name)
        if device.type == 'cuda':
            torch.cuda.set_device(device)
        torch.set_num_threads(settings['threads'])
        torch.use_deterministic_algorithms(settings['deterministic'],
                                          warn_only=settings['warn_only'])
        torch.set_float32_matmul_precision(settings['matmul_precision'])
        torch.backends.cuda.matmul.allow_tf32 = settings['matmul_tf32']
        torch.backends.cudnn.allow_tf32 = settings['cudnn_tf32']
        torch.backends.cudnn.benchmark = settings['cudnn_benchmark']
        torch.backends.cudnn.deterministic = settings['cudnn_deterministic']
        backbone = build_backbone(backbone_config)
        backbone.load_state_dict({key: torch.from_numpy(value) for key, value in state.items()}, strict=True)
        backbone.configure_policy('frozen', 0)
        backbone.to(device).eval()
        connection.send(('ready', None))
        while True:
            request = connection.recv()
            if request is None:
                break
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
            xc, xq, normalized, truth, denominator, divisor, chunk_size, ranges = request
            leaves = tuple(torch.from_numpy(value).to(device).requires_grad_(True) for value in (xc, xq))
            normalized = torch.from_numpy(normalized).to(device)
            truth = torch.from_numpy(truth).to(device)
            for start, stop, prediction in backbone.iter_task_predictions(
                    leaves[0], normalized, leaves[1], task_chunk_size=chunk_size,
                    checkpoint_tasks=False, task_start=ranges[0][0], task_stop=ranges[-1][1]):
                # Reset only leaf gradients; PFN parameters stay frozen. This
                # yields each canonical chunk's contribution before any summing.
                for leaf in leaves:
                    leaf.grad = None
                if prediction.shape != truth[start:stop].shape:
                    raise RuntimeError('Scalar PFN output shape violates target-task contract')
                chunk_sum = (prediction - truth[start:stop]).square().sum()
                if not torch.isfinite(chunk_sum):
                    raise FloatingPointError(f'Non-finite parallel target loss at [{start},{stop})')
                (chunk_sum / (denominator * divisor)).backward()
                if any(leaf.grad is None or not torch.isfinite(leaf.grad).all() for leaf in leaves):
                    raise FloatingPointError('Missing/non-finite worker common-X gradients')
                # Plain arrays avoid CUDA IPC ownership and torch shared-memory
                # lifetime hazards. The pipe bounds queued results/backpressure.
                connection.send(('chunk', (start, _array(chunk_sum),
                                           *(_array(leaf.grad) for leaf in leaves))))
                del prediction, chunk_sum
            connection.send(('done', dict(pid=os.getpid(), device=str(device),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
                peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type == 'cuda' else None)))
            del leaves, normalized, truth
    except BaseException:
        try:
            connection.send(('error', traceback.format_exc()))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        connection.close()


class TargetParallelExecutor:
    """Persistent two-device frozen-PFN executor; use as a context manager.

    CUDA devices must be distinct and match in hardware. Two CPU devices are
    accepted only for debug_ridge process/equivalence tests. Original chunk
    boundaries are preserved, including chunks crossing episode boundaries.
    """

    def __init__(self, model, devices, *, startup_timeout=180.0):
        self.model = model
        self.devices = tuple(torch.device(value) for value in devices)
        self._process = None
        self._connection = None
        self._reader = None
        self._closed = False
        if len(self.devices) != 2:
            raise ValueError('Target parallelism requires exactly two devices')
        primary = next(model.parameters()).device
        if self.devices[0] != primary:
            raise ValueError('First target device must match the model/primary device')
        if all(device.type == 'cpu' for device in self.devices):
            if not model.backbone.debug_only:
                raise ValueError('CPU target parallelism is only for debug_ridge tests')
        elif any(device.type != 'cuda' or device.index is None for device in self.devices):
            raise ValueError('Target parallelism requires explicit CUDA device indices')
        else:
            if self.devices[0] == self.devices[1]:
                raise ValueError('Target devices must be distinct GPUs')
            properties = [torch.cuda.get_device_properties(device) for device in self.devices]
            if any((p.name, p.major, p.minor) != (properties[0].name, properties[0].major, properties[0].minor)
                   for p in properties[1:]):
                raise ValueError('Exact target parallelism requires matching GPU hardware')
        if any(parameter.requires_grad for parameter in model.backbone.parameters()):
            raise ValueError('Target parallelism requires a frozen PFN')
        if not isinstance(model.backbone, ScalarBackbone):
            raise ValueError('Target parallelism requires a scalar-task PFN')
        if not any(parameter.requires_grad for parameter in model.feature_generator.parameters()):
            raise ValueError('Target parallelism requires trainable temporal features')
        # Standard LimiX fixes per-forward feature randomness and disables
        # dropout. Other stochastic backbones need a separate RNG contract.
        if not model.backbone.debug_only and model.cfg['backbone']['name'] != 'limix':
            raise ValueError('Target parallelism supports LimiX or debug_ridge only')
        settings = dict(threads=torch.get_num_threads(),
                        deterministic=torch.are_deterministic_algorithms_enabled(),
                        warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                        matmul_precision=torch.get_float32_matmul_precision(),
                        matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                        cudnn_tf32=torch.backends.cudnn.allow_tf32,
                        cudnn_benchmark=torch.backends.cudnn.benchmark,
                        cudnn_deterministic=torch.backends.cudnn.deterministic)
        context = mp.get_context('spawn')
        parent, child = context.Pipe()
        self._connection = parent
        self._process = context.Process(target=_worker, args=(
            child, deepcopy(model.cfg['backbone']),
            {key: _array(value) for key, value in model.backbone.state_dict().items()},
            str(self.devices[1]), settings), daemon=True)
        try:
            self._process.start()
            child.close()
            kind, value = self._receive(timeout=startup_timeout)
            if kind != 'ready':
                raise RuntimeError(f'Unexpected target worker startup message: {kind}: {value}')
            self._reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix='target-results')
        except BaseException:
            child.close()
            self.close()
            raise

    def _receive(self, timeout=None):
        deadline = time.monotonic() + timeout if timeout is not None else None
        while True:
            try:
                if self._connection.poll(0.2):
                    kind, value = self._connection.recv()
                    if kind == 'error':
                        raise RuntimeError(f'Target worker failed:\n{value}')
                    return kind, value
            except (EOFError, OSError) as exc:
                raise RuntimeError('Target worker connection closed unexpectedly') from exc
            if not self._process.is_alive():
                raise RuntimeError(f'Target worker exited with code {self._process.exitcode}')
            if deadline is not None and time.monotonic() >= deadline:
                raise RuntimeError('Timed out starting target worker')

    def backward(self, batch, *, target_chunk_size, loss_divisor=1.0):
        if self._closed:
            raise RuntimeError('Target executor is closed')
        try:
            return self._backward(batch, target_chunk_size=target_chunk_size, loss_divisor=loss_divisor)
        except BaseException:
            self.close()
            raise

    def _collect(self, ranges):
        # Drain while the primary GPU computes. A synchronous send/recv after
        # the primary half would block the worker on the small OS pipe buffer
        # and serialize almost the entire second half.
        results = []
        for expected_start, _ in ranges:
            kind, value = self._receive()
            if kind != 'chunk' or value[0] != expected_start:
                raise RuntimeError('Target worker changed canonical chunk order')
            results.append(value)
        kind, memory = self._receive()
        if kind != 'done':
            raise RuntimeError('Target worker did not complete all chunks')
        return results, memory

    def _backward(self, batch, *, target_chunk_size, loss_divisor):
        b, h, c = _check_training_contract(self.model, batch)
        if batch.inputs.z_context.device != self.devices[0]:
            raise ValueError('Batch must be on the primary target device')
        if isinstance(target_chunk_size, bool) or int(target_chunk_size) != target_chunk_size or target_chunk_size < 1:
            raise ValueError('target_chunk_size must be a positive integer')
        if not math.isfinite(loss_divisor) or loss_divisor <= 0:
            raise ValueError('loss_divisor must be positive and finite')
        chunk_size = int(target_chunk_size)
        self.model.backbone.check_task_batch(min(b * c, chunk_size), batch.inputs.z_context.shape[1])
        ranges = [(start, min(b*c, start+chunk_size)) for start in range(0, b*c, chunk_size)]
        if len(ranges) < 2:
            return full_target_backward(self.model, batch, target_chunk_size=chunk_size,
                                        loss_divisor=loss_divisor)
        features, normalized, stats = self.model.make_features(batch.inputs)
        originals = (features.x_context, features.x_query)
        if not all(value.requires_grad for value in originals):
            raise RuntimeError('Temporal Xc/Xq detached before the two-stage VJP')
        leaves = tuple(value.detach().requires_grad_(True) for value in originals)
        truth = _target_truth(batch, stats)
        denominator = b*h*c
        split = (len(ranges) + 1)//2
        try:
            self._connection.send((*(_array(value) for value in (*leaves, normalized, truth)),
                                   denominator, loss_divisor, chunk_size, ranges[split:]))
        except (EOFError, OSError) as exc:
            raise RuntimeError('Target worker connection closed unexpectedly') from exc
        pending = self._reader.submit(self._collect, ranges[split:])
        squared_error_sum = batch.target.new_zeros(())
        for start, stop, prediction in self.model.backbone.iter_task_predictions(
                leaves[0], normalized.detach(), leaves[1], task_chunk_size=chunk_size,
                checkpoint_tasks=False, task_stop=ranges[split-1][1]):
            if prediction.shape != truth[start:stop].shape:
                raise RuntimeError('Scalar PFN output shape violates target-task contract')
            chunk_sum = (prediction - truth[start:stop]).square().sum()
            if not torch.isfinite(chunk_sum):
                raise FloatingPointError(f'Non-finite full-target loss at task range [{start},{stop})')
            squared_error_sum.add_(chunk_sum.detach())
            (chunk_sum/(denominator*loss_divisor)).backward()
            del prediction, chunk_sum
        results, worker_memory = pending.result()
        for value in results:
            _, chunk_sum, *gradients = value
            squared_error_sum.add_(torch.from_numpy(chunk_sum).to(squared_error_sum))
            for leaf, gradient in zip(leaves, gradients):
                if leaf.grad is None:
                    raise RuntimeError('Missing primary common-X gradient')
                # Match AccumulateGrad's in-place addition once per original
                # chunk. Never pre-sum or average contributions on the worker.
                leaf.grad.add_(torch.from_numpy(gradient).to(leaf))
        gradients = tuple(leaf.grad for leaf in leaves)
        if not all(value is not None and torch.isfinite(value).all() for value in gradients):
            raise FloatingPointError('Non-finite common-X gradients')
        torch.autograd.backward(originals, gradients)
        modules, backbone = _gradient_reports(self.model, strict_temporal=True)
        return float(squared_error_sum/denominator), dict(
            objective='context_normalized_mse', loss_divisor=float(loss_divisor),
            batch_size=b, horizon=h, channels=c, feature_count=int(originals[0].shape[-1]),
            target_chunk_size=chunk_size, target_chunks=len(ranges), target_tasks=b*c,
            target_chunking_applied=True, output_mode='multi_output', scalar_task_core=True,
            target_elements=denominator, targets_per_episode=c, target_coverage=f'{c}/{c}',
            input_grad_norm=dict(context=float(gradients[0].norm()), query=float(gradients[1].norm())),
            input_grad_finite=True, module_gradients=modules, backbone_gradients=backbone,
            backbone_parameter_gradients_absent=all(p.grad is None for p in self.model.backbone.parameters()),
            execution='two-device PFN targets; original chunk accumulation order; generator once',
            devices=[str(device) for device in self.devices], ordered_chunk_accumulation=True,
            worker_memory=worker_memory,
            debug_only=bool(self.model.backbone.debug_only))

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._connection is not None:
            self._connection.close()
        if self._process is not None and self._process.pid is not None:
            # Closing a pipe also interrupts a blocked result send. Termination
            # handles a worker still inside a long CUDA task after a parent error.
            if self._process.is_alive():
                self._process.terminate()
            self._process.join(timeout=10)
            if self._process.is_alive():
                self._process.kill()
                self._process.join(timeout=5)
        if self._reader is not None:
            self._reader.shutdown(wait=True, cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, tb):
        self.close()
