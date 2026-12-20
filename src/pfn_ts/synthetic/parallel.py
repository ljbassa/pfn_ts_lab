"""Target parallelism with the single-device floating-point accumulation order.

Only frozen PFN tasks run on worker devices. The original temporal graph,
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

from ..backbones.registry import build_backbone, NATIVE_PFNS
from ..backbones.base import ScalarBackbone
from .optimization import (_check_training_contract, _target_truth,
                           _gradient_reports, full_target_backward, training_loss_name,
                           _loss_sum, _objective_label)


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
            xc, xq, normalized, truth, baseline, loss_name, denominator, divisor, chunk_size, ranges = request
            leaves = tuple(torch.from_numpy(value).to(device).requires_grad_(True) for value in (xc, xq))
            normalized = torch.from_numpy(normalized).to(device)
            truth = torch.from_numpy(truth).to(device)
            baseline = None if baseline is None else torch.from_numpy(baseline).to(device)
            for start, stop, prediction in backbone.iter_task_predictions(
                    leaves[0], normalized, leaves[1], task_chunk_size=chunk_size,
                    checkpoint_tasks=False, task_start=ranges[0][0], task_stop=ranges[-1][1]):
                # Reset only leaf gradients; PFN parameters stay frozen. This
                # yields each canonical chunk's contribution before any summing.
                for leaf in leaves:
                    leaf.grad = None
                if prediction.shape != truth[start:stop].shape:
                    raise RuntimeError('Scalar PFN output shape violates target-task contract')
                chunk_sum = _loss_sum(prediction, truth[start:stop], loss_name,
                                      None if baseline is None else baseline[start:stop])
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
    """One ordinary device, or persistent frozen-PFN workers on N devices.

    Multi-GPU devices must be distinct and match in hardware. Repeated CPU
    devices are accepted only for debug_ridge tests. Original chunk boundaries
    and accumulation order are preserved, including across episode boundaries.
    """

    def __init__(self, model, devices, *, startup_timeout=180.0):
        self.model = model
        self.devices = tuple(torch.device(value) for value in devices)
        self._processes = []
        self._connections = []
        self._reader = None
        self._closed = False
        if not self.devices:
            raise ValueError('At least one target device is required')
        if self.devices[0] != next(model.parameters()).device:
            raise ValueError('First target device must match the model/primary device')
        if len(self.devices) == 1:
            # Placement only: all backends/policies supported by the ordinary
            # backward remain available, and no process or thread is created.
            return
        if all(device.type == 'cpu' for device in self.devices):
            if not model.backbone.debug_only:
                raise ValueError('CPU target parallelism is only for debug_ridge tests')
        elif any(device.type != 'cuda' or device.index is None for device in self.devices):
            raise ValueError('Target parallelism requires explicit CUDA device indices')
        else:
            if len(set(self.devices)) != len(self.devices):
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
        if not model.backbone.debug_only and model.cfg['backbone']['name'] not in NATIVE_PFNS:
            raise ValueError('Target parallelism requires a native PFN or debug_ridge')
        settings = dict(threads=torch.get_num_threads(),
                        deterministic=torch.are_deterministic_algorithms_enabled(),
                        warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                        matmul_precision=torch.get_float32_matmul_precision(),
                        matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                        cudnn_tf32=torch.backends.cudnn.allow_tf32,
                        cudnn_benchmark=torch.backends.cudnn.benchmark,
                        cudnn_deterministic=torch.backends.cudnn.deterministic)
        context = mp.get_context('spawn')
        state = {key: _array(value) for key, value in model.backbone.state_dict().items()}
        try:
            for device in self.devices[1:]:
                parent, child = context.Pipe()
                backbone_config=deepcopy(model.cfg['backbone'])
                fixed_input_features=getattr(model.backbone,'fixed_input_features',0)
                if fixed_input_features:
                    backbone_config['fixed_input_features']=fixed_input_features
                process = context.Process(target=_worker, args=(
                    child, backbone_config, state, str(device), settings), daemon=True)
                self._connections.append(parent)
                self._processes.append(process)
                try:
                    process.start()
                finally:
                    child.close()
            for index in range(len(self._processes)):
                kind, value = self._receive(index, timeout=startup_timeout)
                if kind != 'ready':
                    raise RuntimeError(f'Unexpected target worker startup message: {kind}: {value}')
            self._reader = ThreadPoolExecutor(max_workers=len(self._processes), thread_name_prefix='target-results')
        except BaseException:
            self.close()
            raise

    def _receive(self, index, timeout=None):
        deadline = time.monotonic() + timeout if timeout is not None else None
        connection, process = self._connections[index], self._processes[index]
        while True:
            if self._closed:
                raise RuntimeError('Target executor is closed')
            try:
                if connection.poll(0.2):
                    kind, value = connection.recv()
                    if kind == 'error':
                        raise RuntimeError(f'Target worker {index + 1} failed:\n{value}')
                    return kind, value
            except (EOFError, OSError, ValueError) as exc:
                raise RuntimeError('Target worker connection closed unexpectedly') from exc
            if not process.is_alive():
                raise RuntimeError(f'Target worker {index + 1} exited with code {process.exitcode}')
            if deadline is not None and time.monotonic() >= deadline:
                raise RuntimeError(f'Timed out starting target worker {index + 1}')

    def backward(self, batch, *, target_chunk_size, loss_divisor=1.0):
        if self._closed:
            raise RuntimeError('Target executor is closed')
        try:
            return self._backward(batch, target_chunk_size=target_chunk_size, loss_divisor=loss_divisor)
        except BaseException:
            self.close()
            raise

    def _collect(self, index, ranges):
        # Drain while the primary GPU computes. A synchronous send/recv after
        # the primary half would block the worker on the small OS pipe buffer
        # and serialize almost the entire second half.
        results = []
        for expected_start, _ in ranges:
            kind, value = self._receive(index)
            if kind != 'chunk' or value[0] != expected_start:
                raise RuntimeError('Target worker changed canonical chunk order')
            results.append(value)
        kind, memory = self._receive(index)
        if kind != 'done':
            raise RuntimeError('Target worker did not complete all chunks')
        return results, memory

    def _backward(self, batch, *, target_chunk_size, loss_divisor):
        for index, process in enumerate(self._processes):
            if not process.is_alive():
                raise RuntimeError(f'Target worker {index + 1} exited with code {process.exitcode}')
        b, h, c = _check_training_contract(self.model, batch)
        loss_name = training_loss_name(self.model)
        if batch.inputs.z_context.device != self.devices[0]:
            raise ValueError('Batch must be on the primary target device')
        if isinstance(target_chunk_size, bool) or int(target_chunk_size) != target_chunk_size or target_chunk_size < 1:
            raise ValueError('target_chunk_size must be a positive integer')
        if not math.isfinite(loss_divisor) or loss_divisor <= 0:
            raise ValueError('loss_divisor must be positive and finite')
        chunk_size = int(target_chunk_size)
        ranges = [(start, min(b*c, start+chunk_size)) for start in range(0, b*c, chunk_size)]
        active = min(len(self.devices), len(ranges))
        if active == 1:
            loss, report = full_target_backward(self.model, batch, target_chunk_size=chunk_size,
                                                loss_divisor=loss_divisor)
            report.update(devices=[str(device) for device in self.devices],
                          active_devices=[str(self.devices[0])],
                          chunks_per_device=[report['target_chunks'], *([0] * (len(self.devices)-1))],
                          ordered_chunk_accumulation=True, worker_memory=[])
            return loss, report
        self.model.backbone.check_task_batch(min(b * c, chunk_size), batch.inputs.z_context.shape[1])
        features, normalized, stats = self.model.make_features(batch.inputs)
        labels, baseline_query = self.model.pfn_targets(normalized, batch.inputs)
        originals = (features.x_context, features.x_query)
        if not all(value.requires_grad for value in originals):
            raise RuntimeError('Temporal Xc/Xq detached before the two-stage VJP')
        leaves = tuple(value.detach().requires_grad_(True) for value in originals)
        truth = _target_truth(batch, stats)
        baseline_tasks = (baseline_query.transpose(1, 2).reshape(b*c, h)
                          if baseline_query is not None else None)
        denominator = b*h*c
        # Distribute whole canonical chunks in contiguous, balanced ranges.
        # Extra devices stay idle when a microbatch has fewer chunks than GPUs.
        quotient, remainder = divmod(len(ranges), active)
        sizes = [quotient + (index < remainder) for index in range(active)]
        partitions, cursor = [], 0
        for size in sizes:
            partitions.append(ranges[cursor:cursor+size])
            cursor += size
        payload = tuple(_array(value) for value in (*leaves, labels, truth))
        pending = []
        for index, partition in enumerate(partitions[1:]):
            try:
                self._connections[index].send((*payload,
                    None if baseline_tasks is None else _array(baseline_tasks), loss_name,
                    denominator, loss_divisor, chunk_size, partition))
            except (EOFError, OSError) as exc:
                raise RuntimeError('Target worker connection closed unexpectedly') from exc
            # Each worker is drained independently while the primary computes;
            # waiting for an earlier worker must not stall later GPU work.
            pending.append(self._reader.submit(self._collect, index, partition))
        squared_error_sum = batch.target.new_zeros(())
        for start, stop, prediction in self.model.backbone.iter_task_predictions(
                leaves[0], labels.detach(), leaves[1], task_chunk_size=chunk_size,
                checkpoint_tasks=False, task_stop=partitions[0][-1][1]):
            if prediction.shape != truth[start:stop].shape:
                raise RuntimeError('Scalar PFN output shape violates target-task contract')
            chunk_sum = _loss_sum(prediction, truth[start:stop], loss_name,
                                  None if baseline_tasks is None else baseline_tasks[start:stop])
            if not torch.isfinite(chunk_sum):
                raise FloatingPointError(f'Non-finite full-target loss at task range [{start},{stop})')
            squared_error_sum.add_(chunk_sum.detach())
            (chunk_sum/(denominator*loss_divisor)).backward()
            del prediction, chunk_sum
        worker_memory = []
        # Futures can finish in any order, but apply their individual chunk
        # results in original target order. Never reduce worker-local sums.
        for future in pending:
            results, memory = future.result()
            worker_memory.append(memory)
            for value in results:
                _, chunk_sum, *gradients = value
                squared_error_sum.add_(torch.from_numpy(chunk_sum).to(squared_error_sum))
                for leaf, gradient in zip(leaves, gradients):
                    if leaf.grad is None:
                        raise RuntimeError('Missing primary common-X gradient')
                    leaf.grad.add_(torch.from_numpy(gradient).to(leaf))
        gradients = tuple(leaf.grad for leaf in leaves)
        if not all(value is not None and torch.isfinite(value).all() for value in gradients):
            raise FloatingPointError('Non-finite common-X gradients')
        torch.autograd.backward(originals, gradients)
        modules, backbone = _gradient_reports(self.model, strict_temporal=True)
        return float(squared_error_sum/denominator), dict(
            objective=_objective_label(loss_name), loss_divisor=float(loss_divisor),
            batch_size=b, horizon=h, channels=c, feature_count=int(originals[0].shape[-1]),
            target_chunk_size=chunk_size, target_chunks=len(ranges), target_tasks=b*c,
            target_chunking_applied=True, output_mode='multi_output', scalar_task_core=True,
            target_elements=denominator, targets_per_episode=c, target_coverage=f'{c}/{c}',
            input_grad_norm=dict(context=float(gradients[0].norm()), query=float(gradients[1].norm())),
            input_grad_finite=True, module_gradients=modules, backbone_gradients=backbone,
            backbone_parameter_gradients_absent=all(p.grad is None for p in self.model.backbone.parameters()),
            execution='N-device PFN targets; original chunk accumulation order; generator once',
            devices=[str(device) for device in self.devices], ordered_chunk_accumulation=True,
            active_devices=[str(device) for device in self.devices[:active]],
            chunks_per_device=[*sizes, *([0] * (len(self.devices)-active))],
            worker_memory=worker_memory,
            debug_only=bool(self.model.backbone.debug_only))

    def close(self):
        if self._closed:
            return
        self._closed = True
        for connection in self._connections:
            connection.close()
        started = [process for process in self._processes if process.pid is not None]
        for process in started:
            if process.is_alive():
                process.terminate()
        for process in started:
            process.join(timeout=10)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
        if self._reader is not None:
            self._reader.shutdown(wait=True, cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, tb):
        self.close()
