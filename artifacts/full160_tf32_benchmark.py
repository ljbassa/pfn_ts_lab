"""Disposable TF32 measurements; never write model state or source-run artifacts."""
from __future__ import annotations

import argparse
from copy import deepcopy
import gc
import json
import os
from pathlib import Path
import signal
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import torch
from pfn_ts.data.episodes import EpisodeBatch, ForecastInputs
from pfn_ts.engine.repro import seed_all, state_digest
from pfn_ts.synthetic import checkpoints
from pfn_ts.synthetic.optimization import full_target_backward


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--pause-pid', type=int, required=True)
    parser.add_argument('--chunk-size', type=int, required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    if args.chunk_size < 1:
        parser.error('--chunk-size must be positive')
    checkpoint = Path(args.checkpoint).resolve()
    out = Path(args.out).resolve()
    if out.exists():
        raise FileExistsError(out)
    if out.is_relative_to(checkpoint.parent):
        raise ValueError('Benchmark output must be outside the source run directory')
    if not out.parent.is_dir():
        raise FileNotFoundError(out.parent)
    cmdline = Path(f'/proc/{args.pause_pid}/cmdline').read_bytes().replace(b'\0', b' ')
    if b'synthetic_experiments.py train' not in cmdline:
        raise RuntimeError('Pause target is not the expected synthetic trainer')

    torch.set_num_threads(2)
    original_precision = torch.get_float32_matmul_precision()
    report = dict(
        checkpoint=str(checkpoint), chunk_size=args.chunk_size, results=[],
        scope='Same checkpoint weights, optimizer state and fixed random synthetic C160 batch per trial; one highest-FP32 and two high-TF32 updates',
        timing_scope='Full-target backward, gradient clipping and AdamW step; excludes model loading, state restoration and numerical diagnostics',
        numerical_note='Measurements only: no threshold establishes equivalent training or forecast quality. TF32 changes internal GEMM precision; tensor storage stays FP32.',
        paused_pid=args.pause_pid, allocator_fraction=0.84, threads=2,
        initial_matmul_precision=original_precision,
        initial_tf32_environment=os.environ.get('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE'),
        status='running',
    )
    paused = False

    def abort(signum, frame):
        raise KeyboardInterrupt(f'signal {signum}')

    signal.signal(signal.SIGTERM, abort)
    started_all = time.perf_counter()
    try:
        paused = True
        os.kill(args.pause_pid, signal.SIGSTOP)
        print(json.dumps({'event': 'trainer_paused', 'pid': args.pause_pid}), flush=True)
        time.sleep(1)
        torch.cuda.set_per_process_memory_fraction(0.84, 0)
        seed_all(20261025, deterministic=True)
        torch.set_float32_matmul_precision('highest')
        model, saved, cfg = checkpoints.load_model(checkpoint, device='cuda:0')
        if (cfg['data']['lookback'], cfg['data']['horizon'], cfg['data']['channels']) != (96, 96, 160):
            raise ValueError('Benchmark requires L96/H96/C160')
        if cfg['training']['batch_size'] != 1 or cfg['training']['grad_accum_steps'] != 1:
            raise ValueError('Benchmark requires batch_size=grad_accum_steps=1')
        if any(p.requires_grad for p in model.backbone.parameters()):
            raise ValueError('This diagnostic is for the frozen-backbone run only')
        if any(p.dtype != torch.float32 for p in model.parameters()):
            raise ValueError('Expected FP32 model parameters')
        model.backbone.check_task_batch(args.chunk_size, 96)
        report.update(source_update=saved['global_update'], torch=str(torch.__version__),
                      gpu=torch.cuda.get_device_name(0), input_seed=20261025,
                      input_shape=[1, 192, 160], amp=False, tensor_dtype='float32')
        frozen_before = state_digest(model.backbone)
        b, l, h, c = 1, 96, 96, 160
        seed_all(20261025, deterministic=True)
        z = torch.randn(b, l+h, c, device='cuda:0')
        times = torch.arange(l+h, device='cuda:0', dtype=torch.float64)[None]
        batch = EpisodeBatch(ForecastInputs(z[:, :l], times[:, :l], times[:, l:]),
                             z[:, l:], torch.zeros(b, dtype=torch.long, device='cuda:0'))
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(model.optimizer_groups(), weight_decay=cfg['training']['weight_decay'])
        reference_gradient = reference_prediction = reference_loss = None

        for trial, precision in enumerate(('highest', 'high', 'high')):
            result = dict(trial=trial, matmul_precision=precision, status='running')
            report['results'].append(result)
            print(json.dumps({'event': 'trial_started', **result}), flush=True)
            torch.set_float32_matmul_precision(precision)
            result['allow_tf32'] = torch.backends.cuda.matmul.allow_tf32
            model.feature_generator.load_state_dict(saved['feature_state'], strict=True)
            optimizer.load_state_dict(deepcopy(saved['optimizer']))
            optimizer.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            seed_all(20261025, deterministic=True)
            model.train()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            loss, detail = full_target_backward(model, batch, target_chunk_size=args.chunk_size)
            torch.cuda.synchronize()
            backward_seconds = time.perf_counter() - started

            # Exclude CPU copies and numerical comparisons from update timing.
            missing = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
            if missing:
                raise RuntimeError(f'Missing trainable gradients: {missing}')
            gradient = torch.cat([p.grad.detach().flatten().cpu() for p in params]).double()
            if reference_gradient is None:
                reference_gradient, reference_loss = gradient.clone(), loss
            reference_norm = reference_gradient.norm()
            difference = gradient - reference_gradient
            result.update(
                loss=loss,
                loss_absolute_difference_vs_highest=abs(loss-reference_loss),
                loss_relative_difference_vs_highest=abs(loss-reference_loss)/max(abs(reference_loss), 1e-30),
                gradients_finite=bool(torch.isfinite(gradient).all()),
                gradient_reference_l2=float(reference_norm),
                gradient_l2=float(gradient.norm()),
                gradient_difference_l2=float(difference.norm()),
                gradient_relative_l2_vs_highest=float(difference.norm()/reference_norm.clamp_min(1e-30)),
                gradient_cosine_similarity_vs_highest=float(torch.dot(gradient, reference_gradient)/(gradient.norm()*reference_norm).clamp_min(1e-30)),
                gradient_max_absolute_difference_vs_highest=float(difference.abs().max()),
                target_tasks=detail['target_tasks'], feature_count=detail['feature_count'],
            )
            del gradient, difference

            torch.cuda.synchronize()
            started = time.perf_counter()
            norm = torch.nn.utils.clip_grad_norm_(params, cfg['training']['clip_grad_norm'], error_if_nonfinite=True)
            optimizer.step()
            torch.cuda.synchronize()
            optimizer_seconds = time.perf_counter()-started
            result.update(
                backward_seconds=backward_seconds,
                clip_and_optimizer_seconds=optimizer_seconds,
                update_seconds=backward_seconds+optimizer_seconds,
                gradient_norm_before_clipping=float(norm),
                peak_training_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_training_reserved_bytes=torch.cuda.max_memory_reserved(),
            )

            if trial < 2:
                # Compare predictions from identical pre-update weights.
                model.feature_generator.load_state_dict(saved['feature_state'], strict=True)
                optimizer.zero_grad(set_to_none=True)
                model.backbone.task_chunk_size = args.chunk_size
                model.eval()
                seed_all(20261025, deterministic=True)
                torch.cuda.synchronize()
                started = time.perf_counter()
                with torch.no_grad():
                    prediction = model(batch.inputs)
                torch.cuda.synchronize()
                result['prediction_seconds'] = time.perf_counter()-started
                prediction = prediction.detach().cpu().double()
                if reference_prediction is None:
                    reference_prediction = prediction.clone()
                difference = prediction-reference_prediction
                result.update(
                    predictions_finite=bool(torch.isfinite(prediction).all()),
                    prediction_max_absolute_difference_vs_highest=float(difference.abs().max()),
                    prediction_rmse_difference_vs_highest=float(difference.square().mean().sqrt()),
                    prediction_reference_rms=float(reference_prediction.square().mean().sqrt()),
                )
                del prediction, difference
            result['status'] = 'measured'
            out.write_text(json.dumps(report, indent=2, allow_nan=False))
            print(json.dumps({'event': 'trial_done', **result}), flush=True)

        report['frozen_backbone_unchanged'] = state_digest(model.backbone) == frozen_before
        baseline = report['results'][0]['update_seconds']
        tf32_times = [row['update_seconds'] for row in report['results'][1:]]
        report.update(status='measured', tf32_mean_update_seconds=sum(tf32_times)/len(tf32_times),
                      speedup_vs_single_highest_trial=baseline/(sum(tf32_times)/len(tf32_times)))
    except BaseException as exc:
        report.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        # Resume before diagnostics or report IO, including on OOM and interruption.
        if paused:
            try:
                os.kill(args.pause_pid, signal.SIGCONT)
                report['trainer_resumed'] = True
                print(json.dumps({'event': 'trainer_resumed', 'pid': args.pause_pid}), flush=True)
            except ProcessLookupError:
                report['trainer_resumed'] = False
                report['trainer_resume_error'] = 'Trainer process no longer exists'
        report['total_wall_seconds'] = time.perf_counter()-started_all
        torch.set_float32_matmul_precision(original_precision)
        out.write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
