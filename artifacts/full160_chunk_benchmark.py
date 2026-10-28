"""Bounded disposable chunk benchmark; automatically resumes the paused trainer."""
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
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--pause-pid', type=int, required=True)
    parser.add_argument('--chunks', nargs='+', type=int, default=[1, 2, 4, 6, 7])
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    cmdline = Path(f'/proc/{args.pause_pid}/cmdline').read_bytes().replace(b'\0', b' ')
    if b'synthetic_experiments.py train' not in cmdline:
        raise RuntimeError('Pause target is not the expected synthetic trainer')
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.84, 0)
    report = dict(checkpoint=args.checkpoint, chunks=args.chunks, results=[],
                  scope='Fixed random C160 input, restored real checkpoint weights and optimizer per trial; excludes loading/checkpoint IO',
                  paused_pid=args.pause_pid, allocator_fraction=0.84)
    paused = False
    def abort(signum, frame):
        raise KeyboardInterrupt(f'signal {signum}')
    signal.signal(signal.SIGTERM, abort)
    try:
        os.kill(args.pause_pid, signal.SIGSTOP)
        paused = True
        print(json.dumps({'event': 'trainer_paused', 'pid': args.pause_pid}), flush=True)
        time.sleep(1)
        seed_all(20261025, deterministic=True)
        model, saved, cfg = checkpoints.load_model(args.checkpoint, device='cuda:0')
        model.train()
        assert cfg['data']['channels'] == 160
        assert cfg['training']['batch_size'] == cfg['training']['grad_accum_steps'] == 1
        report['source_update'] = saved['global_update']
        frozen_before = state_digest(model.backbone)
        b, l, h, c = 1, cfg['data']['lookback'], cfg['data']['horizon'], 160
        z = torch.randn(b, l+h, c, device='cuda:0')
        times = torch.arange(l+h, device='cuda:0', dtype=torch.float64)[None]
        batch = EpisodeBatch(ForecastInputs(z[:, :l], times[:, :l], times[:, l:]),
                             z[:, l:], torch.zeros(b, dtype=torch.long, device='cuda:0'))
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(model.optimizer_groups(), weight_decay=cfg['training']['weight_decay'])
        ref_gradient = ref_prediction = None
        ref_loss = None
        for chunk in args.chunks:
            result = dict(chunk=chunk, status='running', update_seconds=[])
            report['results'].append(result)
            print(json.dumps({'event': 'chunk_started', 'chunk': chunk}), flush=True)
            try:
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                for repeat in range(2):
                    model.feature_generator.load_state_dict(saved['feature_state'])
                    optimizer.load_state_dict(deepcopy(saved['optimizer']))
                    optimizer.zero_grad(set_to_none=True)
                    seed_all(20261025, deterministic=True)
                    model.train()
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    loss, detail = full_target_backward(model, batch, target_chunk_size=chunk)
                    torch.cuda.synchronize()
                    backward_seconds = time.perf_counter() - started
                    if repeat == 0:
                        gradient = torch.cat([p.grad.detach().flatten().cpu() for p in params])
                        if ref_gradient is None:
                            ref_gradient, ref_loss = gradient, loss
                        result['gradient_relative_l2_vs_chunk1'] = float((gradient-ref_gradient).norm()/ref_gradient.norm())
                        result['loss_absolute_difference_vs_chunk1'] = abs(loss-ref_loss)
                        del gradient
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    torch.nn.utils.clip_grad_norm_(params, cfg['training']['clip_grad_norm'], error_if_nonfinite=True)
                    optimizer.step()
                    torch.cuda.synchronize()
                    seconds = backward_seconds + time.perf_counter() - started
                    result['update_seconds'].append(seconds)
                    print(json.dumps({'event': 'trial_done', 'chunk': chunk, 'repeat': repeat,
                                      'seconds': seconds, 'peak_GiB': torch.cuda.max_memory_allocated()/2**30}), flush=True)
                result['peak_training_allocated_bytes'] = torch.cuda.max_memory_allocated()
                result['peak_training_reserved_bytes'] = torch.cuda.max_memory_reserved()
                model.feature_generator.load_state_dict(saved['feature_state'])
                model.backbone.task_chunk_size = chunk
                model.eval()
                torch.cuda.synchronize()
                started = time.perf_counter()
                with torch.no_grad():
                    prediction = model(batch.inputs)
                torch.cuda.synchronize()
                result['validation_episode_seconds'] = time.perf_counter() - started
                prediction = prediction.cpu()
                if ref_prediction is None:
                    ref_prediction = prediction
                result['max_prediction_difference_vs_chunk1'] = float((prediction-ref_prediction).abs().max())
                if not torch.allclose(prediction, ref_prediction, atol=1e-5, rtol=1e-4):
                    raise RuntimeError('Chunk prediction invariance failed')
                if result['gradient_relative_l2_vs_chunk1'] > 1e-4:
                    raise RuntimeError('Chunk gradient invariance failed')
                result['status'] = 'passed'
                result['mean_update_seconds'] = sum(result['update_seconds'])/len(result['update_seconds'])
            except torch.cuda.OutOfMemoryError as exc:
                result.update(status='allocator_cap_oom', error=str(exc))
                optimizer.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
            out.write_text(json.dumps(report, indent=2))
            print(json.dumps(result), flush=True)
        report['frozen_backbone_unchanged'] = state_digest(model.backbone) == frozen_before
    finally:
        if paused:
            os.kill(args.pause_pid, signal.SIGCONT)
            report['trainer_resumed'] = True
            print(json.dumps({'event': 'trainer_resumed', 'pid': args.pause_pid}), flush=True)
        out.write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
