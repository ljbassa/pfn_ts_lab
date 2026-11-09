"""Snapshot an active PFN-only run and evaluate matched initial/last ETT models.

Uses the repository's checkpoint loader, dataset loader, and metric evaluator.
Only execution batching changes, after comparison against saved chunk=1 output.
"""
from copy import deepcopy
from pathlib import Path
import argparse
import csv
import gc
import json
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import torch
from pfn_ts.synthetic import checkpoints
from pfn_ts.synthetic.evaluator import _check_initial
from pfn_ts.multidata.data import read_table
from pfn_ts.data.episodes import EpisodeDataset, collate_episodes
from pfn_ts.engine import evaluator
from pfn_ts.engine.repro import atomic_json, sha256_file, state_digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--snapshots', type=Path,
                        help='Reuse an already fixed initial.pt/last.pt pair')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--task-chunk-size', type=int, default=56)
    parser.add_argument('--cuda-memory-fraction', type=float, default=0.08)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.batch_size < 1 or not 1 <= args.task_chunk_size <= 96:
        raise ValueError('Positive batch size and task chunk <= 96 required')
    if torch.device(args.device).type == 'cuda':
        torch.cuda.set_device(args.device)
        torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction, args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    snapshots = args.out / 'checkpoints'
    snapshots.mkdir()
    # Open once: atomic replacement of a source last.pt cannot mix two versions.
    for name in ('initial.pt', 'last.pt'):
        with ((args.snapshots or args.run) / name).open('rb') as source, (snapshots / name).open('wb') as dest:
            shutil.copyfileobj(source, dest, 1024 * 1024)
    initial = checkpoints.read(snapshots / 'initial.pt')
    selected = checkpoints.read(snapshots / 'last.pt')
    _check_initial(initial, selected)
    if selected['config']['policy'].get('feature_mode') != 'frozen':
        raise ValueError('Expected frozen front for PFN-only evaluation')
    if selected['global_update'] < 1:
        raise ValueError('The selected checkpoint has no fine-tuning updates')
    features_equal = all(torch.equal(v, selected['feature_state'][k])
                         for k, v in initial['feature_state'].items())
    if not features_equal:
        raise ValueError('Front weights changed despite frozen feature policy')
    changed = [key for key, value in initial['backbone_state'].items()
               if not torch.equal(value, selected['backbone_state'][key])]
    if not changed:
        raise ValueError('PFN weights did not change')
    protocol = dict(source_run=str(args.run.resolve()), split='test', allow_test=True,
                    lookback=96, horizon=96, channels=7, stride=1,
                    batch_size=args.batch_size, execution_task_chunk_size=args.task_chunk_size,
                    cuda_memory_fraction=args.cuda_memory_fraction,
                    initial_update=initial['global_update'], selected_update=selected['global_update'],
                    selected_checkpoint='last.pt', validation_best_update=selected['selection']['best_update'],
                    source_run_completed_at_snapshot=(args.run/'training_summary.json').is_file(),
                    source_initialization=selected['provenance'].get('initialization'),
                    feature_weights_unchanged=features_equal,
                    changed_backbone_state_entries=len(changed),
                    checkpoint_sha256={name: sha256_file(snapshots/name) for name in ('initial.pt','last.pt')},
                    test_used_for_training_or_checkpoint_selection=False,
                    model_state_unchanged=None, batching_checks=[], results=[])
    atomic_json(args.out/'snapshot_protocol.json', protocol)
    print(json.dumps({'event':'snapshot_ready', **{k: protocol[k] for k in (
        'selected_update','validation_best_update','feature_weights_unchanged',
        'changed_backbone_state_entries','source_run_completed_at_snapshot')}}), flush=True)
    del initial, selected
    gc.collect()
    # Progress only; underlying dataset batching and evaluation code are unchanged.
    original_loader = evaluator.DataLoader
    def progress_loader(*values, **kwargs):
        loader = original_loader(*values, **kwargs)
        total = len(loader)
        last_log = time.monotonic()
        for index, batch in enumerate(loader, 1):
            yield batch
            if time.monotonic() - last_log >= 25 or index == total:
                print(json.dumps({'event':'progress', 'batch':index,'total_batches':total}), flush=True)
                last_log = time.monotonic()
    evaluator.DataLoader = progress_loader
    for variant, name in [('B1','initial.pt'), ('B2','last.pt')]:
        model, saved, cfg = checkpoints.load_model(snapshots/name, args.device)
        if (cfg['data']['lookback'], cfg['data']['horizon']) != (96, 96):
            raise ValueError('ETT protocol requires L=H=96')
        model.eval()
        before = state_digest(model)
        for dataset in ('ETTh1', 'ETTh2'):
            table = read_table(dataset, ROOT/'assets/data', lookback=96, horizon=96,
                               time_feature_mode=cfg['module'].get('time_feature_mode','relative'),
                           calendar_timezone=cfg['data'].get('calendar_timezone'))
            ds = EpisodeDataset(table, 'test', stride=1)
            # Verify batching on spread-out test origins without using their labels.
            indices = torch.linspace(0, len(ds)-1, args.batch_size).long().tolist()
            examples = [ds[index] for index in indices]
            with torch.no_grad():
                model.chunk = int(cfg['backbone']['task_chunk_size'])
                reference = torch.cat([model(collate_episodes([item]).to(args.device).inputs)
                                       for item in examples])
                model.chunk = args.task_chunk_size
                candidate = model(collate_episodes(examples).to(args.device).inputs)
                maximum = float((candidate-reference).abs().max())
                # Batched FP32 kernels can round differently, especially near
                # raw zero. Bound differences in the units used by both losses.
                observed = collate_episodes(examples).to(args.device).inputs.z_context
                scale = observed.std(1, correction=0).clamp_min(cfg['module']['context_std_eps'])[:,None]
                context_error = float(((candidate-reference).abs()/scale).max())
                metric_error = float(((candidate-reference).abs()/table.train_std.to(args.device)[None,None]).max())
                if max(context_error, metric_error) > 1e-4:
                    raise RuntimeError(f'Batching changed standardized predictions: {context_error}, {metric_error}')
            protocol['batching_checks'].append(dict(dataset=dataset, variant=variant,
                origins=indices, original_task_chunk_size=cfg['backbone']['task_chunk_size'],
                max_absolute_prediction_difference=maximum,
                max_context_standardized_difference=context_error,
                max_train_standardized_difference=metric_error,
                standardized_absolute_tolerance=1e-4, passed=True))
            print(json.dumps({'event':'evaluation_start','dataset':dataset,'variant':variant,
                              'update':saved['global_update'],'origins':len(ds),
                              'batching_max_abs_difference':maximum}), flush=True)
            eval_cfg = deepcopy(cfg)
            eval_cfg['data'] = deepcopy(table.cfg)
            eval_cfg['evaluation'].update(stride=1, batch_size=args.batch_size,
                                         save_predictions=True, allow_test=True)
            metadata = dict(dataset=dataset, variant=variant, phase=saved['phase'],
                selected_step=saved['global_update'], checkpoint=str(snapshots/name),
                checkpoint_sha256=protocol['checkpoint_sha256'][name],
                target_file_sha256=table.file_sha256, train_channels=cfg['data']['channels'],
                eval_channels=7, backbone=model.backbone.identity(),
                training_provenance=saved['provenance'], selection_provenance=saved['selection'],
                execution_task_chunk_size=args.task_chunk_size,
                comparison_stage='before PFN fine-tuning' if variant=='B1' else 'after PFN fine-tuning',
                module_parameter_update_during_evaluation=False,
                model_input_normalization='per-episode observed context only',
                target_train_statistics_used_for_metrics_only=True,
                direct_forecast=True, autoregressive_rollout=False)
            started = time.perf_counter()
            metrics = evaluator.evaluate(model, table, 'test', eval_cfg,
                outdir=args.out/dataset/f'{variant}_test', metadata=metadata)
            if state_digest(model) != before:
                raise RuntimeError('Evaluation modified model state')
            row = {key: metrics[key] for key in ('dataset','variant','selected_step','mse','mae',
                                                'raw_mse','raw_mae','n_origins')}
            row['runtime_seconds'] = time.perf_counter()-started
            protocol['results'].append(row)
            atomic_json(args.out/'snapshot_protocol.json', protocol)
            print(json.dumps({'event':'evaluation_complete', **row}), flush=True)
        del model, saved
        gc.collect()
        if torch.device(args.device).type == 'cuda':
            torch.cuda.empty_cache()
    comparison = []
    for dataset in ('ETTh1', 'ETTh2'):
        rows = {row['variant']:row for row in protocol['results'] if row['dataset']==dataset}
        record = dict(dataset=dataset)
        for metric in ('mse','mae'):
            pre, post = rows['B1'][metric], rows['B2'][metric]
            record.update({f'before_{metric}':pre,f'after_{metric}':post,
                           f'{metric}_change_percent':100*(post/pre-1)})
        comparison.append(record)
    protocol['model_state_unchanged'] = True
    protocol['comparison'] = comparison
    atomic_json(args.out/'evaluation_protocol.json', protocol)
    atomic_json(args.out/'comparison.json', comparison)
    with (args.out/'comparison.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparison[0]))
        writer.writeheader()
        writer.writerows(comparison)
    print(json.dumps({'event':'complete','out':str(args.out),'comparison':comparison}), flush=True)


if __name__ == '__main__':
    main()
