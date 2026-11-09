"""Compare immutable C160/C40 snapshots on identical ETT validation origins."""
from copy import deepcopy
import argparse
import csv
import gc
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import torch
from pfn_ts.synthetic import checkpoints
from pfn_ts.data.episodes import EpisodeDataset, collate_episodes
from pfn_ts.multidata.data import read_table, stratified_origins
from pfn_ts.multidata.runner import evaluate
from pfn_ts.engine.repro import atomic_json, sha256_file, state_digest, seed_all


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--include-last', action='store_true',
                        help='Also evaluate the latest saved C160 optimization state')
    parser.add_argument('--reuse-report', type=Path,
                        help='Reuse unchanged checkpoint evaluations after identity checks')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    snapshots = args.out / 'checkpoints'
    snapshots.mkdir()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.08, 0)
    seed_all(0, deterministic=True)
    c160 = ROOT / 'runs/synthetic/full160_seed0_20261025_153519'
    c40 = ROOT / 'runs/synthetic/full40_lr0.0001_a4_k16_u40000_s0'
    sources = {'C160_initial': c160/'initial.pt', 'C160_best': c160/'best.pt',
               'C40_best': c40/'best.pt'}
    if args.include_last:
        sources['C160_last'] = c160/'last.pt'
    previous = json.loads(args.reuse_report.read_text()) if args.reuse_report else None
    if previous is not None and not previous.get('complete'):
        raise ValueError('Only a completed report can provide reused baseline evaluations')
    report = dict(split='val', lookback=96, horizon=96, eval_channels=7,
                  origins_per_dataset=240, batch_size=4, task_chunk_size=28,
                  cuda_memory_fraction=0.08, metric='per-variable train-std standardized MSE/MAE',
                  test_evaluated=False, checkpoint_selection='pre-existing synthetic validation best; optional last is latest saved optimization state',
                  note='One diagnostic on fixed validation windows, not a matched training-budget ablation or a test result; source training continues independently.',
                  sources={}, datasets={}, results=[], batching_checks=[])
    for label, source in sources.items():
        destination = snapshots / f'{label}.pt'
        with source.open('rb') as src, destination.open('wb') as dst:
            shutil.copyfileobj(src, dst)
        saved = checkpoints.read(destination)
        report['sources'][label] = dict(path=str(source), snapshot=str(destination),
            checkpoint_sha256=sha256_file(destination), update=saved['global_update'],
            training_channels=saved['config']['data']['channels'],
            grad_accum_steps=saved['config']['training']['grad_accum_steps'],
            synthetic_selection=saved['selection'])
        del saved
    initial160 = checkpoints.read(snapshots/'C160_initial.pt')
    initial40 = checkpoints.read(c40/'initial.pt')
    report['same_initial_feature_weights'] = (
        initial160['feature_state'].keys() == initial40['feature_state'].keys() and
        all(torch.equal(v, initial40['feature_state'][k]) for k,v in initial160['feature_state'].items()))
    report['same_initial_backbone_identity'] = initial160['backbone_identity'] == initial40['backbone_identity']
    del initial160, initial40
    tables = {name: read_table(name, ROOT/'assets/data', lookback=96, horizon=96, time_feature_mode='relative')
              for name in ('ETTh1', 'ETTh2')}
    for name, table in tables.items():
        ds = stratified_origins(EpisodeDataset(table, 'val', stride=1), 240)
        report['datasets'][name] = dict(csv_sha256=table.file_sha256, origins=ds.origins,
                                       train_std=table.train_std.tolist())
    atomic_json(args.out/'report.json', report)
    for label in sources:
        if (previous is not None and label in previous['sources'] and
                previous['sources'][label]['checkpoint_sha256'] ==
                report['sources'][label]['checkpoint_sha256']):
            for key in ('split','lookback','horizon','eval_channels','origins_per_dataset',
                        'batch_size','task_chunk_size','metric','datasets'):
                if previous[key] != report[key]:
                    raise ValueError(f'Reused evaluation protocol differs: {key}')
            rows = [deepcopy(row) for row in previous['results'] if row['model'] == label]
            if {row['dataset'] for row in rows} != set(tables) or len(rows) != len(tables):
                raise ValueError(f'Reused checkpoint lacks dataset results: {label}')
            for row in rows:
                row['evaluation_reused_from'] = str(args.reuse_report)
            report['results'].extend(rows)
            for check in previous['batching_checks']:
                if check['model'] == label:
                    reused_check = deepcopy(check)
                    reused_check['evaluation_reused_from'] = str(args.reuse_report)
                    report['batching_checks'].append(reused_check)
            report['sources'][label]['evaluation_reused_from'] = str(args.reuse_report)
            atomic_json(args.out/'report.json', report)
            print(json.dumps({'reused_checkpoint':label,'report':str(args.reuse_report)}), flush=True)
            continue
        model, saved, cfg = checkpoints.load_model(snapshots/f'{label}.pt', 'cuda:0')
        model.eval()
        before = state_digest(model)
        for name, table in tables.items():
            mode = cfg['module'].get('time_feature_mode', 'relative')
            if table.time_feature_mode != mode:
                table = read_table(name, ROOT/'assets/data', lookback=96, horizon=96,
                                   time_feature_mode=mode)
            ds = stratified_origins(EpisodeDataset(table, 'val', stride=1), 240)
            items = [ds[i] for i in (0, 79, 159, 239)]
            with torch.no_grad():
                model.chunk = cfg['backbone']['task_chunk_size']
                reference = torch.cat([model(collate_episodes([item]).to('cuda:0').inputs)
                                       for item in items])
                model.chunk = 28
                candidate = model(collate_episodes(items).to('cuda:0').inputs)
                error = float(((candidate-reference).abs()/table.train_std.to('cuda:0')[None,None]).max())
                if error > 1e-4:
                    raise RuntimeError(f'Execution batching changed standardized forecasts: {label} {name} {error}')
            report['batching_checks'].append(dict(model=label,dataset=name,max_standardized_error=error))
            del candidate, reference
            local_cfg = deepcopy(cfg)
            local_cfg['data'] = deepcopy(table.cfg)
            local_cfg['evaluation'].update(batch_size=4, save_predictions=True, allow_test=False)
            started = time.perf_counter()
            metrics = evaluate(model, table, name, local_cfg, split='val', stride=1,
                max_origins=240, out=args.out/label/name,
                metadata=dict(model=label, selected_update=saved['global_update'],
                              training_channels=cfg['data']['channels'],
                              checkpoint_sha256=report['sources'][label]['checkpoint_sha256']))
            result = {k: metrics[k] for k in ('mse','mae','n_origins','horizon','n_variables')}
            result.update(model=label,dataset=name,update=saved['global_update'],
                          runtime_seconds=time.perf_counter()-started)
            report['results'].append(result)
            atomic_json(args.out/'report.json', report)
            print(json.dumps(result), flush=True)
        if state_digest(model) != before:
            raise RuntimeError('Evaluation modified model state')
        del model, saved
        gc.collect()
        torch.cuda.empty_cache()
    comparisons = []
    for name in tables:
        values = {r['model']: r for r in report['results'] if r['dataset'] == name}
        row = dict(dataset=name)
        for metric in ('mse','mae'):
            for label in sources:
                row[f'{label}_{metric}'] = values[label][metric]
            row[f'C160_vs_C40_{metric}_change_percent'] = 100*(values['C160_best'][metric]/values['C40_best'][metric]-1)
            row[f'C160_vs_initial_{metric}_change_percent'] = 100*(values['C160_best'][metric]/values['C160_initial'][metric]-1)
            if 'C160_last' in values:
                row[f'C160_last_vs_C40_{metric}_change_percent'] = 100*(values['C160_last'][metric]/values['C40_best'][metric]-1)
            if previous is not None:
                old = next(r for r in previous['results'] if r['model']=='C160_best' and r['dataset']==name)
                row[f'previous_C160_best_{metric}'] = old[metric]
                row['previous_C160_best_update'] = old['update']
                row[f'C160_best_vs_previous_{metric}_change_percent'] = 100*(values['C160_best'][metric]/old[metric]-1)
        comparisons.append(row)
    report['comparison'] = comparisons
    report['model_states_unchanged'] = True
    report['complete'] = True
    atomic_json(args.out/'report.json', report)
    with (args.out/'comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)
    print(json.dumps({'complete':True,'comparison':comparisons}), flush=True)


if __name__ == '__main__':
    main()
