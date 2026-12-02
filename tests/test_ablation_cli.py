"""Launcher and comparison safeguards, without training or a GPU."""
import csv
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_ablation import read_suite, resolve


def test_suite_factors_and_resolved_event_defaults():
    suite = read_suite(ROOT/'configs/ablations/event_seasonal_v1.yaml')
    configs = [resolve(suite, a, 'smoke', 0, 'cpu')[0] for a in 'ABCD']
    assert [(c['events']['enabled'], c['seasonal_residual']['enabled']) for c in configs] == [
        (False, False), (True, False), (False, True), (True, True)]
    assert all(c['events']['prefix_steps'] == 64 for c in configs)
    assert all(c['training']['max_updates'] == 2 for c in configs)
    assert all(c['data']['channel_mix'] == [7, 16, 24, 40] for c in configs)
    assert all(c['run']['seed'] == 0 for c in configs)


def _write_run(root, arm, *, data_hash='same-data', config_hash='same-config'):
    path = root/arm/'seed_0'
    evaluation = path/'evaluation'/'L96_H96_s96'
    evaluation.mkdir(parents=True)
    manifest = dict(suite_id='s', profile='proxy', seed=0, common_config_sha256=config_hash,
                    python_source_sha256='source', launcher_sha256='launcher', initial_frontend_sha256='init',
                    backbone_initial_sha256='backbone', train_corpus_sha256='train',
                    validation_corpus_sha256='val', fixed_validation_sha256='panel',
                    global_update=2, training={'max_updates':2},
                    best_checkpoint_sha256=arm, pairing_lineage={
                        'episodes':8, 'base_crop_sha256':'base',
                        'event_realization_sha256':'events' if arm in 'BD' else None})
    (path/'run_manifest.json').write_text(json.dumps(manifest))
    (path/'status.json').write_text(json.dumps({'status':'max_updates'}))
    row = dict(dataset='ETTh1', L='96', H='96', stride='96', method='model', mse='1', mae='1',
               metric_scale='train_std_ddof0', origin_sha256='origin', target_file_sha256=data_hash,
               checkpoint_sha256=arm)
    with (evaluation/'evaluation.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(row)); w.writeheader(); w.writerow(row)


def _compare(root):
    result = subprocess.run([sys.executable, str(ROOT/'scripts/compare_ablations.py'), '--suite-dir',str(root)],
                            text=True, capture_output=True, check=True)
    return json.loads(result.stdout)


def test_compare_rejects_changed_data_and_cross_pair_interaction(tmp_path):
    for arm in 'AB': _write_run(tmp_path, arm)
    for arm in 'CD': _write_run(tmp_path, arm, config_hash='different-config')
    result = _compare(tmp_path)['results'][0]
    assert result['contrasts']['event_direct']['status'] == 'ok'
    assert result['contrasts']['event_residual']['status'] == 'ok'
    assert result['interaction_mse'] is None
    _write_run_data = tmp_path/'B'/'seed_0'/'evaluation'/'L96_H96_s96'/'evaluation.csv'
    with _write_run_data.open(newline='') as f: row = next(csv.DictReader(f))
    row['target_file_sha256'] = 'different-data'
    with _write_run_data.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(row)); w.writeheader(); w.writerow(row)
    assert _compare(tmp_path)['results'][0]['contrasts']['event_direct']['status'] == 'incompatible'


def test_compare_missing_arms_never_launches_training(tmp_path):
    result = _compare(tmp_path)
    assert result['missing_or_incomplete'] == list('ABCD')
    assert list(tmp_path.iterdir()) == []
