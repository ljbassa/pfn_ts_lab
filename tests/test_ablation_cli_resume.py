"""Exercise the actual launcher with a tiny CPU debug-ridge fixture."""
import json
from pathlib import Path
import subprocess
import sys

import yaml

from pfn_ts.synthetic import checkpoints
from pfn_ts.synthetic.config import load_config
from test_fresh_corpus import fixture_bank


ROOT = Path(__file__).resolve().parents[1]


def test_cli_same_arm_resume_and_cross_arm_rejection(tmp_path):
    train = fixture_bank(tmp_path, 'cli_train', length=160, channels=20,
                         correlated_count=3, independent_count=61)
    val = fixture_bank(tmp_path, 'cli_val', seed=2, purpose='validation', length=160,
                       channels=20, correlated_count=3, independent_count=61)
    cfg = load_config(ROOT/'configs/experiment/synthetic_full160.yaml')
    cfg.update(profile_name='debug_smoke', debug_smoke=True)
    cfg['data'].update(train_corpus=str(train.root), validation_corpus=str(val.root),
                       channels=20, channel_mix=[7, 16], lookback=72, horizon=16,
                       crop_stride=1, independent_first_updates=0)
    cfg['module'].update(d_model=8, n_heads=2, n_layers=1, features_per_variable=2,
                         dropout=.2, time_feature_mode='relative')
    cfg['run'].update(device='cpu', target_devices=[], seed=42)
    cfg['backbone'].update(name='debug_ridge', checkpoint_tasks=False, task_chunk_size=4)
    cfg['training'].update(max_updates=2, val_every=1, save_last_every=1, grad_accum_steps=2,
                           target_chunk_size=4, allow_debug_backbone=True, log_every=1)
    cfg['validation'].update(num_episodes=2, batch_size=1, channels=20)
    base_path = tmp_path/'base.json'
    base_path.write_text(json.dumps(cfg))
    suite = dict(suite_id='test_suite', base_config=str(base_path), output_root=str(tmp_path/'runs'),
                 events={'enabled': False, 'seed': 91},
                 seasonal_residual={'enabled': False, 'periods_hours': [6., 24.]},
                 validation_event_panel={'enabled': True, 'seed': 910101},
                 profiles={'smoke': {'max_updates': 2, 'val_every': 1, 'save_last_every': 1,
                                     'num_episodes': 2}},
                 gpu_assignment={'A': 2, 'B': 3, 'C': 4, 'D': 5})
    suite_path = tmp_path/'suite.yaml'
    suite_path.write_text(yaml.safe_dump(suite))

    # Throw a KeyboardInterrupt at the first microbatch of update 2. This uses
    # the actual CLI and trainer's committed-boundary interrupt handler while
    # keeping the planned budget and complete config fixed at two updates.
    interrupt_harness = '''
import sys, runpy
sys.path.insert(0, sys.argv.pop(1))
script = sys.argv.pop(1)
import pfn_ts.synthetic.runner as runner
original = runner.full_target_backward
count = 0
def interrupt_after_one_update(*args, **kwargs):
    global count
    count += 1
    if count == 3:
        raise KeyboardInterrupt('controlled test interruption')
    return original(*args, **kwargs)
runner.full_target_backward = interrupt_after_one_update
sys.argv[0] = script
runpy.run_path(script, run_name='__main__')
'''

    def launch(arm, *args, interrupt=False):
        command = ([sys.executable, '-c', interrupt_harness, str(ROOT/'src'),
                    str(ROOT/'scripts/run_ablation.py')] if interrupt else
                   [sys.executable, str(ROOT/'scripts/run_ablation.py')])
        return subprocess.run(command + [
            '--suite', str(suite_path), '--arm', arm, '--profile', 'smoke',
            '--stage', 'train', '--device', 'cpu', *args], cwd=ROOT,
            text=True, capture_output=True)

    first = launch('D', interrupt=True)
    assert first.returncode != 0 and 'controlled test interruption' in first.stderr
    run = tmp_path/'runs'/'test_suite'/'smoke'/'D'/'seed_0'
    before = checkpoints.read(run/'last.pt')
    assert before['global_update'] == 1
    assert before['config']['training']['max_updates'] == 2
    assert before['config']['events']['prefix_steps'] == 64
    assert before['config']['events']['enabled'] and before['config']['seasonal_residual']['enabled']

    resumed = launch('D', '--resume', str(run/'last.pt'))
    assert resumed.returncode == 0, resumed.stderr
    after = checkpoints.read(run/'last.pt')
    assert after['global_update'] == 2
    assert after['config']['events'] == before['config']['events']
    assert after['throughput']['pairing_lineage']['episodes'] == 4
    assert (run/'run_manifest.json').is_file()
    summary = json.loads((run/'training_summary.json').read_text())
    for key in ('pairing_lineage', 'event_statistics', 'baseline_statistics'):
        assert summary['throughput'][key] == after['throughput'][key]

    cross_arm = launch('B', '--resume', str(run/'last.pt'))
    assert cross_arm.returncode != 0 and 'SAME run directory' in cross_arm.stderr
    changed_seed = launch('D', '--seed', '1', '--resume', str(run/'last.pt'))
    assert changed_seed.returncode != 0 and 'SAME run directory' in changed_seed.stderr
    suite['profiles']['smoke']['max_updates'] = 3
    suite_path.write_text(yaml.safe_dump(suite))
    changed_budget = launch('D', '--resume', str(run/'last.pt'))
    assert changed_budget.returncode != 0 and 'preserve the original optimizer update budget' in changed_budget.stderr
    suite['profiles']['smoke']['max_updates'] = 2
    suite['events']['seed'] = 92
    suite_path.write_text(yaml.safe_dump(suite))
    changed_method = launch('D', '--resume', str(run/'last.pt'))
    assert changed_method.returncode != 0 and 'Resume changes protocol/config' in changed_method.stderr
    assert checkpoints.read(run/'last.pt')['global_update'] == 2
