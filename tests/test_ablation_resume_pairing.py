"""Small CPU integration test; debug_ridge is not a pretrained PFN."""
from copy import deepcopy
from pathlib import Path

import torch
import pytest

from pfn_ts.synthetic import checkpoints, runner
from pfn_ts.synthetic.config import load_config
from test_fresh_corpus import fixture_bank


def test_four_arms_are_paired_and_event_residual_resume_is_exact(tmp_path, monkeypatch):
    train_bank = fixture_bank(tmp_path, 'pair_train', length=160, channels=20,
                              correlated_count=3, independent_count=61)
    val_bank = fixture_bank(tmp_path, 'pair_val', seed=2, purpose='validation',
                            length=160, channels=20, correlated_count=3, independent_count=61)
    cfg = load_config(Path(__file__).parents[1] / 'configs/experiment/synthetic_full160.yaml')
    cfg.update(profile_name='debug_smoke', debug_smoke=True)
    cfg['data'].update(train_corpus=str(train_bank.root), validation_corpus=str(val_bank.root),
                       channels=20, channel_mix=[7, 16], lookback=72, horizon=16,
                       crop_stride=1, independent_first_updates=0)
    cfg['module'].update(d_model=8, n_heads=2, n_layers=1, features_per_variable=2,
                         dropout=.2, time_feature_mode='relative')
    cfg['run'].update(device='cpu', target_devices=[], seed=42)
    cfg['backbone'].update(name='debug_ridge', checkpoint_tasks=False, task_chunk_size=4)
    cfg['training'].update(max_updates=2, val_every=1, save_last_every=1, grad_accum_steps=2,
                           target_chunk_size=4, allow_debug_backbone=True, log_every=1)
    cfg['validation'].update(num_episodes=2, batch_size=1, channels=20,
                             event_panel={'enabled': True, 'seed': 910101})
    cfg['events'] = {'enabled': False, 'seed': 91,
                     'family_probabilities': {'clean': 0., 'transient_shock': 0.,
                         'permanent_shift': 0., 'amplitude_suppression': 0., 'observed_hold': 1.}}
    cfg['seasonal_residual'] = {'enabled': False, 'periods_hours': [6., 24.]}

    outputs = {}
    for arm, (events, seasonal) in {'A': (False, False), 'B': (True, False),
                                     'C': (False, True), 'D': (True, True)}.items():
        current = deepcopy(cfg)
        current['events']['enabled'] = events
        current['seasonal_residual']['enabled'] = seasonal
        run = tmp_path / arm
        runner.train(current, run)
        outputs[arm] = checkpoints.read(run/'last.pt')
        assert outputs[arm]['global_update'] == 2
    lineages = {a: c['throughput']['pairing_lineage'] for a, c in outputs.items()}
    assert all(lineages[a]['episodes'] == 4 for a in lineages)
    assert len({lineages[a]['base_crop_sha256'] for a in lineages}) == 1
    assert lineages['B']['event_realization_sha256'] == lineages['D']['event_realization_sha256']
    assert lineages['B']['event_realization_sha256'] != '0' * 64
    assert outputs['B']['throughput']['event_statistics'] == outputs['D']['throughput']['event_statistics']
    assert outputs['D']['throughput']['event_statistics']['families']['observed_hold'] == 4
    assert outputs['D']['throughput']['baseline_statistics']['episodes_with_active_periods'] == 4
    initial = checkpoints.read(tmp_path/'A'/'initial.pt')['feature_state']
    for arm in ('B', 'C', 'D'):
        other = checkpoints.read(tmp_path/arm/'initial.pt')['feature_state']
        assert all(torch.equal(v, other[k]) for k, v in initial.items())

    resumed_cfg = deepcopy(cfg)
    resumed_cfg['events']['enabled'] = True
    resumed_cfg['seasonal_residual']['enabled'] = True
    resumed_run = tmp_path/'D_resumed'
    original_backward = runner.full_target_backward
    count = 0

    def interrupt_after_first_update(*args, **kwargs):
        nonlocal count
        count += 1
        if count == 3:
            raise KeyboardInterrupt('controlled interruption at update boundary')
        return original_backward(*args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(runner, 'full_target_backward', interrupt_after_first_update)
        with pytest.raises(KeyboardInterrupt, match='controlled interruption'):
            runner.train(resumed_cfg, resumed_run)
    interrupted = checkpoints.read(resumed_run/'last.pt')
    assert interrupted['global_update'] == 1
    assert interrupted['config']['training']['max_updates'] == 2
    runner.train(resumed_cfg, resumed_run, resume=resumed_run/'last.pt')
    resumed = checkpoints.read(resumed_run/'last.pt')
    continuous = outputs['D']
    assert resumed['global_update'] == 2
    assert resumed['throughput']['pairing_lineage'] == continuous['throughput']['pairing_lineage']
    assert resumed['throughput']['event_statistics'] == continuous['throughput']['event_statistics']
    assert resumed['throughput']['baseline_statistics'] == continuous['throughput']['baseline_statistics']
    assert all(torch.equal(v, continuous['feature_state'][k])
               for k, v in resumed['feature_state'].items())
    assert torch.equal(resumed['rng']['torch'], continuous['rng']['torch'])
