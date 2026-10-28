#!/usr/bin/env python
"""Exercise all requested L/H presets and exact resume on CPU test fixtures.

This checks functional training, validation and checkpoint behavior. It does not
measure forecasting accuracy or reproduce official TimePFN/LimiX training.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def _make_corpus(out, purpose, seed, channels):
    import numpy as np
    import pyarrow as pa
    from pyarrow import ipc
    from pfn_ts.synthetic.corpus import import_arrow

    rng = np.random.default_rng(seed)
    length = 1024
    paths = []
    for family, rows, width in [('correlated', 2, channels * length),
                                ('independent', channels + 21, length)]:
        path = out / 'raw' / f'{purpose}_{family}.arrow'
        values = rng.normal(size=(rows, width)).astype(np.float32)
        table = pa.table({'target': values.tolist()})
        with pa.OSFile(str(path), 'wb') as sink:
            with ipc.new_file(sink, table.schema) as writer:
                writer.write_table(table)
        paths.append(path)
    destination = out / f'{purpose}_corpus'
    import_arrow([paths[0]], [paths[1]], destination, origin='test_fixture',
                 namespace=f'length_smoke_{purpose}_seed{seed}', purpose=purpose,
                 recipe={'test_fixture': True, 'seed': seed}, length=length,
                 channels=channels, smoke=True)
    return destination


def _config(out, channels):
    from pfn_ts.synthetic.config import load_config

    cfg = load_config(ROOT / 'configs/experiment/synthetic_full160.yaml')
    cfg.update(profile_name='debug_smoke', debug_smoke=True)
    cfg['data'].update(train_corpus=str(_make_corpus(out, 'train', 187, channels)),
                       validation_corpus=str(_make_corpus(out, 'validation', 891, channels)),
                       channels=channels, crop_stride=16, independent_first_updates=0)
    cfg['module'].update(d_model=4, n_heads=1, n_layers=1, features_per_variable=1,
                         periods_hours=[6., 24.], dropout=0.1)
    cfg['run'].update(device='cpu', seed=42)
    cfg['backbone'].update(name='debug_ridge', checkpoint_tasks=False, task_chunk_size=20)
    cfg['training'].update(batch_size=1, grad_accum_steps=1, target_chunk_size=20,
                           allow_debug_backbone=True, log_every=1, save_last_every=1)
    cfg['validation'].update(num_episodes=2, channels=channels, batch_size=1)
    return cfg


def _assert_same_tree(actual, expected, path='checkpoint'):
    import torch

    if isinstance(expected, torch.Tensor):
        equal = torch.equal(actual, expected)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key in expected:
            _assert_same_tree(actual[key], expected[key], f'{path}.{key}')
        return
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected), path
        for index, (left, right) in enumerate(zip(actual, expected)):
            _assert_same_tree(left, right, f'{path}[{index}]')
        return
    else:
        equal = actual == expected
    assert equal, f'Interrupted/resumed state differs: {path}'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path,
                        help='New output directory for the fixture corpora, runs and report.json')
    parser.add_argument('--channels', type=int, choices=[20, 40, 80, 160], default=20)
    parser.add_argument('--cycles', type=int, default=1,
                        help='Balanced passes over each mode\'s length pairs (default: 1)')
    args = parser.parse_args(argv)
    if args.cycles < 1:
        parser.error('--cycles must be positive')

    import torch
    from pfn_ts.engine.repro import atomic_json
    from pfn_ts.synthetic import checkpoints, runner
    from pfn_ts.synthetic.lengths import resolve_length_pairs

    torch.set_num_threads(1)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'raw').mkdir()
    cfg = _config(out, args.channels)
    report = dict(status='passed', device='cpu', channels=args.channels,
                  corpus_origin='test_fixture', corpus_length=1024,
                  backbone='debug_ridge', debug_only=True,
                  generalization_accuracy_tested=False, actual_limix_gpu_training=False,
                  modes={})
    original_backward = runner.full_target_backward
    both_cfg = None
    for mode in ('short', 'long', 'both'):
        current = deepcopy(cfg)
        current['data']['length_mode'] = mode
        pairs = resolve_length_pairs(current['data'])
        updates = len(pairs) * args.cycles
        current['training'].update(max_updates=updates, val_every=updates)
        run = out / mode
        observations = []

        def observe(model, batch, **kwargs):
            loss, stats = original_backward(model, batch, **kwargs)
            assert math.isfinite(loss) and stats['input_grad_finite']
            b, l, c = batch.inputs.z_context.shape
            observations.append(dict(batch=b, lookback=l, horizon=batch.target.shape[1],
                                     channels=c, loss=loss, finite_input_gradients=True))
            return loss, stats

        with patch.object(runner, 'full_target_backward', observe):
            runner.train(current, run)
        initial, last = (checkpoints.read(run / name) for name in ('initial.pt', 'last.pt'))
        assert last['global_update'] == updates
        assert sorted((entry['lookback'], entry['horizon']) for entry in observations) == sorted(
            [tuple(pair) for pair in pairs] * args.cycles)
        expected_values = sum(item['batch'] * item['channels'] * item['horizon']
                              for item in observations)
        assert last['throughput']['forecast_values'] == expected_values
        assert initial['backbone_current_digest'] == last['backbone_current_digest']
        changed = any(not torch.equal(value, last['feature_state'][key])
                      for key, value in initial['feature_state'].items())
        assert changed
        validation = json.loads((run / 'validation' / f'update_{updates:07d}.json').read_text())
        assert set(validation['synthetic']['lengths']) == {f'{l}-{h}' for l, h in pairs}
        assert all(math.isfinite(value) for value in validation['synthetic']['lengths'].values())
        reloaded = runner.validate_checkpoint(run / 'last.pt', run / 'revalidated.json', device='cpu')
        assert reloaded['synthetic'] == validation['synthetic']
        report['modes'][mode] = dict(length_pairs=[list(pair) for pair in pairs],
                                    completed_updates=updates, observations=observations,
                                    feature_state_changed=changed, frozen_backbone_unchanged=True,
                                    checkpoint_validation_reproduced=True,
                                    forecast_values=expected_values,
                                    validation=validation['synthetic'],
                                    exposure=last['throughput']['corpus_exposure'])
        if mode == 'both':
            both_cfg = current

    # Interrupt after actual backward has run, so partial gradients, sampling,
    # dropout RNG, and optimizer-update rollback are all exercised.
    interrupted_dir = out / 'both_interrupted'
    calls = 0

    def interrupt_after_backward(*positional, **kwargs):
        nonlocal calls
        calls += 1
        result = original_backward(*positional, **kwargs)
        if calls == 2:
            raise KeyboardInterrupt('length smoke interruption after backward')
        return result

    with patch.object(runner, 'full_target_backward', interrupt_after_backward):
        try:
            runner.train(both_cfg, interrupted_dir)
        except KeyboardInterrupt as exc:
            if str(exc) != 'length smoke interruption after backward':
                raise
        else:
            raise AssertionError('Smoke interruption was not reached')
    boundary = checkpoints.read(interrupted_dir / 'last.pt')
    assert boundary['global_update'] == 1 and boundary['stop_reason'] == 'interrupted'
    runner.train(both_cfg, interrupted_dir, resume=interrupted_dir / 'last.pt')
    resumed, continuous = (checkpoints.read(path / 'last.pt')
                            for path in (interrupted_dir, out / 'both'))
    compared = ['feature_state', 'backbone_state', 'optimizer', 'scheduler',
                'sampler_state', 'rng', 'selection', 'throughput']
    for key in compared:
        _assert_same_tree(resumed[key], continuous[key], key)
    report['interrupted_resume'] = dict(status='passed', interrupted_committed_update=1,
                                        completed_updates=resumed['global_update'],
                                        exact_state_equality=compared)
    atomic_json(out / 'report.json', report)
    print(json.dumps(dict(report=str(out / 'report.json'), status=report['status'],
                          debug_only=True, generalization_accuracy_tested=False), indent=2))
    return out / 'report.json'


if __name__ == '__main__':
    main()
