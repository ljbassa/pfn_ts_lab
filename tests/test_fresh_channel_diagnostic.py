"""Paired channel diagnostics preserve task identity and never touch training."""
from copy import deepcopy
from pathlib import Path
import csv
import hashlib
import json

import numpy as np
import pytest
import torch

from pfn_ts.data.episodes import ForecastInputs
from pfn_ts.engine.repro import state_digest
from pfn_ts.synthetic import checkpoints, cli, runner
from pfn_ts.synthetic.corpus import CorpusBank, FixedValidation
from test_fresh_runner import fresh_case


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree_digests(root):
    return {str(path.relative_to(root)): digest(path)
            for path in root.rglob('*') if path.is_file()}


@pytest.fixture
def diagnostic_run(fresh_case):
    cfg, run = fresh_case
    cfg['training'].update(max_updates=1, val_every=1)
    cfg['validation'].update(num_episodes=6, noise=0.3)
    runner.train(cfg, run)
    return cfg, run


def test_cli_dispatches_standalone_diagnostic_without_training(tmp_path, monkeypatch):
    from pfn_ts.synthetic import channel_diagnostic
    calls = []

    def inspect(paths, **options):
        calls.append((paths, options))
        return {'fixture': True}

    monkeypatch.setattr(channel_diagnostic, 'evaluate_channels', inspect)
    monkeypatch.setattr(runner, 'train', lambda *a, **k: pytest.fail('Diagnostic started training'))
    result = cli.main([
        'diagnose-channels', '--checkpoints', 'run/initial.pt', 'run/last.pt',
        '--out', str(tmp_path/'diagnostic'), '--device', 'cpu',
        '--subset-channels', '7', '--channel-seed', '31',
        '--task-chunk-size', '1', '--max-episodes', '2',
        '--cuda-memory-fraction', '0.1',
    ])
    assert result == {'fixture': True}
    paths, options = calls[0]
    assert paths == ['run/initial.pt', 'run/last.pt']
    assert options == dict(out=str(tmp_path/'diagnostic'), device='cpu',
                           subset_channels=7, channel_seed=31, task_chunk_size=1,
                           max_episodes=2, cuda_memory_fraction=0.1)


def test_paired_tasks_match_noise_time_targets_and_independent_metrics(
        diagnostic_run, monkeypatch):
    from pfn_ts import model as model_module
    from pfn_ts.synthetic import channel_diagnostic
    import pandas as pd

    cfg, run = diagnostic_run
    original_tree = tree_digests(run)
    original_forward = model_module.TemporalPFN.forward
    original_bank_init = CorpusBank.__init__
    calls = []
    loaded = []
    original_load = checkpoints.load_model

    def validation_only(self, root, *args, **kwargs):
        assert Path(root).resolve() == Path(cfg['data']['validation_corpus']).resolve()
        return original_bank_init(self, root, *args, **kwargs)

    def record_load(path, *args, **kwargs):
        # Loading happens from private, immutable snapshots, never the live run.
        assert Path(path).resolve().parent != run.resolve()
        model, saved, config = original_load(path, *args, **kwargs)
        loaded.append((model, state_digest(model), deepcopy(config)))
        return model, saved, config

    def record_forward(self, inputs):
        assert not self.training
        assert not torch.is_grad_enabled()
        result = original_forward(self, inputs)
        calls.append((ForecastInputs(inputs.z_context.clone(), inputs.t_context.clone(),
                                     inputs.t_query.clone()), result.clone()))
        return result

    monkeypatch.setattr(CorpusBank, '__init__', validation_only)
    monkeypatch.setattr(checkpoints, 'load_model', record_load)
    monkeypatch.setattr(model_module.TemporalPFN, 'forward', record_forward)
    monkeypatch.setattr(pd, 'read_csv', lambda *a, **k: pytest.fail('Diagnostic opened ETT'))
    monkeypatch.setattr(torch.optim.AdamW, 'step',
                        lambda *a, **k: pytest.fail('Diagnostic updated weights'))
    out = run.parent/'diagnostic'
    report = channel_diagnostic.evaluate_channels(
        [run/'initial.pt', run/'last.pt'], out=out, device='cpu',
        subset_channels=7, channel_seed=37, task_chunk_size=3)
    assert tree_digests(run) == original_tree
    assert len(loaded) == 2
    for model, before, original_cfg in loaded:
        assert state_digest(model) == before
        assert model.cfg == original_cfg
        assert model.cfg['data']['channels'] == 160
    assert {row['global_update'] for row in report['checkpoints']} == {0, 1}
    assert all(row['model_state_unchanged'] for row in report['checkpoints'])
    assert (out/'report.json').is_file()
    assert (out/'summary.csv').is_file()
    assert (out/'per_episode.csv').is_file()
    for row in report['checkpoints']:
        assert digest(row['snapshot']) == digest(row['source']) == row['sha256']

    selections = json.loads((out/'channel_selections.json').read_text())
    if isinstance(selections, dict):
        selections = selections['episodes']
    assert len(selections) == 6
    assert len(calls) == 2 * 6 * 2
    bank = CorpusBank(cfg['data']['validation_corpus'], strict=True, allow_smoke=True)
    fixed = FixedValidation(bank, run/'validation_episodes.json')
    summary = report['summary']
    expected = {}
    for model_index, checkpoint in enumerate(report['checkpoints']):
        for episode_index, selection in enumerate(selections):
            channels = selection['channels']
            assert channels == sorted(set(channels)) and len(channels) == 7
            original_index = selection['original_episode_index']
            assert selection['ref'] == fixed.refs[original_index]
            raw = bank.batch([selection['ref']], fixed.L, fixed.H, fixed.manifest['noise'])
            without_noise = bank.batch([selection['ref']], fixed.L, fixed.H, 0.0)
            assert not torch.equal(raw.inputs.z_context, without_noise.inputs.z_context)
            full, reduced = calls[(model_index*6+episode_index)*2:(model_index*6+episode_index)*2+2]
            full_inputs, full_prediction = full
            reduced_inputs, reduced_prediction = reduced
            assert torch.equal(full_inputs.z_context, raw.inputs.z_context)
            assert torch.equal(reduced_inputs.z_context, raw.inputs.z_context[..., channels])
            assert torch.equal(full_inputs.t_context, reduced_inputs.t_context)
            assert torch.equal(full_inputs.t_query, reduced_inputs.t_query)
            assert torch.equal(full_inputs.t_context, raw.inputs.t_context)
            assert torch.equal(full_inputs.t_query, raw.inputs.t_query)
            scale = raw.inputs.z_context.double().std(1, correction=0).float().clamp_min(
                cfg['module']['context_std_eps'])[:, None]
            reduced_scale = reduced_inputs.z_context.double().std(1, correction=0).float().clamp_min(
                cfg['module']['context_std_eps'])[:, None]
            assert torch.equal(scale[..., channels], reduced_scale)
            full_error = (full_prediction-raw.target)/scale
            reduced_error = (reduced_prediction-raw.target[..., channels])/scale[..., channels]
            conditions = {
                'Syn-Val-160': full_error,
                'Full-160-same-7': full_error[..., channels],
                'Syn-Val-7': reduced_error,
            }
            for condition, error in conditions.items():
                for family in ('overall', selection['ref']['family']):
                    key = checkpoint['label'], condition, family
                    expected.setdefault(key, []).append(
                        (float(error.square().mean()), float(error.abs().mean())))
    assert len(summary) == len(expected) == 18
    for row in summary:
        values = expected[(row['checkpoint'], row['condition'], row['family'])]
        assert row['episodes'] == len(values)
        assert row['context_normalized_mse'] == pytest.approx(np.mean([v[0] for v in values]), rel=1e-6)
        assert row['context_normalized_mae'] == pytest.approx(np.mean([v[1] for v in values]), rel=1e-6)
    summary_by_key = {(r['checkpoint'], r['condition'], r['family']): r for r in summary}
    for row in report['paired_deltas']:
        full = summary_by_key[(row['checkpoint'], 'Full-160-same-7', row['family'])]
        reduced = summary_by_key[(row['checkpoint'], 'Syn-Val-7', row['family'])]
        assert row['mse_reduced_minus_full_same_targets'] == pytest.approx(
            reduced['context_normalized_mse']-full['context_normalized_mse'], abs=1e-7)
    initial_label = report['checkpoints'][0]['label']
    assert len(report['learning_effects']) == 9
    for row in report['learning_effects']:
        initial = summary_by_key[(initial_label, row['condition'], row['family'])]
        trained = summary_by_key[(row['checkpoint'], row['condition'], row['family'])]
        assert row['initial_checkpoint'] == initial_label
        assert row['initial_mse'] == initial['context_normalized_mse']
        assert row['trained_mse'] == trained['context_normalized_mse']
        assert row['mse_change'] == pytest.approx(
            trained['context_normalized_mse']-initial['context_normalized_mse'])
    for step, label in ((0, initial_label), (1, report['checkpoints'][1]['label'])):
        original_validation = json.loads((run/'validation'/f'update_{step:07d}.json').read_text())
        assert summary_by_key[(label, 'Syn-Val-160', 'overall')]['context_normalized_mse'] == (
            pytest.approx(original_validation['synthetic']['overall'], rel=1e-6))
    with (out/'per_episode.csv').open(newline='') as stream:
        assert len(list(csv.DictReader(stream))) == 2*6*3


def test_subset_is_fixed_across_checkpoints_and_stratifies_both_families(diagnostic_run):
    from pfn_ts.synthetic import channel_diagnostic

    _, run = diagnostic_run
    outputs = []
    for name in ('first', 'repeat'):
        out = run.parent/name
        report = channel_diagnostic.evaluate_channels(
            [run/'initial.pt', run/'last.pt'], out=out, device='cpu',
            max_episodes=2, channel_seed=31, task_chunk_size=32)
        outputs.append((json.loads((out/'channel_selections.json').read_text()), report))
    assert outputs[0][0] == outputs[1][0]
    assert outputs[0][1]['summary'] == outputs[1][1]['summary']
    assert {r['family'] for r in outputs[0][1]['summary']} == {
        'overall', 'independent', 'correlated'}
    assert all(r['episodes'] == (2 if r['family'] == 'overall' else 1)
               for r in outputs[0][1]['summary'])
    with pytest.raises(FileExistsError):
        channel_diagnostic.evaluate_channels(
            [run/'initial.pt', run/'last.pt'], out=run.parent/'first', device='cpu')


def test_other_run_initialization_is_rejected_before_any_forward(diagnostic_run, monkeypatch):
    from pfn_ts import model as model_module
    from pfn_ts.synthetic import channel_diagnostic

    _, run = diagnostic_run
    other = run.parent/'other_run'
    other.mkdir()
    saved = checkpoints.read(run/'initial.pt')
    saved['config']['run']['output_dir'] = str(other)
    saved['config']['run']['seed'] += 1
    torch.save(saved, other/'initial.pt')
    monkeypatch.setattr(model_module.TemporalPFN, 'forward',
                        lambda *a, **k: pytest.fail('Mismatched lineage was evaluated'))
    with pytest.raises(ValueError):
        channel_diagnostic.evaluate_channels(
            [other/'initial.pt', run/'last.pt'], out=run.parent/'bad_lineage', device='cpu')


def test_legacy_initial_and_normalized_resumed_checkpoint_share_fixed_schema(diagnostic_run):
    from pfn_ts.synthetic import channel_diagnostic
    _, run = diagnostic_run
    initial = checkpoints.read(run / 'initial.pt')
    for key in ('length_mode', 'length_pairs'):
        del initial['config']['data'][key]
    torch.save(initial, run / 'initial.pt')
    report = channel_diagnostic.evaluate_channels(
        [run / 'initial.pt', run / 'last.pt'], out=run.parent / 'legacy_diagnostic',
        device='cpu', max_episodes=2)
    assert len(report['checkpoints']) == 2


@pytest.mark.parametrize('options', [
    {'subset_channels': 0}, {'subset_channels': 161}, {'max_episodes': 1},
    {'max_episodes': -1}, {'task_chunk_size': 0}, {'cuda_memory_fraction': 0.0},
    {'cuda_memory_fraction': 1.1}, {'cuda_memory_fraction': float('nan')},
])
def test_invalid_options_do_not_evaluate(diagnostic_run, monkeypatch, options):
    from pfn_ts import model as model_module
    from pfn_ts.synthetic import channel_diagnostic

    _, run = diagnostic_run
    monkeypatch.setattr(model_module.TemporalPFN, 'forward',
                        lambda *a, **k: pytest.fail('Invalid diagnostic options reached inference'))
    with pytest.raises(ValueError):
        channel_diagnostic.evaluate_channels(
            [run/'initial.pt', run/'last.pt'], out=run.parent/'invalid', device='cpu', **options)


def test_snapshot_survives_live_checkpoint_atomic_replacement(tmp_path, monkeypatch):
    from pfn_ts.synthetic.channel_diagnostic import _snapshot

    source = tmp_path/'live.pt'
    replacement = tmp_path/'replacement.pt'
    destination = tmp_path/'snapshot.pt'
    old_bytes = b'old checkpoint contents' * 100_000
    new_bytes = b'new checkpoint contents' * 100_000
    source.write_bytes(old_bytes)
    replacement.write_bytes(new_bytes)
    original_open = Path.open

    class ReplaceAfterOpen:
        def __init__(self, stream):
            self.stream = stream
            self.replaced = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.stream.close()

        def fileno(self):
            return self.stream.fileno()

        def read(self, count):
            if not self.replaced:
                replacement.replace(source)
                self.replaced = True
            return self.stream.read(count)

    def replace_live_checkpoint(path, *args, **kwargs):
        stream = original_open(path, *args, **kwargs)
        if path == source and args == ('rb',):
            return ReplaceAfterOpen(stream)
        return stream

    monkeypatch.setattr(Path, 'open', replace_live_checkpoint)
    sha = _snapshot(source, destination)
    # The source filename now points to a new inode, but the snapshot is complete
    # and its recorded hash describes the exact old state that it will evaluate.
    monkeypatch.setattr(Path, 'open', original_open)
    assert source.read_bytes() == new_bytes
    assert destination.read_bytes() == old_bytes
    assert sha == hashlib.sha256(old_bytes).hexdigest()
