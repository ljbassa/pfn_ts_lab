"""CPU fixtures verify opt-in task batching transitions, not native GPU speed."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest
import torch

from pfn_ts.synthetic import checkpoints, cli, runner
from pfn_ts.synthetic.config import load_config
from test_fresh_runner import fresh_case, scripted_validation, CPUFixtureBackbone


def assert_tree_equal(left, right):
    if isinstance(left, torch.Tensor):
        assert isinstance(right, torch.Tensor) and torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_tree_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert type(left) is type(right) and len(left) == len(right)
        for first, second in zip(left, right):
            assert_tree_equal(first, second)
    else:
        assert left == right


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize('retune_again', [False, True], ids=['one-transition', 'same-update-recovery'])
def test_retune_interrupt_preserves_state_archives_and_resumes(fresh_case, monkeypatch, retune_again):
    cfg, run = fresh_case
    cfg['backbone'].update(name='limix', task_chunk_size=4)
    cfg['training'].update(max_updates=2, target_chunk_size=4)
    # The real native-adapter gate is tested separately. No GPU/native model is
    # constructed by this CPU fixture; all state restoration uses the real runner.
    monkeypatch.setattr(runner, '_validate_task_chunk_model', lambda model: None)
    scripted_validation(monkeypatch, [1.0, 0.8])
    runner.train(cfg, run)
    before = checkpoints.read(run / 'last.pt')
    archived_digests = {name: digest(run / name) for name in
                        ('last.pt', 'best.pt', 'config.json', 'protocol.json', 'history.csv')}
    initial_digest = digest(run / 'initial.pt')
    cfg['training'].update(max_updates=4, target_chunk_size=2)
    cfg['backbone']['task_chunk_size'] = 3
    original_backward = runner.full_target_backward

    def interrupt_before_update(model, *args, **kwargs):
        assert model.chunk == cfg['backbone']['task_chunk_size']
        assert kwargs['target_chunk_size'] == cfg['training']['target_chunk_size']
        boundary = checkpoints.read(run / 'last.pt')
        for key in ('optimizer', 'scheduler', 'rng', 'sampler_state', 'selection', 'feature_state'):
            assert_tree_equal(boundary[key], before[key])
        assert boundary['global_update'] == before['global_update']
        raise KeyboardInterrupt('CPU test at the first retuned update')

    monkeypatch.setattr(runner, 'full_target_backward', interrupt_before_update)
    with pytest.raises(KeyboardInterrupt):
        runner.train(cfg, run, resume=run / 'last.pt', retune_task_chunks=True)
    interrupted = checkpoints.read(run / 'last.pt')
    for key in ('optimizer', 'scheduler', 'rng', 'sampler_state', 'selection', 'feature_state'):
        assert_tree_equal(interrupted[key], before[key])
    assert interrupted['global_update'] == 2
    assert interrupted['config']['training']['target_chunk_size'] == 2
    assert interrupted['config']['backbone']['task_chunk_size'] == 3
    archive = run / 'execution_transitions' / 'update_0000002'
    for name, expected in archived_digests.items():
        assert digest(archive / name) == expected
    record = json.loads((archive / 'transition.json').read_text())
    assert record['previous'] == {'target_chunk_size': 4, 'task_chunk_size': 4}
    assert record['current'] == {'target_chunk_size': 2, 'task_chunk_size': 3}
    assert interrupted['provenance']['execution_transitions'] == [record]
    assert digest(run / 'initial.pt') == initial_digest
    assert digest(run / 'best.pt') == archived_digests['best.pt']
    records = [record]

    if retune_again:
        # Recover from an interrupted/OOM first update by reducing chunks again
        # without advancing/resetting optimizer, sampler, RNG or selection state.
        second_digests = {name: digest(run / name) for name in archived_digests}
        cfg['training']['target_chunk_size'] = 1
        cfg['backbone']['task_chunk_size'] = 2
        with pytest.raises(KeyboardInterrupt):
            runner.train(cfg, run, resume=run / 'last.pt', retune_task_chunks=True)
        twice_interrupted = checkpoints.read(run / 'last.pt')
        for key in ('optimizer', 'scheduler', 'rng', 'sampler_state', 'selection', 'feature_state'):
            assert_tree_equal(twice_interrupted[key], before[key])
        assert twice_interrupted['global_update'] == 2
        second_archive = run / 'execution_transitions' / 'update_0000002_02'
        second_record = json.loads((second_archive / 'transition.json').read_text())
        assert second_record['previous'] == record['current']
        assert second_record['current'] == {'target_chunk_size': 1, 'task_chunk_size': 2}
        records.append(second_record)
        assert twice_interrupted['provenance']['execution_transitions'] == records
        for name, expected in second_digests.items():
            assert digest(second_archive / name) == expected
        # Retrying an exact archive record neither copies the newer checkpoint
        # over its original snapshot nor allocates a third archive directory.
        runner._archive_execution_transition(run, 2, second_record)
        runner._archive_execution_transition(run, 2, record)
        assert len(list((run / 'execution_transitions').iterdir())) == 2
        for name, expected in archived_digests.items():
            assert digest(archive / name) == expected
        for name, expected in second_digests.items():
            assert digest(second_archive / name) == expected

    original_step = torch.optim.AdamW.step
    seen = []

    def inspect_first_step(optimizer, *args, **kwargs):
        if not seen:
            assert_tree_equal(optimizer.state_dict(), before['optimizer'])
            seen.append(True)
        return original_step(optimizer, *args, **kwargs)

    monkeypatch.setattr(runner, 'full_target_backward', original_backward)
    monkeypatch.setattr(torch.optim.AdamW, 'step', inspect_first_step)
    scripted_validation(monkeypatch, [0.9])
    runner.train(cfg, run, resume=run / 'last.pt')
    last = checkpoints.read(run / 'last.pt')
    assert seen and last['global_update'] == 4
    assert last['throughput']['microbatches'] == 4
    assert last['selection']['best_update'] == before['selection']['best_update']
    assert last['selection']['validation_count'] == before['selection']['validation_count'] + 1
    assert last['provenance']['execution_transitions'] == records
    assert digest(run / 'initial.pt') == initial_digest
    assert digest(run / 'best.pt') == archived_digests['best.pt']


@pytest.fixture
def mock_resume(tmp_path, monkeypatch):
    cfg = load_config(Path(__file__).parents[1] / 'configs/experiment/synthetic_full160.yaml')
    run = tmp_path / 'run'
    cfg['run']['output_dir'] = str(run)
    saved = dict(config=deepcopy(cfg), global_update=2, provenance={})
    monkeypatch.setattr(checkpoints, 'read', lambda path: deepcopy(saved))
    monkeypatch.setattr(runner, '_banks', lambda *args: pytest.fail('Invalid retune opened corpus'))
    cfg['training']['target_chunk_size'] = 4
    cfg['backbone']['task_chunk_size'] = 4
    return cfg, saved, run


@pytest.mark.parametrize('group,key,value', [
    ('data', 'noise', 0.2), ('training', 'batch_size', 2),
    ('training', 'grad_accum_steps', 2), ('run', 'seed', 1),
    ('training', 'lr', 2e-4), ('validation', 'num_episodes', 16),
])
def test_retune_keeps_other_protocol_guards(mock_resume, group, key, value):
    cfg, _, run = mock_resume
    cfg[group][key] = value
    with pytest.raises(ValueError, match='Resume changes'):
        runner.train(cfg, run, resume=run / 'last.pt', retune_task_chunks=True)
    assert not run.exists()


def test_retune_requires_explicit_resume_flag_and_a_change(mock_resume):
    cfg, saved, run = mock_resume
    with pytest.raises(ValueError, match='requires --resume'):
        runner.train(cfg, run, retune_task_chunks=True)
    with pytest.raises(ValueError, match='Resume changes'):
        runner.train(cfg, run, resume=run / 'last.pt')
    cfg['training']['target_chunk_size'] = saved['config']['training']['target_chunk_size']
    cfg['backbone']['task_chunk_size'] = saved['config']['backbone']['task_chunk_size']
    with pytest.raises(ValueError, match='actual task chunk size change'):
        runner.train(cfg, run, resume=run / 'last.pt', retune_task_chunks=True)
    assert not run.exists()


@pytest.mark.parametrize('group,key,value', [
    ('backbone', 'name', 'debug_ridge'), ('policy', 'mode', 'full'),
    ('module', 'dropout', 0.1), ('training', 'target_chunk_size', 97),
    ('backbone', 'task_chunk_size', 2.5), ('training', 'target_chunk_size', True),
])
def test_task_transition_rejects_unsupported_execution(mock_resume, group, key, value):
    cfg, saved, _ = mock_resume
    cfg[group][key] = value
    with pytest.raises(ValueError):
        runner._task_chunk_transition(saved, cfg)


def test_actual_adapter_gate_rejects_cpu_or_plugin_standins():
    class Model:
        backbone = CPUFixtureBackbone()
    with pytest.raises(ValueError, match='native LimiX adapter'):
        runner._validate_task_chunk_model(Model())


def test_cli_forwards_retune_and_requires_resume(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match='requires --resume'):
        cli.main(['train', '--run', str(tmp_path / 'run'), '--retune-task-chunks'])
    calls = []
    monkeypatch.setattr(runner, 'train', lambda cfg, run, **kwargs: calls.append((cfg, kwargs)))
    cli.main(['train', '--config', 'configs/experiment/synthetic_full160.yaml',
              '--run', str(tmp_path / 'run'), '--resume', str(tmp_path / 'run' / 'last.pt'),
              '--retune-task-chunks', '--target-chunk-size', '4',
              '--set', 'backbone.task_chunk_size=8'])
    cfg, execution = calls[0]
    assert execution['retune_task_chunks'] is True
    assert cfg['training']['target_chunk_size'] == 4
    assert cfg['backbone']['task_chunk_size'] == 8
