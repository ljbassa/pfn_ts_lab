"""Tests for safe full-suite resume and locally configured baselines."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import benchmark_full as runner


class Model:
    metadata = {'model': 'dummy', 'context_length_max': 96}

    def verify_unchanged(self):
        pass


def test_resume_checks_data_and_does_not_claim_subset_is_full(tmp_path, monkeypatch):
    data = tmp_path / 'data'
    data.mkdir()
    (data / 'series.csv').write_text('one')
    output = tmp_path / 'out'
    calls = []
    monkeypatch.setattr(runner, 'make_model', lambda *args: Model())
    monkeypatch.setattr(runner, 'specs', lambda _: [('a/short', ('a', 'short'), 1), ('b/short', ('b', 'short'), 1)])
    monkeypatch.setattr(runner, 'evaluator_identity', lambda: {'fake': 1})

    def run(forecaster, *, output_dir, **kwargs):
        calls.append(kwargs['datasets'][0])
        result = {'status': 'completed', 'forecaster': forecaster.metadata,
                  'results': [{'complete_task': True}]}
        (output_dir / 'protocol.json').write_text(json.dumps(result))
        return result
    monkeypatch.setattr(runner, 'run_gift_eval', run)
    monkeypatch.setattr(sys, 'argv', ['run', '--suite', 'gift', '--model', 'pfn_ts',
                                     '--gift-root', str(data), '--output-root', str(output), '--task', 'a/short'])
    runner.main()
    assert calls == ['a']
    progress = json.loads((output / 'progress.json').read_text())
    assert not progress['complete_benchmark']
    assert not Path(progress['tasks'][0]['protocol']).is_absolute()
    assert (output / progress['tasks'][0]['protocol']).is_file()
    runner.main()
    assert calls == ['a']
    (data / 'series.csv').write_text('modified content')
    runner.main()
    assert calls == ['a', 'a']


def test_failed_task_exits_nonzero(tmp_path, monkeypatch):
    data = tmp_path / 'data'
    data.mkdir()
    monkeypatch.setattr(runner, 'make_model', lambda *args: Model())
    monkeypatch.setattr(runner, 'specs', lambda _: [('a/short', ('a', 'short'), 1)])
    monkeypatch.setattr(runner, 'evaluator_identity', lambda: {})
    def fail(*args, **kwargs):
        raise RuntimeError('failed')
    monkeypatch.setattr(runner, 'run_gift_eval', fail)
    monkeypatch.setattr(sys, 'argv', ['run', '--suite', 'gift', '--model', 'pfn_ts',
                                     '--gift-root', str(data), '--output-root', str(tmp_path / 'out')])
    with pytest.raises(SystemExit) as exc:
        runner.main()
    assert exc.value.code == 1
    result = json.loads((tmp_path / 'out/progress.json').read_text())
    assert not result['complete_benchmark'] and result['tasks'][0]['status'] == 'failed'


def test_legacy_resume_requires_explicit_trust(tmp_path, monkeypatch):
    data = tmp_path / 'data'
    data.mkdir()
    output = tmp_path / 'out'
    attempt = output / runner.slug('a/short') / 'attempt_001'
    attempt.mkdir(parents=True)
    (attempt / 'protocol.json').write_text(json.dumps({
        'status': 'completed', 'forecaster': Model.metadata, 'dataset_root': str(data),
        'results': [{'complete_task': True}],
    }))
    monkeypatch.setattr(runner, 'make_model', lambda *args: Model())
    monkeypatch.setattr(runner, 'specs', lambda _: [('a/short', ('a', 'short'), 1)])
    monkeypatch.setattr(runner, 'evaluator_identity', lambda: {})
    monkeypatch.setattr(runner, 'run_gift_eval', lambda *args, **kwargs: pytest.fail('unexpected rerun'))
    monkeypatch.setattr(sys, 'argv', ['run', '--suite', 'gift', '--model', 'pfn_ts',
                                     '--gift-root', str(data), '--output-root', str(output),
                                     '--trust-legacy-resume'])
    runner.main()
    progress = json.loads((output / 'progress.json').read_text())
    assert progress['complete_benchmark']
    assert progress['tasks'][0]['legacy_unverified_resume']


def test_baseline_source_must_be_explicit(monkeypatch):
    from pfn_ts.benchmarks.tabpfn_predictor import TabPFNTSForecaster
    from pfn_ts.benchmarks.tabpfn_mv_predictor import TabPFNMVForecaster
    from pfn_ts.benchmarks.timestral_predictor import TimestralPointPredictor
    monkeypatch.delenv('PFN_TS_TABPFN_SOURCE', raising=False)
    monkeypatch.delenv('PFN_TS_TIMESTRAL_CHECKPOINT', raising=False)
    for cls in (TabPFNTSForecaster, TabPFNMVForecaster):
        with pytest.raises(ValueError, match='PFN_TS_TABPFN_SOURCE'):
            cls()
    with pytest.raises(ValueError, match='PFN_TS_TIMESTRAL_CHECKPOINT'):
        TimestralPointPredictor()
