import json
import sys

from pfn_ts.benchmarks import __main__ as cli
from pfn_ts.benchmarks import fev_bench


def test_cli_passes_missing_value_policy_and_reports_task_coverage(monkeypatch, capsys, tmp_path):
    calls = {}

    class Forecaster:
        def __init__(self, checkpoint, **kwargs):
            calls['checkpoint'] = checkpoint
            calls['options'] = kwargs

        def verify_unchanged(self):
            calls['verified'] = True

    def run(forecaster, **kwargs):
        calls['run'] = kwargs
        return {'status': 'completed', 'complete_benchmark': False,
                'complete_task_coverage': True}

    monkeypatch.setattr(cli, 'PFNForecaster', Forecaster)
    monkeypatch.setattr(fev_bench, 'run_fev_bench', run)
    monkeypatch.setattr(sys, 'argv', ['benchmarks', 'fev', '--checkpoint', str(tmp_path / 'best.pt'),
                                      '--output-dir', str(tmp_path / 'out'), '--full', '--all-missing', 'zero'])
    cli.main()
    result = json.loads(capsys.readouterr().out)
    assert calls['options']['all_missing'] == 'zero'
    assert calls['run']['full'] is True
    assert calls['verified'] is True
    assert result['complete_task_coverage'] is True
    assert result['complete_benchmark'] is False
