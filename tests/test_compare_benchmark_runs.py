import importlib.util
import json
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location('compare_benchmark_runs',
    Path(__file__).resolve().parents[1] / 'scripts' / 'compare_benchmark_runs.py')
compare_runs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare_runs)


def write_run(root, scores, *, data_hash='same', windows=1):
    root.mkdir()
    tasks = []
    for key, score in scores.items():
        protocol = {'status': 'completed', 'protocol_revision': 'v1',
                    'to_univariate': True, 'axis': None, 'mask_invalid_label': True,
                    'results': [{'dataset': key, 'prediction_length': 2, 'frequency': 'D',
                                 'seasonality': 7, 'official_windows': windows,
                                 'official_forecast_instances': 3, 'evaluated_forecast_instances': 3,
                                 'complete_task': True, 'metrics': {'MASE[0.5]': score}}]}
        filename = key + '.json'
        (root / filename).write_text(json.dumps(protocol))
        tasks.append({'status': 'completed', 'count': 1, 'protocol': filename})
    progress = {'suite': 'gift', 'context_length_max': 96, 'forecast_distribution': 'degenerate',
                'covariates_used': False, 'missing_context_policy': 'zero', 'tasks': tasks,
                'run_identity': {'dataset': {'path_size_mtime_sha256': data_hash}}}
    path = root / 'progress.json'
    path.write_text(json.dumps(progress))
    return path


def test_common_subset_means_and_exclusion(tmp_path):
    a = write_run(tmp_path / 'a', {'a': 1., 'b': 4., 'bad': None, 'only_a': 100.})
    b = write_run(tmp_path / 'b', {'a': 4., 'b': 16., 'bad': 2.})
    result = compare_runs.compare({'a': a, 'b': b})
    assert result['common_complete_task_count'] == 3
    assert result['common_valid_mase_tasks'] == ['a', 'b']
    assert 'bad' in result['excluded_tasks']
    assert result['models']['a']['common_mase_geometric_mean'] == pytest.approx(2.)
    assert result['models']['b']['common_mase_arithmetic_mean'] == pytest.approx(10.)
    assert result['models']['b']['common_mase_geometric_mean'] == pytest.approx(8.)


def test_unverified_datasets_need_explicit_opt_in(tmp_path):
    a = write_run(tmp_path / 'a', {'a': 1.}, data_hash=None)
    b = write_run(tmp_path / 'b', {'a': 2.}, data_hash=None)
    with pytest.raises(ValueError, match='Dataset metadata'):
        compare_runs.compare({'a': a, 'b': b})
    assert not compare_runs.compare({'a': a, 'b': b}, allow_unverified_data=True)['dataset_local_metadata_matches']


def test_mismatched_task_settings_are_rejected(tmp_path):
    a = write_run(tmp_path / 'a', {'a': 1.}, windows=1)
    b = write_run(tmp_path / 'b', {'a': 2.}, windows=2)
    with pytest.raises(ValueError, match='Incompatible task protocol'):
        compare_runs.compare({'a': a, 'b': b})


def test_legacy_resume_common_task_requires_explicit_opt_in(tmp_path):
    a = write_run(tmp_path / 'a', {'a': 1., 'only_a': 2.})
    b = write_run(tmp_path / 'b', {'a': 2.})
    progress = json.loads(a.read_text())
    progress['tasks'][0]['legacy_unverified_resume'] = True
    a.write_text(json.dumps(progress))
    with pytest.raises(ValueError, match='legacy identity verification'):
        compare_runs.compare({'a': a, 'b': b})
    summary = compare_runs.compare({'a': a, 'b': b}, allow_unverified_data=True)
    assert summary['dataset_local_metadata_matches'] is False
    assert summary['legacy_unverified_common_tasks'] == {'a': ['a']}
    progress['tasks'][0]['legacy_unverified_resume'] = False
    progress['tasks'][1]['legacy_unverified_resume'] = True
    a.write_text(json.dumps(progress))
    assert compare_runs.compare({'a': a, 'b': b})['dataset_local_metadata_matches'] is True
