"""Parallel wrapper checks using cheap NumPy fixtures, never official GP draws."""
from pathlib import Path
import argparse
import json

import numpy as np
import pytest

pytest.importorskip('pyarrow')
from pfn_ts.synthetic import official
from pfn_ts.synthetic.corpus import PINNED_SOURCE_DIGESTS, CorpusBank, _target_rows


@pytest.fixture
def fixture_source(tmp_path, monkeypatch):
    """Real importable files let spawned children exercise the worker boundary."""
    directory = tmp_path / 'mocked_source' / 'synthetic_data_generation'
    directory.mkdir(parents=True)
    (directory / 'kernel-synth.py').write_text('''
import numpy as np
LENGTH = 1024
def generate_time_series(max_kernels):
    return {'target': np.random.normal(size=LENGTH)}
''')
    (directory / 'LMC_Synth.py').write_text('''
import numpy as np
LENGTH = 1024
def sample_from_gp_prior_efficient(kernel, X, random_seed=None, method='eigh'):
    return np.random.default_rng(random_seed).normal(size=len(X))
def generate_time_series(dirichlet_min, dirichlet_max, weibull_shape,
                         weibul_scale, max_kernels, num_channels):
    X = np.arange(LENGTH)
    first = sample_from_gp_prior_efficient(None, X)
    explicit_seed = int(np.random.randint(0, 2**32 - 1))
    second = sample_from_gp_prior_efficient(None, X, random_seed=explicit_seed)
    weights = np.random.uniform(dirichlet_min, dirichlet_max, size=num_channels)
    target = np.stack([first * weight + second for weight in weights])
    return {'target': target}
''')
    monkeypatch.setattr(official, 'verify_source', lambda source: {
        'files': PINNED_SOURCE_DIGESTS, 'test_fixture': True,
    })
    for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        monkeypatch.setenv(variable, '1')
    return directory.parent


def assert_numpy_state_equal(before):
    after = np.random.get_state()
    assert before[0] == after[0] and before[2:] == after[2:]
    np.testing.assert_array_equal(before[1], after[1])


@pytest.mark.parametrize('family', ['independent', 'correlated'])
def test_spawn_workers_preserve_serial_values_order_and_latent_identity(
        tmp_path, fixture_source, family):
    """Fixture parity includes both seeded global draws and LMC latent hooks."""
    options = dict(family=family, seed=123, namespace='fixture-pool',
                   purpose='validation', num_series=7, dirichlet_min=0.1,
                   dirichlet_max=5.0, weibull_shape=1.5, weibull_scale=3.5)
    paths = [tmp_path / 'serial.arrow', tmp_path / 'parallel.arrow']
    numpy_state = np.random.get_state()
    manifests = []
    for path, workers in zip(paths, [1, 2]):
        manifests.append(official.generate_official(
            fixture_source, path, workers=workers, **options))
        assert_numpy_state_equal(numpy_state)

    serial_rows, parallel_rows = [list(_target_rows(path)) for path in paths]
    assert len(serial_rows) == len(parallel_rows) == 7
    for serial, parallel in zip(serial_rows, parallel_rows):
        np.testing.assert_array_equal(serial, parallel)
    # Arrow batches and sidecar rows remain in the same order, so their digests
    # match even though worker count is separately recorded in the manifest.
    assert paths[0].read_bytes() == paths[1].read_bytes()
    sidecars = [Path(str(path) + '.realizations.jsonl').read_bytes() for path in paths]
    assert sidecars[0] == sidecars[1]
    identities = [json.loads(line) for line in sidecars[0].splitlines()]
    expected_pool = f'fixture-pool:{family}:123'
    assert [row['realization_id'] for row in identities] == [
        f'{expected_pool}:{index}' for index in range(7)]
    assert len({row['generation_seed'] for row in identities}) == 7
    for row in identities:
        assert len(row['latent_realization_ids']) == (2 if family == 'correlated' else 1)
        assert row['generation_seed'] == sum(
            word << (32 * i) for i, word in enumerate(row['numpy_seed_words']))
    for key in ('sha256', 'realizations_sha256', 'recipe', 'rng_recipe'):
        assert manifests[0][key] == manifests[1][key]


@pytest.mark.parametrize('channels', [20, 40, 80])
def test_generated_width_survives_cli_import_without_smoke(tmp_path, fixture_source, channels):
    """Mocked official functions exercise provenance and production validation import."""
    namespace = f'mocked-c{channels}-validation'
    paths = {}
    for family, count in [('correlated', 2), ('independent', channels + 21)]:
        paths[family] = tmp_path / f'c{channels}_{family}.arrow'
        manifest = official.generate_official(
            fixture_source, paths[family], family=family, seed=123, namespace=namespace,
            purpose='validation', channels=channels, num_series=count, dirichlet_min=0.1,
            dirichlet_max=5.0, weibull_shape=1.5, weibull_scale=3.5)
        assert manifest['recipe']['channels'] == channels
        assert f'researcher-selected C={channels}' in manifest['changes'][-1]
        assert next(_target_rows(paths[family])).size == 1024 * (channels if family == 'correlated' else 1)
    recipe = tmp_path / 'recipe.json'
    recipe.write_text(json.dumps({'expected_rows': {'correlated': 2, 'independent': channels + 21}}))
    parser = argparse.ArgumentParser()
    official.attach_subcommands(parser.add_subparsers(dest='command', required=True))
    args = parser.parse_args([
        'import-corpus', '--correlated', str(paths['correlated']), '--independent', str(paths['independent']),
        '--out', str(tmp_path / f'bank{channels}'), '--origin', 'official_generator_regenerated',
        '--namespace', namespace, '--purpose', 'validation', '--recipe', str(recipe), '--channels', str(channels)])
    result = official.run_command(args)
    bank = CorpusBank(result['corpus'])
    assert bank.channels == channels and bank.manifest['usage_profile'] == 'validation'
    assert bank.trajectory('correlated', 0).shape == (1024, channels)
    assert bank.family_inventory['independent']['trajectories'] == 2


def test_parallel_submission_window_is_bounded_and_results_stay_ordered(monkeypatch):
    """A corpus-size input cannot become a corpus-size future/result list."""
    submitted, pending, consumed = [], set(), []
    maximum_pending = 0
    executor_options = {}

    class Future:
        def __init__(self, row):
            self.row = row

        def result(self):
            pending.remove(self.row)
            consumed.append(self.row)
            return self.row

    class Executor:
        def __init__(self, **kwargs):
            executor_options.update(kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def submit(self, function, row):
            nonlocal maximum_pending
            assert function is official._worker_generate_row
            submitted.append(row)
            pending.add(row)
            maximum_pending = max(maximum_pending, len(pending))
            return Future(row)

    monkeypatch.setattr(official, 'ProcessPoolExecutor', Executor)
    results = list(official._iter_parallel_rows(
        '/unused-fixture', 'independent', workers=2, num_series=1001,
        length=1024, row_options={}))
    assert results == consumed == submitted == list(range(1001))
    assert maximum_pending == 4
    assert not pending
    assert executor_options['max_workers'] == 2
    assert executor_options['mp_context'].get_start_method() == 'spawn'


@pytest.mark.parametrize('workers', [0, -1, 1.5, True, False, '2'])
def test_generator_rejects_invalid_workers_before_creating_output(
        tmp_path, fixture_source, workers):
    destination = tmp_path / 'invalid_workers.arrow'
    with pytest.raises(ValueError, match='worker'):
        official.generate_official(
            fixture_source, destination, family='independent', seed=1,
            namespace='fixture-invalid', purpose='validation', num_series=1,
            workers=workers)
    assert not destination.exists()
    assert not Path(str(destination) + '.manifest.json').exists()


def test_official_cli_keeps_sequential_default_and_forwards_workers(monkeypatch):
    parser = argparse.ArgumentParser()
    official.attach_subcommands(parser.add_subparsers(dest='command', required=True))
    command = ['official-generate', '--source', '/fixture', '--out', '/fixture.arrow',
               '--family', 'independent', '--seed', '1', '--namespace', 'fixture',
               '--purpose', 'validation']
    assert parser.parse_args(command).workers == 1
    captured = {}

    def generate(source, out, **kwargs):
        captured.update(kwargs)
        return 'fixture-only'

    monkeypatch.setattr(official, 'generate_official', generate)
    assert official.run_command(parser.parse_args(command + ['--workers', '3'])) == 'fixture-only'
    assert captured['workers'] == 3


def test_parallel_invalid_row_fails_without_success_manifest(
        tmp_path, fixture_source):
    """A worker error must never mark a partial Arrow as a complete corpus."""
    (fixture_source / 'synthetic_data_generation' / 'kernel-synth.py').write_text('''
import numpy as np
def generate_time_series(max_kernels):
    return {'target': np.full(1024, np.nan)}
''')
    path = tmp_path / 'malformed.arrow'
    numpy_state = np.random.get_state()
    with pytest.raises(ValueError, match='malformed|nonfinite'):
        official.generate_official(
            fixture_source, path, family='independent', seed=1,
            namespace='fixture-malformed', purpose='validation', num_series=2,
            workers=2)
    assert not Path(str(path) + '.manifest.json').exists()
    assert_numpy_state_equal(numpy_state)
