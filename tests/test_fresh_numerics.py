"""Numerical backend failures must stop generation before creating artifacts."""
import numpy as np
import pytest

from pfn_ts.synthetic import official


def test_healthy_numerical_backend_preserves_global_rng():
    before = np.random.get_state()
    report = official.verify_numerical_backend()
    after = np.random.get_state()

    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]
    assert report['numpy_version'] == np.__version__
    assert isinstance(report['blas_libraries'], list)
    assert report['eigh_probe']['size'] == 128
    for metric in ('max_orthogonality_error', 'max_relative_residual'):
        error = report['eigh_probe'][metric]
        assert np.isfinite(error)
        assert 0 <= error < 1e-7


@pytest.mark.parametrize('scale', [2.0, 1e300], ids=['nonunit', 'overflow'])
def test_finite_scaled_eigenvectors_are_rejected(monkeypatch, scale):
    original_eigh = np.linalg.eigh

    def scaled_eigh(matrix):
        eigenvalues, eigenvectors = original_eigh(matrix)
        return eigenvalues, eigenvectors * scale

    monkeypatch.setattr(np.linalg, 'eigh', scaled_eigh)
    with pytest.raises(RuntimeError, match='Numerical backend check failed') as failure:
        official.verify_numerical_backend()
    assert 'numpy==1.26.4' in str(failure.value)


@pytest.mark.parametrize('component', ['eigenvalues', 'eigenvectors'])
@pytest.mark.parametrize('invalid', [np.nan, np.inf], ids=['nan', 'inf'])
def test_nonfinite_eigendecomposition_is_rejected(monkeypatch, component, invalid):
    original_eigh = np.linalg.eigh

    def nonfinite_eigh(matrix):
        eigenvalues, eigenvectors = original_eigh(matrix)
        target = eigenvalues if component == 'eigenvalues' else eigenvectors
        target.flat[0] = invalid
        return eigenvalues, eigenvectors

    monkeypatch.setattr(np.linalg, 'eigh', nonfinite_eigh)
    with pytest.raises(RuntimeError, match='Numerical backend check failed') as failure:
        official.verify_numerical_backend()
    assert 'numpy==1.26.4' in str(failure.value)


def test_orthonormal_vectors_with_wrong_eigenvalues_are_rejected(monkeypatch):
    def wrong_eigh(matrix):
        size = len(matrix)
        return np.zeros(size), np.eye(size)

    monkeypatch.setattr(np.linalg, 'eigh', wrong_eigh)
    with pytest.raises(RuntimeError, match='Numerical backend check failed') as failure:
        official.verify_numerical_backend()
    assert 'numpy==1.26.4' in str(failure.value)


def test_linalg_failure_includes_repair_hint(monkeypatch):
    def failed_eigh(matrix):
        raise np.linalg.LinAlgError('fixture eigensolver did not converge')

    monkeypatch.setattr(np.linalg, 'eigh', failed_eigh)
    with pytest.raises(RuntimeError, match='Numerical backend check failed') as failure:
        official.verify_numerical_backend()
    assert 'numpy==1.26.4' in str(failure.value)


@pytest.mark.parametrize('workers', [1, 2])
def test_failed_backend_prevents_generator_loading_and_output(
        tmp_path, monkeypatch, workers):
    pytest.importorskip('pyarrow')
    destination = tmp_path / 'not_created' / 'sample.arrow'
    loader_calls = []

    def failed_backend():
        raise RuntimeError('Numerical backend check failed: fixture failure')

    def track_loader(*args, **kwargs):
        loader_calls.append((args, kwargs))
        raise AssertionError('Generator must not load after failed numerical preflight')

    monkeypatch.setattr(official, 'verify_source', lambda source: {'files': {}})
    monkeypatch.setattr(official, 'verify_numerical_backend', failed_backend)
    monkeypatch.setattr(official, '_load_generator', track_loader)
    with pytest.raises(RuntimeError, match='Numerical backend check failed'):
        official.generate_official(
            tmp_path / 'source', destination, family='independent', seed=1,
            namespace='fixture-backend-failure', purpose='validation',
            num_series=1, workers=workers)

    assert not loader_calls
    assert not destination.parent.exists()
