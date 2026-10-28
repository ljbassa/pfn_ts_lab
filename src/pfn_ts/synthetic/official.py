"""Verified upstream acquisition and bounded-memory official generator execution.

This wrapper calls the pinned *official* GP/LMC functions. The sole sampling hook
supplies reproducible latent RNG seeds where upstream uses OS entropy. It neither
copies TimePFN's model nor silently invents unpublished distribution constants.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import hashlib
import importlib.util
import json
import multiprocessing
from numbers import Integral
import os
from pathlib import Path
import subprocess

from ..engine.repro import atomic_json, sha256_file
from .corpus import (PINNED_COMMIT, PINNED_SOURCE_DIGESTS, CorpusBank, import_arrow,
                     holdout_from_corpus, validate_disjoint)

REPOSITORY = 'https://github.com/egetaga/TimePFN.git'
SOURCE_FILES = ('synthetic_data_generation/LMC_Synth.py',
                'synthetic_data_generation/kernel-synth.py',
                'data_provider/data_loader.py', 'data_provider/data_factory.py',
                'pfn_scripts/train/train_w_LMC_curriculum.sh',
                'pfn_scripts/train/train_p_LMC.sh')


def verify_source(source):
    source = Path(source)
    revision = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != PINNED_COMMIT:
        raise ValueError(f'Official generator must be pinned to {PINNED_COMMIT}')
    files = {}
    for relative in SOURCE_FILES:
        p = source / relative
        original = subprocess.check_output(['git', '-C', str(source), 'show', f'{PINNED_COMMIT}:{relative}'])
        if p.read_bytes() != original:
            raise ValueError(f'Official source was modified: {relative}')
        files[relative] = sha256_file(p)
        if files[relative] != PINNED_SOURCE_DIGESTS[relative]:
            raise ValueError(f'Pinned source audit digest mismatch: {relative}')
    return {'repository': REPOSITORY, 'source_revision': revision, 'files': files,
            'author_corpus_download_found': False,
            'unresolved_author_recipe': ['dirichlet_min', 'dirichlet_max', 'weibull_shape', 'weibul_scale'],
            'verified_generator_paths': list(SOURCE_FILES[:2]),
            'verified_generation_shell_scripts': [],
            'paper': 'https://arxiv.org/html/2502.16294v1',
            'source_recipe_counts': {'correlated': 15000, 'independent_base_rows': 20000}}


def acquire_source(out):
    out = Path(out)
    if out.exists():
        raise FileExistsError('Official source destination must be new')
    subprocess.run(['git', 'clone', '--filter=blob:none', REPOSITORY, str(out)], check=True)
    subprocess.run(['git', '-C', str(out), 'checkout', '--detach', PINNED_COMMIT], check=True)
    manifest = verify_source(out)
    atomic_json(out / 'source-audit.json', manifest)
    return manifest


def _load_generator(source, family):
    path = Path(source) / ('synthetic_data_generation/LMC_Synth.py' if family == 'correlated' else 'synthetic_data_generation/kernel-synth.py')
    spec = importlib.util.spec_from_file_location(f'_official_timepfn_{family}', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_numerical_backend():
    """Reject broken BLAS/LAPACK results before generating or writing a corpus."""
    import numpy as np
    from threadpoolctl import threadpool_info

    libraries = [{key: library.get(key) for key in
                  ('internal_api', 'version', 'architecture', 'num_threads')}
                 for library in threadpool_info() if library['user_api'] == 'blas']
    message = (
        f'Numerical backend check failed (NumPy {np.__version__}, BLAS {libraries}). '
        'The eigensolver cannot reliably sample the GP prior. Repair the generator environment: '
        'conda run -n timepfn-generator python -m pip install "numpy==1.26.4". '
        'Restart generation in a new raw directory; do not reuse partial data.'
    )
    grid = np.linspace(0, 1, 128)
    covariance = np.exp(-0.5 * (grid[:, None] - grid[None, :]) ** 2)
    try:
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    except np.linalg.LinAlgError as error:
        raise RuntimeError(message) from error
    if not np.isfinite(eigenvalues).all() or not np.isfinite(eigenvectors).all():
        raise RuntimeError(message)
    with np.errstate(over='ignore', invalid='ignore'):
        orthogonality_error = float(np.max(np.abs(eigenvectors.T @ eigenvectors - np.eye(len(grid)))))
        relative_residual = float(np.max(np.abs(covariance @ eigenvectors - eigenvectors * eigenvalues))
                                  / max(1.0, float(np.max(np.abs(covariance)))))
    if (not np.isfinite([orthogonality_error, relative_residual]).all()
            or max(orthogonality_error, relative_residual) > 1e-8):
        raise RuntimeError(f'{message} Orthogonality error={orthogonality_error}, '
                           f'relative residual={relative_residual}.')
    return {'numpy_version': np.__version__, 'blas_libraries': libraries,
            'eigh_probe': {'size': len(grid), 'max_orthogonality_error': orthogonality_error,
                           'max_relative_residual': relative_residual}}


def _generate_row(module, row, *, family, latent_pool, length, channels,
                  max_kernels, params):
    """Keep each trajectory's RNG recipe independent of worker scheduling."""
    import numpy as np
    row_seed = int.from_bytes(hashlib.sha256(f'{latent_pool}:{row}'.encode()).digest()[:16], 'little')
    numpy_seed_words = [(row_seed >> (32 * word)) & 0xffffffff for word in range(4)]
    np.random.seed(numpy_seed_words)
    observed_latents = []
    if family == 'correlated':
        original_sampler = module.sample_from_gp_prior_efficient
        def seeded_sampler(kernel, X, random_seed=None, method='eigh'):
            latent_seed = int(np.random.randint(0, 2**32 - 1)) if random_seed is None else int(random_seed)
            observed_latents.append(f'{latent_pool}:{row}:latent:{len(observed_latents)}:{latent_seed}')
            return original_sampler(kernel, X, random_seed=latent_seed, method=method)
        module.sample_from_gp_prior_efficient = seeded_sampler
        try:
            sample = module.generate_time_series(**params, max_kernels=max_kernels, num_channels=channels)
        finally:
            module.sample_from_gp_prior_efficient = original_sampler
    else:
        sample = module.generate_time_series(max_kernels=max_kernels)
        observed_latents.append(f'{latent_pool}:{row}:base')
    values = np.asarray(sample['target'], dtype=np.float32).reshape(-1)
    expected = length * channels if family == 'correlated' else length
    if values.size != expected or not np.isfinite(values).all():
        raise ValueError('Official generator returned malformed/nonfinite row; no silent fill')
    identity = {'realization_id': f'{latent_pool}:{row}',
                'latent_realization_ids': list(observed_latents),
                'latent_pool_id': latent_pool, 'generation_seed': row_seed,
                'numpy_seed_words': numpy_seed_words}
    return values, identity


_WORKER_GENERATOR = None
_WORKER_ROW_OPTIONS = None
_WORKER_THREAD_LIMITER = None


def _worker_init(source, family, length, row_options):
    """Initialize isolated generator/RNG state and one numerical thread per process."""
    global _WORKER_GENERATOR, _WORKER_ROW_OPTIONS, _WORKER_THREAD_LIMITER
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = '1'
    import torch
    from threadpoolctl import threadpool_limits
    # Spawn imports this module before running the initializer, so also limit
    # numerical libraries already loaded rather than relying on env vars alone.
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _WORKER_GENERATOR = _load_generator(source, family)
    _WORKER_GENERATOR.LENGTH = length
    _WORKER_ROW_OPTIONS = row_options
    _WORKER_THREAD_LIMITER = threadpool_limits(limits=1)
    verify_numerical_backend()


def _worker_generate_row(row):
    return _generate_row(_WORKER_GENERATOR, row, **_WORKER_ROW_OPTIONS)


def _iter_parallel_rows(source, family, *, workers, num_series, length, row_options):
    """Bound both queued work and buffered rows, preserving source row order."""
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                             initializer=_worker_init,
                             initargs=(str(source), family, length, row_options)) as pool:
        pending = deque()
        next_row = 0
        try:
            while next_row < min(2 * workers, num_series):
                pending.append(pool.submit(_worker_generate_row, next_row))
                next_row += 1
            while pending:
                # Completing out of order must not change independent GP groups.
                result = pending.popleft().result()
                yield result
                if next_row < num_series:
                    pending.append(pool.submit(_worker_generate_row, next_row))
                    next_row += 1
        finally:
            for future in pending:
                future.cancel()


def generate_official(source, out, *, family, seed, namespace, purpose,
                      num_series=None, length=1024, channels=160, max_kernels=5,
                      dirichlet_min=None, dirichlet_max=None,
                      weibull_shape=None, weibull_scale=None, workers=1):
    """Explicit generation action; never invoked during verification/training.

    PyArrow IPC writes one trajectory per record batch. Upstream Parallel(...)
    accumulates the corpus in RAM and has no reproducible seed argument; this
    wrapper calls its existing functions with seeded latent draws. Optional
    processes preserve row order and bound queued work instead of collecting the
    entire generated corpus in memory.
    """
    import numpy as np
    import pyarrow as pa
    import pyarrow.ipc as ipc
    if isinstance(workers, bool) or not isinstance(workers, Integral) or workers < 1:
        raise ValueError('workers must be a positive integer')
    workers = int(workers)
    audit = verify_source(source)
    out = Path(out)
    if out.exists() or Path(str(out) + '.manifest.json').exists():
        raise FileExistsError(out)
    if family not in {'correlated', 'independent'} or purpose not in {'train', 'validation'} or not namespace:
        raise ValueError('Explicit family, purpose and namespace required')
    if channels not in (20, 40, 80, 160) or length != 1024:
        raise ValueError('Official-source profiles require length=1024 and C=20, 40, 80 or 160')
    num_series = int(num_series if num_series is not None else (15000 if family == 'correlated' else 20000))
    if num_series < 1 or max_kernels < 1:
        raise ValueError('Counts/max_kernels must be positive')
    params = dict(dirichlet_min=dirichlet_min, dirichlet_max=dirichlet_max,
                  weibull_shape=weibull_shape, weibul_scale=weibull_scale)
    if family == 'correlated':
        if any(value is None or not np.isfinite(value) or value <= 0 for value in params.values()) or dirichlet_max < dirichlet_min:
            raise ValueError('Unpublished LMC constants require explicit positive Dirichlet/Weibull parameters')
    numerical_backend = verify_numerical_backend()
    module = _load_generator(source, family) if workers == 1 else None
    if module is not None:
        module.LENGTH = length
    schema = pa.schema([('start', pa.timestamp('s')), ('target', pa.list_(pa.float32()))])
    out.parent.mkdir(parents=True, exist_ok=True)
    identity_path = Path(str(out) + '.realizations.jsonl')
    original_state = np.random.get_state()
    # Namespaces determine independently seeded latent pools; same seed in different
    # namespaces is still distinct, but train/val auditing also requires new seeds.
    latent_pool = f'{namespace}:{family}:{seed}'
    row_options = dict(family=family, latent_pool=latent_pool, length=length,
                       channels=channels, max_kernels=max_kernels, params=params)
    rows = ((_generate_row(module, row, **row_options) for row in range(num_series))
            if workers == 1 else _iter_parallel_rows(source, family, workers=workers,
                                                    num_series=num_series, length=length,
                                                    row_options=row_options))
    try:
        with pa.OSFile(str(out), 'wb') as sink, ipc.new_file(sink, schema, options=ipc.IpcWriteOptions(compression='lz4')) as writer, identity_path.open('w') as identities:
            for row, (values, identity) in enumerate(rows):
                writer.write_batch(pa.record_batch([pa.array([datetime(2000, 1, 1)], type=pa.timestamp('s')),
                                                    pa.array([values], type=pa.list_(pa.float32()))], schema=schema))
                identities.write(json.dumps(identity) + '\n')
                if row == 0 or (row + 1) % 100 == 0 or row + 1 == num_series:
                    print(f'{family}: {row + 1}/{num_series}', flush=True)
    finally:
        try:
            rows.close()
        finally:
            np.random.set_state(original_state)
    manifest = {'origin': 'official_generator_regenerated', 'repository': REPOSITORY,
                'source_revision': PINNED_COMMIT, 'source_hashes': audit['files'],
                'family': family, 'purpose': purpose, 'namespace': namespace,
                'seed': int(seed), 'latent_pool_id': latent_pool,
                'rng_recipe': {'row_seed_bits': 128, 'hash': 'SHA256 first16bytes',
                               'numpy_global_seed': 'four little-endian uint32 words'},
                'recipe': {'num_series': num_series, 'length': length, 'channels': channels,
                           'max_kernels': max_kernels, **(params if family == 'correlated' else {})},
                'numerical_backend': numerical_backend,
                'execution': {'workers': workers,
                              'mode': 'sequential' if workers == 1 else 'ordered_process_pool',
                              'multiprocessing_start_method': None if workers == 1 else 'spawn',
                              'max_pending_rows': 1 if workers == 1 else 2 * workers,
                              'worker_blas_threads': None if workers == 1 else 1,
                              'worker_torch_threads': None if workers == 1 else 1,
                              'parent_thread_environment': {name: os.environ.get(name) for name in
                                                            ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')}},
                'unpublished_parameters_explicit': family == 'correlated',
                'exact_author_realizations': False, 'exact_author_recipe_verified': False,
                'layout': 'flattened channel-major[C,T]' if family == 'correlated' else 'univariate GP[T]',
                'changes': [('bounded sequential execution instead of joblib full list' if workers == 1 else
                             'bounded ordered process execution instead of joblib full list'),
                            'seeded global NumPy and explicit LMC latent RNG instead of OS entropy',
                            'float32 Arrow storage; unchanged official kernels/mixture functions'],
                'sha256': sha256_file(out), 'realizations_sha256': sha256_file(identity_path),
                'realization_metadata': identity_path.name}
    if channels != 160:
        manifest['changes'].append(f'researcher-selected C={channels} instead of source-default C=160')
    atomic_json(str(out) + '.manifest.json', manifest)
    return manifest


def attach_subcommands(subparsers):
    p = subparsers.add_parser('official-source', help='Acquire and audit the pinned upstream source only')
    p.add_argument('--out', required=True)
    p = subparsers.add_parser('official-generate', help='Explicit full/smoke-row generation; uses isolated generator environment')
    for name in ['source', 'out', 'namespace']:
        p.add_argument(f'--{name}', required=True)
    p.add_argument('--family', choices=['correlated', 'independent'], required=True)
    p.add_argument('--purpose', choices=['train', 'validation'], required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--num-series', type=int)
    p.add_argument('--channels', type=int, choices=[20, 40, 80, 160], default=160)
    p.add_argument('--length', type=int, default=1024)
    p.add_argument('--max-kernels', type=int, default=5)
    p.add_argument('--workers', type=int, default=1,
                   help='Positive number of CPU row processes; each parallel worker uses one BLAS thread')
    for name in ['dirichlet-min', 'dirichlet-max', 'weibull-shape', 'weibull-scale']:
        p.add_argument(f'--{name}', type=float, help='Explicit researcher choice; author value unverified')
    p = subparsers.add_parser('import-corpus', help='Stream both official Arrow families to uncapped mmap shards')
    p.add_argument('--correlated', nargs='+', required=True)
    p.add_argument('--independent', nargs='+', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--origin', choices=['author_corpus', 'official_generator_regenerated'], required=True)
    p.add_argument('--namespace', required=True)
    p.add_argument('--purpose', choices=['train', 'validation'], required=True)
    p.add_argument('--recipe', required=True, help='JSON with exact expected_rows and explicit generation recipe')
    p.add_argument('--channels', type=int, choices=[20, 40, 80, 160], default=160,
                   help='All generated channels; must match both source manifests (default: 160)')
    p.add_argument('--time-step-hours', type=float, default=1.0)
    p.add_argument('--shard-rows', type=int, default=64)
    p.add_argument('--independent-drop-last', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--smoke', action='store_true', help='Label reduced-row diagnostic corpus, never full training')
    p = subparsers.add_parser('corpus-audit', help='Verify train/val identities, hashes, layouts and computed windows')
    p.add_argument('--train', required=True)
    p.add_argument('--val', required=True)
    p.add_argument('--lookback', type=int, default=96)
    p.add_argument('--horizon', type=int, default=96)
    p.add_argument('--allow-smoke', action='store_true')
    p = subparsers.add_parser('corpus-holdout', help='Explicit base-row holdout, reducing original training corpus')
    p.add_argument('--bank', required=True)
    p.add_argument('--train-out', required=True)
    p.add_argument('--val-out', required=True)
    p.add_argument('--val-fraction', type=float, default=0.1)
    p.add_argument('--seed', type=int, default=910002)
    p.add_argument('--allow-smoke', action='store_true')


COMMANDS = {'official-source', 'official-generate', 'import-corpus', 'corpus-audit', 'corpus-holdout'}


def run_command(args):
    command = getattr(args, 'command', getattr(args, 'cmd', None))
    if command == 'official-source':
        return acquire_source(args.out)
    if command == 'official-generate':
        return generate_official(args.source, args.out, family=args.family, seed=args.seed,
                                 namespace=args.namespace, purpose=args.purpose, num_series=args.num_series,
                                 length=args.length, channels=args.channels, max_kernels=args.max_kernels,
                                 dirichlet_min=args.dirichlet_min, dirichlet_max=args.dirichlet_max,
                                 weibull_shape=args.weibull_shape, weibull_scale=args.weibull_scale,
                                 workers=args.workers)
    if command == 'import-corpus':
        root = import_arrow(args.correlated, args.independent, args.out, origin=args.origin,
                            namespace=args.namespace, recipe=json.loads(Path(args.recipe).read_text()),
                            purpose=args.purpose, channels=args.channels, step_hours=args.time_step_hours,
                            independent_drop_last=args.independent_drop_last,
                            shard_rows=args.shard_rows, smoke=args.smoke)
        return {'corpus': str(root), 'manifest_sha256': sha256_file(root / 'manifest.json')}
    if command == 'corpus-audit':
        train = CorpusBank(args.train, allow_smoke=args.allow_smoke)
        val = CorpusBank(args.val, allow_smoke=args.allow_smoke)
        return dict(validate_disjoint(train, val), train=train.inventory(args.lookback, args.horizon),
                    validation=val.inventory(args.lookback, args.horizon),
                    train_origin=train.manifest['origin'], validation_origin=val.manifest['origin'])
    if command == 'corpus-holdout':
        bank = CorpusBank(args.bank, allow_smoke=args.allow_smoke)
        roots = holdout_from_corpus(bank, args.train_out, args.val_out, args.val_fraction, args.seed)
        return {'train': str(roots[0]), 'validation': str(roots[1]), 'full_original_training_corpus_preserved': False}
    raise ValueError(f'Unknown official corpus command: {command}')
