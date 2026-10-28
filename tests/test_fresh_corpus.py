"""Small honest fixtures: storage/split/cursor tests, not official generation."""
from pathlib import Path
import copy
import json

import numpy as np
import pytest
import torch

pa = pytest.importorskip('pyarrow')
from pfn_ts.synthetic.corpus import (
    CorpusBank, ExhaustiveSampler, FixedValidation, import_arrow,
    holdout_from_corpus, validate_disjoint,
)
from pfn_ts.synthetic.official import attach_subcommands, run_command, PINNED_COMMIT


def write_arrow(path, rows, stream=False):
    import pyarrow.ipc as ipc
    schema = pa.schema([('target', pa.list_(pa.float32()))])
    with pa.OSFile(str(path), 'wb') as sink:
        constructor = ipc.new_stream if stream else ipc.new_file
        with constructor(sink, schema) as writer:
            for row in rows:
                writer.write_batch(pa.record_batch([pa.array([row.reshape(-1)], type=pa.list_(pa.float32()))], schema=schema))


def fixture_bank(tmp_path, name, *, seed=1, purpose='train', length=192,
                 correlated_count=3, independent_count=181, channels=160):
    """Tiny fixture keeps every generated channel and never claims official origin."""
    tmp_path = Path(tmp_path)
    rng = np.random.default_rng(seed)
    cp, ip = tmp_path / f'{name}_c.arrow', tmp_path / f'{name}_i.arrow'
    write_arrow(cp, (rng.normal(size=(channels, length)).astype(np.float32) for _ in range(correlated_count)))
    write_arrow(ip, (rng.normal(size=length).astype(np.float32) for _ in range(independent_count)), stream=True)
    out = import_arrow([cp], [ip], tmp_path / name, origin='test_fixture', namespace=f'fixture:{name}',
                       purpose=purpose, recipe={'test_fixture': True}, length=length, channels=channels,
                       smoke=True, shard_rows=7)
    return CorpusBank(out, allow_smoke=True)


def test_streamed_layout_group_overlap_no_cap_or_channel_selection(tmp_path):
    bank = fixture_bank(tmp_path, 'bank')
    assert bank.channels == 160
    assert bank.family_inventory['correlated']['rows'] == 3
    assert bank.family_inventory['independent'] == {'rows': 181, 'used_base_rows': 180, 'trajectories': 2}
    first, second = bank.trajectory('independent', 0), bank.trajectory('independent', 1)
    np.testing.assert_array_equal(first[:, 20:], second[:, :140])
    corr = bank.trajectory('correlated', 0)
    assert corr.shape == (192, 160)
    ref = {'family': 'correlated', 'trajectory': 0, 'start': 0}
    batch = bank.batch([ref], 96, 96)
    assert batch.inputs.z_context.shape == batch.target.shape == (1, 96, 160)
    assert bank.inventory(96, 96)['correlated']['valid_windows'] == 3
    assert len(bank._cache) <= bank.cache_shards
    with pytest.raises(ValueError, match='crosses trajectory'):
        bank.episode(dict(ref, start=1), 96, 96)
    with pytest.raises(ValueError, match='Smoke corpus'):
        CorpusBank(bank.root)


def test_full_import_rejects_caps_partial_families_and_inspired_pilot(tmp_path):
    with pytest.raises(ValueError, match='caps'):
        import_arrow([], [], tmp_path / 'capped', origin='test_fixture', namespace='x', recipe={}, smoke=True, max_series=2048)
    with pytest.raises(ValueError, match='160'):
        import_arrow([], [], tmp_path / 'subset', origin='test_fixture', namespace='x', recipe={}, smoke=True, channels=7)
    with pytest.raises(ValueError, match='origin'):
        import_arrow([], [], tmp_path / 'pilot', origin='inspired_pilot', namespace='x', recipe={}, smoke=True)
    with pytest.raises(ValueError, match='correlated and independent'):
        import_arrow([], [], tmp_path / 'missing', origin='test_fixture', namespace='x', recipe={}, smoke=True)


@pytest.mark.parametrize('channels', [20, 40, 80])
def test_generated_channels_are_preserved_with_complete_independent_groups(tmp_path, channels):
    name = f'c{channels}'
    bank = fixture_bank(tmp_path, name, channels=channels, independent_count=channels + 41)
    assert bank.channels == channels
    assert bank.family_inventory['independent'] == {
        'rows': channels + 41, 'used_base_rows': channels + 40, 'trajectories': 3}
    for group in range(3):
        trajectory = bank.trajectory('independent', group)
        assert trajectory.shape == (192, channels)
        for channel in range(channels):
            np.testing.assert_array_equal(trajectory[:, channel], bank._row('independent', group * 20 + channel))
    batch = bank.batch([{'family': 'correlated', 'trajectory': 0, 'start': 0}], 96, 96)
    assert batch.inputs.z_context.shape == batch.target.shape == (1, 96, channels)
    # Channel width does not grant permission to relabel reduced row counts.
    with pytest.raises(ValueError, match='Reduced-row regeneration'):
        import_arrow([tmp_path / f'{name}_c.arrow'], [tmp_path / f'{name}_i.arrow'], tmp_path / 'false_full',
                     origin='official_generator_regenerated', namespace='x', recipe={}, channels=channels, length=192)


def test_disjoint_base_gps_shared_latents_and_fixed_validation(tmp_path):
    train = fixture_bank(tmp_path, 'train')
    val = fixture_bank(tmp_path, 'val', seed=2, purpose='validation')
    assert validate_disjoint(train, val)['disjoint']
    fixed = FixedValidation.create(val, tmp_path / 'fixed.json', 96, 96, num_episodes=4, seed=910001)
    torch_state = torch.get_rng_state().clone()
    numpy_state = np.random.get_state()
    a = list(fixed.batches())
    b = list(fixed.batches())
    for aa, bb in zip(a, b):
        assert torch.equal(aa.inputs.z_context, bb.inputs.z_context)
        assert torch.equal(aa.target, bb.target)
    assert torch.equal(torch_state, torch.get_rng_state())
    assert np.array_equal(numpy_state[1], np.random.get_state()[1])
    assert FixedValidation.create(val, fixed.path, 96, 96, num_episodes=4, seed=910001).digest == fixed.digest
    with pytest.raises(ValueError, match='Immutable'):
        FixedValidation.create(val, fixed.path, 96, 96, num_episodes=4, seed=910002)
    val.realizations['independent'][0]['latent_realization_ids'] = train.realizations['independent'][0]['latent_realization_ids']
    with pytest.raises(ValueError, match='shared latent'):
        validate_disjoint(train, val)


def test_base_row_holdout_happens_before_overlapping_groups(tmp_path):
    bank = fixture_bank(tmp_path, 'source', independent_count=641, correlated_count=4)
    train_root, val_root = holdout_from_corpus(bank, tmp_path / 'hold_train', tmp_path / 'hold_val', 0.5, 5)
    train = CorpusBank(train_root, allow_smoke=True)
    val = CorpusBank(val_root, allow_smoke=True)
    assert validate_disjoint(train, val)['validation_mode'] == 'holdout_from_corpus'
    assert not train.manifest['full_original_training_corpus_preserved']
    assert not val.manifest['full_original_training_corpus_preserved']
    tbase = {r['realization_id'] for r in train.realizations['independent']}
    vbase = {r['realization_id'] for r in val.realizations['independent']}
    assert tbase.isdisjoint(vbase)
    assert train.channels == val.channels == 160


@pytest.mark.parametrize('curriculum', [None, 0, 2])
def test_exhaustive_sampler_resume_noise_and_exposure(tmp_path, curriculum):
    bank = fixture_bank(tmp_path, f'bank_{curriculum}')
    sampler = ExhaustiveSampler(bank, 96, 96, seed=42, independent_first_updates=curriculum)
    sampler.batch(2, 0)
    checkpoint = tmp_path / 'cursor.pt'
    torch.save(sampler.state_dict(), checkpoint)
    state = torch.load(checkpoint, weights_only=True)
    resumed = ExhaustiveSampler(bank, 96, 96, seed=999, independent_first_updates=curriculum)
    resumed.load_state_dict(state)
    for update in range(1, 6):
        a = sampler.batch(1, update)
        b = resumed.batch(1, update)
        assert sampler.last_refs == resumed.last_refs
        assert torch.equal(a.inputs.z_context, b.inputs.z_context)
        assert torch.equal(a.target, b.target)
    assert sampler.exposure_report() == resumed.exposure_report()
    report = sampler.exposure_report()
    assert report['total_episodes'] == 7
    assert report['all_targets_per_episode'] == 160
    for family in ['independent', 'correlated']:
        f = report['families'][family]
        assert f['unique_episodes'] + f['duplicate_exposures'] == f['episodes']
    if curriculum is None:
        initial = ExhaustiveSampler(bank, 96, 96, seed=1)
        initial.batch(5, 0, noise=0)
        assert [r['family'] for r in initial.last_refs] == ['independent'] * 2 + ['correlated'] * 3
        assert {r['trajectory'] for r in initial.last_refs[2:]} == {0, 1, 2}


def test_nonfinite_rows_fail_without_future_fill(tmp_path):
    cp, ip = tmp_path / 'c.arrow', tmp_path / 'i.arrow'
    raw = np.zeros((160, 192), np.float32); raw[-1, -1] = np.nan
    write_arrow(cp, [raw])
    write_arrow(ip, (np.full(192, i, np.float32) for i in range(161)))
    with pytest.raises(ValueError, match='Nonfinite'):
        import_arrow([cp], [ip], tmp_path / 'bad', origin='test_fixture', namespace='x', recipe={}, length=192, smoke=True)


def test_official_cli_parser_and_source_audit_are_real(tmp_path):
    import argparse
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    attach_subcommands(sub)
    args = parser.parse_args(['official-generate', '--source', '/source', '--out', '/out.arrow',
                              '--family', 'correlated', '--seed', '3', '--namespace', 'train3', '--purpose', 'train',
                              '--dirichlet-min', '0.5', '--dirichlet-max', '1', '--weibull-shape', '2', '--weibull-scale', '3'])
    assert args.channels == 160 and args.length == 1024
    assert args.weibull_scale == 3
    args = parser.parse_args(['corpus-audit', '--train', '/train', '--val', '/val'])
    assert args.lookback == args.horizon == 96
    assert len(PINNED_COMMIT) == 40


def test_bank_rejects_smoke_relabeling_and_inconsistent_purpose(tmp_path):
    bank = fixture_bank(tmp_path, 'fixture')
    path = bank.root / 'manifest.json'
    original = copy.deepcopy(bank.manifest)
    changed = copy.deepcopy(original)
    changed['usage_profile'] = 'full'
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match='Reduced-row'):
        CorpusBank(bank.root, allow_smoke=True)
    changed = copy.deepcopy(original)
    changed['purpose'] = 'validation'
    changed['usage_profile'] = 'full'
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match='purpose mismatch'):
        CorpusBank(bank.root, allow_smoke=True)
    changed = copy.deepcopy(original)
    changed['usage_profile'] = 'validation'
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match='purpose mismatch'):
        CorpusBank(bank.root, allow_smoke=True)


def test_generator_wrapper_uses_128bit_row_seed_and_restores_rng(tmp_path, monkeypatch):
    """Mock functions only: this does NOT execute/verify the official GP generator."""
    from types import SimpleNamespace
    from pfn_ts.synthetic import official
    from pfn_ts.synthetic.corpus import PINNED_SOURCE_DIGESTS, _target_rows
    calls = []
    def fixture_generator(max_kernels):
        calls.append(max_kernels)
        return {'target': np.random.normal(size=1024)}
    # Deliberately nonexistent source, with both source audit and generator loading
    # replaced. All Arrow files here are temporary mocked unit-test fixtures.
    monkeypatch.setattr(official, 'verify_source', lambda source: {'files': PINNED_SOURCE_DIGESTS, 'test_fixture': True})
    monkeypatch.setattr(official, '_load_generator', lambda source, family: SimpleNamespace(generate_time_series=fixture_generator))
    state = np.random.get_state()
    files = []
    for name, namespace in [('mocked_fixture_a', 'fixture-namespace'),
                            ('mocked_fixture_b', 'fixture-namespace'),
                            ('mocked_fixture_c', 'other-fixture-namespace')]:
        path = tmp_path / f'{name}.arrow'
        official.generate_official('/nonexistent-mocked-fixture-source', path,
                                   family='independent', seed=123, namespace=namespace,
                                   purpose='validation', num_series=16)
        files.append(path)
        current = np.random.get_state()
        assert current[0] == state[0] and current[2:] == state[2:]
        np.testing.assert_array_equal(current[1], state[1])
    a = list(_target_rows(files[0])); b = list(_target_rows(files[1])); c = list(_target_rows(files[2]))
    assert len(a) == len(b) == len(c) == 16 and len(calls) == 48
    for x, y, z in zip(a, b, c):
        np.testing.assert_array_equal(x, y)
        assert not np.array_equal(x, z)
    identities = [json.loads(line) for line in Path(str(files[0]) + '.realizations.jsonl').read_text().splitlines()]
    assert len({row['generation_seed'] for row in identities}) == 16
    assert len({row['realization_id'] for row in identities}) == 16
    for row in identities:
        assert row['generation_seed'] > 2**32
        assert len(row['numpy_seed_words']) == 4
        assert row['generation_seed'] == sum(word << (32 * i) for i, word in enumerate(row['numpy_seed_words']))
    manifest = json.loads(Path(str(files[0]) + '.manifest.json').read_text())
    assert manifest['rng_recipe']['row_seed_bits'] == 128


def test_separate_author_banks_require_real_latent_identity_evidence(tmp_path):
    """Simulate provenance states on honest unit fixtures, not author data."""
    train = fixture_bank(tmp_path, 'author_guard_train')
    val = fixture_bank(tmp_path, 'author_guard_val', seed=2, purpose='validation')
    for bank in (train, val):
        bank.manifest['origin'] = 'author_corpus'
        for family in ['independent', 'correlated']:
            bank.manifest['families'][family]['latent_metadata'] = 'source_row_identity_only'
    with pytest.raises(ValueError, match='row identities cannot prove latent disjointness'):
        validate_disjoint(train, val)
    # A separately regenerated bank has an explicitly new latent pool and namespace.
    val.manifest['origin'] = 'official_generator_regenerated'
    for family in ['independent', 'correlated']:
        val.manifest['families'][family]['latent_metadata'] = 'verified_generator_sidecar'
    assert validate_disjoint(train, val)['disjoint']
    # Author sidecars are accepted, and actual latent overlap still fails.
    val.manifest['origin'] = 'author_corpus'
    for bank in (train, val):
        for family in ['independent', 'correlated']:
            bank.manifest['families'][family]['latent_metadata'] = 'author_latent_sidecar'
    assert validate_disjoint(train, val)['disjoint']
    val.realizations['correlated'][0]['latent_realization_ids'] = train.realizations['correlated'][0]['latent_realization_ids']
    with pytest.raises(ValueError, match='shared latent realization'):
        validate_disjoint(train, val)


def test_author_base_holdout_keeps_explicit_shared_parent_exception(tmp_path):
    bank = fixture_bank(tmp_path, 'author_holdout_fixture', independent_count=641, correlated_count=4)
    # In-memory policy fixture only; no actual author corpus is loaded here.
    bank.manifest['origin'] = 'author_corpus'
    for family in ['independent', 'correlated']:
        bank.manifest['families'][family]['latent_metadata'] = 'source_row_identity_only'
    tr, va = holdout_from_corpus(bank, tmp_path / 'author_policy_hold_train', tmp_path / 'author_policy_hold_val', 0.5, 8)
    train, val = CorpusBank(tr, allow_smoke=True), CorpusBank(va, allow_smoke=True)
    result = validate_disjoint(train, val)
    assert result['disjoint'] and result['validation_mode'] == 'holdout_from_corpus'
    assert train.manifest['holdout']['parent_digest'] == val.manifest['holdout']['parent_digest']
    assert not train.manifest['full_original_training_corpus_preserved']
    assert not val.manifest['full_original_training_corpus_preserved']
