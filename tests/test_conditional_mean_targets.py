"""Training-only AR integration preserves sampled inputs and validation."""
from copy import deepcopy

import numpy as np
import pytest
import torch

from pfn_ts.data.episodes import EpisodeBatch
from pfn_ts.synthetic.calendar_coherent import CalendarCoherentCorpusBank, calendar_harmonics
from pfn_ts.synthetic.conditional_mean_targets import (
    KIND, CalendarARConditionalMeanTargetBank, validate_training_target_projection)
from pfn_ts.synthetic.config import normalize_config, validate_config
from pfn_ts.synthetic.corpus import CorpusBank
from pfn_ts.synthetic.lengths import LengthMixtureSampler
from pfn_ts.synthetic.mixed import _select_channels
from test_calendar_coherent import corpus, ref, training_config


@pytest.fixture
def config(corpus, tmp_path):
    return training_config(corpus, tmp_path)


def bank(config, projected=True, **kwargs):
    cls = CalendarARConditionalMeanTargetBank if projected else CalendarCoherentCorpusBank
    extra = dict(training_target_projection={'enabled': True}) if projected else {}
    return cls(config['data']['train_corpus'], allow_smoke=True,
        time_feature_mode='continuous_calendar14',
        calendar_shift=config['data']['calendar_shift'],
        calendar_coherent=config['calendar_coherent'], **extra, **kwargs)


def assert_inputs_equal(a, b):
    assert set(vars(a)) == set(vars(b)) == {'z_context', 't_context', 't_query',
        'time_features_context', 'time_features_query'}
    for key in vars(a):
        assert torch.equal(getattr(a, key), getattr(b, key))


@pytest.mark.parametrize('horizon', [1, 96])
def test_exact_analytic_target_nonzero_cut_and_heterogeneous_phi(config, horizon):
    projected = bank(config)
    sampled = bank(config, False)
    request = ref()
    parameters, center, scale, ar = projected._trajectory_components('correlated', 0)
    parameters = deepcopy(parameters)
    parameters['ar_phi'] = [0., .5, .999] + parameters['ar_phi'][3:]
    projected._components[('correlated', 0)] = (parameters, center.copy(), scale.copy(), ar.copy())
    # Use the same latent fixture in the canonical view, including phi=0.
    sampled._components[('correlated', 0)] = deepcopy(projected._components[('correlated', 0)])
    actual = projected.episode(request, 96, horizon, noise=.1, noise_seed=37)
    canonical = sampled.episode(request, 96, horizon, noise=.1, noise_seed=37)
    base = CorpusBank.episode(projected, request, 96, horizon, noise=.1, noise_seed=37)
    cut = request['start']+96
    retained = (center + parameters['background_weight']*(base.target.numpy().astype(np.float64)-center)
        + scale*(calendar_harmonics(base.inputs.time_features_query.numpy(), parameters)
        + base.inputs.t_query.numpy()[:, None]/96*np.asarray(parameters['trend_per_96'])))
    expected_ar = np.asarray(parameters['ar_phi'])**np.arange(1, horizon+1)[:, None]*ar[cut-1]
    # Match the original renderer's grouping before its single float32 cast.
    expected = (center + parameters['background_weight']*(base.target.numpy().astype(np.float64)-center)
        + scale*(calendar_harmonics(base.inputs.time_features_query.numpy(), parameters)
        + base.inputs.t_query.numpy()[:, None]/96*np.asarray(parameters['trend_per_96'])
        + expected_ar)).astype(np.float32)
    np.testing.assert_array_equal(actual.target.numpy(), expected)
    np.testing.assert_allclose(actual.target[:, 0].numpy(), retained[:, 0].astype(np.float32), atol=0, rtol=0)
    assert_inputs_equal(actual.inputs, canonical.inputs)
    assert projected.last_calendar_metadata['training_target_projection']['context_end_index'] == cut-1
    assert projected.last_calendar_metadata['training_target_projection']['first_future_power'] == 1
    assert torch.isfinite(actual.target).all()


def test_original_context_calendar_prior_and_source_are_unchanged(config):
    projected, sampled = bank(config), bank(config, False)
    original_values = np.asarray(projected.trajectory('correlated', 0)).copy()
    request = ref('original')
    a, b = projected.episode(request, 96, 96, .1), sampled.episode(request, 96, 96, .1)
    assert_inputs_equal(a.inputs, b.inputs)
    assert torch.equal(a.target, b.target) and torch.equal(a.origins, b.origins)
    assert projected.prior_fingerprint == sampled.prior_fingerprint
    assert projected.schema['calendar_coherent'] == sampled.schema['calendar_coherent']
    assert projected.sampled_bank_digest == sampled.digest != projected.digest
    assert projected.base_digest == sampled.base_digest
    assert projected.calendar_shift_identity == sampled.calendar_shift_identity
    np.testing.assert_array_equal(original_values, projected.trajectory('correlated', 0))
    assert not projected.last_calendar_metadata['training_target_projection']['applied']


def test_future_AR_innovation_counterfactual_cannot_change_projected_inputs_or_labels(config):
    a, b = bank(config), bank(config)
    request = ref()
    first = a.episode(request, 96, 96, .1)
    parameters, center, scale, ar = b._trajectory_components('correlated', 0)
    before = ar.copy()
    changed = ar.copy()
    cut = request['start']+96
    # Correlated future innovation changes are intentionally large and finite.
    changed[cut:] += np.arange(1, len(changed)-cut+1)[:, None]*np.linspace(1., 2., b.channels)
    b._components[('correlated', 0)] = (parameters, center, scale, changed)
    other = b.episode(request, 96, 96, .1)
    assert_inputs_equal(first.inputs, other.inputs)
    assert torch.equal(first.target, other.target)
    canonical = CalendarCoherentCorpusBank.episode(b, request, 96, 96, .1)
    assert not torch.equal(first.target, canonical.target)
    np.testing.assert_array_equal(a._trajectory_components('correlated', 0)[3], before)
    np.testing.assert_array_equal(b._trajectory_components('correlated', 0)[3], changed)


def test_future_GP_and_measurement_noise_are_retained_without_future_input_leak(config, monkeypatch):
    a, b = bank(config), bank(config)
    request = ref()
    first = a.episode(request, 96, 96, .1)
    b._trajectory_components('correlated', 0)
    original_trajectory = b.trajectory
    cut = request['start']+96
    def changed(family, trajectory):
        result = np.asarray(original_trajectory(family, trajectory)).copy()
        result[cut:] += 10.
        return result
    monkeypatch.setattr(b, 'trajectory', changed)
    gp_changed = b.episode(request, 96, 96, .1)
    assert_inputs_equal(first.inputs, gp_changed.inputs)
    assert not torch.equal(first.target, gp_changed.target)
    # A direct counterfactual to the future measurement realization is kept.
    original_episode = CorpusBank.episode
    def changed_noise(self, *args, **kwargs):
        result = original_episode(self, *args, **kwargs)
        return EpisodeBatch(result.inputs, result.target+3., result.origins)
    monkeypatch.setattr(CorpusBank, 'episode', changed_noise)
    noisy = a.episode(request, 96, 96, .1)
    assert_inputs_equal(first.inputs, noisy.inputs)
    assert not torch.equal(first.target, noisy.target)


def test_reversed_channel_subset_projection_is_after_full_source_render(config):
    projected = bank(config)
    request = ref()
    full = projected.batch([request], 96, 96, .1)
    indices = [6, 3, 1, 0]
    selected = _select_channels(full, [indices])
    assert torch.equal(selected.target, full.target[:, :, indices])
    assert torch.equal(selected.inputs.z_context, full.inputs.z_context[:, :, indices])
    previous_context, previous_target = full.inputs.z_context.clone(), full.target.clone()
    projected.batch([dict(request, start=73)], 96, 96, .1)
    assert torch.equal(full.inputs.z_context, previous_context)
    assert torch.equal(full.target, previous_target)


def test_projection_sampler_replays_exactly_and_rejects_sampled_resume(config):
    projected = bank(config)
    options = dict(channel_mix=[7], shape_schedule='independent')
    sampler = LengthMixtureSampler(projected, [[96, 96], [512, 96]], 1, 17, 0, **options)
    for _ in range(4):
        sampler.batch(1, 0, .1)
    saved = deepcopy(sampler.state_dict())
    expected = sampler.batch(1, 2, .1)
    expected_metadata = deepcopy(projected.last_calendar_records)
    resumed_bank = bank(config)
    resumed = LengthMixtureSampler(resumed_bank, [[96, 96], [512, 96]], 1, 17, 0, **options)
    resumed.load_state_dict(saved)
    actual = resumed.batch(1, 2, .1)
    assert_inputs_equal(expected.inputs, actual.inputs)
    assert torch.equal(expected.target, actual.target)
    assert resumed_bank.last_calendar_records == expected_metadata
    sampled = LengthMixtureSampler(bank(config, False), [[96, 96], [512, 96]], 1, 17, 0, **options)
    with pytest.raises(ValueError, match='corpus'):
        sampled.load_state_dict(saved)
    with pytest.raises(ValueError, match='corpus'):
        resumed.load_state_dict(sampled.state_dict())


def test_runner_validation_stays_sampled_and_absent_disabled_identity_is_legacy(config, tmp_path):
    from pfn_ts.synthetic import runner
    before = deepcopy(config)
    assert 'training_target_projection' not in normalize_config(config)
    baseline = runner._banks(config, tmp_path/'baseline')
    assert config == before
    enabled = deepcopy(config)
    enabled['training_target_projection'] = {'enabled': True}
    enabled = normalize_config(enabled)
    validate_config(enabled)
    train, validation, fixed, identity = runner._banks(enabled, tmp_path/'projected')
    old_train, old_validation, old_fixed, old_identity = baseline
    assert type(train) is CalendarARConditionalMeanTargetBank
    assert type(validation) is type(old_validation) is CalendarCoherentCorpusBank
    assert train.prior_fingerprint == old_train.prior_fingerprint
    assert validation.schema == old_validation.schema
    assert fixed.manifest == old_fixed.manifest
    assert fixed.digest == old_fixed.digest
    for a, b in zip(fixed.batches(), old_fixed.batches()):
        assert_inputs_equal(a.inputs, b.inputs)
        assert torch.equal(a.target, b.target)
    assert identity['train_corpus_sha256'] != old_identity['train_corpus_sha256']
    assert identity['training_schema']['calendar_coherent'] == old_identity['training_schema']['calendar_coherent']
    expected_identity = deepcopy(identity)
    expected_identity['train_corpus_sha256'] = old_identity['train_corpus_sha256']
    del expected_identity['training_schema']['training_target_projection']
    assert expected_identity == old_identity
    assert runner._resume_config(enabled) != runner._resume_config(config)
    disabled = deepcopy(config)
    disabled['training_target_projection'] = {'enabled': False}
    off = runner._banks(normalize_config(disabled), tmp_path/'off')
    assert type(off[0]) is CalendarCoherentCorpusBank
    assert off[2].manifest == old_fixed.manifest and off[3] == old_identity
    assert 'training_target_projection' not in old_train.schema
    assert 'training_target_projection' not in old_identity['training_schema']


@pytest.mark.parametrize('change', ['noncalendar', 'events', 'residual', 'asinh', 'conditional', 'panel'])
def test_incompatible_projection_config_is_rejected(config, change):
    config['training_target_projection'] = {'enabled': True}
    if change == 'noncalendar':
        config.pop('calendar_coherent')
    elif change == 'events':
        config['events'] = {'enabled': True}
    elif change == 'residual':
        config['seasonal_residual'] = {'enabled': True}
    elif change == 'asinh':
        config['training']['loss_name'] = 'asinh_mse'
    elif change == 'conditional':
        config['conditional_events'] = {'version': 'conditional_v2'}
    elif change == 'panel':
        config['validation']['event_panel'] = {'enabled': True}
    with pytest.raises(ValueError, match='Conditional AR mean'):
        validate_config(config)


@pytest.mark.parametrize('value', [None, {'enabled': 1}, {'enabled': 'true'},
    {'type': 'estimate_phi_from_future'}, {'unexpected': True}])
def test_projection_config_is_strict(value):
    with pytest.raises(ValueError):
        validate_training_target_projection(value)


def test_projected_bank_refuses_validation_corpus(config, corpus):
    config['data']['train_corpus'] = str(corpus)
    with pytest.raises(ValueError, match='training-only'):
        bank(config)


def test_existing_CPU_trainer_saves_projection_and_resumes_without_real_data(config, tmp_path, monkeypatch):
    import pandas as pd
    from pfn_ts.synthetic import checkpoints, runner
    monkeypatch.setattr(pd, 'read_csv', lambda *a, **k: pytest.fail('Synthetic target study read a real CSV'))
    config['training_target_projection'] = {'enabled': True}
    config['training']['max_updates'] = 1
    config['validation']['mode'] = 'synthetic'
    run = tmp_path/'projected_run'
    runner.train(config, run)
    first = checkpoints.read(run/'last.pt')
    assert first['global_update'] == 1
    assert first['provenance']['real_gradient_exposure'] == []
    assert first['provenance']['training_target_projection']['sampled_synthetic_validation_unchanged']
    assert 'training_target_projection' in first['training_schema']
    config['training']['max_updates'] = 2
    runner.train(config, run, resume=run/'last.pt')
    resumed = checkpoints.read(run/'last.pt')
    assert resumed['global_update'] == 2
    assert resumed['fixed_validation_sha256'] == first['fixed_validation_sha256']
    assert resumed['train_corpus_sha256'] == first['train_corpus_sha256']
    wrong = deepcopy(config)
    wrong.pop('training_target_projection')
    wrong['training']['max_updates'] = 3
    with pytest.raises(ValueError, match='Resume changes protocol/config'):
        runner.train(wrong, run, resume=run/'last.pt')
