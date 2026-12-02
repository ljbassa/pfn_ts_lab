"""Past-safe calendar augmentation, exact original branch and immutable panels."""
from copy import deepcopy
import json

import numpy as np
import pytest
import torch

from pfn_ts.synthetic.calendar_coherent import (CalendarCoherentCorpusBank,
    FixedCalendarCoherentPanel, calendar_harmonics, validate_calendar_coherent_config)
from pfn_ts.synthetic.corpus import CorpusBank, import_arrow
from pfn_ts.synthetic.mixed import MixedChannelSampler, MixedFixedValidation
from test_fresh_corpus import write_arrow


@pytest.fixture
def corpus(tmp_path):
    clock = np.arange(768)
    values = np.sin(2*np.pi*clock[:,None]/31+np.arange(20)[None,:]/7).astype(np.float32)
    c, i = tmp_path/'c.arrow', tmp_path/'i.arrow'
    write_arrow(c, [(values+.001*j).T.reshape(-1) for j in range(3)])
    write_arrow(i, [values[:,j%20]+.0001*j for j in range(61)])
    return import_arrow([c],[i],tmp_path/'corpus',origin='test_fixture',
        namespace='calendar-coherent-test',recipe={'test_fixture':True},
        purpose='validation',length=768,channels=20,smoke=True)


def bank(corpus, shift=False, **config):
    return CalendarCoherentCorpusBank(corpus,allow_smoke=True,
        time_feature_mode='continuous_calendar14',
        calendar_shift=dict(enabled=shift,seed=1717),
        calendar_coherent=dict(enabled=True,seed=919,**config))


def ref(stratum='augmented', **kwargs):
    return dict(family='correlated',trajectory=0,start=72,noise_seed=451,
        calendar_stratum=stratum,channel_indices=list(range(7)),**kwargs)


def test_original_branch_preserves_values_noise_calendar_and_base(corpus):
    original = CorpusBank(corpus,allow_smoke=True,time_feature_mode='continuous_calendar14',
        calendar_shift=dict(enabled=True,seed=1717))
    augmented = bank(corpus,shift=True)
    untouched = np.asarray(original.trajectory('correlated',0)).copy()
    request = ref('original')
    a, b = original.episode(request,96,96,.1), augmented.episode(request,96,96,.1)
    assert torch.equal(a.inputs.z_context,b.inputs.z_context) and torch.equal(a.target,b.target)
    for key in ('t_context','t_query','time_features_context','time_features_query'):
        assert torch.equal(getattr(a.inputs,key),getattr(b.inputs,key))
    assert original.digest == augmented.base_digest != augmented.digest
    assert original.calendar_shift_identity == augmented.calendar_shift_identity
    np.testing.assert_array_equal(untouched,augmented.trajectory('correlated',0))


def test_horizon_prefix_and_channel_subset_invariance(corpus):
    b = bank(corpus)
    request = ref()
    full = b.episode(request,96,96,.1)
    parameters = deepcopy(b.last_calendar_metadata['parameters'])
    short = b.episode(request,96,48,.1)
    assert torch.equal(full.inputs.z_context,short.inputs.z_context)
    assert torch.equal(full.target[:48],short.target)
    assert b.last_calendar_metadata['parameters'] == parameters
    other = b.episode(dict(request,channel_indices=list(range(3,10))),96,96,.1)
    assert torch.equal(full.inputs.z_context,other.inputs.z_context)
    assert torch.equal(full.target,other.target)
    # Admission is independent of query length even in the unforced mixture.
    unforced = dict(request);unforced.pop('calendar_stratum')
    assert b._stratum(unforced,96,96,None) == b._stratum(unforced,96,48,None)


def test_shifted_dates_drive_only_known_calendar_columns(corpus):
    b = bank(corpus,shift=True)
    first = b.episode(ref(),96,96)
    params, center, scale, ar = b._trajectory_components('correlated',0)
    phases = torch.cat([first.inputs.time_features_context,first.inputs.time_features_query]).numpy()
    original = CorpusBank(corpus,allow_smoke=True,time_feature_mode='continuous_calendar14',
        calendar_shift=dict(enabled=True,seed=1717)).episode(ref(),96,96)
    raw = np.concatenate([original.inputs.z_context.numpy(),original.target.numpy()])
    times = np.r_[first.inputs.t_context.numpy(),first.inputs.t_query.numpy()]
    expected = center+params['background_weight']*(raw-center)+scale*(
        calendar_harmonics(phases,params)+times[:,None]/96*np.asarray(params['trend_per_96'])
        +ar[72:264])
    actual = np.concatenate([first.inputs.z_context.numpy(),first.target.numpy()])
    np.testing.assert_array_equal(actual,expected.astype(np.float32))
    altered = phases.copy();altered[:,:6]=999;altered[:,10:]=-999
    np.testing.assert_array_equal(calendar_harmonics(phases,params),calendar_harmonics(altered,params))


def test_changing_future_base_cannot_change_parameters_or_context(corpus):
    a, b = bank(corpus), bank(corpus)
    request = ref()
    first = a.episode(request,96,96,.1)
    original_trajectory = b.trajectory
    def changed(family,trajectory):
        values = np.asarray(original_trajectory(family,trajectory)).copy()
        values[168:] += 10000
        return values
    b.trajectory = changed
    other = b.episode(request,96,96,.1)
    assert a.last_calendar_metadata['parameters'] == b.last_calendar_metadata['parameters']
    assert a.last_calendar_metadata['calibration_scale'] == b.last_calendar_metadata['calibration_scale']
    assert torch.equal(first.inputs.z_context,other.inputs.z_context)
    assert not torch.equal(first.target,other.target)
    assert set(vars(first.inputs)) == {'z_context','t_context','t_query',
        'time_features_context','time_features_query'}


def test_sampler_resume_is_stateless_and_checks_prior_fingerprint(corpus):
    a = bank(corpus)
    sampler = MixedChannelSampler(a,96,96,1,37,0,channel_mix=[7])
    for _ in range(3):sampler.batch(1,0,.1)
    saved = deepcopy(sampler.state_dict())
    expected = sampler.batch(1,0,.1)
    metadata = deepcopy(a.last_calendar_records)
    resumed_bank = bank(corpus)
    resumed = MixedChannelSampler(resumed_bank,96,96,1,37,0,channel_mix=[7])
    resumed.load_state_dict(saved)
    actual = resumed.batch(1,0,.1)
    assert torch.equal(expected.inputs.z_context,actual.inputs.z_context)
    assert torch.equal(expected.target,actual.target)
    assert resumed_bank.last_calendar_records == metadata
    different = MixedChannelSampler(bank(corpus,daily_amplitude_range=[1.,2.]),96,96,1,37,0,channel_mix=[7])
    with pytest.raises(ValueError,match='bank_digest'):
        different.load_state_dict(saved)


def test_fixed_panel_exact_pairing_and_identity(corpus,tmp_path):
    b = bank(corpus,shift=True)
    base = MixedFixedValidation.create(b,tmp_path/'base.json',96,96,4,37,1,.1,channel_mix=[7])
    fixed = FixedCalendarCoherentPanel.create(b,base,tmp_path/'panel.json')
    assert len(fixed.refs) == 8
    assert [row['calendar_stratum'] for row in fixed.refs] == ['original']*4+['augmented']*4
    batches = list(fixed.batches())
    assert all(tuple(x.target.shape) == (1,96,7) and torch.isfinite(x.target).all() for x in batches)
    for i in range(4):
        original, transformed = fixed.refs[i],fixed.refs[i+4]
        assert all(original[key] == transformed[key] for key in ('family','trajectory','start','noise_seed','channel_indices'))
        assert torch.equal(batches[i].inputs.time_features_query,batches[i+4].inputs.time_features_query)
    assert FixedCalendarCoherentPanel.create(b,base,tmp_path/'panel.json').digest == fixed.digest
    altered = bank(corpus,shift=True,daily_amplitude_range=[1.,2.])
    with pytest.raises(ValueError,match='identity'):
        FixedCalendarCoherentPanel(altered,tmp_path/'panel.json')


@pytest.mark.parametrize('value', [dict(enabled='false'),dict(original_probability=.8),
    dict(ar_phi_range=[.5,1.]),dict(background_weight_range=[-1.,.5]),
    dict(prefix_steps=0),dict(unexpected=True)])
def test_reject_invalid_profile(value):
    with pytest.raises(ValueError):validate_calendar_coherent_config(value)


def test_reject_future_calibration_or_event_stacking(corpus):
    b = bank(corpus)
    with pytest.raises(ValueError,match='prefix'):
        b.episode(ref(),32,96)
    with pytest.raises(ValueError,match='stack'):
        CalendarCoherentCorpusBank(corpus,allow_smoke=True,time_feature_mode='continuous_calendar14',
            calendar_coherent={'enabled':True},events={'enabled':True})


def training_config(corpus, tmp_path):
    from pfn_ts.synthetic.config import load_config, normalize_config
    clock = np.arange(768)
    values = np.cos(2*np.pi*clock[:,None]/29+np.arange(20)[None,:]/9).astype(np.float32)
    c, i = tmp_path/'train_c.arrow',tmp_path/'train_i.arrow'
    write_arrow(c,[(values+.001*j).T.reshape(-1) for j in range(3)])
    write_arrow(i,[values[:,j%20]+.0001*j for j in range(61)])
    train = import_arrow([c],[i],tmp_path/'train',origin='test_fixture',
        namespace='calendar-coherent-independent-train',recipe={'test_fixture':True},
        purpose='train',length=768,channels=20,smoke=True)
    cfg = load_config(__import__('pathlib').Path(__file__).parents[1]/'configs/experiment/synthetic_full160.yaml')
    cfg.update(profile_name='debug_smoke',debug_smoke=True,calendar_coherent={'enabled':True,'seed':919})
    cfg['data'].update(train_corpus=str(train),validation_corpus=str(corpus),channels=20,
        lookback=96,horizon=96,length_mode='custom',length_pairs=[[96,96],[512,96]],
        channel_mix=[7],crop_stride=1,independent_first_updates=0,
        calendar_shift=dict(enabled=True,seed=1717))
    cfg['module'].update(time_feature_mode='continuous_calendar14',d_model=8,n_heads=2,
        n_layers=1,features_per_variable=4,dropout=0.)
    cfg['backbone'].update(name='debug_ridge',task_chunk_size=2,checkpoint_tasks=False)
    cfg['run'].update(device='cpu',target_devices=[],seed=1)
    cfg['training'].update(max_updates=2,val_every=1,save_last_every=1,
        grad_accum_steps=2,target_chunk_size=2,allow_debug_backbone=True)
    cfg['validation'].update(num_episodes=2,channels=20,event_panel={'enabled':False})
    return normalize_config(cfg)


def test_existing_runner_builds_distinct_identity_and_paired_stratum_metrics(corpus,tmp_path):
    from pfn_ts.model import TemporalPFN
    from pfn_ts.synthetic import runner
    from pfn_ts.synthetic.config import validate_config
    from pfn_ts.synthetic.validation import synthetic_metrics
    cfg = training_config(corpus,tmp_path)
    validate_config(cfg)
    train, validation, panel, identity = runner._banks(cfg,tmp_path/'enabled')
    assert isinstance(train,CalendarCoherentCorpusBank) and isinstance(validation,CalendarCoherentCorpusBank)
    assert panel.manifest['format'] == FixedCalendarCoherentPanel.FORMAT
    assert identity['training_schema']['calendar_coherent']['base_manifest_sha256'] == train.base_digest
    model = TemporalPFN(cfg)
    metrics = synthetic_metrics(model,panel,'cpu')
    original, augmented = metrics['calendar_strata']['original'],metrics['calendar_strata']['augmented']
    assert original['episodes'] == augmented['episodes'] == 4
    assert set(original['length_channels']) == set(augmented['length_channels']) == {'96-96-C7','512-96-C7'}
    assert metrics['overall'] == pytest.approx(.5*(original['overall']+augmented['overall']))
    disabled = deepcopy(cfg);disabled.pop('calendar_coherent')
    plain, _, fixed, old_identity = runner._banks(disabled,tmp_path/'disabled')
    assert type(plain) is CorpusBank and plain.digest == train.base_digest
    assert old_identity['train_corpus_sha256'] != identity['train_corpus_sha256']
    assert 'calendar_coherent' not in old_identity['training_schema']
    assert 'calendar_strata' not in synthetic_metrics(TemporalPFN(disabled),fixed,'cpu')
    toggled = deepcopy(cfg);toggled['calendar_coherent'] = {'enabled':False}
    from pfn_ts.synthetic.config import normalize_config
    toggled = normalize_config(toggled)
    off_bank, _, off_fixed, off_identity = runner._banks(toggled,tmp_path/'disabled_section')
    assert type(off_bank) is CorpusBank and off_identity == old_identity
    assert off_fixed.digest == fixed.digest


def test_config_rejects_stacked_event_prior(corpus,tmp_path):
    from pfn_ts.synthetic.config import validate_config
    cfg = training_config(corpus,tmp_path)
    cfg['events'] = {'enabled':True}
    with pytest.raises(ValueError,match='event-free'):
        validate_config(cfg)
