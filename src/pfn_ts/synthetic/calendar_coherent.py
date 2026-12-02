"""An isolated calendar-coherent view of an unchanged GP/LMC corpus.

Original episodes are returned byte-for-byte, including their existing noise
and calendar relabelling. Augmented episodes add known-calendar harmonics,
small drift and an independently generated AR process. No target value or
future-derived statistic selects a stratum or sets a generator parameter.
"""
from collections import OrderedDict
from copy import deepcopy
import hashlib
import json
from numbers import Real
from pathlib import Path

import numpy as np
import torch

from .conditional_events import named_rng
from .corpus import CorpusBank
from .event_validation import FixedEventPanel
from ..data.episodes import EpisodeBatch, ForecastInputs, collate_episodes
from ..engine.repro import atomic_json


DEFAULT_CALENDAR_COHERENT = dict(enabled=True, seed=20261128,
    original_probability=.5, prefix_steps=64, scale_floor=.1,
    background_weight_range=[.15, .5], daily_amplitude_range=[.6, 1.8],
    second_harmonic_ratio_range=[0., .45], weekly_amplitude_range=[0., .4],
    weekly_modulation_range=[0., .25], trend_per_96_range=[-.3, .3],
    ar_phi_range=[.3, .9], ar_stationary_std_range=[.02, .2],
    ar_shared_fraction_range=[0., .6], ar_burnin=128)


def validate_calendar_coherent_config(value):
    if not isinstance(value, dict):
        raise ValueError('calendar_coherent must be a mapping')
    unknown = set(value)-set(DEFAULT_CALENDAR_COHERENT)
    if unknown:
        raise ValueError(f'Unknown calendar_coherent keys: {sorted(unknown)}')
    cfg = {**deepcopy(DEFAULT_CALENDAR_COHERENT), **deepcopy(value)}
    if type(cfg['enabled']) is not bool or type(cfg['seed']) is not int or cfg['seed'] < 0:
        raise ValueError('Calendar coherent profile requires a boolean enabled flag and nonnegative seed')
    if cfg['original_probability'] != .5 or isinstance(cfg['original_probability'], bool):
        raise ValueError('This isolated study fixes the original/augmented mixture at 50/50')
    for key in ('prefix_steps', 'ar_burnin'):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if (isinstance(cfg['scale_floor'], bool) or not isinstance(cfg['scale_floor'], Real)
            or not np.isfinite(cfg['scale_floor']) or cfg['scale_floor'] <= 0):
        raise ValueError('scale_floor must be finite and positive')
    for key in (key for key in cfg if key.endswith('_range')):
        pair = cfg[key]
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                or any(isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(x) for x in pair)
                or pair[0] > pair[1]):
            raise ValueError(f'{key} must be a finite increasing pair')
        cfg[key] = list(map(float, pair))
        if key != 'trend_per_96_range' and pair[0] < 0:
            raise ValueError(f'{key} cannot be negative')
    if not 0 <= cfg['background_weight_range'][0] <= cfg['background_weight_range'][1] <= 1:
        raise ValueError('background_weight_range must lie in [0,1]')
    if cfg['ar_phi_range'][1] >= 1 or cfg['ar_shared_fraction_range'][1] > 1:
        raise ValueError('AR phi must be below 1 and shared fraction at most 1')
    return cfg


def calendar_harmonics(features, parameters):
    """[T,14] known timestamps -> [T,C] daily/weekly periodic values."""
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2 or features.shape[1] != 14 or not np.isfinite(features).all():
        raise ValueError('Calendar harmonics require finite known calendar14 features')
    day_s, day_c = features[:, 6:7], features[:, 7:8]
    week_s, week_c = features[:, 8:9], features[:, 9:10]
    phase = np.asarray(parameters['daily_phase'])[None, :]
    second = np.asarray(parameters['second_phase'])[None, :]
    week_phase = np.asarray(parameters['weekly_phase'])[None, :]
    daily = day_s*np.cos(phase)+day_c*np.sin(phase)
    harmonic = (2*day_s*day_c)*np.cos(second)+(day_c**2-day_s**2)*np.sin(second)
    weekly = week_s*np.cos(week_phase)+week_c*np.sin(week_phase)
    return (np.asarray(parameters['daily_amplitude'])*daily*
            (1+np.asarray(parameters['weekly_modulation'])*weekly)
            + np.asarray(parameters['second_amplitude'])*harmonic
            + np.asarray(parameters['weekly_amplitude'])*weekly)


class CalendarCoherentCorpusBank(CorpusBank):
    def __init__(self, *args, calendar_coherent, **kwargs):
        if (kwargs.get('events') or {}).get('enabled'):
            raise ValueError('Calendar-coherent study cannot stack event priors')
        super().__init__(*args, **kwargs)
        if self.time_feature_mode != 'continuous_calendar14':
            raise ValueError('Calendar-coherent study requires continuous_calendar14')
        self.calendar_coherent = validate_calendar_coherent_config(calendar_coherent)
        if not self.calendar_coherent['enabled']:
            raise ValueError('CalendarCoherentCorpusBank requires enabled=True; use CorpusBank when disabled')
        if self.length < self.calendar_coherent['prefix_steps']:
            raise ValueError('Corpus is shorter than the fixed past calibration prefix')
        # Keep CalendarShift's already-constructed raw-bank identity unchanged.
        # Samplers and fixed panels nevertheless identify this distinct view.
        self.base_digest = self.digest
        self.prior_fingerprint = hashlib.sha256(json.dumps(self.calendar_coherent,
            sort_keys=True).encode()).hexdigest()
        self.digest = hashlib.sha256(json.dumps(dict(base_digest=self.base_digest,
            calendar_coherent=self.prior_fingerprint), sort_keys=True).encode()).hexdigest()
        self.schema['calendar_coherent'] = dict(config=deepcopy(self.calendar_coherent),
            fingerprint=self.prior_fingerprint, base_manifest_sha256=self.base_digest,
            bank_view_sha256=self.digest)
        self._components = OrderedDict()
        self.last_calendar_metadata = None
        self.last_calendar_records = []

    def _trajectory_components(self, family, trajectory):
        key = (family, int(trajectory))
        if key not in self._components:
            cfg = self.calendar_coherent
            identity = dict(base_manifest_sha256=self.base_digest, family=family,
                            trajectory=int(trajectory))
            rng = named_rng(cfg['seed'], identity, 'calendar_coherent_parameters')
            prefix = np.asarray(self.trajectory(family, trajectory)[:cfg['prefix_steps']], dtype=np.float64)
            center = prefix.mean(0)
            scale = np.maximum(prefix.std(0), cfg['scale_floor'])
            C = self.channels
            # Small shared phase groups create cross-channel periodic structure
            # without assigning any channel role from future observed values.
            groups = rng.integers(0, min(3, C), C)
            phases = rng.uniform(-np.pi, np.pi, min(3, C))
            daily_amplitude = rng.uniform(*cfg['daily_amplitude_range'], C)
            parameters = dict(background_weight=float(rng.uniform(*cfg['background_weight_range'])),
                daily_phase=(phases[groups]+rng.uniform(-.4, .4, C)).tolist(),
                second_phase=rng.uniform(-np.pi, np.pi, C).tolist(),
                weekly_phase=rng.uniform(-np.pi, np.pi, C).tolist(),
                daily_amplitude=daily_amplitude.tolist(),
                second_amplitude=(daily_amplitude*rng.uniform(*cfg['second_harmonic_ratio_range'], C)).tolist(),
                weekly_amplitude=rng.uniform(*cfg['weekly_amplitude_range'], C).tolist(),
                weekly_modulation=rng.uniform(*cfg['weekly_modulation_range'], C).tolist(),
                trend_per_96=rng.uniform(*cfg['trend_per_96_range'], C).tolist(),
                ar_phi=rng.uniform(*cfg['ar_phi_range'], C).tolist(),
                ar_stationary_std=rng.uniform(*cfg['ar_stationary_std_range'], C).tolist(),
                ar_shared_fraction=float(rng.uniform(*cfg['ar_shared_fraction_range'])))
            ar_rng = named_rng(cfg['seed'], identity, 'calendar_coherent_ar')
            phi, std = np.asarray(parameters['ar_phi']), np.asarray(parameters['ar_stationary_std'])
            rho = parameters['ar_shared_fraction']
            state = ar_rng.normal(size=C)*std
            ar = np.empty((self.length, C), dtype=np.float64)
            for tick in range(-cfg['ar_burnin'], self.length):
                innovation = np.sqrt(rho)*ar_rng.normal()+np.sqrt(1-rho)*ar_rng.normal(size=C)
                state = phi*state+std*np.sqrt(1-phi**2)*innovation
                if tick >= 0:
                    ar[tick] = state
            self._components[key] = (parameters, center, scale, ar)
            while len(self._components) > 16:
                self._components.popitem(last=False)
        self._components.move_to_end(key)
        return self._components[key]

    def _stratum(self, ref, L, H, noise_seed):
        forced = ref.get('calendar_stratum')
        if forced is not None:
            if forced not in ('original', 'augmented'):
                raise ValueError('Unknown calendar-coherent stratum')
            return forced
        identity = dict(base_manifest_sha256=self.base_digest, family=ref['family'],
            trajectory=int(ref['trajectory']), start=int(ref['start']),
            noise_seed=ref.get('noise_seed') if noise_seed is None else noise_seed)
        rng = named_rng(self.calendar_coherent['seed'], identity, 'calendar_coherent_stratum')
        return 'original' if rng.random() < .5 else 'augmented'

    def episode(self, ref, L, H, noise=0., noise_seed=None):
        if L < self.calendar_coherent['prefix_steps']:
            raise ValueError('Context must contain the complete fixed calibration prefix')
        base = super().episode(ref, L, H, noise=noise, noise_seed=noise_seed)
        stratum = self._stratum(ref, L, H, noise_seed)
        metadata = dict(profile='calendar_coherent_v1', stratum=stratum,
            prior_fingerprint=self.prior_fingerprint, base_manifest_sha256=self.base_digest,
            bank_view_sha256=self.digest, family=ref['family'], trajectory=int(ref['trajectory']),
            crop_start=int(ref['start']), lookback=L, horizon=H,
            original_episode_bitwise_preserved=stratum == 'original',
            parameter_source='fixed original trajectory prefix and independent keyed RNG',
            calibration_prefix=[0, self.calendar_coherent['prefix_steps']],
            calibration_is_observed_past=True, target_values_used_for_parameters=False,
            future_statistics_used=False, branch_selection_uses_future_values=False,
            inference_postprocessing=False)
        if stratum == 'original':
            self.last_calendar_metadata = metadata
            return base
        p, center, scale, ar = self._trajectory_components(ref['family'], int(ref['trajectory']))
        clock = torch.cat([base.inputs.t_context, base.inputs.t_query]).numpy()
        known = torch.cat([base.inputs.time_features_context, base.inputs.time_features_query]).numpy()
        seasonal = calendar_harmonics(known, p)
        trend = clock[:, None]/96*np.asarray(p['trend_per_96'])
        start = int(ref['start'])
        original = torch.cat([base.inputs.z_context, base.target]).numpy().astype(np.float64)
        values = (center+p['background_weight']*(original-center)
            + scale*(seasonal+trend+ar[start:start+L+H])).astype(np.float32)
        if not np.isfinite(values).all():
            raise FloatingPointError('Calendar-coherent generation produced nonfinite values')
        metadata.update(parameters=deepcopy(p), calibration_scale=scale.tolist(),
            calendar_source='known calendar14 timestamps from the original noise/calendar episode',
            background='same noisy original GP realization, centered on the fixed past prefix',
            ar_source='independent causal AR recurrence, stationary-scale innovations, full trajectory before crop')
        self.last_calendar_metadata = metadata
        inputs = base.inputs
        return EpisodeBatch(ForecastInputs(torch.from_numpy(values[:L].copy()),
            inputs.t_context, inputs.t_query, inputs.time_features_context, inputs.time_features_query),
            torch.from_numpy(values[L:].copy()), base.origins)

    def batch(self, refs, L, H, noise=0.):
        episodes, records = [], []
        for ref in refs:
            episodes.append(self.episode(ref, L, H, noise=noise))
            records.append(dict(ref=deepcopy(ref), metadata=deepcopy(self.last_calendar_metadata)))
        self.last_calendar_records = records
        return collate_episodes(episodes)


class FixedCalendarCoherentPanel(FixedEventPanel):
    """Paired original/augmented views of every unchanged fixed reference."""
    FORMAT = 'pfn-ts-calendar-coherent-validation-v1'

    @classmethod
    def create(cls, bank, base, path):
        refs = []
        for stratum in ('original', 'augmented'):
            for source in base.manifest['episodes']:
                ref = deepcopy(source)
                ref['calendar_stratum'] = stratum
                L = int(ref.get('lookback', base.manifest.get('lookback', 0)))
                H = int(ref.get('horizon', base.manifest.get('horizon', 0)))
                bank.episode(ref, L, H, noise=base.manifest['noise'])
                ref['calendar_metadata'] = deepcopy(bank.last_calendar_metadata)
                refs.append(ref)
        manifest = deepcopy(base.manifest)
        manifest.update(format=cls.FORMAT, base_manifest_sha256=base.digest,
            calendar_coherent=deepcopy(bank.schema['calendar_coherent']),
            calendar_stratum_weights=dict(original=.5, augmented=.5),
            episodes=refs, total_num_episodes=len(refs),
            panel_description='Paired original/augmented views; no evidence or future-outcome filter')
        path = Path(path)
        if path.exists():
            if json.loads(path.read_text()) != manifest:
                raise ValueError('Immutable calendar-coherent validation manifest changed')
        else:
            atomic_json(path, manifest)
        return cls(bank, path)
