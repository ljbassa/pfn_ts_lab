"""Lazy, indexed trajectories from the supplied ApolloPFN-like prototype.

This is a separate synthetic family, not an official TimePFN/ApolloPFN corpus.
The generator owns a private RNG; cropping, channel subsets, observation noise
and calendar shifts retain the existing trainer's independently saved streams.
"""
from collections import OrderedDict
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import hashlib
import json

import numpy as np
import torch

from .apollopfn_like import (PriorConfig, generate, validate_prior_config,
                            PRIOR_NAME, PRIOR_PROFILE, PROTOTYPE_SHA256)
from .calendar_shift import CalendarShift, validate_calendar_shift
from .corpus import CorpusBank, _stride
from .events import validate_event_config
from ..data.calendar import DEFAULT_CALENDAR_START, synthetic_time_features
from ..data.continuous_calendar import calendar_phases, pseudo_timestamps

FORMAT = 'pfn-ts-apollopfn-indexed-corpus-v1'
SEED_POLICY = 'numpy-seedsequence-base-split-system-v1'
SPLIT_TAGS = {'train': 0, 'validation': 1, 'test': 2}
CORE_KEYS = ('length', 'channels', 'nodes', 'rho', 'state_dim', 'noise_std')
DEFAULTS = dict(name=PRIOR_NAME, profile=PRIOR_PROFILE, length=1024,
                channels=40, nodes=80, rho=.25, state_dim=6, noise_std=.05,
                base_seed=0, train_num_series=35000, validation_num_series=756,
                cache_size=2)


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return value


def validate_prior_selection(value):
    if not isinstance(value, dict):
        raise ValueError('prior must be a mapping')
    if value.get('name') == 'legacy':
        if set(value) != {'name'}:
            raise ValueError('The legacy prior accepts only prior.name')
        return deepcopy(value)
    if value.get('name') != PRIOR_NAME:
        raise ValueError('prior.name must be legacy or apollopfn_like')
    if set(value) - set(DEFAULTS):
        raise ValueError(f'Unknown Apollo wrapper keys: {sorted(set(value) - set(DEFAULTS))}')
    cfg = {**DEFAULTS, **deepcopy(value)}
    if cfg['profile'] != PRIOR_PROFILE:
        raise ValueError('Only prototype_compat_v1 is implemented')
    core = asdict(validate_prior_config({**{k: cfg[k] for k in CORE_KEYS}, 'seed': 0}))
    cfg.update({k: core[k] for k in CORE_KEYS})
    for key in ('base_seed', 'train_num_series', 'validation_num_series', 'cache_size'):
        _integer(cfg[key], f'prior.{key}', 0 if key == 'base_seed' else 1)
    return cfg


def enabled(cfg):
    return (cfg.get('prior') or {}).get('name') == PRIOR_NAME


def validate_compatibility(cfg):
    prior = validate_prior_selection(cfg['prior'])
    if prior['name'] != PRIOR_NAME:
        return
    from .lengths import resolve_length_pairs
    data, training, validation = cfg['data'], cfg['training'], cfg['validation']
    if data['time_step_hours'] != 1.:
        raise ValueError('Apollo wrapper maps one synthetic index to one model hour')
    if data['channels'] != prior['channels']:
        raise ValueError('Apollo prior.channels must equal data.channels; no implicit truncation')
    if max(L + H for L, H in resolve_length_pairs(data)) > prior['length']:
        raise ValueError('Apollo prior.length must cover every context+horizon pair')
    if data.get('independent_first_updates') != 0:
        raise ValueError('Apollo has one SCM family; set independent_first_updates=0')
    if type(data.get('crop_stride')) is not int or data['crop_stride'] < 1:
        raise ValueError('Apollo requires an explicit positive integer data.crop_stride')
    if (cfg.get('conditional_events') is not None
            or any((cfg.get(k) or {}).get('enabled', False) for k in
                   ('events', 'seasonal_residual', 'narrow_shift', 'calendar_coherent', 'training_target_projection'))
            or (validation.get('event_panel') or {}).get('enabled')
            or validation.get('conditional_v2_panel') is not None):
        raise ValueError('Apollo prototype compatibility is a separate prior without event/target overlays')
    if training.get('loss_name', 'normalized_mse') != 'normalized_mse':
        raise ValueError('Apollo compatibility training retains normalized_mse')


def system_seed(base_seed, split, system_id):
    _integer(base_seed, 'base_seed')
    _integer(system_id, 'system_id')
    if split not in SPLIT_TAGS:
        raise ValueError('split must be train, validation or test')
    return int(np.random.SeedSequence([base_seed, SPLIT_TAGS[split], system_id])
               .generate_state(1, dtype=np.uint64)[0])


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value


class ApolloPFNCorpusBank(CorpusBank):
    """A fixed system-ID inventory with bounded full-trajectory materialization."""
    families = (PRIOR_NAME,)

    def __init__(self, root, *, prior, split, calendar_start=DEFAULT_CALENDAR_START,
                 time_feature_mode='continuous_calendar14', calendar_shift=None,
                 diagnostics_path=None, strict=True, allow_smoke=False, **unused):
        if unused:
            raise ValueError(f'Unexpected Apollo bank options: {sorted(unused)}')
        if split not in ('train', 'validation'):
            raise ValueError('Training banks require train or validation split')
        self.prior = validate_prior_selection(prior)
        if self.prior['name'] != PRIOR_NAME:
            raise ValueError('Apollo bank requires prior.name=apollopfn_like')
        self.root, self.split = Path(root), split
        self.channels, self.length = self.prior['channels'], self.prior['length']
        self.step_hours = 1.0
        self.time_feature_mode = time_feature_mode
        if time_feature_mode not in ('relative', 'running_calendar', 'continuous_calendar14'):
            raise ValueError('Unknown time feature mode')
        self.calendar_start = calendar_start
        self.calendar_shift = validate_calendar_shift(calendar_shift)
        if self.calendar_shift['enabled'] and time_feature_mode != 'continuous_calendar14':
            raise ValueError('Calendar shift requires continuous_calendar14 time features')
        self.events = validate_event_config(None)
        self.last_event_metadata = self.last_event_stats = None
        self.last_event_records = []
        self._event_stats = dict(episodes=0, families={}, counts={}, full_flat_channels=0, channels=0)
        count = self.prior[f'{split}_num_series']
        self.system_seeds = tuple(system_seed(self.prior['base_seed'], split, i) for i in range(count))
        if len(set(self.system_seeds)) != count:
            raise ValueError('Apollo derived system seeds collide within split')
        generator_sha = hashlib.sha256(Path(__file__).with_name('apollopfn_like.py').read_bytes()).hexdigest()
        # Cache size and diagnostics are execution options, not a data distribution.
        resolved = {k: self.prior[k] for k in CORE_KEYS}
        self.manifest = dict(format=FORMAT, origin='apollopfn_like_prototype',
            prior_name=PRIOR_NAME, prior_profile=PRIOR_PROFILE, prior_version=PRIOR_PROFILE,
            prototype_sha256=PROTOTYPE_SHA256, generator_source_sha256=generator_sha,
            resolved_prior_config=resolved, numpy_version=np.__version__, purpose=split,
            usage_profile='full' if split == 'train' else 'validation',
            namespace=f'apollopfn-like:{self.prior["base_seed"]}:{split}',
            base_seed=self.prior['base_seed'], seed_policy_version=SEED_POLICY,
            system_ids=dict(start=0, stop=count), system_seeds_sha256=_fingerprint(self.system_seeds),
            channels=self.channels, length=self.length, step_hours=1.,
            validation_mode='separate_system_seed_namespace',
            full_original_training_corpus_preserved=True,
            count_choice='explicit wrapper inventory; not an official ApolloPFN recipe',
            time_layout=dict(generator_grid='linspace(0,1,N)',
                model_grid='absolute trajectory index * step_hours',
                mapping_is_experiment_choice=True, calendar_conditioned_targets=False),
            families={PRIOR_NAME: dict(original_rows=count, used_base_rows=count,
                trajectories=count, latent_metadata='deterministic_scm_system_seed')})
        self.digest = _fingerprint(self.manifest)
        self._calendar_shift = CalendarShift(self.calendar_shift, self.digest) if self.calendar_shift['enabled'] else None
        self.calendar_shift_identity = deepcopy(self._calendar_shift.identity) if self._calendar_shift is not None else None
        timeline = torch.arange(self.length, dtype=torch.float64)
        self.time_features = (calendar_phases(pseudo_timestamps(timeline, calendar_start=calendar_start))
            if time_feature_mode == 'continuous_calendar14' else
            synthetic_time_features(timeline, calendar_start=calendar_start))
        self.family_inventory = {PRIOR_NAME: dict(rows=count, used_base_rows=count, trajectories=count)}
        self.schema = dict(channels=self.channels, length=self.length, step_hours=1.,
            time_layout=deepcopy(self.manifest['time_layout']), families=deepcopy(self.family_inventory),
            prior=deepcopy(self.manifest))
        if self.calendar_shift_identity is not None:
            self.schema['calendar_shift'] = deepcopy(self.calendar_shift_identity)
        self._cache = OrderedDict()
        self.last_trajectory_metadata = self.last_episode_metadata = None
        self.diagnostics_path = Path(diagnostics_path) if diagnostics_path is not None else None
        self._logged_systems = set()
        if self.diagnostics_path and self.diagnostics_path.exists():
            for line in self.diagnostics_path.read_text().splitlines():
                row = json.loads(line)
                if row['bank_digest'] != self.digest:
                    raise ValueError('Apollo diagnostics belong to another corpus')
                self._logged_systems.add(row['system_id'])

    def trajectory(self, family, trajectory):
        if family != PRIOR_NAME or type(trajectory) is not int or not 0 <= trajectory < len(self.system_seeds):
            raise IndexError((family, trajectory))
        if trajectory not in self._cache:
            core = PriorConfig(**{k: self.prior[k] for k in CORE_KEYS}, seed=self.system_seeds[trajectory])
            values, metadata = generate(core)
            if values.shape != (self.length, self.channels) or values.dtype != np.float32 or not np.isfinite(values).all():
                raise FloatingPointError(f'Invalid Apollo trajectory split={self.split}, system_id={trajectory}, seed={core.seed}')
            metadata = _json_value({k: v for k, v in metadata.items() if k != 'time'})
            metadata.update(system_id=trajectory, split=self.split, base_seed=self.prior['base_seed'],
                system_seed=core.seed, seed_policy_version=SEED_POLICY, bank_digest=self.digest,
                generator_time_definition='np.linspace(0,1,length,dtype=float64)',
                model_timestamp_definition='absolute index hours; inherited calendar shift per episode')
            values.setflags(write=False)
            self._cache[trajectory] = (values, metadata)
            if len(self._cache) > self.prior['cache_size']:
                self._cache.popitem(last=False)
            if self.diagnostics_path is not None and trajectory not in self._logged_systems:
                self.diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
                with self.diagnostics_path.open('a') as stream:
                    stream.write(json.dumps(metadata, sort_keys=True, allow_nan=False) + '\n')
                self._logged_systems.add(trajectory)
        self._cache.move_to_end(trajectory)
        values, metadata = self._cache[trajectory]
        self.last_trajectory_metadata = deepcopy(metadata)
        return values

    def inventory(self, L, H, stride=None):
        stride = 8 if stride is None else stride
        windows = self.windows_per_trajectory(L, H, stride, PRIOR_NAME)
        return {PRIOR_NAME: dict(self.family_inventory[PRIOR_NAME], windows_per_trajectory=windows,
            valid_windows=len(self.system_seeds) * windows, crop_stride=_stride(stride, PRIOR_NAME))}

    def episode(self, ref, L, H, noise=0., noise_seed=None):
        for value, name, minimum in ((L, 'context_length', 1), (H, 'prediction_length', 1),
                (ref.get('start'), 'episode_start', 0), (ref.get('trajectory'), 'system_id', 0)):
            _integer(value, name, minimum)
        result = super().episode(ref, L, H, noise, noise_seed)
        self.last_episode_metadata = dict(system_id=int(ref['trajectory']),
            system_seed=self.system_seeds[int(ref['trajectory'])], split=self.split,
            base_seed=self.prior['base_seed'], seed_policy_version=SEED_POLICY,
            episode_start=int(ref['start']), context_length=L, prediction_length=H,
            selected_channels=deepcopy(ref.get('channel_indices')), bank_digest=self.digest,
            noise=float(noise), noise_seed=ref.get('noise_seed') if noise_seed is None else noise_seed,
            model_input_contains_generator_metadata=False)
        if self.diagnostics_path is not None:
            # Append-only diagnostics do not participate in model inputs, seeds,
            # the immutable corpus identity, or checkpoint selection.
            path = self.diagnostics_path.with_name(
                self.diagnostics_path.stem.removesuffix('_systems') + '_episodes' + self.diagnostics_path.suffix)
            with path.open('a') as stream:
                stream.write(json.dumps(self.last_episode_metadata, sort_keys=True, allow_nan=False) + '\n')
        return result


def validate_disjoint(train, validation):
    if train.split != 'train' or validation.split != 'validation':
        raise ValueError('Apollo bank split mismatch')
    if any(train.prior[k] != validation.prior[k] for k in CORE_KEYS):
        raise ValueError('Apollo train/validation prior configurations differ')
    if set(train.system_seeds) & set(validation.system_seeds):
        raise ValueError('Apollo train/validation derived seed lineages overlap')
    return dict(disjoint=True, evidence='disjoint derived seeds for complete SCM realizations',
                seed_policy_version=SEED_POLICY, train_digest=train.digest, validation_digest=validation.digest)
