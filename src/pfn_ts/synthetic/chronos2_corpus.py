"""Indexed all-target episodes from the independent Chronos-2-style reference.

Complete systems, rather than crops, are the split unit. Generator parameters
and diagnostics never enter ForecastInputs; the original observed-only model
normalization and the existing crop/noise/calendar machinery are reused.
"""
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import math

import numpy as np
import torch

from . import chronos2_style as core
from .chronos2_style.rng import (SEED_SCHEME, lineage as core_lineage,
                               fingerprint as core_fingerprint, component_rng)
from .calendar_shift import CalendarShift, validate_calendar_shift
from .corpus import CorpusBank, _stride
from .events import validate_event_config
from ..data.calendar import DEFAULT_CALENDAR_START, synthetic_time_features
from ..data.continuous_calendar import calendar_phases, pseudo_timestamps


PRIOR_NAME = 'chronos2_style'
FORMAT = 'pfn-ts-chronos2-style-indexed-corpus-v1'
SPLITS = {'train': 'train', 'validation': 'val'}
WRAPPER_DEFAULTS = dict(train_num_series=35000, validation_num_series=756, cache_size=2)
LINEAGE_SCHEME = SEED_SCHEME
SAMPLING_STREAM_VERSION = 'chronos2-style-crop-v1'


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return value


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def _fingerprint(value):
    return hashlib.sha256(json.dumps(_json_value(value), sort_keys=True,
        separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf-8')).hexdigest()


def validate_prior_selection(value):
    """Resolve execution inventory separately from the core distribution."""
    if not isinstance(value, dict) or value.get('name') != PRIOR_NAME:
        raise ValueError('Chronos-2-style adapter requires prior.name=chronos2_style')
    wrapper = {key: value.get(key, default) for key, default in WRAPPER_DEFAULTS.items()}
    for key, number in wrapper.items():
        _integer(number, f'prior.{key}', 1)
    resolved = core.validate_config({key: deepcopy(item) for key, item in value.items()
                                     if key not in WRAPPER_DEFAULTS})
    return {**resolved, **wrapper}


def validate_compatibility(cfg):
    """The reference adapter always predicts every returned raw channel."""
    prior = validate_prior_selection(cfg['prior'])
    from .lengths import resolve_length_pairs
    data, training, validation = cfg['data'], cfg['training'], cfg['validation']
    if data['channels'] != prior['channels']:
        raise ValueError('Chronos-2 prior.channels must equal data.channels; no implicit truncation')
    if data.get('channel_mix'):
        raise ValueError('Chronos-2 all-target forecasting requires data.channel_mix=[]; all C channels are targets')
    if data.get('shape_schedule', 'independent') != 'independent':
        raise ValueError('Chronos-2 all-target length mixtures require shape_schedule=independent')
    if max(L + H for L, H in resolve_length_pairs(data)) > prior['length']:
        raise ValueError('Chronos-2 prior.length must cover every context+horizon pair')
    if data.get('independent_first_updates') != 0:
        raise ValueError('Chronos-2 has one explicit mixture family; set independent_first_updates=0')
    if type(data.get('crop_stride')) is not int or data['crop_stride'] != 1:
        raise ValueError('Chronos-2 uniform_valid_start requires data.crop_stride=1')
    if (cfg.get('conditional_events') is not None
            or any((cfg.get(key) or {}).get('enabled', False) for key in
                   ('events', 'seasonal_residual', 'narrow_shift', 'calendar_coherent', 'training_target_projection'))
            or (validation.get('event_panel') or {}).get('enabled')
            or validation.get('conditional_v2_panel') is not None):
        raise ValueError('Chronos-2-style reference is a separate prior without event/target overlays')
    if training.get('loss_name', 'normalized_mse') != 'normalized_mse':
        raise ValueError('Chronos-2-style adapter retains normalized_mse')


def lineage_key(master_seed, split, system_id):
    """Inventory identity, independent of config, process order and worker ID.

    The core owns component RNG derivation. Its exact root lineage identifier
    records the (master seed, core split, system ID) namespace in the adapter.
    """
    _integer(master_seed, 'master_seed')
    _integer(system_id, 'system_id')
    if split not in SPLITS:
        raise ValueError('Training banks require train or validation split')
    return core_fingerprint(core_lineage(master_seed, SPLITS[split], system_id))


def _source_identity():
    package = Path(core.__file__).parent
    files = {str(path.relative_to(package)): hashlib.sha256(path.read_bytes()).hexdigest()
             for path in sorted(package.rglob('*.py'))}
    return dict(core_files=files,
                shared_sampler_files={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                      for name in ('corpus.py', 'lengths.py')},
                adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


class Chronos2StyleCorpusBank(CorpusBank):
    """Lazy fixed-system inventory with a bounded complete-trajectory LRU."""
    families = (PRIOR_NAME,)

    def __init__(self, root, *, prior, split, calendar_start=DEFAULT_CALENDAR_START,
                 time_feature_mode='continuous_calendar14', calendar_shift=None,
                 diagnostics_path=None, step_hours=1.0, strict=True, allow_smoke=False, **unused):
        if unused:
            raise ValueError(f'Unexpected Chronos-2 bank options: {sorted(unused)}')
        if split not in SPLITS:
            raise ValueError('Training banks require train or validation split')
        self.prior = validate_prior_selection(prior)
        self.core_config = {key: deepcopy(value) for key, value in self.prior.items()
                            if key not in WRAPPER_DEFAULTS}
        if isinstance(step_hours, bool) or not isinstance(step_hours, (int, float)) or not math.isfinite(step_hours) or step_hours <= 0:
            raise ValueError('step_hours must be finite and positive')
        self.root, self.split = Path(root), split
        self.channels, self.length = self.prior['channels'], self.prior['length']
        self.step_hours = float(step_hours)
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
        self.system_lineages = tuple(lineage_key(self.prior['master_seed'], split, i) for i in range(count))
        if len(set(self.system_lineages)) != count:
            raise ValueError('Chronos-2 system lineage identifiers collide within split')
        # Cache size and append-only diagnostics are execution options. Source,
        # NumPy and BLAS config are distribution/reproducibility resume guards.
        blas = _json_value(getattr(np.__config__, 'CONFIG', {}))
        self.manifest = dict(format=FORMAT, origin='chronos2_style_independent_reference',
            prior_name=PRIOR_NAME, prior_version=self.prior['version'],
            backend=self.prior['backend'], resolved_prior_config=deepcopy(self.core_config),
            generator_source=_source_identity(), numpy_version=np.__version__, blas_config=blas,
            purpose=split, core_split=SPLITS[split],
            usage_profile='full' if split == 'train' else 'validation',
            namespace=f'chronos2-style:{self.prior["master_seed"]}:{SPLITS[split]}',
            master_seed=self.prior['master_seed'], lineage_scheme=LINEAGE_SCHEME,
            sampling_rng=dict(version=SAMPLING_STREAM_VERSION,
                root_system_id=0, root_split=SPLITS[split],
                component_template='crop/{component}/schedule_seed/{seed}',
                root_reservation='system ID 0 shares the lineage namespace but crop/* components are disjoint from generator components',
                algorithm='canonical core JSON/SHA256/little-endian uint32/SeedSequence/PCG64',
                window_schedule='existing shuffled exhaustive source windows; every valid integer start',
                observation_augmentation='existing independent multiplicative-noise draw from each checkpointed crop noise_seed'),
            system_ids=dict(start=0, stop=count), system_lineages_sha256=_fingerprint(self.system_lineages),
            channels=self.channels, length=self.length, step_hours=self.step_hours,
            target_mode='all_channels', known_future_channels=[],
            validation_mode='separate_complete_system_lineage_namespace',
            original_timepfn_and_apollo_corpus_files_unchanged=True,
            exact_official_distribution_reproduction=False,
            count_choice='explicit local wrapper inventory; not official corpus counts',
            time_layout=dict(generator_grid='integer sample steps; periods measured in steps',
                model_grid='absolute trajectory index * step_hours',
                calendar_conditioned_targets=False),
            families={PRIOR_NAME: dict(original_rows=count, used_base_rows=count,
                trajectories=count, latent_metadata='core system parameters kept outside model inputs')})
        self.digest = _fingerprint(self.manifest)
        self._calendar_shift = CalendarShift(self.calendar_shift, self.digest) if self.calendar_shift['enabled'] else None
        self.calendar_shift_identity = deepcopy(self._calendar_shift.identity) if self._calendar_shift is not None else None
        timeline = torch.arange(self.length, dtype=torch.float64) * self.step_hours
        self.time_features = (calendar_phases(pseudo_timestamps(timeline, calendar_start=calendar_start))
            if time_feature_mode == 'continuous_calendar14' else
            synthetic_time_features(timeline, calendar_start=calendar_start))
        self.family_inventory = {PRIOR_NAME: dict(rows=count, used_base_rows=count, trajectories=count)}
        self.schema = dict(channels=self.channels, length=self.length, step_hours=self.step_hours,
            time_layout=deepcopy(self.manifest['time_layout']), families=deepcopy(self.family_inventory),
            prior=deepcopy(self.manifest), target_mode='all_channels', known_future_channels=[])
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
                    raise ValueError('Chronos-2 diagnostics belong to another source/config/environment/corpus')
                self._logged_systems.add(row['system_id'])

    def trajectory(self, family, trajectory):
        if family != PRIOR_NAME or type(trajectory) is not int or not 0 <= trajectory < len(self.system_lineages):
            raise IndexError((family, trajectory))
        if trajectory not in self._cache:
            system = core.sample_system(self.core_config, self.prior['master_seed'], SPLITS[self.split], trajectory)
            values, metadata = core.generate_raw(system, length=self.length)
            if values.shape != (self.length, self.channels) or values.dtype != np.float32 or not np.isfinite(values).all():
                raise FloatingPointError(f'Invalid Chronos-2 trajectory split={self.split}, system_id={trajectory}, config={self.core_config}')
            metadata = _json_value(metadata)
            if metadata.get('lineage_id') != self.system_lineages[trajectory]:
                raise ValueError('Chronos-2 generated system lineage differs from its inventory key')
            metadata.update(system_id=trajectory, split=self.split, core_split=SPLITS[self.split],
                master_seed=self.prior['master_seed'], lineage_key=self.system_lineages[trajectory],
                bank_digest=self.digest, model_input_contains_generator_metadata=False)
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

    def sampling_rng(self, component, seed):
        """Canonical private crop/schedule stream; generator draws stay separate.

        System ID zero is a reserved root for crop/* components only. Generator
        system zero uses other component names, so no stream is shared. Existing
        resumable samplers own and checkpoint the returned PCG64 state.
        """
        _integer(seed, 'sampling schedule seed')
        if not isinstance(component, str) or not component:
            raise ValueError('sampling component must be a nonempty string')
        root = core_lineage(self.prior['master_seed'], SPLITS[self.split], 0)
        return component_rng(root, f'crop/{component}/schedule_seed/{seed}')

    def inventory(self, L, H, stride=None):
        stride = 1 if stride is None else stride
        windows = self.windows_per_trajectory(L, H, stride, PRIOR_NAME)
        return {PRIOR_NAME: dict(self.family_inventory[PRIOR_NAME], windows_per_trajectory=windows,
            valid_windows=len(self.system_lineages) * windows, crop_stride=_stride(stride, PRIOR_NAME))}

    def episode(self, ref, L, H, noise=0., noise_seed=None):
        for value, name, minimum in ((L, 'context_length', 1), (H, 'prediction_length', 1),
                (ref.get('start'), 'episode_start', 0), (ref.get('trajectory'), 'system_id', 0)):
            _integer(value, name, minimum)
        if ref.get('channel_indices') is not None:
            raise ValueError('Chronos-2 all-target episodes cannot select a channel subset')
        result = super().episode(ref, L, H, noise, noise_seed)
        self.last_episode_metadata = dict(system_id=ref['trajectory'],
            lineage_key=self.system_lineages[ref['trajectory']], split=self.split, core_split=SPLITS[self.split],
            episode_start=ref['start'], context_length=L, prediction_length=H,
            channels=self.channels, target_mode='all_channels', known_future_channels=[],
            bank_digest=self.digest, noise=float(noise),
            noise_seed=ref.get('noise_seed') if noise_seed is None else noise_seed,
            model_input_contains_generator_metadata=False)
        if self.diagnostics_path is not None:
            path = self.diagnostics_path.with_name(
                self.diagnostics_path.stem.removesuffix('_systems') + '_episodes' + self.diagnostics_path.suffix)
            with path.open('a') as stream:
                stream.write(json.dumps(self.last_episode_metadata, sort_keys=True, allow_nan=False) + '\n')
        return result


def validate_disjoint(train, validation):
    if train.split != 'train' or validation.split != 'validation':
        raise ValueError('Chronos-2 bank split mismatch')
    if train.core_config != validation.core_config:
        raise ValueError('Chronos-2 train/validation prior configurations differ')
    for key in ('generator_source', 'numpy_version', 'blas_config'):
        if train.manifest[key] != validation.manifest[key]:
            raise ValueError(f'Chronos-2 train/validation {key} differs')
    if set(train.system_lineages) & set(validation.system_lineages):
        raise ValueError('Chronos-2 train/validation system lineages overlap')
    return dict(disjoint=True, evidence='separate core train/val complete-system root keys',
                lineage_scheme=LINEAGE_SCHEME, train_digest=train.digest, validation_digest=validation.digest)
