"""Uncapped, streaming TimePFN corpus adapter; never reads a real CSV.

Correlated rows are flattened channel-major MTS. Independent rows are *base
univariate GPs*, grouped with the chosen channel count and upstream stride 20.
These layouts intentionally use different storage and indexing.
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
import copy
import hashlib
import json
import math

import numpy as np
import torch

from ..data.episodes import EpisodeBatch, ForecastInputs, collate_episodes
from ..data.calendar import DEFAULT_CALENDAR_START, synthetic_time_features
from ..data.continuous_calendar import calendar_phases, pseudo_timestamps, assemble14
from ..engine.repro import atomic_json, sha256_file
from .calendar_shift import CalendarShift, validate_calendar_shift
from .events import apply_events, event_episode_stats, keyed_rng, validate_event_config

FORMAT = 'pfn-ts-official-corpus-v2'
PINNED_COMMIT = 'e11d5c2982b0e49b87873cbddcb7712641861268'
FAMILIES = ('independent', 'correlated')
# Actual bytes audited from the pinned public commit, not caller declarations.
PINNED_SOURCE_DIGESTS = {
    'synthetic_data_generation/LMC_Synth.py': '32b05f9c4aaf4780da32bd05315529396fcdc8b0ab2fb0bd14927542935ed9d9',
    'synthetic_data_generation/kernel-synth.py': '5f0cf9abf9caf3e2139c883b6597c5b0e0442c1afff157dc67cd231e76c5cd15',
    'data_provider/data_loader.py': 'e8da4e37f37b7de8d386a5dabb254997e87de7d5fe59a1bd1bf0d815464b8eec',
    'data_provider/data_factory.py': 'c75f8d8017b26dd10c679927b7439814f2c6d8fa4e0849578418f124bf7034ce',
    'pfn_scripts/train/train_w_LMC_curriculum.sh': 'c9015dc122640728325a3f444f63f5291f8fdccfeeadcb19464e624de9a4daca',
    'pfn_scripts/train/train_p_LMC.sh': '597aa81c3126300bb085c015e1ece3fedebc649a0c302ff8037651894aab1a24',
}


def _safe(root, relative):
    p = (root / relative).resolve()
    if not p.is_relative_to(root.resolve()):
        raise ValueError('Corpus file escapes root')
    return p


def _stride(stride, family):
    value = stride[family] if isinstance(stride, dict) else stride
    if int(value) != value or int(value) < 1:
        raise ValueError('Crop stride must be a positive integer')
    return int(value)


def bank_families(bank):
    """Legacy banks keep their exact family order; opt-in banks name their own."""
    return tuple(getattr(bank, 'families', FAMILIES))


def validation_allocation(counts, num_episodes):
    if num_episodes < len(counts) or num_episodes > sum(counts.values()):
        raise ValueError('Validation subset must cover all corpus families and fit corpus')
    if tuple(counts) == FAMILIES:
        # Preserve legacy rounding, quotas and RNG consumption exactly.
        nind = min(counts['independent'], max(1, min(num_episodes - 1,
            round(num_episodes * counts['independent'] / sum(counts.values())))))
        allocation = {'independent': nind, 'correlated': num_episodes - nind}
        if allocation['correlated'] > counts['correlated']:
            allocation['correlated'] = counts['correlated']
            allocation['independent'] = num_episodes - counts['correlated']
        return allocation
    if len(counts) == 1:
        return {next(iter(counts)): num_episodes}
    raise ValueError('Unsupported nonlegacy family allocation')


def _target_rows(path, batch_size=8):
    """Bounded record batches; IPC stream and IPC file Arrow both supported."""
    import pyarrow as pa
    import pyarrow.ipc as ipc
    import pyarrow.dataset as ds
    path = Path(path)
    if path.is_dir():
        for part in sorted(path.rglob('*.arrow')):
            yield from _target_rows(part, batch_size)
        return
    with pa.memory_map(str(path), 'r') as mm:
        try:
            reader = ipc.open_file(mm)
        except pa.ArrowInvalid:
            mm.seek(0)
            try:
                reader = ipc.open_stream(mm)
            except pa.ArrowInvalid:
                reader = None
        if reader is not None:
            batches = (reader.get_batch(i) for i in range(reader.num_record_batches)) if hasattr(reader, 'num_record_batches') else iter(reader)
            for batch in batches:
                col = batch.column(batch.schema.get_field_index('target'))
                for i in range(len(col)):
                    # One trajectory, never the complete Arrow column/table.
                    yield np.asarray(col[i].as_py(), dtype=np.float32)
            return
    for batch in ds.dataset(str(path), format='arrow').scanner(columns=['target'], batch_size=batch_size).to_batches():
        for scalar in batch.column(0):
            yield np.asarray(scalar.as_py(), dtype=np.float32)


def _row_count(path):
    # IPC streams often have no footer count; bounded scan is still RAM-safe.
    return sum(1 for _ in _target_rows(path))


def _source_metadata(path):
    sidecar = Path(str(path) + '.manifest.json')
    return json.loads(sidecar.read_text()) if sidecar.exists() else None


def import_arrow(correlated_files, independent_files, out, *, origin,
                 namespace, recipe, purpose='train', length=1024, channels=160,
                 step_hours=1.0, independent_group_stride=20,
                 independent_drop_last=True, shard_rows=64, smoke=False,
                 max_series=None, max_channels=None):
    """Import every row, with no default corpus cap or channel subsampling.

    recipe must explicitly identify expected_rows for full imports; generator
    sidecars record seeds, latent pools and source identities. test_fixture is
    accepted only in a labelled smoke corpus. Missing/nonfinite data is rejected.
    """
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    if max_series is not None or max_channels is not None:
        raise ValueError('Fresh full corpus forbids max_series/max_channels caps')
    if channels not in (20, 40, 80, 160):
        raise ValueError('Fresh corpus requires all generated channels: C=20, 40, 80 or 160')
    if origin == 'inspired_pilot' or origin not in {'author_corpus', 'official_generator_regenerated', 'test_fixture'}:
        raise ValueError('Unsupported origin: inspired pilot is not an official corpus')
    if origin == 'test_fixture' and not smoke:
        raise ValueError('Test fixtures must be labelled smoke')
    if purpose not in {'train', 'validation'} or not namespace:
        raise ValueError('Explicit purpose and RNG namespace required')
    if min(length, shard_rows, independent_group_stride) < 1 or not math.isfinite(step_hours) or step_hours <= 0:
        raise ValueError('Invalid shape/shard/time mapping')
    paths_by_family = {'correlated': [Path(p) for p in correlated_files],
                       'independent': [Path(p) for p in independent_files]}
    paths = [p.resolve() for vv in paths_by_family.values() for p in vv]
    if len(paths) != len(set(paths)):
        raise ValueError('Repeated Arrow source')
    if not all(paths_by_family.values()):
        raise ValueError('Complete corpus requires correlated and independent sources')
    counts = {family: sum(_row_count(p) for p in pp) for family, pp in paths_by_family.items()}
    if counts['independent'] - int(independent_drop_last) < channels or counts['correlated'] < 1:
        raise ValueError(f'Insufficient base rows for one {channels}-channel task')
    if not smoke and purpose == 'train' and origin == 'author_corpus' and counts['correlated'] < 15000:
        raise ValueError('Reduced author corpus must use smoke; paper full correlated inventory is 15000')
    if not smoke and purpose == 'train' and origin == 'official_generator_regenerated' and (counts['correlated'] < 15000 or counts['independent'] < 20000):
        raise ValueError('Reduced-row regeneration must use smoke; upstream full counts are 15000/20000')
    if not smoke and recipe.get('expected_rows') != counts:
        raise ValueError(f'Full import requires exact recipe.expected_rows={counts}; no implicit cap')
    manifest = {'format': FORMAT, 'origin': origin, 'source_revision': PINNED_COMMIT,
                'recipe': copy.deepcopy(recipe), 'purpose': purpose, 'namespace': namespace,
                'usage_profile': 'smoke' if smoke else ('full' if purpose == 'train' else 'validation'),
                'validation_mode': 'separate_regeneration',
                'full_original_training_corpus_preserved': purpose == 'train',
                'channels': channels, 'length': length, 'step_hours': float(step_hours),
                'time_layout': {'generator_grid': 'linspace(0,1,T)',
                                'model_grid': 'absolute trajectory index * step_hours',
                                'query_horizon_changes_time_scale': False,
                                'mapping_is_experiment_choice': True},
                'families': {}, 'source_files': [],
                'caps': {'max_series': None, 'max_channels': None},
                'transformations': ['storage float32', 'no channel subsampling'],
                'missing_values': 'reject; no upstream column-mean fill',
                'original_timepfn_training_reproduced': False}
    out.mkdir(parents=True)
    all_signatures = set()
    for family, pp in paths_by_family.items():
        n = counts[family]
        shape_tail = (length, channels) if family == 'correlated' else (length,)
        item = {'layout': ('row=flattened[C,T]; storage[N,T,C]' if family == 'correlated' else
                           'row=univariate[T]; storage[N,T]; ' +
                           ('overlapping groups' if independent_group_stride < channels else 'nonoverlapping groups')),
                'original_rows': n, 'used_base_rows': n - int(independent_drop_last and family == 'independent'),
                'group_stride': independent_group_stride if family == 'independent' else 1,
                'dropped_last_base_row': bool(independent_drop_last and family == 'independent'),
                'shards': [], 'metadata': f'{family}_realizations.jsonl'}
        metadata_file = out / item['metadata']
        k = 0
        arr = None
        author_latents_complete = origin == 'author_corpus'
        with metadata_file.open('w', encoding='utf-8') as meta:
            for source in pp:
                source_sha = sha256_file(source) if source.is_file() else hashlib.sha256(''.join(sha256_file(p) for p in sorted(source.rglob('*.arrow'))).encode()).hexdigest()
                upstream = _source_metadata(source)
                if origin == 'official_generator_regenerated':
                    if not upstream or upstream.get('source_revision') != PINNED_COMMIT or upstream.get('origin') != origin:
                        raise ValueError('Official regeneration needs pinned generator sidecar')
                    if upstream.get('source_hashes') != PINNED_SOURCE_DIGESTS:
                        raise ValueError('Official generator source byte hashes do not match pinned audit')
                    if upstream.get('namespace') != namespace or upstream.get('purpose') != purpose:
                        raise ValueError('Generator namespace/purpose does not match import')
                    if upstream.get('sha256') != source_sha:
                        raise ValueError('Generated Arrow hash mismatch')
                    identity_path = Path(str(source) + '.realizations.jsonl')
                    if not identity_path.exists() or sha256_file(identity_path) != upstream.get('realizations_sha256'):
                        raise ValueError('Generated realization metadata missing or modified')
                    if upstream.get('family') != family:
                        raise ValueError('Independent and correlated source layouts must not be confused')
                source_record = {'path': str(source.resolve()), 'sha256': source_sha,
                                 'family': family, 'generation': upstream}
                manifest['source_files'].append(source_record)
                identity_path = Path(str(source) + '.realizations.jsonl')
                identity_reader = identity_path.open() if identity_path.exists() else None
                source_written = 0
                try:
                    for source_row, raw in enumerate(_target_rows(source)):
                        expected = length * channels if family == 'correlated' else length
                        if raw.ndim != 1 or raw.size != expected:
                            raise ValueError(f'{family} source row size {raw.shape} != {expected}; no channel clipping')
                        if not np.isfinite(raw).all():
                            raise ValueError('Nonfinite source row; no future-aware filling')
                        sig = hashlib.sha256(raw.tobytes()).hexdigest()
                        if sig in all_signatures:
                            raise ValueError('Duplicate base realization across corpus rows/families')
                        all_signatures.add(sig)
                        if k % shard_rows == 0:
                            if arr is not None:
                                arr.flush()
                                del arr
                            count = min(shard_rows, n - k)
                            rel = f'{family}_{len(item["shards"]):05d}.npy'
                            arr = np.lib.format.open_memmap(out / rel, mode='w+', dtype=np.float32, shape=(count, *shape_tail))
                            item['shards'].append({'path': rel, 'start': k, 'rows': count, 'shape': [count, *shape_tail]})
                        arr[k % shard_rows] = raw.reshape(channels, length).T if family == 'correlated' else raw
                        identity = json.loads(next(identity_reader)) if identity_reader else {}
                        if origin == 'author_corpus':
                            author_latents_complete = author_latents_complete and bool(identity.get('realization_id') and identity.get('latent_realization_ids') and identity.get('latent_pool_id'))
                        if origin == 'official_generator_regenerated':
                            if not isinstance(identity.get('generation_seed'), int) or not identity.get('realization_id') or not identity.get('latent_realization_ids') or not identity.get('latent_pool_id'):
                                raise ValueError('Generated row must identify its RNG seed, trajectory and latent realizations')
                            if identity['latent_pool_id'] != upstream.get('latent_pool_id'):
                                raise ValueError('Generated row latent pool differs from source manifest')
                        realization_id = identity.get('realization_id', f'{namespace}:{family}:{source_sha}:{source_row}')
                        latent_ids = identity.get('latent_realization_ids', [realization_id])
                        meta.write(json.dumps({'row': k, 'source_row': source_row, 'source_sha256': source_sha,
                                               'realization_id': realization_id, 'latent_realization_ids': latent_ids,
                                               'values_sha256': sig, 'generation_seed': identity.get('generation_seed'),
                                               'numpy_seed_words': identity.get('numpy_seed_words'),
                                               'latent_pool_id': identity.get('latent_pool_id', namespace)}) + '\n')
                        k += 1; source_written += 1
                    if identity_reader and identity_reader.read().strip():
                        raise ValueError('Extra realization metadata rows beyond Arrow source')
                    if origin == 'official_generator_regenerated':
                        if upstream.get('recipe', {}).get('num_series') != source_written or not isinstance(upstream.get('seed'), int):
                            raise ValueError('Generator sidecar row count/seed mismatch')
                        if upstream['recipe'].get('length') != length or upstream['recipe'].get('channels') != channels:
                            raise ValueError('Generator sidecar shape recipe mismatch')
                finally:
                    if identity_reader:
                        identity_reader.close()
        if arr is not None:
            arr.flush()
            del arr
        if k != n:
            raise RuntimeError('Source changed during import')
        for shard in item['shards']:
            shard['sha256'] = sha256_file(out / shard['path'])
        item['metadata_sha256'] = sha256_file(metadata_file)
        item['trajectories'] = n if family == 'correlated' else (item['used_base_rows'] - channels) // independent_group_stride + 1
        item['eligible_base_rows'] = item['used_base_rows']
        if family == 'independent':
            item['used_base_rows'] = (item['trajectories'] - 1) * independent_group_stride + channels
        item['excluded_rows'] = {'official_last_row_drop': int(family == 'independent' and independent_drop_last),
                                 'incomplete_trailing_group': item['eligible_base_rows'] - item['used_base_rows'],
                                 'nonfinite_fill': 0, 'channel_subsample': 0, 'corpus_cap': 0}
        item['latent_metadata'] = ('verified_generator_sidecar' if origin == 'official_generator_regenerated' else
                                  'explicit_test_fixture_ids' if origin == 'test_fixture' else
                                  'author_latent_sidecar' if author_latents_complete else 'source_row_identity_only')
        manifest['families'][family] = item
    atomic_json(out / 'manifest.json', manifest)
    return out


class CorpusBank:
    def __init__(self, root, verify=True, strict=True, allow_smoke=False, cache_shards=2,
                 calendar_start=DEFAULT_CALENDAR_START, time_feature_mode='continuous_calendar14',
                 calendar_shift=None, events=None):
        if time_feature_mode not in ('relative', 'running_calendar', 'continuous_calendar14'):
            raise ValueError('Unknown time feature mode')
        self.time_feature_mode = time_feature_mode
        self.events = validate_event_config(events)
        self.last_event_metadata = None
        self.last_event_stats = None
        self.last_event_records = []
        self._event_stats = dict(episodes=0, families={}, counts={}, full_flat_channels=0, channels=0)
        self.calendar_shift = validate_calendar_shift(calendar_shift)
        if self.calendar_shift['enabled'] and time_feature_mode != 'continuous_calendar14':
            raise ValueError('Calendar shift requires continuous_calendar14 time features')
        self.root = Path(root)
        self.manifest = json.loads((self.root / 'manifest.json').read_text())
        m = self.manifest
        if m.get('format') != FORMAT:
            raise ValueError('Legacy/pilot corpus cannot be used as fresh full corpus')
        if m.get('origin') == 'inspired_pilot':
            raise ValueError('inspired_pilot is forbidden')
        if m.get('origin') not in {'author_corpus', 'official_generator_regenerated', 'test_fixture'}:
            raise ValueError('Unknown corpus origin')
        if m.get('purpose') not in {'train', 'validation'}:
            raise ValueError('Explicit corpus purpose required')
        if m.get('usage_profile') == 'full' and m['purpose'] != 'train':
            raise ValueError('Full training corpus purpose mismatch')
        if m.get('usage_profile') == 'validation' and m['purpose'] != 'validation':
            raise ValueError('Validation corpus purpose mismatch')
        if m.get('usage_profile') not in {'full', 'validation'} and not allow_smoke:
            raise ValueError('Smoke corpus requires explicit debug_smoke profile')
        if m.get('origin') == 'test_fixture' and not allow_smoke:
            raise ValueError('Fixture is not an official corpus')
        if strict and m.get('origin') not in {'official_generator_regenerated', 'author_corpus'} and not allow_smoke:
            raise ValueError('Strict synthetic corpus requires official origin')
        if m.get('source_revision') != PINNED_COMMIT or m.get('caps') != {'max_series': None, 'max_channels': None}:
            raise ValueError('Unpinned or capped corpus')
        if m.get('channels') not in (20, 40, 80, 160) or set(m.get('families', {})) != set(FAMILIES):
            raise ValueError('Both corpus families and all generated channels (C=20, 40, 80 or 160) required')
        if m.get('usage_profile') == 'full':
            holdout = m.get('validation_mode') == 'holdout_from_corpus'
            if holdout and (m.get('full_original_training_corpus_preserved') or not m.get('holdout', {}).get('parent_digest')):
                raise ValueError('Reduced holdout must explicitly record its parent and exclusions')
            if not holdout:
                counts = {f: m['families'][f]['original_rows'] for f in FAMILIES}
                if counts['correlated'] < 15000 or (m['origin'] == 'official_generator_regenerated' and counts['independent'] < 20000):
                    raise ValueError('Reduced-row corpus cannot be relabelled full; use explicit smoke')
        self.digest = sha256_file(self.root / 'manifest.json')
        self._calendar_shift = (CalendarShift(self.calendar_shift, self.digest)
                                if self.calendar_shift['enabled'] else None)
        self.calendar_shift_identity = (copy.deepcopy(self._calendar_shift.identity)
                                        if self._calendar_shift is not None else None)
        self.channels, self.length, self.step_hours = int(m['channels']), int(m['length']), float(m['step_hours'])
        if self.channels not in (20, 40, 80, 160) or self.length < 2 or not math.isfinite(self.step_hours) or self.step_hours <= 0:
            raise ValueError('Invalid corpus shape/time mapping')
        if self.events['enabled'] and self.length <= self.events['prefix_steps']:
            raise ValueError('Event trajectory length must exceed prefix_steps')
        self.calendar_start = calendar_start
        timeline = torch.arange(self.length, dtype=torch.float64) * self.step_hours
        self.time_features = (calendar_phases(pseudo_timestamps(timeline, calendar_start=calendar_start))
                              if time_feature_mode == 'continuous_calendar14' else
                              synthetic_time_features(timeline, calendar_start=calendar_start))
        self.cache_shards = max(1, int(cache_shards))
        self._cache = OrderedDict()
        self.realizations = {}
        for family, item in m['families'].items():
            meta_path = _safe(self.root, item['metadata'])
            if verify and sha256_file(meta_path) != item['metadata_sha256']:
                raise ValueError('Realization metadata checksum mismatch')
            self.realizations[family] = [json.loads(line) for line in meta_path.open()]
            if len(self.realizations[family]) != item['original_rows']:
                raise ValueError('Realization metadata row count mismatch')
            if verify:
                for shard in item['shards']:
                    if sha256_file(_safe(self.root, shard['path'])) != shard['sha256']:
                        raise ValueError('Corpus shard checksum mismatch')
        self.family_inventory = {family: {'rows': item['original_rows'], 'used_base_rows': item['used_base_rows'],
                                         'trajectories': item['trajectories']}
                                 for family, item in m['families'].items()}
        self.schema = {'channels': self.channels, 'length': self.length, 'step_hours': self.step_hours,
                       'time_layout': m['time_layout'], 'families': copy.deepcopy(self.family_inventory)}
        if self.calendar_shift_identity is not None:
            self.schema['calendar_shift'] = copy.deepcopy(self.calendar_shift_identity)

    def _row(self, family, row):
        item = self.manifest['families'][family]
        if not 0 <= row < item['original_rows']:
            raise IndexError(row)
        # At most ceil(N/shard_rows) metadata entries, no trajectory cache.
        shard = next(s for s in item['shards'] if s['start'] <= row < s['start'] + s['rows'])
        key = shard['path']
        if key not in self._cache:
            arr = np.load(_safe(self.root, key), mmap_mode='r', allow_pickle=False)
            if list(arr.shape) != shard['shape']:
                raise ValueError('Corpus shard shape mismatch')
            self._cache[key] = arr
            if len(self._cache) > self.cache_shards:
                self._cache.popitem(last=False)
        self._cache.move_to_end(key)
        return self._cache[key][row - shard['start']]

    def trajectory(self, family, trajectory):
        if family not in FAMILIES or not 0 <= int(trajectory) < self.family_inventory[family]['trajectories']:
            raise IndexError((family, trajectory))
        if family == 'correlated':
            return self._row(family, int(trajectory))
        start = int(trajectory) * self.manifest['families'][family]['group_stride']
        # Only one multichannel task materializes. Groups may overlap *inside* split.
        result = np.empty((self.length, self.channels), np.float32)
        for channel in range(self.channels):
            result[:, channel] = self._row(family, start + channel)
        return result

    def windows_per_trajectory(self, L, H, stride, family):
        if min(L, H) < 1 or L + H > self.length:
            raise ValueError('L+H must fit entirely inside each trajectory')
        return (self.length - L - H) // _stride(stride, family) + 1

    def inventory(self, L, H, stride=None):
        stride = stride if stride is not None else {'correlated': 8, 'independent': 1}
        return {family: dict(self.family_inventory[family], windows_per_trajectory=self.windows_per_trajectory(L, H, stride, family),
                             valid_windows=self.family_inventory[family]['trajectories'] * self.windows_per_trajectory(L, H, stride, family),
                             crop_stride=_stride(stride, family)) for family in FAMILIES}

    def episode(self, ref, L, H, noise=0.0, noise_seed=None):
        start = int(ref['start'])
        if not 0 <= start <= self.length - L - H or min(L, H) < 1:
            raise ValueError('Episode crop crosses trajectory boundary')
        if not math.isfinite(noise) or noise < 0:
            raise ValueError('Noise must be finite/nonnegative')
        trajectory = self.trajectory(ref['family'], int(ref['trajectory']))
        z = np.asarray(trajectory[start:start + L + H], np.float32).copy()
        if noise:
            noise_seed = ref.get('noise_seed') if noise_seed is None else noise_seed
            if noise_seed is None:
                raise ValueError('Explicit independent train/fixed validation noise seed required')
            rng = np.random.default_rng(int(noise_seed))
            z *= rng.normal(1.0, noise, size=z.shape).astype(np.float32)
        if self.events['enabled']:
            # Preserve the exact legacy crop/noise values while constructing an
            # independently noised full trajectory.  Its crop is overwritten
            # before the event so A/B have exactly the same pre-event crop.
            event_ref = dict(ref, noise_seed=ref.get('noise_seed') if noise_seed is None else noise_seed)
            full = np.asarray(trajectory, np.float32).copy()
            if noise:
                outside_rng = keyed_rng(self.events, self.digest, event_ref, L, H, component='outside_noise')
                full *= outside_rng.normal(1.0, noise, size=full.shape).astype(np.float32)
            full[start:start + L + H] = z
            selected = ref.get('channel_indices')
            if selected is not None:
                selected = np.asarray(selected, dtype=np.int64)
                if (selected.ndim != 1 or not len(selected) or len(np.unique(selected)) != len(selected)
                        or np.any(selected < 0) or np.any(selected >= self.channels)):
                    raise ValueError('Invalid event channel subset')
                event_base = full[:, selected]
                clean_crop = z[:, selected].copy()
            else:
                event_base = full
                clean_crop = z.copy()
            event_rng = keyed_rng(self.events, self.digest, event_ref, L, H)
            transformed, metadata = apply_events(event_base, self.events, event_rng,
                                                 forced_family=ref.get('event_family'))
            if selected is None:
                z = transformed[start:start + L + H].copy()
                event_crop = z
            else:
                z[:, selected] = transformed[start:start + L + H]
                metadata['channels'] = selected[np.asarray(metadata['channels'], dtype=np.int64)].tolist()
                metadata['selected_channels'] = selected.tolist()
                event_crop = z[:, selected]
            self.last_event_metadata = metadata
            self.last_event_stats = event_episode_stats(metadata, event_crop, start, L, H,
                                                        base_observed=clean_crop)
            self._record_event_stats(self.last_event_stats)
        times = torch.arange(start, start + L + H, dtype=torch.float64) * self.step_hours
        time_features = self.time_features[start:start + L + H]
        if self._calendar_shift is not None:
            # This key consumes no source, noise, or global RNG. Fixed validation
            # noise seeds freeze its dates; revisited training windows can obtain
            # another date when their independently sampled noise seed changes.
            nonce = ref.get('noise_seed') if noise_seed is None else noise_seed
            key = dict(family=ref['family'], trajectory=int(ref['trajectory']), start=start,
                       L=int(L), H=int(H), effective_noise_seed=None if nonce is None else int(nonce))
            time_features = calendar_phases(self._calendar_shift.timestamps(times, key))
        if self.time_feature_mode == 'continuous_calendar14':
            time_features = assemble14(time_features, times[:L], times[L:])
        origin = int(ref['trajectory']) * (self.length + 1) + start + L
        return EpisodeBatch(ForecastInputs(torch.from_numpy(z[:L].copy()), times[:L], times[L:],
                                          time_features[:L].clone(), time_features[L:].clone()),
                            torch.from_numpy(z[L:].copy()), torch.tensor(origin))

    def _record_event_stats(self, record):
        stats = self._event_stats
        boolean_fields = ('no_affected_values', 'context_affected', 'active_at_context_end',
                          'release_in_horizon', 'persists_to_horizon_end', 'future_only_onset')
        stats['episodes'] += 1
        stats['families'][record['family']] = stats['families'].get(record['family'], 0) + 1
        for key in boolean_fields:
            stats['counts'][key] = stats['counts'].get(key, 0) + int(record[key])
        for key, value in (('partial_channel_event', 0 < record['event_channels'] < record['channels']),
                           ('all_channel_event', record['event_channels'] == record['channels'])):
            stats['counts'][key] = stats['counts'].get(key, 0) + int(value)
        stats['full_flat_channels'] += record['full_flat_channels']
        stats['channels'] += record['channels']

    def event_statistics(self):
        """Return episode-level counts and rates; never passed to the model."""
        stats = copy.deepcopy(self._event_stats)
        count = stats['episodes']
        stats['rates'] = {key: value/count for key, value in stats['counts'].items()} if count else {}
        stats['full_flat_channel_fraction'] = (stats['full_flat_channels']/stats['channels']
                                                if stats['channels'] else 0.)
        return stats

    def batch(self, refs, L, H, noise=0.0):
        episodes = []
        self.last_event_records = []
        for ref in refs:
            episodes.append(self.episode(ref, L, H, noise=noise))
            if self.events['enabled']:
                self.last_event_records.append(dict(ref=copy.deepcopy(ref),
                    metadata=copy.deepcopy(self.last_event_metadata),
                    stats=copy.deepcopy(self.last_event_stats)))
        return collate_episodes(episodes)


def validate_disjoint(train, val):
    if train.manifest['purpose'] != 'train' or val.manifest['purpose'] != 'validation':
        raise ValueError('Train/validation bank purpose mismatch')
    if train.channels != val.channels or train.length != val.length or train.step_hours != val.step_hours:
        raise ValueError('Train/validation channel/time schema mismatch')
    if train.digest == val.digest:
        raise ValueError('Training and validation use same corpus')
    holdout = val.manifest.get('validation_mode') == 'holdout_from_corpus'
    if holdout and (train.manifest.get('validation_mode') != 'holdout_from_corpus' or
                    train.manifest.get('holdout', {}).get('parent_digest') != val.manifest.get('holdout', {}).get('parent_digest') or
                    train.manifest.get('full_original_training_corpus_preserved') or val.manifest.get('full_original_training_corpus_preserved')):
        raise ValueError('Holdout provenance must explicitly reduce the same original corpus')
    if not holdout and train.manifest['namespace'] == val.manifest['namespace']:
        raise ValueError('Train/validation RNG namespaces must differ')
    if not holdout and train.manifest['origin'] == val.manifest['origin'] == 'author_corpus':
        known_latents = {'author_latent_sidecar', 'verified_generator_sidecar'}
        if any(bank.manifest['families'][family].get('latent_metadata') not in known_latents
               for bank in (train, val) for family in FAMILIES):
            raise ValueError('Separate author banks need latent realization sidecars; row identities cannot prove latent disjointness. Use separate regenerated validation or explicit base-row holdout.')
    def sets(bank):
        ids, latents, hashes, pools = set(), set(), set(), set()
        for family, rows in bank.realizations.items():
            for row in rows[:bank.manifest['families'][family]['used_base_rows']]:
                ids.add(row['realization_id']); latents.update(row['latent_realization_ids'])
                hashes.add(row['values_sha256']); pools.add(row['latent_pool_id'])
        return ids, latents, hashes, pools
    a, b = sets(train), sets(val)
    for name, aa, bb in zip(['trajectory/base GP realization', 'shared latent realization', 'base values', 'latent pool'], a, b):
        if aa & bb and (name != 'latent pool' or not holdout):
            raise ValueError(f'Train/validation overlap in {name}')
    # Separate generation with identical family seed is also an unsafe declaration.
    if not holdout:
        for family in FAMILIES:
            def priors(bank):
                return {json.dumps({k: v for k, v in s['generation']['recipe'].items() if k != 'num_series'}, sort_keys=True)
                        for s in bank.manifest['source_files'] if s['family'] == family and (s.get('generation') or {}).get('origin') == 'official_generator_regenerated'}
            ap, bp = priors(train), priors(val)
            if ap and bp and ap != bp:
                raise ValueError(f'Train/validation generator prior recipe mismatch: {family}')
            aa = {s['generation']['seed'] for s in train.manifest['source_files'] if s['family'] == family and (s.get('generation') or {}).get('origin') == 'official_generator_regenerated'}
            bb = {s['generation']['seed'] for s in val.manifest['source_files'] if s['family'] == family and (s.get('generation') or {}).get('origin') == 'official_generator_regenerated'}
            if aa & bb:
                raise ValueError('Train/validation generation seeds must differ')
    return {'disjoint': True, 'validation_mode': val.manifest.get('validation_mode'),
            'latent_identity_evidence': {'train': {f: train.manifest['families'][f].get('latent_metadata', 'unspecified') for f in FAMILIES},
                                        'validation': {f: val.manifest['families'][f].get('latent_metadata', 'unspecified') for f in FAMILIES}},
            'train_digest': train.digest, 'validation_digest': val.digest}


class ExhaustiveSampler:
    """Shuffled exhaustive windows, resumable curriculum/data/noise RNG cursor.

    None: official independent-then-correlated ordering each corpus epoch.
    0: shuffled combined pool. Positive: explicit independent-only update budget,
    followed by the combined pool. This is recorded as an experiment override.
    """
    def __init__(self, bank, L, H, stride=None, seed=0, independent_first_updates=None):
        self.bank, self.L, self.H = bank, int(L), int(H)
        self.families = bank_families(bank)
        self.stride = stride if stride is not None else {'correlated': 8, 'independent': 1}
        sampling_rng = getattr(bank, 'sampling_rng', None)
        if callable(sampling_rng) and stride is None:
            self.stride = 1
        self.inventory = bank.inventory(L, H, self.stride)
        self.counts = {f: self.inventory[f]['valid_windows'] for f in self.families}
        if independent_first_updates is not None and int(independent_first_updates) < 0:
            raise ValueError('Independent-first update budget must be >=0 or None')
        self.independent_first_updates = independent_first_updates
        if callable(sampling_rng):
            self.rng = sampling_rng(f'exhaustive/L/{self.L}/H/{self.H}', int(seed))
        else:
            self.rng = np.random.default_rng(int(seed))
        self.cursor = 0; self.epoch = 0; self.phase = None; self.order = None
        self._order_rng_state = None
        self.visited = {f: np.zeros(self.counts[f], dtype=np.bool_) for f in self.families}
        self.exposures = {f: 0 for f in self.families}
        self.last_refs = []

    def _mode(self, update):
        if self.families != FAMILIES:
            if self.independent_first_updates not in (None, 0):
                raise ValueError('Independent curriculum requires the legacy independent family')
            return 'combined'
        if self.independent_first_updates is None:
            return 'official'
        if update < self.independent_first_updates:
            return 'independent'
        return 'combined'

    def _size(self, phase):
        return self.counts['independent'] if phase == 'independent' else sum(self.counts.values())

    def _new_order(self, phase):
        self.phase = phase; self.cursor = 0
        self._order_rng_state = copy.deepcopy(self.rng.bit_generator.state)
        if phase == 'official':
            self.order = np.concatenate([self.rng.permutation(self.counts['independent']),
                                         self.rng.permutation(self.counts['correlated']) + self.counts['independent']])
        else:
            self.order = self.rng.permutation(self._size(phase))

    def batch(self, batch_size=1, global_update=0, noise=0.1, *, event_channel_indices=None,
              system_index_selector=None):
        refs = self.draw_refs(batch_size, global_update, event_channel_indices=event_channel_indices,
                              system_index_selector=system_index_selector)
        return self.bank.batch(refs, self.L, self.H, noise)

    def draw_refs(self, batch_size, global_update, *, event_channel_indices=None,
                  system_index_selector=None):
        if batch_size < 1:
            raise ValueError('batch_size must be positive')
        phase = self._mode(global_update)
        refs = []
        for _ in range(batch_size):
            if self.order is None or self.phase != phase or self.cursor == len(self.order):
                if self.order is not None and self.cursor == len(self.order):
                    self.epoch += 1
                self._new_order(phase)
            index = int(self.order[self.cursor]); self.cursor += 1
            for family in self.families:
                if index < self.counts[family]:
                    break
                index -= self.counts[family]
            windows = self.inventory[family]['windows_per_trajectory']
            ref = {'family': family, 'trajectory': index // windows,
                   'start': (index % windows) * _stride(self.stride, family),
                   'noise_seed': int(self.rng.integers(0, 2**63 - 1))}
            refs.append(ref); self.visited[family][index] = True; self.exposures[family] += 1
        if event_channel_indices is not None:
            if len(event_channel_indices) != batch_size:
                raise ValueError('Event channel subsets must match batch size')
            for ref, indices in zip(refs, event_channel_indices):
                ref['channel_indices'] = list(indices)
        if system_index_selector is not None:
            for ref in refs:
                ref['system_index'] = system_index_selector(ref)
        self.last_refs = refs
        return refs

    def state_dict(self):
        state = {'bank_digest': self.bank.digest, 'L': self.L, 'H': self.H,
                'stride': copy.deepcopy(self.stride), 'independent_first_updates': self.independent_first_updates,
                'rng': copy.deepcopy(self.rng.bit_generator.state), 'order_rng': copy.deepcopy(self._order_rng_state),
                'cursor': self.cursor, 'epoch': self.epoch, 'phase': self.phase,
                'visited': {f: torch.from_numpy(v.copy()) for f, v in self.visited.items()}, 'exposures': dict(self.exposures)}
        if self.bank.calendar_shift_identity is not None:
            state['calendar_shift'] = copy.deepcopy(self.bank.calendar_shift_identity)
        return state

    def load_state_dict(self, state):
        if state.get('calendar_shift') != self.bank.calendar_shift_identity:
            raise ValueError('Sampler resume changed calendar_shift')
        for key in ['bank_digest', 'L', 'H', 'stride', 'independent_first_updates']:
            current = self.bank.digest if key == 'bank_digest' else getattr(self, key)
            if state[key] != current:
                raise ValueError(f'Sampler resume changed {key}')
        self.cursor, self.epoch, self.phase = state['cursor'], state['epoch'], state['phase']
        if self.phase is not None:
            self.rng.bit_generator.state = copy.deepcopy(state['order_rng'])
            self._new_order(self.phase)
            self.cursor = state['cursor']
        self.rng.bit_generator.state = copy.deepcopy(state['rng'])
        self.visited = {f: np.asarray(state['visited'][f], dtype=np.bool_).copy() for f in self.families}
        self.exposures = dict(state['exposures'])

    def exposure_report(self):
        families = {}
        for f in self.families:
            unique = int(self.visited[f].sum())
            windows = self.inventory[f]['windows_per_trajectory']
            trajectories = int(self.visited[f].reshape(-1, windows).any(1).sum())
            visited_groups = np.flatnonzero(self.visited[f].reshape(-1, windows).any(1))
            if f == 'independent':
                base_visited = np.zeros(self.bank.manifest['families'][f]['original_rows'], dtype=np.bool_)
                group_stride = self.bank.manifest['families'][f]['group_stride']
                for group in visited_groups:
                    start = int(group) * group_stride
                    base_visited[start:start + self.bank.channels] = True
                base_count = int(base_visited.sum())
            else:
                base_count = trajectories
            families[f] = dict(self.inventory[f], actual_visited_trajectories=trajectories,
                               actual_visited_base_rows=base_count,
                               episodes=self.exposures[f], unique_episodes=unique,
                               duplicate_exposures=self.exposures[f] - unique,
                               target_values=self.exposures[f] * self.H * self.bank.channels)
        return {'families': families, 'total_episodes': sum(self.exposures.values()),
                'all_targets_per_episode': self.bank.channels,
                'epoch': self.epoch, 'cursor': self.cursor, 'phase': self.phase,
                'independent_first_updates': self.independent_first_updates}


class FixedValidation:
    def __init__(self, bank, path):
        self.bank, self.path = bank, Path(path)
        self.manifest = json.loads(self.path.read_text())
        if self.manifest['bank_digest'] != bank.digest:
            raise ValueError('Fixed validation corpus identity changed')
        if self.manifest.get('calendar_shift') != bank.calendar_shift_identity:
            raise ValueError('Fixed validation calendar_shift identity changed')
        self.digest = sha256_file(self.path)
        self.L, self.H = self.manifest['lookback'], self.manifest['horizon']
        self.refs = self.manifest['episodes']

    @classmethod
    def create(cls, bank, path, L, H, num_episodes=32, seed=910001, stride=None, noise=0.1):
        if bank.manifest['purpose'] != 'validation':
            raise ValueError('Fixed validation requires validation corpus')
        sampling_rng = getattr(bank, 'sampling_rng', None)
        if stride is None and callable(sampling_rng):
            stride = 1
        else:
            stride = stride if stride is not None else {'correlated': 8, 'independent': 1}
        inv = bank.inventory(L, H, stride)
        families = bank_families(bank)
        counts = {f: inv[f]['valid_windows'] for f in families}
        allocation = validation_allocation(counts, num_episodes)
        if callable(sampling_rng):
            rng = sampling_rng(f'fixed-validation/L/{int(L)}/H/{int(H)}', int(seed))
        else:
            rng = np.random.default_rng(int(seed))
        refs = []
        for f in families:
            for index in rng.choice(counts[f], size=allocation[f], replace=False):
                w = inv[f]['windows_per_trajectory']
                refs.append({'family': f, 'trajectory': int(index) // w,
                             'start': (int(index) % w) * _stride(stride, f),
                             'noise_seed': int(rng.integers(0, 2**63 - 1))})
        manifest = {'format': 'pfn-ts-fixed-validation-v1', 'bank_digest': bank.digest,
                    'lookback': int(L), 'horizon': int(H), 'channels': bank.channels,
                    'stride': copy.deepcopy(stride), 'seed': int(seed), 'noise': float(noise),
                    'noise_mode': 'fixed', 'episodes': refs, 'family_counts': allocation,
                    'weighting': 'equal episode/H/channel weights; family metrics separate',
                    'immutable_distribution_across_curriculum': True}
        if bank.calendar_shift_identity is not None:
            manifest['calendar_shift'] = copy.deepcopy(bank.calendar_shift_identity)
        path = Path(path)
        if path.exists():
            if json.loads(path.read_text()) != manifest:
                raise ValueError('Immutable fixed validation manifest changed')
        else:
            atomic_json(path, manifest)
        return cls(bank, path)

    def batches(self, batch_size=1):
        for start in range(0, len(self.refs), batch_size):
            yield self.bank.batch(self.refs[start:start + batch_size], self.L, self.H, self.manifest['noise'])

    def iter_batches(self, batch_size=1):
        for start in range(0, len(self.refs), batch_size):
            refs = self.refs[start:start + batch_size]
            yield self.bank.batch(refs, self.L, self.H, self.manifest['noise']), [r['family'] for r in refs]


def holdout_from_corpus(bank, train_out, val_out, val_fraction=0.1, seed=910002):
    """Split *base rows* before independent grouping; preserve realization IDs.

    No original train task is allowed to mix base GPs from both splits. New grouping
    occurs only after row separation. This is an explicit corpus reduction, not full
    original training corpus preservation.
    """
    if not 0 < val_fraction < 1:
        raise ValueError('Holdout fraction must lie in (0,1)')
    paths = [Path(train_out), Path(val_out)]
    if any(p.exists() for p in paths):
        raise FileExistsError('Use new holdout output directories')
    rng = np.random.default_rng(int(seed))
    splits = {}
    for family in FAMILIES:
        n = bank.manifest['families'][family]['used_base_rows']
        count = int(round(n * val_fraction))
        minimum = bank.channels if family == 'independent' else 1
        if count < minimum or n - count < minimum:
            raise ValueError(f'Holdout must contain complete {bank.channels}-channel groups in both splits')
        order = rng.permutation(n)
        splits[family] = {'train': np.sort(order[count:]), 'validation': np.sort(order[:count])}
    for purpose, out in zip(['train', 'validation'], paths):
        out.mkdir(parents=True)
        m = copy.deepcopy(bank.manifest)
        m.update(purpose=purpose, usage_profile=('smoke' if bank.manifest['usage_profile'] == 'smoke' else 'full' if purpose == 'train' else 'validation'),
                 validation_mode='holdout_from_corpus',
                 full_original_training_corpus_preserved=False,
                 holdout={'parent_digest': bank.digest, 'seed': int(seed), 'fraction': float(val_fraction),
                          'unit': 'correlated full row / independent base GP row before grouping'})
        for family in FAMILIES:
            selected = splits[family][purpose]; item = m['families'][family]
            item['shards'] = []; item['original_rows'] = item['used_base_rows'] = len(selected)
            item['dropped_last_base_row'] = False
            meta_path = out / item['metadata']
            with meta_path.open('w') as meta:
                for start in range(0, len(selected), 64):
                    ix = selected[start:start + 64]
                    rel = f'{family}_{start // 64:05d}.npy'
                    tail = (bank.length, bank.channels) if family == 'correlated' else (bank.length,)
                    arr = np.lib.format.open_memmap(out / rel, mode='w+', dtype=np.float32, shape=(len(ix), *tail))
                    for j, oldrow in enumerate(ix):
                        arr[j] = bank._row(family, int(oldrow))
                        identity = dict(bank.realizations[family][int(oldrow)], row=start + j)
                        meta.write(json.dumps(identity) + '\n')
                    arr.flush(); del arr
                    item['shards'].append({'path': rel, 'start': start, 'rows': len(ix),
                                           'shape': [len(ix), *tail], 'sha256': sha256_file(out / rel)})
            item['metadata_sha256'] = sha256_file(meta_path)
            item['trajectories'] = len(selected) if family == 'correlated' else (len(selected) - bank.channels) // item['group_stride'] + 1
            item['eligible_base_rows'] = len(selected)
            if family == 'independent':
                item['used_base_rows'] = (item['trajectories'] - 1) * item['group_stride'] + bank.channels
            item['excluded_rows'] = {'official_last_row_drop': 0,
                                     'incomplete_trailing_group': len(selected) - item['used_base_rows'],
                                     'nonfinite_fill': 0, 'channel_subsample': 0, 'corpus_cap': 0,
                                     'holdout_removed': bank.manifest['families'][family]['original_rows'] - len(selected)}
        atomic_json(out / 'manifest.json', m)
    return tuple(paths)
