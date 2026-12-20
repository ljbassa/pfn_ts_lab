"""Balanced context/horizon mixtures over an unchanged synthetic corpus."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import json
import math

import numpy as np

from .corpus import ExhaustiveSampler, FAMILIES, _stride, bank_families, validation_allocation
from ..engine.repro import atomic_json, sha256_file


SHORT_PAIRS = ((96, 96), (96, 192), (96, 336))
LONG_PAIRS = ((256, 96), (672, 192))


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f'{name} must be a positive integer')


def _pairs(values):
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError('length_pairs must contain at least one [lookback, horizon] pair')
    result = []
    for pair in values:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError('Each length_pairs entry must be [lookback, horizon]')
        for value in pair:
            _positive_integer(value, 'length_pairs lookback/horizon')
        result.append(tuple(pair))
    if len(set(result)) != len(result):
        raise ValueError('length_pairs must contain unique pairs')
    return result


def resolve_length_pairs(data):
    """Resolve a validated preset or explicit list without changing the config."""
    mode = data.get('length_mode', 'fixed')
    values = data.get('length_pairs', [])
    if mode not in ('fixed', 'short', 'long', 'both', 'custom'):
        raise ValueError('length_mode must be fixed, short, long, both, or custom')
    if not isinstance(values, list):
        raise ValueError('length_pairs must be a list of [lookback, horizon] pairs')
    if mode == 'custom':
        return _pairs(values)
    if values:
        raise ValueError('Explicit length_pairs require length_mode=custom')
    if mode == 'fixed':
        return _pairs([(data['lookback'], data['horizon'])])
    if mode == 'short':
        return list(SHORT_PAIRS)
    if mode == 'long':
        return list(LONG_PAIRS)
    return list(SHORT_PAIRS + LONG_PAIRS)


def _key(pair):
    return f'{pair[0]}-{pair[1]}'


def _pair_seed(seed, pair):
    return int(np.random.SeedSequence([int(seed), 0x4C454E, *pair]).generate_state(1, dtype=np.uint64)[0])


class LengthMixtureSampler:
    """One shape per microbatch, one visit to each shape per shuffled cycle.

    Every length owns an exhaustive source-window/noise cursor. A cycle may span
    optimizer updates, so arbitrary gradient accumulation counts are supported.
    Optional channel mixtures are balanced independently within every length by
    default. balanced_cartesian instead pairs equally many lengths/channel counts
    so each cycle visits every length and width, and N cycles cover all N*N pairs.
    balanced_cartesian_update holds each shape for the whole optimizer update.
    """
    FORMAT = 'pfn-ts-length-mixture-sampler-v1'
    BALANCED_FORMAT = 'pfn-ts-length-mixture-sampler-v2'

    def __init__(self, bank, pairs, stride=None, seed=0, independent_first_updates=None,
                 *, channel_mix=None, shape_schedule='independent', source_seed=None):
        self.bank, self.pairs = bank, _pairs(pairs)
        self.families = bank_families(bank)
        self.channel_mix = list(channel_mix or [])
        if shape_schedule not in ('independent', 'balanced_cartesian', 'balanced_cartesian_update'):
            raise ValueError('Unknown shape_schedule')
        self.shape_schedule = shape_schedule
        self.balanced = shape_schedule in ('balanced_cartesian', 'balanced_cartesian_update')
        self.shape_update = None
        self.update_system_indices = {}
        if self.balanced and (len(self.channel_mix) != len(self.pairs) or len(self.pairs) < 2
                              or len({pair[0] for pair in self.pairs}) != len(self.pairs)):
            raise ValueError('balanced_cartesian requires equally many distinct context lengths and channel counts')
        factory = ExhaustiveSampler
        kwargs = {}
        if self.channel_mix:
            from .mixed import MixedChannelSampler
            factory = MixedChannelSampler
            kwargs['channel_mix'] = self.channel_mix
            if self.balanced:
                kwargs['externally_scheduled'] = True
        source_seed = seed if source_seed is None else source_seed
        self.samplers = {_key(pair): factory(bank, *pair, stride, _pair_seed(source_seed, pair),
                                             independent_first_updates, **kwargs)
                         for pair in self.pairs}
        self.inventory = {
            family: dict(bank.family_inventory[family],
                         windows_per_trajectory=sum(s.inventory[family]['windows_per_trajectory']
                                                    for s in self.samplers.values()),
                         valid_windows=sum(s.inventory[family]['valid_windows']
                                           for s in self.samplers.values()),
                         crop_stride=next(iter(self.samplers.values())).inventory[family]['crop_stride'])
            for family in self.families}
        sampling_rng = getattr(bank, 'sampling_rng', None)
        if callable(sampling_rng):
            component = 'length-order/' + ','.join(_key(pair) for pair in self.pairs)
            self.rng = sampling_rng(component, int(seed))
        else:
            self.rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0x4C454E]))
        self.order, self.cursor, self.cycles = [], 0, 0
        self.channel_order = []
        self.block_lengths, self.block_channels, self.block_offsets = [], [], []
        self.block_cursor, self.supercycles = 0, 0
        self.batch_counts = {_key(pair): 0 for pair in self.pairs}
        self.episode_counts = dict(self.batch_counts)
        self.last_refs = []

    def batch(self, batch_size=1, global_update=0, noise=0.1):
        _positive_integer(batch_size, 'batch_size')
        if not math.isfinite(noise) or noise < 0:
            raise ValueError('Noise must be finite/nonnegative')
        pair, channels = self.next_shape(global_update)
        options = {'channels': channels} if self.balanced else {}
        if (self.shape_schedule == 'balanced_cartesian_update'
                and getattr(self.bank, 'conditional', {}).get('version') == 'conditional_v2'
                and getattr(self.bank, 'conditional', {}).get('sampling') == 'natural'
                and callable(getattr(self.bank, 'system_count', None))):
            options['system_index_selector'] = self._next_system_index
        key = _key(pair)
        sampler = self.samplers[key]
        batch = sampler.batch(batch_size, global_update, noise, **options)
        self.last_refs = [dict(ref, lookback=pair[0], horizon=pair[1]) for ref in sampler.last_refs]
        self.batch_counts[key] += 1
        self.episode_counts[key] += batch_size
        return batch

    def next_shape(self, global_update=0):
        repeat_shape = (self.shape_schedule == 'balanced_cartesian_update'
                        and self.shape_update == global_update)
        if not repeat_shape and self.cursor == len(self.order):
            if self.balanced:
                # A Latin square gives every L and C once per cycle, and every
                # (L,C) exactly once per N-cycle supercycle. Random permutations
                # change lengths, channels, offsets, and microbatch order without
                # consuming any source-window/noise/subset RNG.
                count = len(self.pairs)
                if self.block_cursor == len(self.block_offsets):
                    self.block_lengths = self.rng.permutation(count).tolist()
                    self.block_channels = self.rng.permutation(self.channel_mix).tolist()
                    self.block_offsets = self.rng.permutation(count).tolist()
                    self.block_cursor = 0
                    self.supercycles += 1
                offset = self.block_offsets[self.block_cursor]
                self.block_cursor += 1
                rows = self.rng.permutation(count).tolist()
                self.order = [self.block_lengths[row] for row in rows]
                self.channel_order = [self.block_channels[(row + offset) % count] for row in rows]
            else:
                self.order = self.rng.permutation(len(self.pairs)).tolist()
            self.cursor = 0
            self.cycles += 1
        index = self.cursor - 1 if repeat_shape else self.cursor
        pair = self.pairs[self.order[index]]
        channels = self.channel_order[index] if self.balanced else None
        if not repeat_shape:
            self.cursor += 1
            self.shape_update = global_update
            self.update_system_indices = {}
        return pair, channels

    def _next_system_index(self, ref):
        # Uniform systems without replacement within an update. No event-kind
        # or event-occurrence filtering, quotas, or extra loss weights.
        used = self.update_system_indices.setdefault(ref['family'], [])
        available = np.setdiff1d(np.arange(self.bank.system_count(ref['family'])), used)
        if not len(available):
            raise ValueError('Not enough distinct conditional systems for one optimizer update')
        selected = int(self.rng.choice(available))
        used.append(selected)
        return selected

    def state_dict(self):
        state = dict(format=self.BALANCED_FORMAT if self.balanced else self.FORMAT, bank_digest=self.bank.digest,
                    length_pairs=[list(pair) for pair in self.pairs], channel_mix=self.channel_mix.copy(),
                    rng=deepcopy(self.rng.bit_generator.state), order=list(self.order),
                    cursor=self.cursor, cycles=self.cycles,
                    batch_counts=deepcopy(self.batch_counts), episode_counts=deepcopy(self.episode_counts),
                    samplers={key: sampler.state_dict() for key, sampler in self.samplers.items()},
                    sampler_last_refs={key: deepcopy(sampler.last_refs) for key, sampler in self.samplers.items()},
                    last_refs=deepcopy(self.last_refs))
        if self.balanced:
            state.update(shape_schedule=self.shape_schedule, channel_order=list(self.channel_order),
                         block_lengths=list(self.block_lengths), block_channels=list(self.block_channels),
                         block_offsets=list(self.block_offsets), block_cursor=self.block_cursor,
                         supercycles=self.supercycles)
        if self.shape_schedule == 'balanced_cartesian_update':
            state['shape_update'] = self.shape_update
            state['update_system_indices'] = deepcopy(self.update_system_indices)
        return state

    def load_state_dict(self, state):
        expected_format = self.BALANCED_FORMAT if self.balanced else self.FORMAT
        if (state.get('format') != expected_format or state.get('bank_digest') != self.bank.digest
                or state.get('length_pairs') != [list(pair) for pair in self.pairs]
                or state.get('channel_mix') != self.channel_mix
                or state.get('shape_schedule', 'independent') != self.shape_schedule):
            raise ValueError('Length sampler resume changed length_pairs, channel_mix, shape_schedule, or corpus')
        if self.shape_schedule == 'balanced_cartesian_update':
            self.shape_update = state['shape_update']
            self.update_system_indices = deepcopy(state['update_system_indices'])
        order, cursor = state['order'], state['cursor']
        if ((order and sorted(order) != list(range(len(self.pairs))))
                or isinstance(cursor, bool) or not isinstance(cursor, int)
                or not 0 <= cursor <= len(order)):
            raise ValueError('Invalid length schedule state')
        if self.balanced:
            count = len(self.pairs)
            channel_order = state['channel_order']
            block_cursor = state['block_cursor']
            block_lengths, block_channels, block_offsets = (
                state[key] for key in ('block_lengths', 'block_channels', 'block_offsets'))
            initial = not order
            if initial:
                valid = not any((channel_order, block_lengths, block_channels, block_offsets,
                                 block_cursor, state['supercycles'], state['cycles']))
            else:
                valid = (sorted(channel_order) == sorted(self.channel_mix)
                         and sorted(block_lengths) == list(range(count))
                         and sorted(block_channels) == sorted(self.channel_mix)
                         and sorted(block_offsets) == list(range(count))
                         and type(block_cursor) is int and 1 <= block_cursor <= count
                         and type(state['supercycles']) is int and state['supercycles'] >= 1
                         and state['cycles'] == (state['supercycles'] - 1) * count + block_cursor)
                if valid:
                    offset = block_offsets[block_cursor - 1]
                    valid = channel_order == [block_channels[(block_lengths.index(i) + offset) % count]
                                              for i in order]
            if not valid:
                raise ValueError('Invalid balanced length/channel schedule state')
        for key, sampler in self.samplers.items():
            sampler.load_state_dict(state['samplers'][key])
            sampler.last_refs = deepcopy(state['sampler_last_refs'][key])
        self.rng.bit_generator.state = deepcopy(state['rng'])
        self.order, self.cursor, self.cycles = list(order), cursor, int(state['cycles'])
        self.batch_counts = deepcopy(state['batch_counts'])
        self.episode_counts = deepcopy(state['episode_counts'])
        self.last_refs = deepcopy(state['last_refs'])
        if self.balanced:
            self.channel_order = list(state['channel_order'])
            self.block_lengths, self.block_channels, self.block_offsets = (
                list(state[key]) for key in ('block_lengths', 'block_channels', 'block_offsets'))
            self.block_cursor, self.supercycles = state['block_cursor'], state['supercycles']

    def exposure_report(self):
        reports = {key: sampler.exposure_report() for key, sampler in self.samplers.items()}
        families = {}
        for family in self.families:
            entries = [report['families'][family] for report in reports.values()]
            trajectory_seen = np.zeros(self.bank.family_inventory[family]['trajectories'], dtype=np.bool_)
            rows_seen = np.zeros(self.bank.manifest['families'][family]['original_rows'], dtype=np.bool_)
            for sampler in self.samplers.values():
                base = sampler.base if self.channel_mix else sampler
                visited = base.visited[family].reshape(-1, base.inventory[family]['windows_per_trajectory']).any(1)
                trajectory_seen |= visited
                if family == 'independent':
                    if self.channel_mix:
                        rows_seen |= sampler.independent_rows_seen
                    else:
                        for group in np.flatnonzero(visited):
                            start = int(group) * self.bank.manifest['families'][family]['group_stride']
                            rows_seen[start:start + self.bank.channels] = True
                else:
                    rows_seen |= visited
            fields = ['episodes', 'target_values']
            fields += (['unique_source_windows', 'repeated_source_window_draws', 'target_tasks']
                       if self.channel_mix else ['unique_episodes', 'duplicate_exposures'])
            families[family] = dict(self.inventory[family], **{
                field: sum(entry[field] for entry in entries) for field in fields},
                actual_visited_trajectories=int(trajectory_seen.sum()),
                actual_visited_base_rows=int(rows_seen.sum()))
            if not self.channel_mix:
                families[family]['target_tasks'] = families[family]['episodes'] * self.bank.channels
        report = dict(families=families, total_episodes=sum(self.episode_counts.values()),
                      total_target_tasks=sum(entry['target_tasks'] for entry in families.values()),
                      total_target_values=sum(entry['target_values'] for entry in families.values()),
                      source_channels=self.bank.channels, length_pairs=[list(pair) for pair in self.pairs],
                      lengths=reports, length_sampling='shuffled balanced microbatch cycles',
                      microbatches_per_length_pair=deepcopy(self.batch_counts),
                      episodes_per_length_pair=deepcopy(self.episode_counts),
                      length_cycle=self.cycles, length_cycle_cursor=self.cursor,
                      windows_include_length_pair=True, source_corpus_unchanged=True)
        if self.shape_schedule == 'balanced_cartesian_update':
            report['length_sampling'] = 'shuffled balanced update cycles; fixed shape within accumulation'
        if self.channel_mix:
            report.update(channel_mix=self.channel_mix.copy(), all_selected_targets_per_episode=True,
                          all_source_channels_per_episode=False,
                          microbatches_per_channel_count={str(c): sum(
                              entry['microbatches_per_channel_count'][str(c)] for entry in reports.values())
                              for c in self.channel_mix},
                          episodes_per_channel_count={str(c): sum(
                              entry['episodes_per_channel_count'][str(c)] for entry in reports.values())
                              for c in self.channel_mix})
            if self.balanced:
                report.update(shape_schedule=self.shape_schedule,
                              length_channel_sampling='each cycle contains every L and C once; '
                                                      'each supercycle contains every (L,C) once',
                              shape_supercycles=self.supercycles,
                              microbatches_per_length_channel_count={key: deepcopy(
                                  entry['microbatches_per_channel_count']) for key, entry in reports.items()})
        else:
            report['all_targets_per_episode'] = self.bank.channels
        return report


def _validation_refs(bank, pair, num_episodes, seed, stride):
    """The same proportional family allocation as ordinary FixedValidation."""
    inventory = bank.inventory(*pair, stride)
    families = bank_families(bank)
    counts = {family: inventory[family]['valid_windows'] for family in families}
    allocation = validation_allocation(counts, num_episodes)
    sampling_rng = getattr(bank, 'sampling_rng', None)
    if callable(sampling_rng):
        rng = sampling_rng(f'length-validation/L/{pair[0]}/H/{pair[1]}', int(seed))
    else:
        rng = np.random.default_rng(seed)
    refs = []
    for family in families:
        for index in rng.choice(counts[family], size=allocation[family], replace=False):
            windows = inventory[family]['windows_per_trajectory']
            refs.append(dict(family=family, trajectory=int(index) // windows,
                             start=(int(index) % windows) * _stride(stride, family),
                             noise_seed=int(rng.integers(0, 2**63 - 1)),
                             lookback=pair[0], horizon=pair[1]))
    return refs


class LengthFixedValidation:
    """Immutable episodes per length and, optionally, per channel count.

    Channel subsets share the same windows and noise within a length. Every
    length/channel group receives equal weight in the selection metric.
    """
    FORMAT = 'pfn-ts-length-fixed-validation-v1'

    def __init__(self, bank, path):
        self.bank, self.path = bank, Path(path)
        self.manifest = json.loads(self.path.read_text())
        manifest = self.manifest
        if (manifest.get('format') != self.FORMAT or manifest['bank_digest'] != bank.digest
                or manifest['source_channels'] != bank.channels
                or manifest.get('calendar_shift') != getattr(bank, 'calendar_shift_identity', None)):
            raise ValueError('Length fixed validation corpus identity/schema changed')
        if bank.manifest['purpose'] != 'validation':
            raise ValueError('Length fixed validation requires validation corpus')
        self.pairs = _pairs(manifest['length_pairs'])
        self.channel_mix = manifest['channel_mix']
        if self.channel_mix:
            from .mixed import _channel_mix
            self.channel_mix = _channel_mix(self.channel_mix, bank.channels)
        expected = manifest['episodes_per_length_channel_count']
        _positive_integer(expected, 'episodes_per_length_channel_count')
        self.refs = manifest['episodes']
        if len(self.refs) != expected * len(self.pairs) * len(self.channel_mix or [bank.channels]):
            raise ValueError('Length fixed validation episode count changed')
        for pair in self.pairs:
            bank.inventory(*pair, manifest['stride'])
            for channels in self.channel_mix or [bank.channels]:
                refs = [ref for ref in self.refs if (ref['lookback'], ref['horizon']) == pair
                        and ref.get('channels', bank.channels) == channels]
                if len(refs) != expected:
                    raise ValueError('Length fixed validation group count changed')
                if self.channel_mix and sorted(ref['paired_episode'] for ref in refs) != list(range(expected)):
                    raise ValueError('Length fixed validation must pair channel episodes')
                for ref in refs:
                    family = ref['family']
                    if (family not in bank_families(bank) or not 0 <= ref['trajectory'] < bank.family_inventory[family]['trajectories']
                            or not 0 <= ref['start'] <= bank.length - sum(pair)
                            or ref['start'] % _stride(manifest['stride'], family)):
                        raise ValueError('Invalid length fixed validation source window')
                    if self.channel_mix:
                        indices = ref['channel_indices']
                        if (len(indices) != channels or sorted(set(indices)) != indices
                                or any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < bank.channels
                                       for i in indices)):
                            raise ValueError('Invalid length fixed validation channel indices')
        self.digest = sha256_file(self.path)

    @classmethod
    def create(cls, bank, path, pairs, num_episodes=32, seed=910001, stride=None, noise=0.1,
               *, channel_mix=None):
        if bank.manifest['purpose'] != 'validation':
            raise ValueError('Length fixed validation requires validation corpus')
        pairs = _pairs(pairs)
        _positive_integer(num_episodes, 'num_episodes')
        if not math.isfinite(noise) or noise < 0:
            raise ValueError('Noise must be finite/nonnegative')
        mix = []
        if channel_mix:
            from .mixed import _channel_mix
            mix = _channel_mix(channel_mix, bank.channels)
        if stride is None and callable(getattr(bank, 'sampling_rng', None)):
            stride = 1
        else:
            stride = stride if stride is not None else {'correlated': 8, 'independent': 1}
        refs = []
        for pair in pairs:
            pair_seed = _pair_seed(seed, pair)
            base_refs = _validation_refs(bank, pair, num_episodes, pair_seed, stride)
            if mix:
                rng = np.random.default_rng(np.random.SeedSequence([pair_seed, 0x4D4958]))
                permutations = [rng.permutation(bank.channels) for _ in base_refs]
                refs.extend(dict(ref, channels=channels, paired_episode=index,
                                 channel_indices=np.sort(permutations[index][:channels]).tolist())
                            for channels in mix for index, ref in enumerate(base_refs))
            else:
                refs.extend(base_refs)
        manifest = dict(format=cls.FORMAT, bank_digest=bank.digest, source_channels=bank.channels,
                        length_pairs=[list(pair) for pair in pairs], channel_mix=mix,
                        stride=deepcopy(stride), seed=int(seed), noise=float(noise), noise_mode='fixed',
                        episodes=refs, total_num_episodes=len(refs),
                        episodes_per_length_channel_count=num_episodes,
                        episodes_per_length_pair={_key(pair): num_episodes * len(mix or [bank.channels])
                                                  for pair in pairs},
                        family_counts={family: sum(ref['family'] == family for ref in refs) for family in bank_families(bank)},
                        weighting='equal length/channel groups; equal episodes within each group',
                        paired_base_windows_across_channel_counts=bool(mix),
                        immutable_distribution_across_curriculum=True)
        if getattr(bank, 'calendar_shift_identity', None) is not None:
            manifest['calendar_shift'] = deepcopy(bank.calendar_shift_identity)
        path = Path(path)
        if path.exists():
            if json.loads(path.read_text()) != manifest:
                raise ValueError('Immutable length fixed validation manifest changed')
        else:
            atomic_json(path, manifest)
        return cls(bank, path)

    def batches(self, batch_size=1):
        for batch, _ in self.iter_batches(batch_size):
            yield batch

    def iter_batches(self, batch_size=1):
        _positive_integer(batch_size, 'batch_size')
        start = 0
        while start < len(self.refs):
            first = self.refs[start]
            shape = (first['lookback'], first['horizon'], first.get('channels', self.bank.channels))
            end = start + 1
            while end < min(start + batch_size, len(self.refs)):
                ref = self.refs[end]
                if (ref['lookback'], ref['horizon'], ref.get('channels', self.bank.channels)) != shape:
                    break
                end += 1
            refs = self.refs[start:end]
            batch = self.bank.batch(refs, shape[0], shape[1], self.manifest['noise'])
            if self.channel_mix:
                from .mixed import _select_channels
                batch = _select_channels(batch, [ref['channel_indices'] for ref in refs])
            yield batch, [ref['family'] for ref in refs]
            start = end
