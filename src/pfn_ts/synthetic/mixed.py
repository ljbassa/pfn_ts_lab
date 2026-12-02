"""Explicit channel subsets from an unchanged full-width synthetic corpus.

The underlying exhaustive sampler still visits the complete source-window pool.
Only cropped episodes are narrowed, with the same channel indices for observed
context and future targets. No new corpus, row cap, or real dataset is involved.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import json
import math

import numpy as np
import torch

from .corpus import ExhaustiveSampler, FAMILIES, _stride
from ..data.episodes import EpisodeBatch, ForecastInputs
from ..engine.repro import atomic_json, sha256_file


def _channel_mix(values, source_channels, *, allow_single=True):
    if not isinstance(values, (list, tuple)) or len(values) < (1 if allow_single else 2):
        raise ValueError('channel_mix must contain at least one channel count')
    if any(isinstance(c, bool) or not isinstance(c, int) or not 1 <= c <= source_channels
           for c in values) or len(set(values)) != len(values):
        raise ValueError('channel_mix must contain unique positive integers <= source channels')
    return list(values)


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f'{name} must be a positive integer')


def _select_channels(batch, indices):
    """Select independently per episode without modifying the source batch."""
    index = torch.tensor(indices, dtype=torch.long, device=batch.target.device)
    inputs = batch.inputs
    context = inputs.z_context.gather(2, index[:, None].expand(-1, inputs.z_context.shape[1], -1))
    target = batch.target.gather(2, index[:, None].expand(-1, batch.target.shape[1], -1))
    return EpisodeBatch(ForecastInputs(
        context, inputs.t_context, inputs.t_query,
        time_features_context=inputs.time_features_context,
        time_features_query=inputs.time_features_query), target, batch.origins)


class MixedChannelSampler:
    """One channel count per batch, balanced shuffled cycles across batch calls.

    The schedule advances once per microbatch, not once per optimizer update.
    Use accumulation steps divisible by len(channel_mix) for an equal number of
    microbatches at each channel count within every optimizer update.
    An explicit external schedule lets LengthMixtureSampler coordinate widths
    across lengths; the underlying source cursor and random subsets remain local.
    """
    FORMAT = 'pfn-ts-mixed-channel-sampler-v1'

    def __init__(self, bank, L, H, stride=None, seed=0, independent_first_updates=None,
                 *, channel_mix, externally_scheduled=False):
        self.bank, self.L, self.H = bank, int(L), int(H)
        self.channel_mix = _channel_mix(channel_mix, bank.channels)
        if not isinstance(externally_scheduled, bool):
            raise ValueError('externally_scheduled must be boolean')
        self.externally_scheduled = externally_scheduled
        self.base = ExhaustiveSampler(bank, L, H, stride, seed, independent_first_updates)
        self.inventory = self.base.inventory
        # Independent from source-window and fixed-noise RNG, and from global RNG.
        self.rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0x4D4958]))
        self.order = []
        self.cursor = 0
        self.cycles = 0
        self.batch_counts = {str(c): 0 for c in self.channel_mix}
        self.episode_counts = {str(c): 0 for c in self.channel_mix}
        self.target_tasks = {family: 0 for family in FAMILIES}
        self.independent_rows_seen = np.zeros(
            bank.manifest['families']['independent']['original_rows'], dtype=np.bool_)
        self.last_refs = []

    def batch(self, batch_size=1, global_update=0, noise=0.1, *, channels=None):
        _positive_integer(batch_size, 'batch_size')
        if not math.isfinite(noise) or noise < 0:
            raise ValueError('Noise must be finite/nonnegative')
        if self.externally_scheduled:
            if type(channels) is not int or channels not in self.channel_mix:
                raise ValueError('External channel schedule must select a configured channel count')
        else:
            if channels is not None:
                raise ValueError('Explicit channels require an external channel schedule')
            if self.cursor == len(self.order):
                self.order = self.rng.permutation(self.channel_mix).tolist()
                self.cursor = 0
                self.cycles += 1
            channels = self.order[self.cursor]
            self.cursor += 1
        # Channel RNG is independent of the base sampler, so sampling indices
        # first preserves the existing source/crop and channel selection order.
        # The selected channels define the event prior's episode width.
        indices = [np.sort(self.rng.choice(self.bank.channels, channels, replace=False)).tolist()
                   for _ in range(batch_size)]
        full = self.base.batch(batch_size, global_update, noise, event_channel_indices=indices)
        result = _select_channels(full, indices)
        self.last_refs = [dict(ref, channels=channels, channel_indices=selected)
                          for ref, selected in zip(self.base.last_refs, indices)]
        self.batch_counts[str(channels)] += 1
        self.episode_counts[str(channels)] += batch_size
        for ref in self.last_refs:
            family = ref['family']
            self.target_tasks[family] += channels
            if family == 'independent':
                start = ref['trajectory'] * self.bank.manifest['families'][family]['group_stride']
                self.independent_rows_seen[start + np.asarray(ref['channel_indices'])] = True
        return result

    def state_dict(self):
        state = dict(format=self.FORMAT, channel_mix=list(self.channel_mix),
                    source_channels=self.bank.channels, base=self.base.state_dict(),
                    rng=deepcopy(self.rng.bit_generator.state), order=list(self.order),
                    cursor=self.cursor, cycles=self.cycles,
                    batch_counts=deepcopy(self.batch_counts), episode_counts=deepcopy(self.episode_counts),
                    target_tasks=deepcopy(self.target_tasks), last_refs=deepcopy(self.last_refs),
                    independent_rows_seen=torch.from_numpy(self.independent_rows_seen.copy()))
        if self.externally_scheduled:
            state['externally_scheduled'] = True
        return state

    def load_state_dict(self, state):
        if (state.get('format') != self.FORMAT or state.get('channel_mix') != self.channel_mix
                or state.get('source_channels') != self.bank.channels
                or state.get('externally_scheduled', False) != self.externally_scheduled):
            raise ValueError('Mixed sampler resume changed channel_mix or source schema')
        order, cursor = state['order'], state['cursor']
        if ((order and sorted(order) != sorted(self.channel_mix))
                or isinstance(cursor, bool) or not isinstance(cursor, int)
                or not 0 <= cursor <= len(order)):
            raise ValueError('Invalid mixed channel schedule state')
        if self.externally_scheduled and (order or cursor or state['cycles']):
            raise ValueError('External channel schedule cannot contain an internal schedule cursor')
        seen = np.asarray(state['independent_rows_seen'], dtype=np.bool_)
        if seen.shape != self.independent_rows_seen.shape:
            raise ValueError('Mixed sampler independent row inventory changed')
        self.base.load_state_dict(state['base'])
        self.rng.bit_generator.state = deepcopy(state['rng'])
        self.order, self.cursor, self.cycles = list(order), cursor, int(state['cycles'])
        self.batch_counts = deepcopy(state['batch_counts'])
        self.episode_counts = deepcopy(state['episode_counts'])
        self.target_tasks = deepcopy(state['target_tasks'])
        self.independent_rows_seen = seen.copy()
        self.last_refs = deepcopy(state['last_refs'])

    def exposure_report(self):
        report = self.base.exposure_report()
        for family, entry in report['families'].items():
            # Source-window repetition is not repetition of a channel subset.
            entry['unique_source_windows'] = entry.pop('unique_episodes')
            entry['repeated_source_window_draws'] = entry.pop('duplicate_exposures')
            entry['target_tasks'] = self.target_tasks[family]
            entry['target_values'] = self.H * self.target_tasks[family]
            if family == 'independent':
                entry['actual_visited_base_rows'] = int(self.independent_rows_seen.sum())
        report.pop('all_targets_per_episode')
        report.update(source_channels=self.bank.channels, channel_mix=list(self.channel_mix),
                      channel_sampling='shuffled balanced microbatch cycles; random sorted per-episode subsets',
                      all_selected_targets_per_episode=True, all_source_channels_per_episode=False,
                      source_corpus_unchanged=True,
                      microbatches_per_channel_count=deepcopy(self.batch_counts),
                      episodes_per_channel_count=deepcopy(self.episode_counts),
                      total_target_tasks=sum(self.target_tasks.values()),
                      total_target_values=self.H * sum(self.target_tasks.values()),
                      channel_cycle=self.cycles, channel_cycle_cursor=self.cursor)
        if self.externally_scheduled:
            report['channel_sampling'] = 'external balanced length/channel schedule; random per-episode subsets'
        return report


class MixedFixedValidation:
    """Immutable paired base windows evaluated at every requested channel count.

    num_episodes is the count PER channel size. Each size receives exactly the
    same base windows/noise seeds, with nested fixed random subsets. Their scores
    should be averaged equally per channel size, then equally across episodes.
    """
    FORMAT = 'pfn-ts-mixed-fixed-validation-v1'

    def __init__(self, bank, path):
        self.bank, self.path = bank, Path(path)
        self.manifest = json.loads(self.path.read_text())
        manifest = self.manifest
        if (manifest.get('format') != self.FORMAT or manifest['bank_digest'] != bank.digest
                or manifest['source_channels'] != bank.channels
                or manifest.get('calendar_shift') != getattr(bank, 'calendar_shift_identity', None)):
            raise ValueError('Mixed fixed validation corpus identity/schema changed')
        if bank.manifest['purpose'] != 'validation':
            raise ValueError('Mixed fixed validation requires validation corpus')
        self.channel_mix = _channel_mix(manifest['channel_mix'], bank.channels)
        self.L, self.H = manifest['lookback'], manifest['horizon']
        bank.inventory(self.L, self.H, manifest['stride'])
        self.refs = manifest['episodes']
        expected = manifest['episodes_per_channel_count']
        if len(self.refs) != expected * len(self.channel_mix):
            raise ValueError('Mixed fixed validation episode count changed')
        for channels in self.channel_mix:
            refs = [ref for ref in self.refs if ref['channels'] == channels]
            if len(refs) != expected or sorted(ref['paired_episode'] for ref in refs) != list(range(expected)):
                raise ValueError('Mixed fixed validation must pair each base episode across channel counts')
            for ref in refs:
                indices = ref['channel_indices']
                if (len(indices) != channels or len(set(indices)) != channels or sorted(indices) != indices
                        or any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < bank.channels
                               for i in indices)):
                    raise ValueError('Invalid fixed validation channel indices')
        self.digest = sha256_file(self.path)

    @classmethod
    def create(cls, bank, path, L, H, num_episodes=32, seed=910001, stride=None, noise=0.1,
               *, channel_mix):
        if bank.manifest['purpose'] != 'validation':
            raise ValueError('Mixed fixed validation requires validation corpus')
        mix = _channel_mix(channel_mix, bank.channels)
        _positive_integer(num_episodes, 'num_episodes')
        if not math.isfinite(noise) or noise < 0:
            raise ValueError('Noise must be finite/nonnegative')
        stride = stride if stride is not None else {'correlated': 8, 'independent': 1}
        inventory = bank.inventory(L, H, stride)
        counts = {family: inventory[family]['valid_windows'] for family in FAMILIES}
        if num_episodes < len(FAMILIES) or num_episodes > sum(counts.values()):
            raise ValueError('Validation subset per channel count must cover both families and fit corpus')
        # Match FixedValidation's proportional, seeded source-window selection.
        rng = np.random.default_rng(int(seed))
        independent = min(counts['independent'], max(1, min(num_episodes - 1,
            round(num_episodes * counts['independent'] / sum(counts.values())))))
        allocation = {'independent': independent, 'correlated': num_episodes - independent}
        if allocation['correlated'] > counts['correlated']:
            allocation['correlated'] = counts['correlated']
            allocation['independent'] = num_episodes - counts['correlated']
        base_refs = []
        for family in FAMILIES:
            for index in rng.choice(counts[family], size=allocation[family], replace=False):
                windows = inventory[family]['windows_per_trajectory']
                base_refs.append(dict(family=family, trajectory=int(index) // windows,
                                      start=(int(index) % windows) * _stride(stride, family),
                                      noise_seed=int(rng.integers(0, 2**63 - 1))))
        channel_rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0x4D4958]))
        permutations = [channel_rng.permutation(bank.channels) for _ in base_refs]
        refs = [dict(ref, paired_episode=index, channels=channels,
                     channel_indices=np.sort(permutations[index][:channels]).tolist())
                for channels in mix for index, ref in enumerate(base_refs)]
        manifest = dict(format=cls.FORMAT, bank_digest=bank.digest,
                        lookback=int(L), horizon=int(H), source_channels=bank.channels,
                        channel_mix=mix, stride=deepcopy(stride), seed=int(seed), noise=float(noise),
                        noise_mode='fixed', episodes=refs, episodes_per_channel_count=num_episodes,
                        total_num_episodes=len(refs),
                        family_counts={f: count * len(mix) for f, count in allocation.items()},
                        family_counts_per_channel_count={str(c): deepcopy(allocation) for c in mix},
                        channel_subsets='nested sorted prefixes of fixed per-episode random permutations',
                        paired_base_windows_across_channel_counts=True,
                        weighting='equal channel-count weights, then equal episode weights; normalized MSE within each episode',
                        immutable_distribution_across_curriculum=True)
        if getattr(bank, 'calendar_shift_identity', None) is not None:
            manifest['calendar_shift'] = deepcopy(bank.calendar_shift_identity)
        path = Path(path)
        if path.exists():
            if json.loads(path.read_text()) != manifest:
                raise ValueError('Immutable mixed fixed validation manifest changed')
        else:
            atomic_json(path, manifest)
        return cls(bank, path)

    def batches(self, batch_size=1):
        _positive_integer(batch_size, 'batch_size')
        if batch_size != 1:
            raise ValueError('Mixed fixed validation currently requires batch_size=1; episode widths differ')
        for ref in self.refs:
            full = self.bank.batch([ref], self.L, self.H, self.manifest['noise'])
            yield _select_channels(full, [ref['channel_indices']])

    def iter_batches(self, batch_size=1):
        for ref, batch in zip(self.refs, self.batches(batch_size)):
            yield batch, [ref['family']]
