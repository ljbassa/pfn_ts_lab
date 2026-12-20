"""Per-rank episode planning for the raw, quiet and active prior mixture."""
from collections import Counter
from copy import deepcopy

import numpy as np

from ..data.episodes import collate_episodes
from .conditional_v2 import active_mix
from .lengths import LengthMixtureSampler, resolve_length_pairs
from .mixed import _select_channels


class EpisodePlan:
    def __init__(self, raw, conditional, cfg, rank, gather):
        self.raw, self.conditional, self.rank, self.gather = raw, conditional, rank, gather
        data = cfg['data']
        self.seed = cfg['episode_parallel']['data_seed']
        self.noise = data['noise']
        rank_seed = np.random.SeedSequence([self.seed, rank, 0x45504450])
        source_seed = int(rank_seed.generate_state(1)[0])
        self.rng = np.random.default_rng(rank_seed.spawn(1)[0])
        self.shapes = LengthMixtureSampler(
            raw, resolve_length_pairs(data), data['crop_stride'], self.seed, 0,
            channel_mix=data['channel_mix'], shape_schedule='balanced_cartesian',
            source_seed=source_seed)
        self.families = tuple(active_mix(conditional.conditional))
        self.completed_updates = 0

    def update_families(self, update):
        active = [*self.families * 3, self.families[update % len(self.families)]]
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, update, 0x51554F54]))
        return rng.permutation(active).tolist()

    @staticmethod
    def base_key(row):
        return row['regime'], row['trajectory']

    @staticmethod
    def system_key(row):
        return row['regime'], row.get('system_index')

    def draw(self, slot, family, sampler, shape, used_bases, used_systems, update):
        lookback, horizon, channels = shape
        while True:
            ref, = sampler.draw_refs(1, update)
            if family != 'raw' or (ref['family'], ref['trajectory']) not in used_bases:
                break
        indices = np.sort(self.rng.choice(self.raw.channels, channels, replace=False)).tolist()
        ref.update(channel_indices=indices, quota_slot=slot)
        row = dict(prior='quiet' if family == 'clean' else family, regime=ref['family'],
                   lookback=lookback, horizon=horizon, channels=channels,
                   channel_indices=indices, noise_seed=ref['noise_seed'])
        if family == 'raw':
            episode = self.raw.episode(ref, lookback, horizon, self.noise)
            row.update(trajectory=ref['trajectory'], start=ref['start'])
        else:
            ref.update(event_family=family, observation_noise_seed=ref['noise_seed'])
            episode = self.conditional.episode(
                ref, lookback, horizon, self.noise, excluded_bases=used_bases,
                excluded_systems=used_systems)
            audit = self.conditional.last_event_metadata
            crop = audit['accepted_crop']
            row.update(trajectory=crop['trajectory'], start=crop['start'],
                       system_index=crop['system_index'], system_id=audit['system']['system_id'],
                       trajectory_id=audit['trajectory_id'], underlying_family=audit['response_family'],
                       requested_trajectory=ref['trajectory'], requested_start=ref['start'])
        return episode, row

    def batches(self, update):
        if update != self.completed_updates:
            raise ValueError('Episode quota cursor does not match optimizer update')
        active = self.update_families(update)
        used_bases, used_systems = set(), set()
        for microbatch in range(4):
            (lookback, horizon), channels = self.shapes.next_shape()
            sampler = self.shapes.samplers[f'{lookback}-{horizon}'].base
            shape = lookback, horizon, channels
            offset = 2 * (microbatch * 2 + self.rank)
            families = ['raw', 'clean', *active[offset:offset+2]]
            episodes, local_rows = [None] * 4, [None] * 4
            pending = set(range(4))
            while True:
                bases, systems = used_bases.copy(), used_systems.copy()
                for slot, row in enumerate(local_rows):
                    if slot not in pending:
                        bases.add(self.base_key(row))
                        if 'system_index' in row:
                            systems.add(self.system_key(row))
                for slot in sorted(pending):
                    episode, row = self.draw(slot, families[slot], sampler, shape, bases, systems, update)
                    episodes[slot], local_rows[slot] = episode, row
                    bases.add(self.base_key(row))
                    if 'system_index' in row:
                        systems.add(self.system_key(row))
                all_rows = self.gather(local_rows)
                bases, systems = used_bases.copy(), used_systems.copy()
                pending, any_collision = set(), False
                for rank, rows in enumerate(all_rows):
                    for slot, row in enumerate(rows):
                        base, system = self.base_key(row), self.system_key(row)
                        if base in bases or system in systems:
                            any_collision = True
                            if rank == self.rank:
                                pending.add(slot)
                        else:
                            bases.add(base)
                            if 'system_index' in row:
                                systems.add(system)
                if not any_collision:
                    used_bases, used_systems = bases, systems
                    break
            batch = _select_channels(collate_episodes(episodes), [r['channel_indices'] for r in local_rows])
            yield batch, all_rows
        self.completed_updates += 1

    def state_dict(self):
        return dict(rank=self.rank, shapes=self.shapes.state_dict(), rng=deepcopy(self.rng.bit_generator.state),
                    quota=dict(completed_updates=self.completed_updates,
                               next_extra_family=self.families[self.completed_updates % len(self.families)]))

    def load_state_dict(self, state, update):
        if state['rank'] != self.rank or state['quota'] != dict(
                completed_updates=update, next_extra_family=self.families[update % len(self.families)]):
            raise ValueError('Checkpoint rank or next-update quota changed')
        self.shapes.load_state_dict(state['shapes'])
        self.rng.bit_generator.state = deepcopy(state['rng'])
        self.completed_updates = update

    def check_quota(self, update, batches):
        observed = Counter(row['prior'] for batch in batches for rows in batch for row in rows)
        expected = Counter(['raw'] * 8 + ['quiet'] * 8 + self.update_families(update))
        if observed != expected:
            raise RuntimeError(f'Global episode quota mismatch: {observed} != {expected}')
        return dict(observed)
