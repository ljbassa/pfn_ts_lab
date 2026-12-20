"""Synthetic task stream for paired LiMiX runs, retaining the original B stream for resume."""
from collections import Counter
from itertools import count, islice
import json
from pathlib import Path

import numpy as np
import torch

from ..data.episodes import EpisodeBatch, ForecastInputs
from ..engine.repro import sha256_file
from . import task_calendar, task_input
from .conditional_v2 import advance_system, draw_system
from .task_input import rng

KINDS = ('raw', 'raw', 'natural', 'active')


def schedule(tasks):
    """Match the B stream's shuffled suites and tasks, avoiding repeats at queue rollover."""
    queues = {suite: [] for suite in tasks}
    previous = None
    for block in count():
        for j, suite in enumerate(rng(0, block).permutation(list(tasks) * 4)):
            i = block * 12 + j
            if not queues[suite]:
                g = rng(1, i)
                queue = queues[suite] = g.permutation(len(tasks[suite])).tolist()
                if previous == (suite, queue[-1]):
                    k = int(g.integers(len(queue) - 1))
                    queue[k], queue[-1] = queue[-1], queue[k]
            idx = queues[suite].pop()
            previous = suite, idx
            short = i % 10 == rng(3, i // 10).integers(10)
            length = int(rng(2, i).choice([8, 16, 32, 64])) if short else 96
            yield dict(tasks[suite][idx], L=length)


def visible_activity(rendered, system, noise, visible, tolerance):
    """A persistent shift already present before the forecast is a quiet baseline."""
    cols = np.intersect1d(visible, system.affected)
    if not len(cols):
        return np.zeros(len(noise), dtype=bool)
    if system.family == 'permanent_shift':
        return np.any(np.diff(rendered['effect'][:, cols], axis=0, prepend=0.) != 0., axis=1)
    if system.family == 'transient_shock':
        scale = np.asarray(system.reference_scale)[cols]
        return np.any(abs(rendered['effect'][:, cols]) > tolerance * scale, axis=1)
    # Suppression and holds require a visible effect during the forecast.
    normal = rendered['normal'][:, cols] + noise[:, cols]
    return rendered['gate'] & np.any(rendered['observed'][:, cols] != normal, axis=1)


def sources(base):
    """Canonical original trajectory IDs, including each underlying univariate GP."""
    if base[0] == 'long':
        return {('long', k) for k in base[1]}
    _, family, idx, columns = base
    if family == 'independent':
        return {(family, idx * 20 + k) for k in columns}
    return {(family, idx)}


def active_families(families, update):
    # Eight active slots per update, exactly eight of each family every five updates.
    return [families[j % 5] for j in range(8 * update, 8 * (update + 1))]


class BenchmarkSamples(task_input.Samples):
    def __init__(self, root, cfg):
        super().__init__(root, cfg['conditional_events'])
        self.noise = cfg['data']['noise']
        if (len(self.families) != 5 or self.events['burnin_steps'] != 320
                or self.pool.shape[1] != 2048 or any(bank.length != 1024 or
                    bank.manifest['families']['independent']['group_stride'] != 20
                    for bank in self.banks.values())):
            raise ValueError('Unexpected conditional-v2 configuration or bank layout')

    def base(self, g, slot, C, long):
        if long:
            return super().base(g, slot, C, long)
        # Both widths share the same independent GP source. Reserve disjoint
        # blocks of 160 original rows across ranks, even when C changes.
        if g.random() < .5:
            bank, family, stride = self.banks[160], 'independent', 8
        else:
            bank, family, stride = self.banks[40 if C <= 40 else 160], 'correlated', 1
        n = bank.family_inventory[family]['trajectories']
        idx = int(g.choice(np.arange(slot * stride, n, 32 * stride)))
        cols = g.choice(bank.channels, C, replace=False)
        return bank.trajectory(family, idx)[:, cols].astype(float), [bank.channels, family, idx, cols.tolist()]

    def episode(self, task, i, slot, kind, family):
        L, H, C = task['L'], task['H'], task['C']
        width = 7 if C < 3 and kind != 'raw' else C
        g = rng(4, 0, i, slot)
        # Permute the 32 disjoint source partitions so none belongs to a fixed prior.
        partition = int(rng(8, i // 4).permutation(32)[slot])
        burnin = 0 if kind == 'raw' else self.events['burnin_steps']
        for attempt in range(self.events['quota_attempts']):
            x, base = self.base(g, partition, width, H > 336)
            noise = x * g.normal(0, self.noise, x.shape)
            visible = g.permutation(width)[:C]
            starts = np.arange(burnin, len(x) - L - H + 1)
            if not len(starts):
                raise ValueError(f'No legal crop for {task} with burn-in {burnin}')
            row = dict(base=base, kind=kind, visible=visible.tolist(), slot=slot, bank_length=len(x))
            if kind == 'raw':
                y = x + noise
            else:
                identity = dict(validation=False, i=i, slot=slot, attempt=attempt)
                system = draw_system(dict(self.events, family=family), identity, x, range(width), 'train')
                r = advance_system(x, system, noise, global_hold=self.events['global_hold'],
                                   global_hold_identity=i * 32 + slot)
                y = r['observed']
                hit = visible_activity(r, system, noise, visible, self.events['shock_quiet_relative_tolerance'])
                if kind == 'active':
                    sums = np.r_[0, hit.cumsum()]
                    starts = starts[sums[starts + L + H] > sums[starts + L]]
                    if not len(starts):
                        continue
                row.update(system=system.system_id, family=system.family, attempt=attempt)
            start = int(g.choice(starts))
            row['start'] = start
            if kind != 'raw':
                row['visible_active'] = bool(hit[start + L:start + L + H].any())
            return torch.tensor(y[start:start + L + H, visible], dtype=torch.float32), row
        raise RuntimeError(f'No visible {family} event for {task}, microbatch {i}, slot {slot}')

    def batch(self, task, i, rank):
        L, C = task['L'], task['C']
        families = rng(5, i // 4).permutation(active_families(self.families, i // 4))
        active = str(families[2 * (i % 4) + rank])
        rows, values, times, features, targets = [], [], [], [], []
        for j, kind in enumerate(KINDS):
            slot = (i % 4) * 8 + rank * 4 + j
            x, row = self.episode(task, i, slot, kind, active if kind == 'active' else None)
            x[:L] = task_calendar.prepare_context(x[:L])
            t, f = task_calendar.calendar(task, rng(6, 0, i, slot))
            ids = rng(7, i, slot).choice(C, min(C, 8), replace=False).tolist()
            row['targets'] = ids
            rows.append(row)
            values.append(x)
            times.append(t)
            features.append(f)
            targets.append(ids)
        x, t, f = map(torch.stack, (values, times, features))
        inputs = ForecastInputs(x[:, :L], t[:, :L], t[:, L:], f[:, :L], f[:, L:])
        return EpisodeBatch(inputs, x[:, L:], torch.full((4,), L)), torch.tensor(targets), rows


class BenchmarkPlan(task_input.TaskInputPlan):
    """Reuse B's rank gather, task lineage and four-microbatch optimizer cursor."""
    def __init__(self, root, cfg, rank, gather):
        self.rank, self.gather = rank, gather
        self.start = self.completed = 0
        self.data = BenchmarkSamples(root, cfg)
        self.tasks = json.loads((root / 'tasks.json').read_text())
        counts = {key: len(rows) for key, rows in self.tasks.items()}
        if (counts != dict(time=98, gift=97, fev=100)
                or any(len({t['name'] for t in rows}) != len(rows) for rows in self.tasks.values())
                or any(t['C'] != 1 for t in self.tasks['gift'])):
            raise ValueError('Expected the 295 evaluation tasks with univariate GIFT')
        self.identity = dict(start_update=0, seed=20261216, task_counts=counts,
                             context96_fraction=.9, target_cap=8, prior=[16, 8, 8],
                             long_above_horizon=336, manifest=sha256_file(root / 'tasks.json'),
                             long_gp=sha256_file(root / 'train.npy'),
                             short_banks=[b.digest for b in self.data.banks.values()],
                             sampler=sha256_file(Path(__file__)),
                             base_sampler=sha256_file(Path(task_input.__file__)),
                             calendar=sha256_file(Path(task_calendar.__file__)))
        self.stream = schedule(self.tasks)

    def load_state_dict(self, state, update):
        self.completed = update
        if state != self.state_dict():
            raise ValueError('Benchmark stream, rank or optimizer cursor changed')
        self.stream = islice(schedule(self.tasks), 4 * update, None)

    def check_quota(self, update, batches):
        quota = super().check_quota(update, batches)
        used, families = set(), []
        for pair in batches:
            task = pair[0][0]['task']
            for local in pair:
                if tuple(row['kind'] for row in local) != KINDS:
                    raise RuntimeError('Incorrect per-rank mixture')
                families.append(local[-1]['family'])
                for row in local:
                    keys = sources(row['base'])
                    if used.intersection(keys) or task != row['task']:
                        raise RuntimeError('Repeated base trajectory or inconsistent task across ranks')
                    used.update(keys)
        if Counter(families) != Counter(active_families(self.data.families, update)):
            raise RuntimeError('Active family quota mismatch')
        return quota
