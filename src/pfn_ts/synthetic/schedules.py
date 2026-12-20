"""Cosine decay indexed by completed optimizer updates, with fixed endpoints."""
from copy import deepcopy
from dataclasses import dataclass, asdict
import math


class UpdateCosineScheduler:
    """Set the LR for the next update; never restart/stretch on budget extension.

    At ``start_update`` completed updates LR equals base_lr; at ``end_update``
    it equals min_lr. Values outside that interval are clamped. No microbatch,
    validation, or wall-clock operation advances this schedule.
    """

    def __init__(self, optimizer, *, base_lrs, start_update, end_update, min_lr,
                 last_update=0):
        self.optimizer = optimizer
        self.base_lrs = list(base_lrs)
        self.start_update = start_update
        self.end_update = end_update
        self.min_lr = min_lr
        if (type(start_update) is not int or type(end_update) is not int or
                start_update < 0 or end_update <= start_update):
            raise ValueError('Cosine requires 0 <= start_update < end_update')
        if (len(self.base_lrs) != len(optimizer.param_groups) or not self.base_lrs or
                not math.isfinite(min_lr) or min_lr < 0 or
                any(not math.isfinite(lr) or lr <= 0 or min_lr > lr for lr in self.base_lrs)):
            raise ValueError('Cosine requires finite 0 <= min_lr <= each positive base LR')
        self._set_update(last_update)

    def rates_at(self, update):
        if type(update) is not int or update < 0:
            raise ValueError('Completed optimizer updates must be a nonnegative integer')
        progress = min(1.0, max(0.0, (update - self.start_update) /
                                (self.end_update - self.start_update)))
        factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        return [self.min_lr + (lr - self.min_lr) * factor for lr in self.base_lrs]

    def _set_update(self, global_update):
        rates = self.rates_at(global_update)
        for group, lr in zip(self.optimizer.param_groups, rates):
            group['lr'] = lr
        self.last_update = global_update

    def step(self, global_update):
        self._set_update(global_update)

    def state_dict(self):
        return dict(name='cosine', base_lrs=list(self.base_lrs),
                    start_update=self.start_update, end_update=self.end_update,
                    min_lr=self.min_lr, last_update=self.last_update)

    def load_state_dict(self, state):
        expected = self.state_dict()
        for key in ('name', 'base_lrs', 'start_update', 'end_update', 'min_lr'):
            if state.get(key) != expected[key]:
                raise ValueError(f'Checkpoint cosine schedule changed: {key}')
        # Do not call step(): restoring a boundary must also work after step fails.
        self._set_update(state['last_update'])


def restore_scheduler(optimizer, training, global_update, *, state=None, starting=False):
    """Restore an existing schedule or explicitly initialize a new decay stage."""
    cfg = training.get('scheduler', {'name': 'none'})
    if cfg['name'] == 'none':
        if state is not None:
            raise ValueError('Constant LR configuration has a saved scheduler')
        return None
    if cfg['name'] != 'cosine':
        raise ValueError(f'Unknown scheduler: {cfg["name"]}')
    if not starting and state is None:
        raise ValueError('Cosine resume requires saved scheduler state')
    if state is not None and state.get('last_update') != global_update:
        raise ValueError('Scheduler update does not match checkpoint global_update')
    previous_rates = [group['lr'] for group in optimizer.param_groups]
    scheduler = UpdateCosineScheduler(
        optimizer, base_lrs=[group.get('initial_lr', training['lr']) for group in optimizer.param_groups],
        start_update=cfg['start_update'], end_update=cfg['end_update'],
        min_lr=cfg['min_lr'], last_update=global_update)
    if state is not None:
        scheduler.load_state_dict(deepcopy(state))
        if any(not math.isclose(old, group['lr'], rel_tol=1e-12, abs_tol=0.0)
               for old, group in zip(previous_rates, optimizer.param_groups)):
            raise ValueError('Checkpoint optimizer LR does not match its cosine schedule')
    return scheduler


@dataclass(frozen=True)
class WarmupCosine:
    start_update: int
    peak_update: int
    end_update: int
    min_lr: float
    peak_lr: float

    def __post_init__(self):
        if (not 0 <= self.start_update < self.peak_update < self.end_update
                or not 0 < self.min_lr <= self.peak_lr < math.inf):
            raise ValueError('Invalid group warmup/cosine endpoints')

    def rate(self, update):
        if update <= self.peak_update:
            fraction = max(0, update - self.start_update) / (self.peak_update - self.start_update)
        else:
            progress = min(1, (update - self.peak_update) / (self.end_update - self.peak_update))
            fraction = (1 + math.cos(math.pi * progress)) / 2
        return self.min_lr + (self.peak_lr - self.min_lr) * fraction


class GroupWarmupCosineScheduler:
    """Indexed by completed updates, including when a new group is added."""

    def __init__(self, optimizer, schedules, update, saved=None):
        self.optimizer = optimizer
        self.schedules = schedules
        previous = [group['lr'] for group in optimizer.param_groups]
        self.step(update)
        if saved is not None and (saved != self.state_dict() or previous != [
                group['lr'] for group in optimizer.param_groups]):
            raise ValueError('Checkpoint optimizer/scheduler groups or learning rates changed')

    def step(self, update):
        self.last_update = update
        for group in self.optimizer.param_groups:
            group['lr'] = self.schedules[group['name']].rate(update)

    def state_dict(self):
        return dict(name='group_warmup_cosine', last_update=self.last_update,
                    groups={name: asdict(schedule) for name, schedule in self.schedules.items()},
                    active_groups=[group['name'] for group in self.optimizer.param_groups])
