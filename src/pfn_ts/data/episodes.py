"""Half-open split intervals. Origin o is the FIRST unobserved row.
Context = [o-L,o), target = [o,o+H). Targets never cross their split.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo
import hashlib
import warnings
import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import Dataset
from .calendar import running_calendar_features
from .continuous_calendar import calendar_phases, assemble14, _timestamps


def _calendar_timestamps(values, timezone=None):
    # Pandas 2.x returns object dtype for DST strings with differing offsets.
    # A named zone is necessary to retain their intended local calendar clock.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='.*mixed time zones.*', category=FutureWarning)
        try:
            times = pd.to_datetime(values, errors='raise')
        except pd.errors.OutOfBoundsDatetime:
            # The ordinary vector parser defaults to nanoseconds (1677..2262).
            # Preserve real dates outside that range using the calendar helper's
            # validated microsecond representation, rather than inventing dates.
            # IANA rules must also remain meaningful beyond pytz's last
            # compiled transition; ZoneInfo applies its recurring future rules.
            if timezone is not None:
                timezone = ZoneInfo(timezone)
            parsed = [pd.Timestamp(value) for value in values]
            aware = [value.tzinfo is not None for value in parsed]
            if any(aware) and not all(aware):
                raise ValueError('Do not mix timezone-aware and naive timestamps')
            if timezone is not None and all(aware):
                parsed = [value.tz_convert(timezone) for value in parsed]
            try:
                dates = _timestamps(parsed)
            except ValueError as exc:
                if timezone is None and 'consistent timezone' in str(exc):
                    raise ValueError('Mixed timestamp offsets require data.calendar_timezone') from exc
                raise
            times = pd.Series(dates, index=values.index, name=values.name)
    if not pd.api.types.is_datetime64_any_dtype(times.dtype):
        if timezone is None:
            raise ValueError('Mixed timestamp offsets require data.calendar_timezone')
        parsed = [pd.Timestamp(value) for value in values]
        if any(value.tzinfo is None for value in parsed):
            raise ValueError('Do not mix timezone-aware and naive timestamps')
        return pd.to_datetime(values, errors='raise', utc=True).dt.tz_convert(timezone)
    if timezone is not None:
        if times.dt.tz is None:
            return times.dt.tz_localize(timezone, ambiguous='raise', nonexistent='raise')
        return times.dt.tz_convert(timezone)
    return times


@dataclass(frozen=True)
class ForecastInputs:
    z_context: Tensor       # [B,L,C], raw units
    t_context: Tensor      # [B,L], elapsed hours
    t_query: Tensor        # [B,H], known timestamps only
    time_features_context: Tensor | None = None  # [B,L,D_time], known timestamp metadata
    time_features_query: Tensor | None = None    # [B,H,D_time], known timestamp metadata

    def to(self, device):
        return ForecastInputs(*(None if x is None else x.to(device) for x in (
            self.z_context, self.t_context, self.t_query,
            self.time_features_context, self.time_features_query)))


@dataclass(frozen=True)
class EpisodeBatch:
    inputs: ForecastInputs
    target: Tensor         # [B,H,C], ONLY trainer/loss/evaluator consumes this
    origins: Tensor

    def to(self, device):
        return EpisodeBatch(self.inputs.to(device), self.target.to(device), self.origins.to(device))


@dataclass
class SeriesTable:
    values: Tensor
    hours: Tensor
    columns: list[str]
    timestamps: list[str]
    train_mean: Tensor
    train_std: Tensor
    file_sha256: str
    cfg: dict
    time_features: Tensor | None = None
    time_feature_mode: str = 'continuous_calendar14'

    @classmethod
    def read(cls, cfg: dict, *, time_feature_mode='continuous_calendar14'):
        if time_feature_mode not in ('relative', 'running_calendar', 'continuous_calendar14'):
            raise ValueError('Unknown time feature mode')
        path = Path(cfg['csv_path'])
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run python scripts/download_data.py first.")
        frame = pd.read_csv(path)
        columns = cfg['columns']
        missing = set(['date', *columns]) - set(frame.columns)
        if missing:
            raise ValueError(f"Missing ETTh1 columns: {sorted(missing)}")
        times = _calendar_timestamps(frame['date'], cfg.get('calendar_timezone'))
        if times.duplicated().any() or not times.is_monotonic_increasing:
            raise ValueError('Timestamps must be unique and strictly increasing')
        if len(frame) < cfg['test_end']:
            raise ValueError('CSV is shorter than the requested split boundaries')
        # Rows after test_end do not participate in this protocol.
        vals = frame.loc[:cfg['test_end']-1, columns].to_numpy(dtype=np.float32)
        if not np.isfinite(vals).all():
            raise ValueError('First prototype expects finite values; do not fill using future data')
        values = torch.from_numpy(vals.copy())
        ts = times.iloc[:cfg['test_end']]
        hours = torch.tensor((ts-ts.iloc[0]).dt.total_seconds().to_numpy()/3600, dtype=torch.float64)
        if cfg['require_hourly'] and not torch.allclose(hours[1:]-hours[:-1], torch.ones_like(hours[1:])):
            raise ValueError('ETTh1 protocol requires hourly intervals')
        tr = values[:cfg['train_end']].double()
        # Benchmark metric scaling only. Input normalization is separate and context-local.
        mean = tr.mean(0).float()
        std = tr.std(0, correction=0).clamp_min(1e-6).float()
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        time_features = (calendar_phases(ts) if time_feature_mode == 'continuous_calendar14'
                         else running_calendar_features(ts, elapsed_hours=hours))
        return cls(values, hours, columns, [str(t) for t in ts], mean, std, sha, cfg,
                   time_features, time_feature_mode)

    def interval(self, split: str) -> tuple[int,int]:
        c = self.cfg
        bounds = {'train':(0,c['train_end']), 'val':(c['train_end'],c['val_end']),
                  'test':(c['val_end'],c['test_end'])}
        if split not in bounds:
            raise ValueError(f'Unknown split {split}')
        return bounds[split]

    def manifest(self) -> dict:
        return {'file_sha256':self.file_sha256, 'columns':self.columns,
                'interval_convention':'zero-based half-open; origin=first query',
                'splits':{s:list(self.interval(s)) for s in ['train','val','test']},
                'train_metric_mean':self.train_mean.tolist(), 'train_metric_std':self.train_std.tolist(),
                'test_targets_used_for_optimization':False}


class EpisodeDataset(Dataset):
    def __init__(self, table: SeriesTable, split: str, stride: int = 1,
                 lookback: int | None = None, horizon: int | None = None):
        self.table, self.split = table, split
        self.L = lookback or table.cfg['lookback']
        self.H = horizon or table.cfg['horizon']
        lo,hi = table.interval(split)
        first = max(self.L, lo)
        if not table.cfg['allow_context_before_split']:
            first = lo+self.L
        last = hi-self.H
        self.origins = list(range(first,last+1,stride))
        if not self.origins:
            raise ValueError(f'No episodes: {split}, L={self.L}, H={self.H}')
        for o in self.origins:
            if not (o-self.L >= 0 and lo <= o and o+self.H <= hi):
                raise AssertionError('Split invariant violated')
        if split == 'train' and self.origins[-1]+self.H > table.cfg['train_end']:
            raise AssertionError('Training target leakage')

    def __len__(self): return len(self.origins)

    def __getitem__(self, idx):
        o = self.origins[idx]
        time_features = self.table.time_features
        if time_features is not None:
            time_features = time_features[o-self.L:o+self.H]
            if self.table.time_feature_mode == 'continuous_calendar14':
                # Only calendar phases are global. Both running coordinates are
                # normalized against this episode's observed and query timeline.
                time_features = assemble14(time_features, self.table.hours[o-self.L:o],
                                           self.table.hours[o:o+self.H])
        # Copies avoid any upstream in-place operation modifying the data table.
        inp = ForecastInputs(self.table.values[o-self.L:o].clone(),
                             self.table.hours[o-self.L:o].clone(),
                             self.table.hours[o:o+self.H].clone(),
                             None if time_features is None else time_features[:self.L].clone(),
                             None if time_features is None else time_features[self.L:].clone())
        return EpisodeBatch(inp, self.table.values[o:o+self.H].clone(), torch.tensor(o))


def collate_episodes(items: list[EpisodeBatch]) -> EpisodeBatch:
    def stack_optional(name):
        values = [getattr(b.inputs, name) for b in items]
        if all(value is None for value in values):
            return None
        if any(value is None for value in values):
            raise ValueError(f'Cannot mix episodes with and without {name}')
        return torch.stack(values)

    return EpisodeBatch(ForecastInputs(
        torch.stack([b.inputs.z_context for b in items]),
        torch.stack([b.inputs.t_context for b in items]),
        torch.stack([b.inputs.t_query for b in items]),
        stack_optional('time_features_context'), stack_optional('time_features_query')),
        torch.stack([b.target for b in items]), torch.stack([b.origins for b in items]))
