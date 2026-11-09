"""ETT station-aware registry. Timestamps remain in real HOURS, including ETTm."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from copy import deepcopy
import hashlib
import json
import subprocess
import urllib.request
import numpy as np
import pandas as pd
import torch
from ..data.episodes import SeriesTable, EpisodeDataset
from ..engine.repro import atomic_json

COLUMNS = ['HUFL', 'HULL', 'MUFL', 'MULL', 'LUFL', 'LULL', 'OT']
REPOSITORY = 'https://github.com/zhouhaoyi/ETDataset.git'

@dataclass(frozen=True)
class ETTSpec:
    name: str
    station: str
    step_hours: float
    train_end: int
    val_end: int
    test_end: int

SPECS = {
    n: ETTSpec(n, 'station' + n[-1], dt, 8640*k, 11520*k, 14400*k)
    for n, dt, k in [('ETTh1', 1., 1), ('ETTh2', 1., 1),
                     ('ETTm1', .25, 4), ('ETTm2', .25, 4)]
}

def data_config(name, root='assets/data', lookback=96, horizon=96):
    s = SPECS[name]
    if lookback < 2 or horizon < 1 or lookback+horizon > s.train_end:
        raise ValueError('Invalid history/horizon or no train episode fits')
    return dict(csv_path=str(Path(root)/f'{name}.csv'), columns=list(COLUMNS),
                train_end=s.train_end, val_end=s.val_end, test_end=s.test_end,
                lookback=int(lookback), horizon=int(horizon), require_hourly=s.step_hours == 1,
                allow_context_before_split=True)

def read_table(name, root='assets/data', lookback=96, horizon=96, *,
               time_feature_mode='continuous_calendar14', calendar_timezone=None):
    cfg = data_config(name, root, lookback, horizon)
    if calendar_timezone is not None:
        cfg['calendar_timezone'] = calendar_timezone
    table = SeriesTable.read(cfg, time_feature_mode=time_feature_mode)
    dt = table.hours[1:] - table.hours[:-1]
    if not torch.allclose(dt, torch.full_like(dt, SPECS[name].step_hours)):
        raise ValueError(f'{name}: expected intervals of {SPECS[name].step_hours} hours')
    return table

def verify_old_source(manifest, cfg, root_override=None):
    """Preserve v1 checkpoint data-integrity checks; NOT a target hash bypass."""
    cfg = deepcopy(cfg)
    if root_override is not None:
        cfg['csv_path'] = str(Path(root_override)/Path(cfg['csv_path']).name)
    table = SeriesTable.read(cfg, time_feature_mode='relative')
    now = table.manifest()
    for key in ['file_sha256', 'columns', 'splits', 'train_metric_mean', 'train_metric_std']:
        if manifest.get(key) != now.get(key):
            raise RuntimeError(f'Source data verification failed: {cfg["csv_path"]}: {key}')
    return table

def train_pool(table, fraction=1.0):
    """Prefix fraction is a data-duration intervention, NOT independent sample count."""
    if not 0 < fraction <= 1:
        raise ValueError('train_fraction must be in (0,1]')
    last = int(table.cfg['train_end'] * fraction)
    ds = EpisodeDataset(table, 'train', stride=1)
    indices = [i for i, o in enumerate(ds.origins) if o + ds.H <= last]
    if not indices:
        raise ValueError('No training episodes fit in the chosen prefix')
    # No out-of-prefix values affect the training loss weights.
    std = table.values[:last].double().std(0, correction=0).clamp_min(1e-6).float()
    return ds, torch.tensor(indices), std, last

def stratified_origins(ds, max_origins):
    """Fixed, spread-out origins; no fixed-midnight-only validation subsample."""
    if max_origins is None or max_origins <= 0 or max_origins >= len(ds):
        return ds
    idx = np.rint(np.linspace(0, len(ds)-1, int(max_origins))).astype(int)
    ds.origins = [ds.origins[i] for i in np.unique(idx)]
    return ds

def provenance(sources, target):
    sources = list(sources)
    if target in sources:
        return 'in_domain_future', False
    source_stations = {SPECS[n].station for n in sources if n in SPECS}
    unseen = SPECS[target].station not in source_stations
    return ('unseen_station' if unseen else 'same_station_cross_resolution'), unseen

def _validate_csv(path, name):
    f = pd.read_csv(path)
    if list(f.columns) != ['date', *COLUMNS] or len(f) < SPECS[name].test_end:
        raise ValueError(f'{name}: invalid columns or insufficient rows')
    t = pd.to_datetime(f['date'], errors='raise')
    if not t.is_monotonic_increasing or t.duplicated().any():
        raise ValueError(f'{name}: invalid timestamp order')
    if not np.allclose(np.diff(t.astype('int64'))/3.6e12, SPECS[name].step_hours):
        raise ValueError(f'{name}: wrong sampling interval')
    if not np.isfinite(f[COLUMNS].to_numpy()).all():
        raise ValueError(f'{name}: non-finite data')
    return len(f)

def prepare(names, root='assets/data', revision=None):
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in names:
        path = root/f'{name}.csv'; lock = path.with_suffix('.source.json')
        if path.exists():
            if not lock.exists():
                raise FileExistsError(f'{path} has no .source.json. Use the original downloader or a NEW data directory; not overwriting.')
            meta = json.loads(lock.read_text())
            if hashlib.sha256(path.read_bytes()).hexdigest() != meta['sha256']:
                raise RuntimeError(f'Checksum mismatch: {path}')
            results[name] = {**meta, 'rows': _validate_csv(path, name)}
            print(f'Verified existing {path}', flush=True)
            continue
        if revision is None:
            text = subprocess.check_output(['git','ls-remote',REPOSITORY,'refs/heads/main'],
                                           text=True, timeout=60)
            revision = text.split()[0]
        if len(revision) != 40 or any(c not in '0123456789abcdef' for c in revision.lower()):
            raise ValueError('Use a full 40-character Git revision')
        url = f'https://raw.githubusercontent.com/zhouhaoyi/ETDataset/{revision}/ETT-small/{name}.csv'
        tmp = path.with_suffix('.csv.part')
        try:
            req = urllib.request.Request(url, headers={'User-Agent':'pfn-ts-ett-extension/1'})
            with urllib.request.urlopen(req, timeout=120) as r, tmp.open('wb') as f:
                while chunk := r.read(1024*1024): f.write(chunk)
            rows = _validate_csv(tmp, name)
            meta = dict(repository=REPOSITORY, revision=revision, url=url, rows=rows,
                        sha256=hashlib.sha256(tmp.read_bytes()).hexdigest(),
                        station=SPECS[name].station, step_hours=SPECS[name].step_hours)
            tmp.replace(path); atomic_json(lock, meta); results[name] = meta
            print(f'Downloaded {path}: {rows} rows', flush=True)
        finally:
            if tmp.exists(): tmp.unlink()
    # Report shared origin, not independent dataset count. No numerical relationship assumed.
    atomic_json(root/'ett_extension_sources.json', results)
    return results
