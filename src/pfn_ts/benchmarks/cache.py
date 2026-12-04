"""Persistent exact-input forecast cache for long, interruptible evaluations."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3
import zlib

import numpy as np
import pandas as pd


class CachedForecaster:
    """Cache deterministic forecasts without using forecast labels as inputs.

    The complete observed history, forecast timestamps, frequency, and horizon
    are hashed; outputs retain their original dtype and exact bytes. The model
    metadata must match the existing cache before any prediction is reused.
    """
    def __init__(self, forecaster, path):
        self.forecaster = forecaster
        self.metadata = forecaster.metadata
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, timeout=60)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('CREATE TABLE IF NOT EXISTS metadata (id INTEGER PRIMARY KEY, value TEXT NOT NULL)')
        self.db.execute('CREATE TABLE IF NOT EXISTS forecasts (key TEXT PRIMARY KEY, dtype TEXT NOT NULL, shape TEXT NOT NULL, value BLOB NOT NULL)')
        identity = json.dumps(self.metadata, sort_keys=True, ensure_ascii=False, default=str)
        saved = self.db.execute('SELECT value FROM metadata WHERE id=1').fetchone()
        if saved and saved[0] != identity:
            raise ValueError(f'Model metadata differs from existing cache: {self.path}')
        if not saved:
            self.db.execute('INSERT INTO metadata (id,value) VALUES (1,?)', (identity,))
            self.db.commit()
        self.cache_hits = 0
        self.cache_misses = 0
        self.all_missing_context_channels_seen = 0
        self._pending = 0

    def predict(self, history, prediction_length, freq=None, *, timestamps=None, start=None):
        h = hashlib.sha256()
        history_array = np.ascontiguousarray(np.asarray(history, dtype=np.float32))
        selected = history_array[-int(self.metadata.get('context_length_max', len(history_array))):]
        if selected.ndim == 1:
            selected = selected[:, None]
        self.all_missing_context_channels_seen += int(np.isnan(selected).all(axis=0).sum())
        h.update(str(history_array.shape).encode())
        h.update(history_array.tobytes())
        h.update(json.dumps([int(prediction_length), str(freq), str(start)], ensure_ascii=False).encode())
        if timestamps is not None:
            dates = pd.DatetimeIndex(timestamps)
            h.update(str(dates.dtype).encode())
            h.update(dates.asi8.tobytes())
        key = h.hexdigest()
        cached = self.db.execute('SELECT dtype, shape, value FROM forecasts WHERE key=?', (key,)).fetchone()
        if cached:
            self.cache_hits += 1
            return np.frombuffer(zlib.decompress(cached[2]), dtype=np.dtype(cached[0])).reshape(json.loads(cached[1])).copy()
        result = np.ascontiguousarray(self.forecaster.predict(history, prediction_length, freq=freq,
                                                              timestamps=timestamps, start=start))
        if result.ndim != 2 or not np.isfinite(result).all():
            raise ValueError('Refusing to cache nonfinite or malformed prediction')
        self.db.execute('INSERT INTO forecasts (key,dtype,shape,value) VALUES (?,?,?,?)',
                        (key, result.dtype.str, json.dumps(result.shape), zlib.compress(result.tobytes())))
        self.cache_misses += 1
        self._pending += 1
        if self.cache_misses % 256 == 0:
            print(f'forecast cache: {self.cache_misses} new, {self.cache_hits} reused', flush=True)
        if self._pending >= 16:
            self.db.commit()
            self._pending = 0
        return result

    def verify_unchanged(self):
        self.db.commit()
        self._pending = 0
        return self.forecaster.verify_unchanged()

    def close(self):
        self.db.commit()
        self.db.close()
