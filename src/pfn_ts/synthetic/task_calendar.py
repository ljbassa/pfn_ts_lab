"""Synthetic dates and context preparation for the benchmark-shaped stream."""
import warnings

import numpy as np
import pandas as pd
import torch

from ..benchmarks.predictor import _calendar_metadata, _prepare_history, _time_data

_FIRST = pd.Timestamp('2000-01-01')
_SPAN_SECONDS = int((pd.Timestamp('2036-01-01') - _FIRST).total_seconds())


def prepare_context(context):
    """Apply the full benchmark's gap policy before model.make_features."""
    return torch.from_numpy(_prepare_history(context.numpy(), len(context), all_missing='zero'))


def calendar(task, g):
    """Use the evaluation adapter with a synthetic origin on the task's time grid."""
    length, horizon, freq = task['L'], task['H'], task['freq']
    start = _FIRST + pd.Timedelta(seconds=int(g.integers(_SPAN_SECONDS)))
    # TIME and GIFT use legacy GluonTS period aliases such as H, 15T and A-DEC.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FutureWarning)
        offset = pd.tseries.frequencies.to_offset(freq)
        start = start.floor(offset) if isinstance(offset, pd.offsets.Tick) else start.normalize()
        if task['suite'] == 'fev':
            timestamps = pd.date_range(start, periods=length + horizon, freq=offset)
            start = None
        else:
            timestamps = None
            start = pd.Period(start, freq=freq)
        tc, tq, dates, hours = _time_data(length, length, horizon, freq, start, timestamps)
    fc, fq = _calendar_metadata('continuous_calendar14', dates, length, length, hours)
    return torch.from_numpy(np.concatenate((tc, tq))), torch.cat((fc[0], fq[0]))
