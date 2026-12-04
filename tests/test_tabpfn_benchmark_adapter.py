import numpy as np
import pandas as pd
import pytest
from pfn_ts.benchmarks.tabpfn_predictor import TabPFNTSForecaster
from pfn_ts.benchmarks.tabpfn_calendar_features import build_ts_features

class CaptureBackend:
    def __init__(self): self.calls = []
    def predict(self, x, y, q):
        self.calls.append((x.copy(), y.copy(), q.copy()))
        return np.full(len(q), y[-1])

def test_context_truncation_missing_and_future_alignment():
    f = TabPFNTSForecaster.__new__(TabPFNTSForecaster)
    f.context_length = 96
    f.all_missing = 'reject'
    f.backend = CaptureBackend()
    f._initial_digest = 'no-model-required-for-test'
    f.calls = 0
    values = np.arange(120, dtype=float)
    values[24:26] = np.nan
    actual = f.predict(values[:, None], 3, freq='D', start=pd.Period('2020-01-01', freq='D'))
    x, y, q = f.backend.calls[0]
    assert len(y) == 96 and len(q) == 3
    assert y[:3].tolist() == [26, 26, 26]
    assert actual[:, 0].tolist() == [119, 119, 119]
    assert x[0, 0] == 0 and q[-1, 0] == 98

def test_calendar_months_and_exact_original_features_on_regular_grid():
    import os
    import sys
    if not os.environ.get('PFN_TS_TABPFN_SOURCE'):
        pytest.skip('set PFN_TS_TABPFN_SOURCE to test against the external original')
    sys.path.insert(0, os.environ['PFN_TS_TABPFN_SOURCE'])
    from pfn_bench.ts_features import build_ts_features as original_features
    values = np.arange(96, dtype=float)
    weekly = pd.date_range('2020-01-05', periods=109, freq='W')
    x, q, _ = build_ts_features(values, weekly, 13)
    ox, oq, _ = original_features(values, weekly, 13)
    np.testing.assert_array_equal(x, ox)
    np.testing.assert_array_equal(q, oq)
    monthly = pd.date_range('2010-01-01', periods=109, freq='MS')
    x, q, _ = build_ts_features(values, monthly, 13)
    assert x.shape == (96, 28) and q.shape == (13, 28)
    with pytest.raises(ValueError):
        build_ts_features(values, monthly[::-1], 13)
