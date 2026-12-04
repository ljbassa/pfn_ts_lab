"""Past-only temporal features matching TabPFN-TS 1.0.4's default algorithms.

This is a small independent implementation, not the upstream package.  The
reference is the Apache-2.0 TabPFN-TS 1.0.4 distribution, specifically
``features/basic_features.py`` and ``features/auto_features.py``:
https://pypi.org/project/tabpfn-time-series/1.0.4/
https://github.com/PriorLabs/tabpfn-time-series

Two easily overlooked implementation details are deliberately preserved:
calendar embeddings divide a zero-based calendar index by ``period - 1``;
automatic seasonality multiplies by a Hann window and pads on the right.
The latter follows the released code, not the slightly different pseudocode
in arXiv:2501.02945 Appendix A.2.  Calendar index semantics match GluonTS:
https://ts.gluon.ai/stable/_modules/gluonts/time_feature/_base.html

Only NumPy, pandas, and SciPy are needed.  No future target values can be
supplied to the feature builder.  Dates, including future dates, are known
covariates.  Missing / nonfinite observed targets are rejected rather than
silently compressing the temporal axis.
"""

from __future__ import annotations

from numbers import Integral
from typing import Any

import numpy as np
import pandas as pd
from scipy import fft
from scipy.signal import detrend, find_peaks


UPSTREAM_FEATURE_VERSION = "tabpfn-time-series==1.0.4"
UPSTREAM_WHEEL_SHA256 = (
    "535541c5004812286f709af9e43db5d1d1872bf9ea7d465ba3497f88b7317144"
)


def _detect_seasonality(
    observed: np.ndarray, top_k: int
) -> list[tuple[float, float]]:
    """Return period / magnitude pairs under the released default settings.

Selection is top-k *before* rounded-period deduplication.  Consequently fewer
than k unique periods may remain.  If no spectral peaks pass the 5% relative
height filter, the upstream fallback considers all FFT bins.  In particular,
this preserves its tie behavior for flat spectra; there is no data-dependent
threshold or model selection beyond the reference algorithm.
    """
    if top_k == 0:
        return []
    length = len(observed)
    windowed = detrend(observed, type="linear") * np.hanning(length)
    magnitudes = np.abs(fft.rfft(windowed, n=2 * length))
    magnitudes[0] = 0.0
    candidates, _ = find_peaks(magnitudes, height=0.05 * magnitudes.max())
    if candidates.size == 0:
        candidates = np.arange(magnitudes.size)
    chosen = candidates[np.argsort(magnitudes[candidates])[::-1][:top_k]]

    frequencies = np.fft.rfftfreq(2 * length, d=1.0)
    periods = np.zeros_like(frequencies)
    np.divide(1.0, frequencies, out=periods, where=frequencies > 0)
    rounded = np.round(periods[chosen])
    valid = rounded != 0
    rounded, chosen = rounded[valid], chosen[valid]
    unique_positions = np.unique(rounded, return_index=True)[1]
    pairs = [
        (float(rounded[i]), float(magnitudes[chosen[i]]))
        for i in unique_positions
    ]
    return sorted(pairs, key=lambda pair: pair[1], reverse=True)


def build_ts_features(
    observed: np.ndarray,
    dates: pd.DatetimeIndex,
    horizon: int,
    top_k: int = 5,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build one channel's context and future temporal feature matrices.

    Parameters
    ----------
    observed:
        One finite 1-D channel, with exactly the requested lookback L.  This
        function never receives future targets, other windows, or a data set.
    dates:
        A regular, strictly increasing ``DatetimeIndex`` of length L + H.
        For ETTh this is hourly.  Calendar indices use the supplied timezone;
        the official ETTh files use timezone-naive timestamps.
    horizon:
        Positive H, usually 96 in this benchmark.
    top_k:
        Number of ranked seasonal sin/cos pairs.  Five matches the upstream
        default; zero is an explicit optional no-ASF ablation.

    Returns
    -------
    train, future, audit:
        Float64 arrays of shape (L, 18 + 2*k) and (H, 18 + 2*k).  The audit
        records names, discovered periods, exact source version, and defaults.
        Missing seasonal ranks contain zeros so channels share a fixed schema.

    Notes
    -----
    For the MV reconstruction, each channel gets its own period discoveries
    in shared rank columns.  arXiv:2604.08400 does not spell out how automatic
    seasonal features are shared across channels, so that is an explicit
    implementation decision, not a claim to reproduce unpublished MV code.
    """
    if not isinstance(horizon, Integral) or isinstance(horizon, bool) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if not isinstance(top_k, Integral) or isinstance(top_k, bool) or top_k < 0:
        raise ValueError("top_k must be a nonnegative integer")
    values = np.asarray(observed, dtype=np.float64)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("observed must be a 1-D array with at least two values")
    if not np.isfinite(values).all():
        raise ValueError("observed must contain only finite values")
    if not isinstance(dates, pd.DatetimeIndex):
        raise TypeError("dates must be a pandas.DatetimeIndex")
    if len(dates) != values.size + horizon:
        raise ValueError("dates must contain exactly len(observed) + horizon timestamps")
    if dates.hasnans:
        raise ValueError("dates must not contain NaT")
    spacings = np.diff(dates.asi8)
    if np.any(spacings <= 0):
        raise ValueError("dates must be strictly increasing")

    running_index = np.arange(len(dates), dtype=np.float64)
    arrays = [running_index, dates.year.to_numpy(dtype=np.float64)]
    names = ["running_index", "year"]
    # All indices are zero based.  ISO week 53 and leap day behavior is kept,
    # including the upstream's fixed natural period constants.
    calendar = (
        ("second_of_minute", dates.second, 60.0),
        ("minute_of_hour", dates.minute, 60.0),
        ("hour_of_day", dates.hour, 24.0),
        ("day_of_week", dates.dayofweek, 7.0),
        ("day_of_month", dates.day - 1, 30.5),
        ("day_of_year", dates.dayofyear - 1, 365.0),
        ("week_of_year", dates.isocalendar().week - 1, 52.0),
        ("month_of_year", dates.month - 1, 12.0),
    )
    for name, index, period in calendar:
        phase = 2 * np.pi * np.asarray(index, dtype=np.int32) / (period - 1)
        arrays.extend((np.sin(phase), np.cos(phase)))
        names.extend((f"{name}_sin", f"{name}_cos"))

    seasonal = _detect_seasonality(values, int(top_k))
    for rank in range(int(top_k)):
        if rank < len(seasonal):
            phase = 2 * np.pi * running_index / seasonal[rank][0]
            arrays.extend((np.sin(phase), np.cos(phase)))
        else:
            arrays.extend((np.zeros(len(dates)), np.zeros(len(dates))))
        names.extend((f"asf_{rank}_sin", f"asf_{rank}_cos"))

    matrix = np.column_stack(arrays)
    audit: dict[str, Any] = {
        "feature_source": UPSTREAM_FEATURE_VERSION,
        "feature_source_wheel_sha256": UPSTREAM_WHEEL_SHA256,
        "implementation": "independent_numpy_pandas_scipy_reimplementation",
        "feature_names": names,
        "n_features": len(names),
        "context_length": int(values.size),
        "horizon": int(horizon),
        "top_k": int(top_k),
        "seasonal_periods": [period for period, _ in seasonal],
        "seasonal_magnitudes": [magnitude for _, magnitude in seasonal],
        "seasonality_fitted_on": "observed_context_only",
        "calendar_denominator": "natural_period_minus_one_as_in_upstream_1.0.4",
        "calendar_natural_periods": {name: period for name, _, period in calendar},
        "spectral_defaults": {
            "detrend": "linear",
            "window": "numpy.hanning_multiplication",
            "zero_padding": "right_to_2L",
            "peak_min_relative_height": 0.05,
            "round_periods": True,
            "top_k_before_deduplication": True,
            "missing_rank_columns": "zeros",
        },
    }
    return matrix[: values.size].copy(), matrix[values.size :].copy(), audit
