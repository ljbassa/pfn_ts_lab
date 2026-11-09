"""One unchanged forecasting path across calendar and irregular resolutions."""
import math

import pandas as pd
import pytest
import torch

from pfn_ts.data.continuous_calendar import calendar_phases, continuous_calendar_features
from pfn_ts.data.episodes import ForecastInputs
from pfn_ts.model import TemporalPFN


@pytest.mark.parametrize('frequency', ['min', 'h', 'D', 'W-MON', 'MS', 'YS'])
def test_all_frequencies_use_the_same_fourteen_column_frontend(cfg, frequency):
    cfg['module']['time_feature_mode'] = 'continuous_calendar14'
    length, horizon = cfg['data']['lookback'], cfg['data']['horizon']
    dates = pd.date_range('2000-01-01', periods=length+horizon, freq=frequency)
    metadata = continuous_calendar_features(dates[:length], dates[length:])[None]
    elapsed = torch.tensor((dates-dates[0]).total_seconds().to_numpy(), dtype=torch.float64)[None]
    inputs = ForecastInputs(torch.randn(1, length, 3), elapsed[:, :length], elapsed[:, length:],
                           metadata[:, :length], metadata[:, length:])
    model = TemporalPFN(cfg).eval()
    with torch.no_grad():
        table, _, _ = model.make_features(inputs)
        prediction = model(inputs)
    actual = torch.cat([table.x_context, table.x_query], 1)
    assert actual.shape[-1] == 14 + 3*cfg['module']['features_per_variable']
    assert metadata.shape[-1] == 14
    assert torch.equal(actual[..., :14], metadata)
    assert torch.equal(metadata[0, :, 2:], calendar_phases(dates))
    assert torch.isfinite(prediction).all() and prediction.shape == (1, horizon, 3)
    if frequency in ('min', 'h', 'D', 'W-MON'):
        torch.testing.assert_close(metadata[..., 0], metadata[..., 1])
    else:
        # Month/year calendar spacing is regular in labels but varies in seconds.
        expected = 2*elapsed[0]/elapsed[0, -1]-1
        torch.testing.assert_close(metadata[0, :, 1], expected.float())


@pytest.mark.parametrize('last_day,days', [('2023-02-28', 28), ('2024-02-29', 29),
                                       ('2024-04-30', 30), ('2024-01-31', 31)])
def test_month_phase_uses_actual_length_through_its_last_fractional_second(last_day, days):
    date = pd.Timestamp(last_day + ' 23:59:59.500000')
    values = calendar_phases([date])
    phase = (days-0.5/86400)/days
    expected = torch.tensor([math.sin(2*math.pi*phase), math.cos(2*math.pi*phase)])
    torch.testing.assert_close(values[0, 8:10], expected, atol=1e-7, rtol=1e-6)


def test_year_and_monday_boundaries_are_continuous_cyclic_phases():
    dates = pd.DatetimeIndex(['2024-12-31 23:59:59.500000', '2025-01-01',
                             '2025-01-05 23:59:59.500000', '2025-01-06'])
    features = calendar_phases(dates)
    year_phase = 1-0.5/(366*86400)
    torch.testing.assert_close(features[0, 10:12], torch.tensor([
        math.sin(2*math.pi*year_phase), math.cos(2*math.pi*year_phase)]))
    assert torch.equal(features[1, 10:12], torch.tensor([0., 1.]))
    week_phase = 1-0.5/(7*86400)
    torch.testing.assert_close(features[2, 6:8], torch.tensor([
        math.sin(2*math.pi*week_phase), math.cos(2*math.pi*week_phase)]))
    assert torch.equal(features[3, 6:8], torch.tensor([0., 1.]))


def test_irregular_future_timestamps_and_row_order_are_retained():
    context = pd.DatetimeIndex(['2024-02-28 23:00:00+09:00', '2024-02-28 23:03:00+09:00',
                                '2024-02-28 23:10:00+09:00'])
    query = pd.DatetimeIndex(['2024-02-29 00:17:15+09:00', '2024-03-01 04:00:30+09:00',
                              '2024-02-29 01:01:45+09:00'])
    actual = continuous_calendar_features(context, query)
    assert actual.shape == (6, 14)
    assert torch.equal(actual[:, 2:], calendar_phases(context.append(query)))
    torch.testing.assert_close(actual[:, 0], torch.linspace(-1, 1, 6))
    assert actual[4, 1] == 1  # Latest actual timestamp, irrespective of row order.
    assert actual[5, 1] < actual[4, 1]
    assert not torch.allclose(actual[:, 0], actual[:, 1])
