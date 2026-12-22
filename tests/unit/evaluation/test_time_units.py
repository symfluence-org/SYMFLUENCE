"""Time steps are right whatever unit the index stores (pandas 3 defaults to us, not ns)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from symfluence.evaluation.forecast_verification import _step_of
from symfluence.models.hype.forcing_processor import complete_day_window
from symfluence.models.parflow.lumped_forcing import FORCING_CACHE_NAME, SnowBands, save_forcing_cache
from symfluence.wiski.kiwis import interval_mean

pytestmark = pytest.mark.unit

UNITS = pytest.mark.parametrize('unit', ['s', 'ms', 'us', 'ns'])


def _hours(unit, periods=72, start='2020-01-01 01:00'):
    return pd.date_range(start, periods=periods, freq='h').as_unit(unit)


@UNITS
def test_forecast_verification_step(unit):
    assert _step_of(_hours(unit)) == pd.Timedelta('1h')


@UNITS
def test_kiwis_interval_mean(unit):
    index = _hours(unit)
    mean = interval_mean(pd.Series(np.arange(72.), index=index), '3h', label='end')
    assert mean.iloc[0] == 1. and mean.notna().all()


@UNITS
def test_hype_complete_days(unit):
    first, last, dropped, interior = complete_day_window(_hours(unit).values)
    assert (first, last) == (pd.Timestamp('2020-01-02'), pd.Timestamp('2020-01-03'))
    assert dropped == [pd.Timestamp('2020-01-01'), pd.Timestamp('2020-01-04')] and interior == []


@UNITS
def test_parflow_cache_stores_nanoseconds(unit, tmp_path):
    index = _hours(unit)
    zeros = np.zeros(len(index))
    bands = SnowBands(np.array([100.]), np.array([1.]), 100., 'test')
    save_forcing_cache(tmp_path, zeros, zeros, zeros, index.values, bands, 60.)
    stored = np.load(tmp_path / FORCING_CACHE_NAME)['times']
    assert (pd.DatetimeIndex(stored.astype('datetime64[ns]')) == index).all()
