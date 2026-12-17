from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from symfluence.models.summa.calibration import tributary as t


def test_band_score():
    assert t.band_score(5, (4.5, 7), (2.25, 10.5)) == 1
    assert t.band_score(2.25, (4.5, 7), (2.25, 10.5)) == 0
    assert t.band_score(3.375, (4.5, 7), (2.25, 10.5)) == pytest.approx(0.5)
    assert t.band_score(8.75, (4.5, 7), (2.25, 10.5)) == pytest.approx(0.5)
    assert t.band_score(20, (4.5, 7), (2.25, 10.5)) == 0


def test_jgk_complete_months_and_perfect_score(tmp_path):
    idx = pd.date_range('2008-07-04', '2008-10-15')
    obs = pd.Series(np.linspace(1, 30, len(idx)), idx)
    p = tmp_path / 'q.csv'
    pd.DataFrame({'timestamp': idx.strftime('%Y-%m-%d 00:00'), 'value_m3s': obs.values, 'quality_code': 200}).to_csv(p, index=False)
    out = t.jgk_metrics(obs.copy(), {'obs_csv': str(p), 'start': '2008-07-01', 'end': '2010-05-31'})
    assert out['JGK_N_MONTHS'] == 2  # Jul (starts 4th) and Oct (ends 15th) incomplete
    assert out['JGK_SCORE'] == pytest.approx(1.0)
    out2 = t.jgk_metrics(obs * 2, {'obs_csv': str(p), 'start': '2008-07-01', 'end': '2010-05-31'})
    assert out2['JGK_beta'] == pytest.approx(2.0)


def test_jdk_flow():
    idx = pd.date_range('2013-01-01', '2013-04-30', freq='3h')
    q = pd.Series(1e-7, idx)  # m/s
    out = t.jdk_metrics(q, {'area_km2': 50.0, 'months': [2, 3], 'period': ['2012-10-01', '2016-09-30'],
                            'band': [4.5, 7.0], 'zero': [2.25, 10.5]})
    assert out['JDK_FLOW'] == pytest.approx(5.0)
    assert out['JDK_SCORE'] == 1.0


def test_group_multiplier(tmp_path, monkeypatch):
    import netCDF4 as nc
    with nc.Dataset(tmp_path / 'attributes.nc', 'w') as a:
        a.createDimension('hru', 4)
        a.createVariable('hruId', 'i4', ('hru',))[:] = [1, 2, 3, 4]
        a.createVariable('hru2gruId', 'i4', ('hru',))[:] = [31, 31, 34, 6]
    with nc.Dataset(tmp_path / 'trialParams.nc', 'w') as d:
        d.createDimension('hru', 4)
        d.createDimension('gru', 3)
        d.createVariable('hruId', 'i4', ('hru',))[:] = [1, 2, 3, 4]
        d.createVariable('gruId', 'i4', ('gru',))[:] = [31, 34, 6]
        d.createVariable('aquiferBaseflowRate', 'f8', ('hru',))[:] = 1.0
        d.createVariable('routingGammaScale', 'f8', ('gru',))[:] = 1.0
    spec = tmp_path / 'spec.json'
    spec.write_text(json.dumps({'group_multipliers': {
        'a': {'param': 'aquiferBaseflowRate', 'grus': [34], 'bounds': [0.1, 10]},
        'b': {'param': 'routingGammaScale', 'grus': [31], 'bounds': [0.1, 10]}}}))
    monkeypatch.setenv(t.SPEC_ENV, str(spec))
    assert t.apply_group_multipliers(tmp_path, {'a': np.array([3.0]), 'b': 2.0})
    with nc.Dataset(tmp_path / 'trialParams.nc') as d:
        assert d['aquiferBaseflowRate'][:].tolist() == [1, 1, 3, 1]
        assert d['routingGammaScale'][:].tolist() == [2, 1, 1]


def test_extra_gauge_keys(tmp_path, monkeypatch):
    idx = pd.date_range('2003-01-01', '2003-03-31')
    obs = pd.Series(np.linspace(1, 9, len(idx)), idx)
    p = tmp_path / 'q.csv'
    pd.DataFrame({'timestamp': idx.strftime('%Y-%m-%d'), 'value_m3s': obs.values}).to_csv(p, index=False)
    monkeypatch.setattr(t, 'reach_daily', lambda d, r: obs * 2)
    out = t.tributary_metrics(tmp_path, tmp_path, {'gauges': [{'name': 'LK', 'reach': 21, 'obs_csv': str(p),
                                                                'start': '2003-01-01', 'end': '2003-12-31', 'scale': 0.5}]})
    assert out['LK_SCORE'] == pytest.approx(1.0) and out['LK_N_MONTHS'] == 3 and 'JGK_SCORE' not in out
