from __future__ import annotations

import numpy as np
import pandas as pd

from symfluence.models.summa.hru_attributes import hru_index, zonal_mean


def test_hru_index_assigns_bands_and_clips():
    hrus = pd.DataFrame({'hruId': [101, 102, 201], 'gruId': [1, 1, 2],
                         'band_lo_m': [0, 200, 0], 'band_hi_m': [200, 400, 200]})
    unit = np.array([[1, 1, 1], [2, 0, 1]])
    elev = np.array([[50., 250., 900.], [10., 5., -20.]])
    idx = hru_index(hrus, unit, elev)
    # 900 m above the top band -> top band; -20 m below the lowest -> lowest; unit 0 -> none
    assert idx.tolist() == [[0, 1, 1], [2, -1, 0]]


def test_zonal_mean_ignores_nan_and_unassigned():
    idx = np.array([0, 0, 1, -1, 1])
    v = np.array([1., 3., np.nan, 100., 5.])
    assert zonal_mean(idx, v, 3).tolist()[:2] == [2.0, 5.0]
    assert np.isnan(zonal_mean(idx, v, 3)[2])
