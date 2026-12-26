from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from symfluence.models.summa import diagnostics as D


def test_kge_parts_perfect_and_biased():
    o = np.sin(np.linspace(0, 20, 500)) + 2
    assert D.kge_parts(o, o)['kge'] == pytest.approx(1.0)
    p = D.kge_parts(1.2 * o, o)
    assert p['beta'] == pytest.approx(1.2) and p['alpha'] == pytest.approx(1.2) and p['r'] == pytest.approx(1.0)


def test_baseflow_index_bounds():
    assert D.baseflow_index(np.full(400, 3.0)) == pytest.approx(1.0)
    flashy = np.ones(400)
    flashy[::20] = 50
    assert D.baseflow_index(flashy) < 0.5


def test_signatures_recession_and_centroid():
    t = pd.date_range('2007-10-01', '2009-09-30')
    q = pd.Series(np.exp(-0.05 * (np.arange(len(t)) % 365)), index=t)
    s = D.signatures(q)
    assert s['rec_k'] == pytest.approx(0.05, rel=0.2)
    assert 0 <= s['centroid'] < 60
