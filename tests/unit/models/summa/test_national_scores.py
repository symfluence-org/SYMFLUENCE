# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>
"""The shared national scores give exactly what each calibration's own copy gave before they were merged."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from symfluence.models.hype import national_calibration as hype
from symfluence.models.modflow import national_gw_calibration as gw
from symfluence.models.summa import national_calibration as summa
from symfluence.models.summa import national_scores as ns


# The former copies: `kge` in hype/ and summa/national_calibration.py (the same text), `kge` in
# modflow/national_gw_calibration.py.
def old_daily_kge(sim, obs):
    m = np.isfinite(sim) & np.isfinite(obs)
    if m.sum() < 365:
        return np.nan
    s, o = sim[m], obs[m]
    r = np.corrcoef(s, o)[0, 1]
    return 1 - np.sqrt((r - 1) ** 2 + (s.std() / o.std() - 1) ** 2 + (s.mean() / o.mean() - 1) ** 2)


def old_kge_log(sim, obs):
    eps = 0.01 * np.nanmean(obs)
    return old_daily_kge(np.log(np.asarray(sim, float) + eps), np.log(np.asarray(obs, float) + eps))


def old_monthly_kge(s, o):
    m = np.isfinite(s) & np.isfinite(o)
    s, o = s[m], o[m]
    if len(o) < 24 or o.std() == 0 or s.std() == 0:
        return np.nan
    r = np.corrcoef(s, o)[0, 1]
    return float(1 - np.sqrt((r - 1) ** 2 + (s.std() / o.std() - 1) ** 2 + (s.mean() / o.mean() - 1) ** 2))


def series():
    rng = np.random.default_rng(3)
    for n in (0, 1, 23, 24, 25, 364, 365, 366, 1461):
        for gaps in (0.0, 0.01, 0.3):
            o = rng.lognormal(2, 1, n)
            s = o * rng.lognormal(0.1, 0.4, n)
            o[rng.random(n) < gaps] = np.nan
            s[rng.random(n) < gaps / 3] = np.inf
            yield s, o
    for c in (0.0, 0.1, 7.3):               # a constant series on either side, or both
        x = rng.lognormal(2, 1, 800)
        yield from ((np.full(800, c), x), (x, np.full(800, c)), (np.full(800, c), np.full(800, c)))


def test_kge_is_bit_identical():
    finite = 0
    with warnings.catch_warnings(), np.errstate(all='ignore'):
        warnings.simplefilter('ignore')
        for s, o in series():
            for new, old in ((ns.kge(s, o), old_daily_kge(s, o)), (ns.kge_log(s, o), old_kge_log(s, o)),
                             (ns.kge(s, o, gw.MIN_MONTHS), old_monthly_kge(s, o))):
                np.testing.assert_array_equal(new, old)
                finite += np.isfinite(new)
    assert finite > 25


def test_calibrations_use_the_shared_functions():
    for m in (hype, summa):
        assert all(getattr(m, f) is getattr(ns, f) for f in ('kge', 'kge_log', 'read_lamah', 'upstream_sets'))


def test_groundwater_scores_keep_the_monthly_minimum():
    t = pd.date_range('2001-01-01', periods=24, freq='MS')
    rng = np.random.default_rng(1)
    obs = pd.DataFrame({7: rng.lognormal(1, 0.5, 24)}, index=t)
    g, fast = pd.DataFrame({1: 0.5, 2: 0.2}, index=t), obs * 0.8
    sc = gw.gauge_scores(g, fast, obs, {7: [1, 2, 3]}, slice(None))
    s, o = (fast[7] + 0.7).to_numpy(), obs[7].to_numpy()
    eps = 0.01 * np.nanmean(o)
    assert sc.kge[7] == old_monthly_kge(s, o)
    assert sc.kge_log[7] == old_monthly_kge(np.log(s + eps), np.log(o + eps))
    assert np.isnan(gw.gauge_scores(g, fast, obs, {7: [1]}, slice('2001-02-01', None)).kge[7])


def test_read_lamah(tmp_path):
    d = tmp_path / 'D_gauges' / 'daily'
    d.mkdir(parents=True)
    (d / 'ID_1.csv').write_text('YYYY;MM;DD;qobs;qc\n2008;10;1;3.5;40\n2008;10;2;-999;40\n2008;10;3;;40\n2008;10;4;0;1\n')
    q = ns.read_lamah(tmp_path, '/elsewhere/D_gauges/daily/ID_1.csv')
    want = pd.Series([3.5, np.nan, np.nan, 0.0], pd.date_range('2008-10-01', periods=4))
    pd.testing.assert_series_equal(q, want, check_freq=False)


def test_upstream_sets():
    ups = ns.upstream_sets(np.array([1, 2, 3, 4, 5]), np.array([3.0, 3.0, 4.0, 0.0, 0.0]))
    assert ups(4) == {1, 2, 3, 4} and ups(3) == {1, 2, 3} and ups(1) == {1} and ups(5) == {5}
    loop = ns.upstream_sets(np.array([1, 2]), np.array([2, 1]))
    assert loop(1) == {1, 2}


@pytest.mark.parametrize('n, finite', [(364, False), (365, True)])
def test_daily_minimum_is_a_year(n, finite):
    o = np.random.default_rng(0).lognormal(size=n)
    assert np.isfinite(ns.kge(o * 1.1, o)) == finite
