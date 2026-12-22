# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>
"""National SUMMA calibration: search, parameters, scores and glacier mass balance on small synthetic inputs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from symfluence.core.exceptions import ConfigurationError, ValidationError
from symfluence.models.summa import national_calibration as nc
from symfluence.models.summa import national_run as nr

ALL = nc.PARAMS + [p for p in nc.PARAMS_R2 if p.cls]


# ---------------------------------------------------------------- search
def test_dds_step_stays_in_bounds_and_always_moves():
    rng = np.random.default_rng(0)
    best = np.array([0.0, 1.0, 0.5, 0.02, 0.98])
    for it in range(1, 200):
        x = nc.dds_step(best, it, 200, rng, r=0.8)
        assert ((x >= 0) & (x <= 1)).all() and (x != best).any()
    np.testing.assert_array_equal(best, [0.0, 1.0, 0.5, 0.02, 0.98])


def test_dds_step_narrows_from_all_to_one_parameter():
    best, rng = np.full(20, 0.5), np.random.default_rng(1)

    def moved(it):
        return np.mean([(nc.dds_step(best, it, 120, rng) != best).sum() for _ in range(300)])
    assert moved(0) == 20
    assert 9 < moved(10) < 11          # p = 1 - ln(11) / ln(121) = 0.5
    assert 1 <= moved(120) < 1.7       # p = 1/20, and at least one


def test_dds_step_values_are_pinned():
    """The sequence a seed gives (first call of seed 1) must not change: a resumed search depends on it."""
    x = nc.dds_step(np.array([0.1, 0.5, 0.9]), 1, 10, np.random.default_rng([1, 1]))
    rng = np.random.default_rng([1, 1])
    sel = rng.random(3) < 1 - np.log(2) / np.log(11)
    want = np.array([0.1, 0.5, 0.9])
    want[sel] += 0.2 * rng.standard_normal(sel.sum())
    want = np.abs(want)
    np.testing.assert_array_equal(x, np.where(want > 1, 2 - want, want))


# ---------------------------------------------------------------- parameters
@pytest.mark.parametrize('p', ALL, ids=lambda p: p.key)
def test_param_round_trip(p):
    assert p.value(0) == pytest.approx(p.lo) and p.value(1) == pytest.approx(p.hi)
    for u in (0.0, 0.123, 0.5, 1.0):
        assert p.unit(p.value(u)) == pytest.approx(u, abs=1e-12)
    assert p.unit(p.lo / 2 - 1) == 0 and p.unit(p.hi * 2) == 1
    if p.log:
        assert p.value(0.5) == pytest.approx(np.sqrt(p.lo * p.hi))


def test_round_two_parameters():
    keys = [p.key for p in nc.PARAMS_R2]
    assert len(keys) == len(set(keys)) == 20
    assert {k for k in keys if '@' in k} == {f'{n}@{c}' for n in nc.SOIL for c in ('lava', 'other')}


@pytest.fixture
def sub(tmp_path):
    """Four land HRUs (the 1st and 4th on lava) in three GRUs, two ice HRUs off lava."""
    st = tmp_path / 'settings' / 'SUMMA'
    for run, nh, ng in (('ice', 2, 1), ('land', 4, 3)):
        (st / run).mkdir(parents=True)
        xr.Dataset({'k_soil': ('hru', np.full(nh, 1e-4)), 'albedoMax': ('hru', np.full(nh, 0.8)),
                    'untouched': ('hru', np.arange(nh, dtype=float)), 'routingGammaShape': ('gru', np.full(ng, 2.5))}
                   ).to_netcdf(st / run / 'trialParams_base.nc')
    pd.DataFrame(dict(hruId=[101, 102, 201, 202, 301, 401], gruId=[1, 1, 2, 2, 3, 4], run=['ice'] * 2 + ['land'] * 4,
                      lava=[False, False, True, False, False, True])).to_csv(st / 'hrus.csv', index=False)
    (st / 'land' / 'localParamInfo.txt').write_text("! name | default | lo | hi\ntheta_sat | 0.550 | 0.3 | 0.6\n"
                                                    'albedoDecayRate | 1.0d+6 | 1d5 | 5d6\n')
    (st / 'land' / 'basinParamInfo.txt').write_text('routingGammaScale | 20000.0 | 1 | 5000000\n')
    return tmp_path


def trial(sub, run):
    return xr.load_dataset(sub / 'settings' / 'SUMMA' / run / 'trialParams.nc')


def test_write_params_by_class(sub):
    params = [nc.Param('k_soil', 1e-6, 1e-2, log=True, cls='lava'), nc.Param('k_soil', 1e-6, 1e-2, log=True, cls='other'),
              nc.Param('theta_sat', 0.35, 0.65, cls='lava'), nc.Param('albedoMax', 0.7, 0.9),
              nc.Param('routingGammaShape', 2.0, 5.0, dim='gru')]
    vals = nc.write_params(sub, np.array([1.0, 0.5, 1.0, 0.25, 0.5]), params)
    assert vals == pytest.approx({'k_soil@lava': 1e-2, 'k_soil@other': 1e-4, 'theta_sat@lava': 0.65,
                                  'albedoMax': 0.75, 'routingGammaShape': 3.5})
    land, ice = trial(sub, 'land'), trial(sub, 'ice')
    np.testing.assert_allclose(land.k_soil, [1e-2, 1e-4, 1e-4, 1e-2])
    np.testing.assert_allclose(ice.k_soil, 1e-4)
    np.testing.assert_allclose(land.theta_sat, [0.65, np.nan, np.nan, 0.65])     # not in the base file: only its class
    np.testing.assert_allclose(land.albedoMax, 0.75)
    np.testing.assert_allclose(land.routingGammaShape, 3.5)
    assert land.sizes == {'hru': 4, 'gru': 3}
    np.testing.assert_array_equal(land.untouched, [0, 1, 2, 3])


def test_write_params_both_classes_equal_is_the_uniform_run(sub):
    uniform = nc.write_params(sub, np.linspace(0, 1, 14), nc.PARAMS)
    a = {r: trial(sub, r) for r in nc.RUNS}
    x = [np.linspace(0, 1, 14)[[p.name for p in nc.PARAMS].index(q.name)] for q in nc.PARAMS_R2]
    nc.write_params(sub, np.array(x), nc.PARAMS_R2)
    for r in nc.RUNS:
        xr.testing.assert_identical(trial(sub, r)[sorted(a[r])], a[r][sorted(a[r])])
        assert set(uniform) <= set(a[r])


def test_write_params_needs_matching_hrus(sub):
    f = sub / 'settings' / 'SUMMA' / 'hrus.csv'
    pd.read_csv(f).iloc[:-1].to_csv(f, index=False)
    with pytest.raises(ValidationError, match='land: hrus.csv has 3 HRUs, trialParams 4'):
        nc.write_params(sub, np.full(20, 0.5), nc.PARAMS_R2)


def test_prior_x(sub):
    ps = {p.name: p for p in nc.PARAMS}
    names = ['k_soil', 'theta_sat', 'albedoDecayRate', 'routingGammaScale']
    x = nc.prior_x(sub, [ps[n] for n in names])            # base file, then the parameter tables' defaults
    np.testing.assert_allclose(x, [ps[n].unit(v) for n, v in zip(names, [1e-4, 0.55, 1e6, 2e4])])
    lava, other = (nc.Param('k_soil', 1e-6, 1e-2, log=True, cls=c) for c in ('lava', 'other'))
    x = nc.prior_x(sub, [lava, other, ps['albedoMax']], {'k_soil': 1e-3, 'k_soil@lava': 1e-5})
    np.testing.assert_allclose(x, [lava.unit(1e-5), other.unit(1e-3), 0.5])
    with pytest.raises(ConfigurationError):
        nc.prior_x(sub, [nc.Param('no_such', 0, 1)])


# ---------------------------------------------------------------- scores
def test_mixed_scores():
    t = pd.date_range('2007-10-01', '2010-09-30')
    o = pd.Series(np.random.default_rng(0).lognormal(1, 0.5, len(t)), index=t)
    obs = pd.DataFrame({'1': o, '2': o, '3': o.where(t < '2009-01-01'), '9': o})
    q = pd.DataFrame({1: o, 2: 1.5 * o, 3: o, 4: o})
    g = pd.DataFrame(dict(gauge=[1, 2, 3, 4, 9], name=list('abcde'), regime='glacier'))
    sc = nc.mixed_scores(q, obs, g, slice('2008-10-01', '2010-09-30')).set_index('gauge')
    assert list(sc.index) == [1, 2]                 # 3: under two years of data; 4 no observations; 9 not simulated
    assert sc.mixed[1] == pytest.approx(1) and sc.n[1] == 730 and sc.bias[2] == pytest.approx(1.5)
    assert sc.kge[2] == pytest.approx(1 - np.sqrt(0.5))
    s, w = 1.5 * o['2008-10-01':].to_numpy(), o['2008-10-01':].to_numpy()
    assert sc.kge_log[2] == nc.kge_log(s, w) and sc.mixed[2] == (sc.kge[2] + sc.kge_log[2]) / 2


def test_objective_weighs_regimes_equally():
    sc = pd.DataFrame(dict(regime=['glacier'] * 3 + ['spring-fed'], mixed=[0.1, 0.8, 0.9, 0.2]))
    score, med = nc.objective(sc)
    assert med == {'glacier': 0.8, 'spring-fed': 0.2} and score == pytest.approx(0.5)


# ---------------------------------------------------------------- glacier mass balance
def ice_output(path, hru, swe, ice, area):
    """Daily block output with an upland and a glacier domain per HRU; values per date for the glacier domain."""
    t = pd.to_datetime(['2007-10-01', '2008-03-01', '2008-10-01', '2009-10-01'])
    n = len(hru)

    def var(glacier, upland):
        a = np.full((len(t), n, 2), float(upland))
        a[:, :, 1] = np.asarray(glacier, float).reshape(len(t), n)
        return ('time', 'hru', 'dom'), a
    xr.Dataset({'hruId': ('hru', hru), 'domType': (('hru', 'dom'), np.tile([1, 2], (n, 1))),
                'scalarSWE': var(swe, 5000), 'scalarGlceWE': var(ice, 0), 'DOMarea': var(area, 9e9)},
               coords={'time': t}).to_netcdf(path)


@pytest.fixture
def ice_out(tmp_path):
    hrus = pd.DataFrame(dict(hruId=[1, 2, 3, 4], run=['ice'] * 3 + ['land'], latitude=[64.4, 64.4, 64.8, 64.4],
                             longitude=[-17.0, -17.0, -18.8, -17.0]))
    # HRU 1 (1 km2) loses 1 m then 2 m w.e.; HRU 2 (3 km2, 1 km2 in the second year) gains 1 m, then loses 1 m
    ice_output(tmp_path / 'a_day.nc', [1, 2], swe=[[0, 0], [900, 900], [0, 500], [0, 0]],
               ice=[[9000, 9000], [9000, 9000], [8000, 9500], [6000, 9000]], area=[[1e6, 3e6]] * 2 + [[1e6, 1e6]] * 2)
    ice_output(tmp_path / 'b_day.nc', [3], swe=[[0], [0], [250], [250]], ice=[[100]] * 4, area=[[0], [0], [2e6], [2e6]])
    return tmp_path, hrus


def test_glacier_mb(ice_out):
    out, hrus = ice_out
    mb = nc.glacier_mb(out, hrus, range(2008, 2010)).set_index(['cap', 'wy'])
    v = mb.loc['Vatnajökull']
    np.testing.assert_allclose(v.mb_sim, [(-1 * 1 + 1 * 3) / 4, (-2 * 1 - 1 * 1) / 2])     # area at the year's start
    np.testing.assert_allclose(v.area_km2, [4, 2])
    assert ('Hofsjökull', 2008) not in mb.index                                            # no glacier area yet
    assert mb.mb_sim['Hofsjökull', 2009] == 0


def test_mb_penalty(ice_out):
    mb = nc.glacier_mb(*ice_out, range(2008, 2010))
    rmse, tab = nc.mb_penalty(mb, {'Vatnajökull': {'2008': 0.2, '2009': -1.1, '2010': 5.0}, 'Langjökull': {'2008': 9.0}})
    assert rmse == pytest.approx(np.sqrt((0.3 ** 2 + 0.4 ** 2) / 2))
    assert len(tab) == 3 and np.isnan(tab.set_index('cap').mb_obs['Hofsjökull']) and 'mb_obs' not in mb
    assert np.isnan(nc.mb_penalty(mb, {'Langjökull': {'2008': 9.0}})[0])


@pytest.mark.parametrize('lat, lon, cap', [(64.4, -17.0, 'Vatnajökull'), (64.8, -18.8, 'Hofsjökull'),
                                           (64.6, -20.2, 'Langjökull'), (63.65, -19.1, None)])
def test_ice_cap(lat, lon, cap):
    assert nc.ice_cap(lat, lon) == cap


# ---------------------------------------------------------------- blocks
@pytest.mark.parametrize('run', nc.RUNS)
@pytest.mark.parametrize('n', [1, 2, 7, 40, 500])
def test_blocks_cover_every_gru_once(run, n):
    sizes = np.random.default_rng(2).integers(1, 9, 100)
    h = pd.DataFrame(dict(gruId=np.repeat(np.arange(100) + 1000, sizes)))
    h = pd.concat([h.assign(run=r) for r in nc.RUNS])
    b = nr.blocks(h, run, n)
    assert len(b) <= n and b[0][0] == 1 and sum(c for _, c in b) == 100
    assert all(s + c == s1 for (s, c), (s1, _) in zip(b, b[1:])) and all(c > 0 for _, c in b)
    if n in (2, 7):
        cost = [sizes[s - 1:s - 1 + c].sum() for s, c in b]
        assert len(b) == n and max(cost) - min(cost) <= 2 * sizes.max()


def test_procs_split():
    h = pd.DataFrame(dict(run=['ice'] * 355 + ['land'] * 1127))
    assert nc.procs_split(h, 22) == {'ice': 12, 'land': 10}
    assert nc.procs_split(h.iloc[:355], 5) == {'ice': 4, 'land': 1}
