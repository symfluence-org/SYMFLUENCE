from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from symfluence.models.summa import transfer_functions as T


def attrs(n=200, seed=0):
    r = np.random.default_rng(seed)
    geo = r.dirichlet(np.ones(len(T.ROCK)), n)
    a = pd.DataFrame({'hruId': np.arange(n), 'gruId': np.arange(n) // 2,
                      'sand_top': r.uniform(5, 90, n), 'clay_top': r.uniform(1, 50, n),
                      'soc_top': r.uniform(0, 35, n), 'bdod_top': r.uniform(0.3, 1.7, n),
                      'wet_frac': r.uniform(0, 1, n), 'imperv': r.uniform(0, 30, n),
                      'latitude': r.uniform(63.5, 66.5, n), 'longitude': r.uniform(-24, -13.5, n),
                      'elevation': r.uniform(0, 2000, n), 'area_km2': 1.0, 'ice_km2': r.uniform(0, 1, n)})
    for c, col in zip(T.ROCK, geo.T):
        a[f'geo_{c}'] = col
    a.loc[:9, ['sand_top', 'clay_top', 'soc_top', 'bdod_top']] = np.nan        # ice / water HRUs
    a.loc[:4, [f'geo_{c}' for c in T.ROCK]] = np.nan
    return a


def test_saxton_rawls_loam():
    # Saxton & Rawls (2006) table 3, loam (40 % sand, 20 % clay, 2.5 % OM): FC ~0.26, WP ~0.12
    sr = T.saxton_rawls(0.40, 0.20, 2.5)
    assert sr['t33'] == pytest.approx(0.26, abs=0.02)
    assert sr['t1500'] == pytest.approx(0.125, abs=0.02)
    assert 5e-7 < sr['ks'] < 1e-5


@pytest.mark.parametrize('u', [0.0, 0.5, 1.0])
def test_ordering_holds_at_any_coefficients(u):
    g = {k: c.value(u) for k, c in T.COEFFS.items()}
    p, gru = T.parameters(attrs(), g)
    assert not [m for m in T.check(p, g) if m.startswith('HARD')]
    assert len(gru) == 100


def test_pure_classes_reproduce_round2_values():
    a = attrs(4)
    for c in T.ROCK:
        a[f'geo_{c}'] = 0.0
    a['geo_holo_lava'] = [1, 1, 0, 0]
    a['geo_tertiary'] = [0, 0, 1, 1]
    a['wet_frac'], a['imperv'] = 0.0, 0.0
    p, _ = T.parameters(a)
    assert p.aquiferBaseflowRate.tolist() == pytest.approx([1.517e-8] * 2 + [5.512e-9] * 2, rel=1e-6)
    assert p.qSurfScale.tolist() == pytest.approx([2.417] * 2 + [1.243] * 2, rel=1e-6)


def test_ice_caps_get_their_own_coefficients():
    a = attrs(3)
    a['latitude'], a['longitude'] = [64.8, 64.4, 65.9], [-18.8, -16.5, -22.0]
    a['ice_km2'] = 1.0
    p, _ = T.parameters(a, {'gtr_Hofsjokull': 3.0, 'gtr_Vatnajokull': 1.0, 'gpm_Hofsjokull': 0.8})
    assert p.ice_cap.tolist() == ['Hofsjokull', 'Vatnajokull', 'other']
    assert p.glacierTempReduction.tolist() == [3.0, 1.0, T.COEFFS['gtr_other'].default]
    assert p.frozenPrecipMultip.tolist() == pytest.approx([1.342 * 0.8, 1.342, 1.342])   # fpm_z = 0 by default


def test_coefficient_unit_roundtrip():
    for c in T.COEFFS.values():
        assert c.value(c.unit(c.default)) == pytest.approx(c.default, rel=1e-9)


def test_rock_free_hrus_use_subglacial_class_not_neighbours():
    a = attrs(4)
    for c in T.ROCK:
        a[f'geo_{c}'] = 0.0
    a['gruId'] = 0
    a['geo_tertiary'] = [1, 1, 0, 0]          # HRUs 2, 3: pure ice in a Tertiary GRU
    a['wet_frac'], a['imperv'] = 0.0, 0.0
    p, _ = T.parameters(a, {'aqscale_tertiary': 0.1, 'aqscale_subglac': 0.5})
    assert p.aquiferScaleFactor.tolist() == pytest.approx([0.1, 0.1, 0.5, 0.5])


def test_rain_mult_leaves_snowfall_unchanged(tmp_path):
    xr = pytest.importorskip('xarray')
    from symfluence.models.summa import national_r3 as R
    a = attrs()
    p0, _ = T.parameters(a, {})
    p1, _ = T.parameters(a, {'rain_mult': 1.2})
    # snowfall = (1 - fracrain) pptrate fpm: pptrate x 1.2 and fpm / 1.2 keep it; rainfall rises 20 %
    assert np.allclose(p1.frozenPrecipMultip * 1.2, p0.frozenPrecipMultip)
    d = tmp_path / 'forcing' / 'SUMMA'
    d.mkdir(parents=True)
    xr.Dataset({'pptrate': (('time', 'hru'), np.full((3, 2), 1e-4, np.float32))}).to_netcdf(d / 'land_WY2008.nc')
    names = R.scaled_forcing(tmp_path, ['land_WY2008.nc'], 1.2)
    assert names == ['land_WY2008_rm1.2.nc']
    with xr.open_dataset(d / names[0]) as f:
        assert np.allclose(f.pptrate.values, 1.2e-4)
    assert R.scaled_forcing(tmp_path, ['land_WY2008.nc'], 1.0) == ['land_WY2008.nc']


def test_soil_resist_slope_written_only_when_changed():
    a = attrs()
    p0, _ = T.parameters(a, {})
    assert 'soilResistSlope' not in p0.columns          # the standard build would reject an unknown parameter
    p1, _ = T.parameters(a, {'soil_resist_slope': 6.0})
    assert (p1.soilResistSlope == 6.0).all()
    assert not [m for m in T.check(p1, {'soil_resist_slope': 6.0}) if m.startswith('HARD')]
