"""SWAT, CRHM and mHM stop on missing forcing; they do not make up weather."""
from __future__ import annotations

import logging
from datetime import datetime

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
import xarray as xr
from rasterio.transform import from_origin
from shapely.geometry import box

from symfluence.core.config.models.root import SymfluenceConfig
from symfluence.core.exceptions import ValidationError
from symfluence.models.crhm.preprocessor import CRHMPreProcessor
from symfluence.models.gsflow.preprocessor import GSFLOWPreProcessor
from symfluence.models.mhm.preprocessor import MHMPreProcessor
from symfluence.models.prms.preprocessor import PRMSPreProcessor
from symfluence.models.swat.preprocessor import SWATPreProcessor
from symfluence.models.watflood.preprocessor import WATFLOODPreProcessor

pytestmark = pytest.mark.unit

START, END = datetime(2010, 1, 1), datetime(2010, 1, 3)
VALUES = {'air_temperature': (280., 'K'), 'precipitation_flux': (1e-4, 'kg m-2 s-1'), 'wind_speed': (4., 'm s-1'),
          'surface_downwelling_shortwave_flux': (120., 'W m-2'), 'specific_humidity': (0.004, 'kg kg-1')}


def _forcing(*without):
    time = pd.date_range(START, periods=48, freq='h')
    return xr.Dataset({k: ('time', np.full(48, v), {'units': u}) for k, (v, u) in VALUES.items() if k not in without},
                      coords={'time': time})


def _pre(cls, tmp_path):
    config = SymfluenceConfig(
        DOMAIN_NAME='basin', EXPERIMENT_ID='run', SYMFLUENCE_DATA_DIR=str(tmp_path),
        SYMFLUENCE_CODE_DIR=str(tmp_path), HYDROLOGICAL_MODEL=cls.MODEL_NAME, FORCING_DATASET='ERA5',
        DOMAIN_DEFINITION_METHOD='lumped', SUB_GRID_DISCRETIZATION='GRUs',
        EXPERIMENT_TIME_START='2010-01-01', EXPERIMENT_TIME_END='2010-01-03')
    pre = cls(config, logging.getLogger('test'))
    path = pre.get_catchment_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    gpd.GeoDataFrame({'HRU_ID': [1]}, geometry=[box(500000, 5500000, 510000, 5510000)], crs=32612).to_file(path)
    # Basin at 1000 m in the west half of a raster whose east half is at 3000 m.
    dem = pre.project_dir / 'data/attributes/elevation/dem/domain_basin_elv.tif'
    dem.parent.mkdir(parents=True)
    z = np.full((20, 40), 3000., dtype='float32')
    z[:, :20] = np.linspace(900., 1100., 20)[:, None]
    with rasterio.open(dem, 'w', driver='GTiff', height=20, width=40, count=1, dtype='float32', nodata=-9999,
                       crs='EPSG:32612', transform=from_origin(500000, 5510000, 500, 500)) as dst:
        dst.write(z, 1)
    return pre


def _weather_files(tmp_path):
    return [p for p in tmp_path.rglob('*') if p.suffix in ('.pcp', '.tmp', '.obs')]


@pytest.mark.parametrize('cls', [SWATPreProcessor, CRHMPreProcessor], ids=lambda c: c.MODEL_NAME)
def test_missing_forcing_fails_and_writes_no_weather(cls, tmp_path):
    assert _pre(cls, tmp_path).run_preprocessing() is False
    assert not _weather_files(tmp_path)


@pytest.mark.parametrize('variable, message', [('precipitation_flux', 'no precipitation'),
                                               ('air_temperature', 'no air temperature')])
def test_swat_missing_variable(variable, message, tmp_path, monkeypatch):
    pre = _pre(SWATPreProcessor, tmp_path)
    pre._create_directory_structure()
    monkeypatch.setattr(pre, '_load_forcing_data', lambda: _forcing(variable))
    with pytest.raises(ValidationError, match=message):
        pre.forcing_generator.generate_forcing_files(START, END)


def test_swat_writes_the_forcing_it_is_given(tmp_path, monkeypatch):
    pre = _pre(SWATPreProcessor, tmp_path)
    pre._create_directory_structure()
    monkeypatch.setattr(pre, '_load_forcing_data', _forcing)
    pre.forcing_generator.generate_forcing_files(START, END)
    assert (pre.forcing_dir / 'pcp1.pcp').read_text().splitlines()[4:] == ['2010  1  8.6', '2010  2  8.6']
    assert (pre.forcing_dir / 'tmp1.tmp').read_text().splitlines()[4:] == ['2010  1  6.9  6.9', '2010  2  6.9  6.9']


@pytest.mark.parametrize('variable, name', [
    ('air_temperature', 't'), ('precipitation_flux', 'p'), ('wind_speed', 'u'),
    ('surface_downwelling_shortwave_flux', 'Qsi'), ('specific_humidity', 'rh')])
def test_crhm_missing_variable(variable, name, tmp_path):
    pre = _pre(CRHMPreProcessor, tmp_path)
    path = tmp_path / 'x.obs'
    with pytest.raises(ValidationError, match=f"variable for '{name}'"):
        pre._write_obs_file(_forcing(variable), path, START, END)
    assert not path.exists()


def test_crhm_derives_humidity_and_writes_every_variable(tmp_path):
    path = tmp_path / 'x.obs'
    _pre(CRHMPreProcessor, tmp_path)._write_obs_file(_forcing(), path, START, END)
    t, p, rh, u, qsi = (float(v) for v in path.read_text().splitlines()[-1].split()[5:])
    assert (t, p, u, qsi) == pytest.approx((6.85, 0.36, 4., 120.))
    assert 40 < rh < 80


@pytest.mark.parametrize('variable', ['precipitation_flux', 'air_temperature'])
def test_mhm_missing_variable(variable, monkeypatch):
    pre = MHMPreProcessor.__new__(MHMPreProcessor)
    monkeypatch.setattr(pre, '_get_catchment_properties', dict)
    with pytest.raises(ValidationError, match=variable):
        pre._write_mhm_forcing(_forcing(variable), START, END)


@pytest.mark.parametrize('cls', [WATFLOODPreProcessor, PRMSPreProcessor, SWATPreProcessor, GSFLOWPreProcessor],
                         ids=lambda c: c.MODEL_NAME)
def test_mean_elevation_excludes_the_raster_outside_the_basin(cls, tmp_path):
    assert _pre(cls, tmp_path)._get_catchment_properties()['elev'] == pytest.approx(1000., abs=0.1)


def test_crhm_bands_exclude_the_raster_outside_the_basin(tmp_path):
    pre = _pre(CRHMPreProcessor, tmp_path)
    pre.elev_band_size, pre.use_terrain_radiation = 100., True
    bands, reference = pre._get_elevation_bands(100.)
    assert max(b['elev'] for b in bands) <= 1100.
    assert sum(b['area_km2'] for b in bands) == pytest.approx(100.)
    assert reference == pytest.approx(1000., abs=0.1)


def test_swat_elevation_and_slope_are_basin_means(tmp_path):
    """Area-weighted over the HRUs (not the first one), slope from data/attributes."""
    pre = _pre(SWATPreProcessor, tmp_path)
    gpd.GeoDataFrame({'elev_mean': [900., 1200.]}, geometry=[box(500000, 5500000, 502500, 5510000),
                     box(502500, 5500000, 510000, 5510000)], crs=32612).to_file(pre.get_catchment_path())
    props = pre._get_catchment_properties()
    assert props['elev'] == pytest.approx(1125., abs=0.5)
    # 10.5 m per 500 m in 19 columns; the last one also sees the 2000 m cliff outside.
    assert props['slope'] == pytest.approx(0.12, abs=1e-3)
