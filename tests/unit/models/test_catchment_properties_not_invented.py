"""WATFLOOD, PRMS and SWAT derive the basin from its data, or raise."""
from __future__ import annotations

import logging

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import box

from symfluence.core.config.models.root import SymfluenceConfig
from symfluence.core.exceptions import ConfigurationError
from symfluence.models.prms.preprocessor import PRMSPreProcessor
from symfluence.models.swat.preprocessor import SWATPreProcessor
from symfluence.models.watflood.preprocessor import WATFLOODPreProcessor

pytestmark = pytest.mark.unit

MODELS = pytest.mark.parametrize(
    'cls', [WATFLOODPreProcessor, PRMSPreProcessor, SWATPreProcessor], ids=lambda c: c.MODEL_NAME)
# 20 x 10 km in UTM 12N: 200 km2, far from every former placeholder.
BASIN = box(490000, 5500000, 510000, 5510000)


def _pre(cls, tmp_path):
    config = SymfluenceConfig(
        DOMAIN_NAME='basin', EXPERIMENT_ID='run', SYMFLUENCE_DATA_DIR=str(tmp_path),
        SYMFLUENCE_CODE_DIR=str(tmp_path), HYDROLOGICAL_MODEL=cls.MODEL_NAME, FORCING_DATASET='ERA5',
        DOMAIN_DEFINITION_METHOD='lumped', SUB_GRID_DISCRETIZATION='GRUs',
        EXPERIMENT_TIME_START='2010-01-01', EXPERIMENT_TIME_END='2010-12-31')
    return cls(config, logging.getLogger('test'))


def _write(path, geometry=(BASIN,), crs=26912, to_crs=None, **columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    gdf = gpd.GeoDataFrame(columns or {'HRU_ID': range(1, len(geometry) + 1)}, geometry=list(geometry), crs=crs)
    (gdf.to_crs(to_crs) if to_crs else gdf).to_file(path)


def _write_dem(pre, value, root='data/attributes'):
    import rasterio
    from rasterio.transform import from_origin

    path = pre.project_dir / root / 'elevation/dem/domain_basin_elv.tif'
    path.parent.mkdir(parents=True)
    with rasterio.open(path, 'w', driver='GTiff', height=4, width=4, count=1, dtype='float32', nodata=-9999,
                       crs='EPSG:26912', transform=from_origin(490000, 5510000, 5000, 2500)) as dst:
        dst.write(np.full((4, 4), value, dtype='float32'), 1)


@MODELS
@pytest.mark.parametrize('to_crs', [None, 4326, 3057], ids=['utm', 'geographic', 'other_projected'])
def test_valid_catchment(cls, to_crs, tmp_path):
    pre = _pre(cls, tmp_path)
    _write(pre.get_catchment_path(), to_crs=to_crs, elev_mean=[1500.])
    props = pre._get_catchment_properties()
    # UTM scale is 0.9996 on the central meridian, hence not exactly 200;
    # an unprojected or Web Mercator area would be off by orders of magnitude.
    assert props['area_km2'] == pytest.approx(200., rel=2e-3)
    assert props['lat'] == pytest.approx(49.697, abs=5e-3)
    assert props['lon'] == pytest.approx(-111., abs=5e-3)
    assert props['elev'] == pytest.approx(1500.)


@MODELS
def test_missing_shapefile_raises(cls, tmp_path):
    with pytest.raises(ConfigurationError, match='define_domain'):
        _pre(cls, tmp_path)._get_catchment_properties()


@MODELS
def test_missing_shapefile_fails_preprocessing_and_writes_no_model_files(cls, tmp_path):
    pre = _pre(cls, tmp_path)
    assert pre.run_preprocessing() is False
    assert not [p for p in tmp_path.rglob('*') if p.suffix in ('.r2c', '.par', '.pcp', '.tmp', '.sub')]


@MODELS
def test_unreadable_shapefile_raises(cls, tmp_path):
    pre = _pre(cls, tmp_path)
    path = pre.get_catchment_path()
    path.parent.mkdir(parents=True)
    path.write_bytes(b'not a shapefile')
    with pytest.raises(ConfigurationError, match='could not be read'):
        pre._get_catchment_properties()


@MODELS
def test_river_basin_outline_of_the_domain_is_used(cls, tmp_path):
    pre = _pre(cls, tmp_path)
    _write(pre.project_dir / 'shapefiles/river_basins/basin_riverBasins_lumped.shp', elev_mean=[900.])
    assert pre._get_catchment_properties()['area_km2'] == pytest.approx(200., rel=2e-3)


@MODELS
def test_missing_elevation_raises_until_a_dem_exists(cls, tmp_path):
    pre = _pre(cls, tmp_path)
    _write(pre.get_catchment_path())
    with pytest.raises(ConfigurationError, match='elevation is unknown'):
        pre._get_catchment_properties()
    _write_dem(pre, 1234.)
    assert pre._get_catchment_properties()['elev'] == pytest.approx(1234.)


@MODELS
def test_nodata_elevation_attribute_is_not_an_elevation(cls, tmp_path):
    pre = _pre(cls, tmp_path)
    _write(pre.get_catchment_path(), elev_mean=[-9999.])
    with pytest.raises(ConfigurationError, match='elevation is unknown'):
        pre._get_catchment_properties()


@MODELS
def test_missing_crs(cls, tmp_path):
    pre = _pre(cls, tmp_path)
    path = pre.get_catchment_path()
    _write(path, crs=None, elev_mean=[1500.])
    with pytest.raises(ConfigurationError, match='no CRS'):
        pre._get_catchment_properties()
    # Degrees without a .prj are still read as EPSG:4326.
    _write(path, geometry=[box(-111.1, 49.6, -110.9, 49.8)], crs=None, elev_mean=[1500.])
    assert pre._get_catchment_properties()['lon'] == pytest.approx(-111., abs=5e-3)


@MODELS
def test_zero_area_raises(cls, tmp_path):
    from shapely.geometry import Point

    pre = _pre(cls, tmp_path)
    _write(pre.get_catchment_path(), geometry=[Point(500000, 5500000)], elev_mean=[1500.])
    with pytest.raises(ConfigurationError, match='area'):
        pre._get_catchment_properties()


@pytest.mark.parametrize('to_crs', [None, 4326], ids=['projected', 'geographic'])
def test_watflood_centroid_is_the_whole_basin(to_crs, tmp_path):
    """Three HRUs of unequal size give the location of their union."""
    whole, split = _pre(WATFLOODPreProcessor, tmp_path / 'a'), _pre(WATFLOODPreProcessor, tmp_path / 'b')
    parts = [box(490000, 5500000, 492000, 5510000), box(492000, 5500000, 510000, 5506000),
             box(492000, 5506000, 510000, 5510000)]
    _write(whole.get_catchment_path(), to_crs=to_crs, elev_mean=[1500.])
    _write(split.get_catchment_path(), geometry=parts, to_crs=to_crs, elev_mean=[1500.] * 3)
    a, b = whole._get_catchment_properties(), split._get_catchment_properties()
    assert b['lat'] == pytest.approx(a['lat'], abs=1e-4)
    assert b['lon'] == pytest.approx(a['lon'], abs=1e-4)
    assert b['x_origin'] == pytest.approx(500000 - 7500, abs=10)
    assert b['y_origin'] == pytest.approx(a['y_origin'], abs=10)
    assert a['epsg'] == b['epsg'] == 32612


@pytest.mark.parametrize('root', ['data/attributes', 'attributes'])
def test_watflood_shd_file_holds_the_real_basin(root, tmp_path):
    """The DEM is found in both project layouts; 800 m was written otherwise."""
    pre = _pre(WATFLOODPreProcessor, tmp_path)
    _write(pre.get_catchment_path(), elev_mean=[900.])
    _write_dem(pre, 1234., root)
    (pre.settings_dir / 'basin').mkdir(parents=True)
    pre._generate_shd_file()
    lines = (pre.settings_dir / 'basin' / 'bow_shd.r2c').read_text().splitlines()
    grid = lines[next(i for i, line in enumerate(lines) if line.startswith(':EndHeader')) + 1:]
    assert float(grid[7].split()[1]) == pytest.approx(200. / 25., rel=2e-3)  # drainage area, 25 km2 cells
    assert [float(v) for v in grid[16].split()] == [1234., 1234., 0.]
