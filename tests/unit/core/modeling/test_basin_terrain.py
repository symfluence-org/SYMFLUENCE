"""DEM statistics describe the basin, not the raster around it."""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from symfluence.core.modeling.utilities.basin_terrain import read_basin_terrain

pytestmark = pytest.mark.unit

X0, Y1, RES = 500000, 5510000, 100.0


def _dem(path, z, crs='EPSG:32612'):
    with rasterio.open(path, 'w', driver='GTiff', height=z.shape[0], width=z.shape[1], count=1, dtype='float64',
                       nodata=-9999, crs=crs, transform=from_origin(X0, Y1, RES, RES)) as dst:
        dst.write(z, 1)
    return path


def _basin(*pixels, crs=32612):
    """Polygons covering (row0, col0, row1, col1) pixel blocks."""
    return gpd.GeoDataFrame(geometry=[box(X0 + c0 * RES, Y1 - r1 * RES, X0 + c1 * RES, Y1 - r0 * RES)
                                      for r0, c0, r1, c1 in pixels], crs=crs)


def test_only_pixels_inside_the_basin_count(tmp_path):
    z = np.full((20, 20), 3000.0)
    z[5:10, 5:10], z[10:12, 5:10] = 100.0, 200.0
    terrain = read_basin_terrain(_dem(tmp_path / 'd.tif', z), _basin((5, 5, 10, 10), (10, 5, 12, 10)))
    assert terrain.elevation.size == 35
    assert terrain.mean_elevation == pytest.approx((25 * 100 + 10 * 200) / 35)


def test_basin_in_another_crs(tmp_path):
    z = np.full((20, 20), 3000.0)
    z[5:10, 5:10] = 100.0
    basin = _basin((5, 5, 10, 10)).to_crs(4326)
    assert read_basin_terrain(_dem(tmp_path / 'd.tif', z), basin).mean_elevation == pytest.approx(100.0)


def test_slope_at_the_divide_uses_the_pixel_outside(tmp_path):
    ramp = np.tile(np.arange(20) * 10.0, (20, 1))  # 10 m per 100 m
    terrain = read_basin_terrain(_dem(tmp_path / 'd.tif', ramp), _basin((5, 5, 10, 6)))
    assert terrain.mean_slope == pytest.approx(0.1)
    assert terrain.mean_slope_degrees == pytest.approx(np.degrees(np.arctan(0.1)))


def test_basin_smaller_than_a_pixel(tmp_path):
    basin = gpd.GeoDataFrame(geometry=[box(X0 + 510, Y1 - 540, X0 + 530, Y1 - 510)], crs=32612)
    z = np.arange(400.0).reshape(20, 20)
    assert read_basin_terrain(_dem(tmp_path / 'd.tif', z), basin).mean_elevation == z[5, 5]


def test_nodata_is_ignored(tmp_path):
    z = np.full((20, 20), 100.0)
    z[5, 5:10] = -9999
    terrain = read_basin_terrain(_dem(tmp_path / 'd.tif', z), _basin((5, 5, 10, 10)))
    assert terrain.elevation.size == 20 and terrain.mean_elevation == 100.0


@pytest.mark.parametrize('block', [(100, 100, 110, 110), (0, 0, 5, 5)], ids=['outside_the_raster', 'all_nodata'])
def test_no_data_in_the_basin_is_none(block, tmp_path):
    z = np.full((20, 20), 100.0)
    z[:8, :8] = -9999
    assert read_basin_terrain(_dem(tmp_path / 'd.tif', z), _basin(block)) is None


@pytest.mark.parametrize('rise, aspect', [('north', 180.), ('south', 0.), ('east', 270.), ('west', 90.)])
def test_aspect_is_the_downslope_compass_direction(rise, aspect, tmp_path):
    row, col = np.mgrid[0:20, 0:20] * 10.0
    z = {'north': 200 - row, 'south': row, 'east': col, 'west': 200 - col}[rise]
    terrain = read_basin_terrain(_dem(tmp_path / 'd.tif', z), _basin((5, 5, 10, 10)))
    assert np.cos(np.radians(terrain.mean_aspect - aspect)) == pytest.approx(1.0)


def test_flat_ground_has_no_aspect(tmp_path):
    terrain = read_basin_terrain(_dem(tmp_path / 'd.tif', np.full((20, 20), 5.0)), _basin((5, 5, 10, 10)))
    assert terrain.mean_aspect is None and terrain.mean_slope == 0.0
