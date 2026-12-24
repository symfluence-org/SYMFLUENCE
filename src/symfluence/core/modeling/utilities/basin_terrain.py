# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""Elevation, slope and aspect of the DEM pixels inside a basin.

Domain DEMs are bounding-box rasters, so statistics over all their pixels
describe the surroundings as much as the basin.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import numpy as np

if TYPE_CHECKING:
    import geopandas as gpd

logger = logging.getLogger(__name__)

#: Metres per degree of latitude.
_M_PER_DEG = 111320.0


@dataclass(frozen=True)
class BasinTerrain:
    """Values of the valid DEM pixels inside a basin (1-D, same order)."""

    elevation: np.ndarray  #: m
    slope: np.ndarray      #: m/m; NaN beside a nodata pixel
    aspect: np.ndarray     #: degrees clockwise from north, downslope; NaN where flat

    @property
    def mean_elevation(self) -> float:
        return float(self.elevation.mean())

    @property
    def mean_slope(self) -> Optional[float]:
        """Mean slope (m/m), or None when no pixel has one."""
        known = self.slope[np.isfinite(self.slope)]
        return float(known.mean()) if known.size else None

    @property
    def mean_slope_degrees(self) -> Optional[float]:
        """Mean of the pixel slopes in degrees, or None when no pixel has one."""
        known = self.slope[np.isfinite(self.slope)]
        return float(np.degrees(np.arctan(known)).mean()) if known.size else None

    @property
    def mean_aspect(self) -> Optional[float]:
        """Circular mean aspect (degrees), or None when no pixel has one."""
        known = np.radians(self.aspect[np.isfinite(self.aspect)])
        if not known.size:
            return None
        return float(np.degrees(np.arctan2(np.sin(known).mean(), np.cos(known).mean())) % 360.0)

    def select(self, pixels: np.ndarray) -> 'BasinTerrain':
        """The subset of pixels chosen by a boolean array."""
        return BasinTerrain(self.elevation[pixels], self.slope[pixels], self.aspect[pixels])


def read_basin_terrain(dem_path: Path, basin: 'gpd.GeoDataFrame') -> Optional[BasinTerrain]:
    """Terrain of the DEM pixels inside the polygons of *basin*.

    Pixels count when their centre is inside; for a basin smaller than a pixel,
    those it touches count. Returns None (with a warning) when the DEM has no
    valid pixel in the basin.
    """
    import rasterio
    from rasterio.errors import WindowError
    from rasterio.features import geometry_mask, geometry_window

    with rasterio.open(dem_path) as src:
        if src.crs is None:
            logger.warning(f"DEM {dem_path} has no CRS; assuming that of the catchment shapefile")
        shapes = list((basin.to_crs(src.crs) if src.crs is not None else basin).geometry)
        try:
            # One pixel of margin, so slopes at the divide use both neighbours.
            window = geometry_window(src, shapes, pad_x=1, pad_y=1)
        except WindowError:
            logger.warning(f"DEM {dem_path} does not overlap the catchment")
            return None
        z = src.read(1, window=window).astype('float64')
        transform, nodata = src.window_transform(window), src.nodata
        xres, yres = (abs(r) for r in src.res)
        if (src.crs or basin.crs).is_geographic:
            south, north = rasterio.windows.bounds(window, src.transform)[1::2]
            xres *= _M_PER_DEG * max(np.cos(np.radians((south + north) / 2.0)), 0.1)
            yres *= _M_PER_DEG

    valid = np.isfinite(z) & (z > -100.0)
    if nodata is not None:
        valid &= z != nodata
    inside = geometry_mask(shapes, z.shape, transform, invert=True)
    if not inside.any():
        inside = geometry_mask(shapes, z.shape, transform, invert=True, all_touched=True)
    pixels = inside & valid
    if not pixels.any():
        logger.warning(f"DEM {dem_path} has no valid pixel inside the catchment")
        return None
    if pixels.sum() < 0.95 * inside.sum():
        logger.warning(f"DEM {dem_path}: {1 - pixels.sum() / inside.sum():.0%} of the catchment pixels have no data")

    if min(z.shape) < 2:
        slope = aspect = np.full(z.shape, np.nan)
    else:
        dzdy, dzdx = np.gradient(np.where(valid, z, np.nan), yres, xres)
        slope = np.hypot(dzdx, dzdy)
        # Rows run southwards, so downslope points (east, north) = (-dzdx, dzdy).
        aspect = np.where(slope > 0, np.degrees(np.arctan2(-dzdx, dzdy)) % 360.0, np.nan)
    return BasinTerrain(z[pixels], slope[pixels], aspect[pixels])
