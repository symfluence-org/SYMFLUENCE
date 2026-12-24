"""Physical attributes per SUMMA HRU (unit x elevation band) for the round-3 transfer functions (ADR 0019).

HRUs are elevation bands of hydrofabric units (`hrus.csv`: gruId = divide id, band_lo_m..band_hi_m). Every layer is
put on one common grid (default 100 m, EPSG:3057). A cell is assigned to the HRU of its unit whose band contains the
cell's elevation (clipped to the unit's lowest/highest band, since the bands were cut on a finer DEM). Attributes
are then cell means / class fractions per HRU:

- soil (SoilGrids 2.0): sand, silt, clay, coarse fragments [%], organic carbon [%], bulk density [g/cm3], as
  thickness-weighted means over 0-100 cm (`*_top`) and 100-200 cm (`*_sub`);
- geology (NÍ 1:600k units, grouped into hydrogeological classes `geo_*` by age and rock type, GEO_CLASSES);
- Copernicus HRL wetness (`wet_frac`: permanent/temporary wet and water) and imperviousness (`imperv` [%]);
- `n_cells` (coverage check).

    python -m symfluence.models.summa.hru_attributes HRUS_CSV DIVIDES DEM SOILGRIDS_DIR GEOLOGY WETNESS IMPERV OUT
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CRS = 'EPSG:3057'
# NÍ 1:600k `flokkur` -> hydrogeological class (youngest/most permeable first)
GEO_CLASSES = {
    'bnew': 'holo_lava', 'snew': 'holo_lava', 'bold': 'holo_lava', 'sold': 'holo_lava',   # Holocene lavas
    'hraun': 'up_lava',                       # Upper Pleistocene (< 0.8 Ma) interglacial lavas
    'mob': 'hyalo',                           # Upper Pleistocene hyaloclastite (móberg)
    'gnew': 'plio_pleist',                    # Plio-Pleistocene (0.8-3.3 Ma) basalts
    'gold': 'tertiary',                       # Tertiary (> 3.3 Ma) basalts
    'sgos': 'acid_intr', 'sinn': 'acid_intr', 'binn': 'acid_intr',   # acid extrusives and intrusives
    'sn': 'sediment',                         # Holocene sediments
    '621': 'glacier', '701': 'water', '743': 'water', '746': 'water',
}
GEO_ORDER = ['holo_lava', 'up_lava', 'hyalo', 'plio_pleist', 'tertiary', 'acid_intr', 'sediment', 'glacier', 'water']
SOIL = {'sand': 0.1, 'silt': 0.1, 'clay': 0.1, 'cfvo': 0.1, 'soc': 0.01, 'bdod': 0.01}   # SoilGrids int -> %, %, g/cm3
DEPTHS = {'0-5cm': 5, '5-15cm': 10, '15-30cm': 15, '30-60cm': 30, '60-100cm': 40, '100-200cm': 100}
TOP = ['0-5cm', '5-15cm', '15-30cm', '30-60cm', '60-100cm']


def grid(bounds, res: float):
    from rasterio.transform import from_origin
    x0, y0, x1, y1 = (np.floor(bounds[0] / res) * res, np.floor(bounds[1] / res) * res,
                      np.ceil(bounds[2] / res) * res, np.ceil(bounds[3] / res) * res)
    w, h = int(round((x1 - x0) / res)), int(round((y1 - y0) / res))
    return from_origin(x0, y1, res, res), (h, w)


def warp(src_path: Path, transform, shape, resampling='average', nodata=None) -> np.ndarray:
    """Read a raster onto the common grid (float32, NaN outside/nodata)."""
    import rasterio
    from rasterio.warp import Resampling, reproject
    out = np.full(shape, np.nan, np.float32)
    with rasterio.open(src_path) as s:
        src_nd = s.nodata if nodata is None else nodata
        reproject(rasterio.band(s, 1), out, src_transform=s.transform, src_crs=s.crs, src_nodata=src_nd,
                  dst_transform=transform, dst_crs=CRS, dst_nodata=np.nan,
                  resampling=getattr(Resampling, resampling))
    return out


def burn(gdf, values, transform, shape, fill=0, dtype='int32') -> np.ndarray:
    from rasterio.features import rasterize
    return rasterize(zip(gdf.geometry, values), out_shape=shape, transform=transform, fill=fill, dtype=dtype)


def hru_index(hrus: pd.DataFrame, unit: np.ndarray, elev: np.ndarray) -> np.ndarray:
    """Per cell: row of `hrus` (-1 = no HRU). Elevation outside a unit's bands goes to its lowest/highest band."""
    out = np.full(unit.shape, -1, np.int64)
    h = hrus.reset_index(drop=True)
    m = (unit > 0) & np.isfinite(elev)
    u, z, idx = unit[m], elev[m], np.flatnonzero(m.ravel())
    res = np.full(u.shape, -1, np.int64)
    order = np.argsort(u, kind='stable')
    us, zs = u[order], z[order]
    for g, grp in h.groupby('gruId'):
        lo_i, hi_i = np.searchsorted(us, g), np.searchsorted(us, g, side='right')
        if lo_i == hi_i:
            continue
        grp = grp.sort_values('band_lo_m')
        edges = grp.band_lo_m.to_numpy()[1:]
        k = np.searchsorted(edges, zs[lo_i:hi_i], side='right')       # clipped to first/last band by construction
        res[order[lo_i:hi_i]] = grp.index.to_numpy()[k]
    out.ravel()[idx] = res
    return out


def zonal_mean(idx: np.ndarray, v: np.ndarray, n: int) -> np.ndarray:
    m = (idx >= 0) & np.isfinite(v)
    s = np.bincount(idx[m], weights=v[m].astype(float), minlength=n)
    c = np.bincount(idx[m], minlength=n)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(c > 0, s / c, np.nan)


def build(hrus_csv: Path, divides: Path, dem: Path, soil_dir: Path, geology: Path, wetness: Path, imperv: Path,
          res: float = 100.0) -> pd.DataFrame:
    import geopandas as gpd
    hrus = pd.read_csv(hrus_csv)
    d = gpd.read_parquet(divides).to_crs(CRS)
    d = d[d.id.isin(hrus.gruId.unique())]
    transform, shape = grid(d.total_bounds, res)
    logger.info('grid %s at %g m', shape, res)
    unit = burn(d, d.id.astype('int32'), transform, shape)
    elev = warp(dem, transform, shape)
    idx = hru_index(hrus, unit, elev)
    del unit, elev
    n = len(hrus)
    out = pd.DataFrame({'hruId': hrus.hruId.to_numpy(), 'n_cells': np.bincount(idx[idx >= 0], minlength=n)})
    for p, scale in SOIL.items():
        for part, depths in (('top', TOP), ('sub', ['100-200cm'])):
            acc, wsum = np.zeros(n), 0.0
            for dp in depths:
                v = warp(soil_dir / f'{p}_{dp}_mean.tif', transform, shape, 'bilinear')
                v[(v < 0) | ((v == 0) & (p in ('sand', 'silt', 'clay', 'bdod')))] = np.nan   # nodata, water, ice
                acc += DEPTHS[dp] * zonal_mean(idx, v * scale, n)
                wsum += DEPTHS[dp]
            out[f'{p}_{part}'] = acc / wsum
    g = gpd.read_file(geology).to_crs(CRS)
    g['cls'] = g.flokkur.astype(str).map(GEO_CLASSES).fillna('other')
    codes = {c: i + 1 for i, c in enumerate(GEO_ORDER + ['other'])}
    geo = burn(g, g.cls.map(codes).astype('int32'), transform, shape)
    m = idx >= 0
    tot = np.bincount(idx[m & (geo > 0)], minlength=n)
    for c, i in codes.items():
        cnt = np.bincount(idx[m & (geo == i)], minlength=n)
        with np.errstate(invalid='ignore', divide='ignore'):
            out[f'geo_{c}'] = np.where(tot > 0, cnt / tot, np.nan)
    del geo
    w = warp(wetness, transform, shape, 'nearest', nodata=255)
    w[w >= 253] = np.nan                                     # sea / unclassifiable / outside
    out['wet_frac'] = zonal_mean(idx, np.where(np.isfinite(w), (w > 0).astype(np.float32), np.nan), n)
    del w
    im = warp(imperv, transform, shape, 'average', nodata=255)
    im[im > 100] = np.nan
    out['imperv'] = zonal_mean(idx, im, n)
    return out


def main() -> int:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    for a in ('hrus_csv', 'divides', 'dem', 'soil_dir', 'geology', 'wetness', 'imperv', 'out'):
        ap.add_argument(a, type=Path)
    ap.add_argument('--res', type=float, default=100.0)
    a = ap.parse_args()
    out = build(a.hrus_csv, a.divides, a.dem, a.soil_dir, a.geology, a.wetness, a.imperv, a.res)
    out.to_csv(a.out, index=False)
    logger.info('wrote %s: %d HRUs, %d without cells', a.out, len(out), int((out.n_cells == 0).sum()))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
