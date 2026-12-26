# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""Multivariate diagnostics of a round-3 run for the hypothesis loop (ADR 0019 §2).

Only calibration data are used: the sub-model's gauges (all in the calibration set) inside the calibration window.
Held-out gauges and the validation period never enter this report.

- discharge per gauge: KGE and its parts (r, alpha = variability ratio, beta = bias ratio), log-KGE, seasonal bias;
- hydrological signatures, simulated vs observed: baseflow index (Lyne-Hollick, 3 passes, a = 0.925), recession
  constant (median -dlnQ/dt over recessions of >= 5 days), FDC mid-segment slope (Q33-Q66, log), Q5/Q50 and Q95/Q50,
  flow centroid (day of the water year by which half the annual volume has passed);
- snow cover: MODIS fractional snow cover outside glaciers (LamaH-Ice, per gauge catchment) against the area fraction
  of upland domains with SWE > 10 mm: mean bias by season and snow-cover duration (days > 50 %). MODIS is
  unreliable in the polar-night months (low sun, Nov-Jan): weigh DJF biases accordingly;
- glacier albedo: MODIS glacier albedo (June-August) against SUMMA's glacier-domain snow albedo (where snow lies);
- glacier mass balance per ice cap and year (from the run record).

    python diagnostics.py <fabric> <sub> <tag> <lamah_A_root> [--compare <tag>]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from . import national_calibration as NC
else:  # run as a script: the files lie side by side
    sys.path.insert(0, str(Path(__file__).parent))
    import national_calibration as NC  # type: ignore[no-redef]

SEASONS = {'DJF': (12, 1, 2), 'MAM': (3, 4, 5), 'JJA': (6, 7, 8), 'SON': (9, 10, 11)}
SWE_SNOW = 10.0             # kg m-2: snow-covered
SIGS = ('bfi', 'rec_k', 'fdc_slope', 'q5_q50', 'q95_q50', 'centroid')


# ------------------------------------------------------------------------------------------------ discharge
def kge_parts(s: np.ndarray, o: np.ndarray) -> dict:
    m = np.isfinite(s) & np.isfinite(o)
    s, o = s[m], o[m]
    r = float(np.corrcoef(s, o)[0, 1])
    a, b = float(s.std() / o.std()), float(s.mean() / o.mean())
    return dict(kge=1 - np.sqrt((r - 1) ** 2 + (a - 1) ** 2 + (b - 1) ** 2), r=r, alpha=a, beta=b)


def baseflow_index(q: np.ndarray, a: float = 0.925, passes: int = 3) -> float:
    b = np.asarray(q, float).copy()
    for p in range(passes):
        x = b if p % 2 == 0 else b[::-1]
        f = np.zeros_like(x)
        for i in range(1, len(x)):
            f[i] = a * f[i - 1] + (1 + a) / 2 * (x[i] - x[i - 1])
        f = np.clip(f, 0, x)
        x = x - f
        b = x if p % 2 == 0 else x[::-1]
    return float(b.sum() / np.sum(q))


def recession_k(q: pd.Series, min_len: int = 5) -> float:
    dq = q.diff()
    falling = (dq < 0).to_numpy()
    ks, run = [], 0
    lq = np.log(q.clip(lower=1e-6)).to_numpy()
    for i, f in enumerate(falling):
        run = run + 1 if f else 0
        if run >= min_len:
            ks.append(lq[i - 1] - lq[i])
    return float(np.median(ks)) if ks else np.nan


def signatures(q: pd.Series) -> dict:
    q = q.dropna()
    if len(q) < 365:
        return {k: np.nan for k in SIGS}
    p = np.percentile(q, [5, 33, 50, 66, 95])        # exceedance: Q5 = 95th percentile
    q95, q66, q50, q33, q5 = p                       # (q95 = low flow, q5 = high flow)
    wy = q.index.year + (q.index.month >= 10)
    cent = []
    for _, s in q.groupby(wy):
        if len(s) > 330:
            c = s.cumsum() / s.sum()
            cent.append(int(np.argmax(c.to_numpy() >= 0.5)))
    return dict(bfi=baseflow_index(q.to_numpy()), rec_k=recession_k(q),
                fdc_slope=float((np.log(max(q33, 1e-6)) - np.log(max(q66, 1e-6))) / 0.33),
                q5_q50=float(q5 / q50), q95_q50=float(q95 / q50),
                centroid=float(np.mean(cent)) if cent else np.nan)


def gauge_table(q: pd.DataFrame, obs: pd.DataFrame, gauges: pd.DataFrame, win: slice) -> pd.DataFrame:
    rows = []
    for g in gauges.itertuples():
        u = int(g.gauge)
        if u not in q.columns or str(u) not in obs.columns:
            continue
        df = pd.concat([q[u][win], obs[str(u)][win]], axis=1, keys=['s', 'o']).dropna()
        if len(df) < 2 * 365:
            continue
        row = dict(gauge=u, name=g.name, regime=g.regime, glac=g.glac, n=len(df))
        row.update(kge_parts(df.s.to_numpy(), df.o.to_numpy()))
        row['kge_log'] = NC.kge_log(df.s.to_numpy(), df.o.to_numpy())
        row['mixed'] = (row['kge'] + row['kge_log']) / 2
        for sname, months in SEASONS.items():
            d = df[df.index.month.isin(months)]
            row[f'beta_{sname}'] = float(d.s.mean() / d.o.mean()) if len(d) > 60 else np.nan
        ss, so = signatures(df.s), signatures(df.o)
        for k in SIGS:
            row[f'{k}_sim'], row[f'{k}_obs'] = ss[k], so[k]
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ snow, albedo
def gauge_hrus(fabric: Path, hrus: pd.DataFrame, gauges: pd.DataFrame) -> dict:
    import netCDF4
    with netCDF4.Dataset(Path(fabric) / 'droute' / 'topology.nc') as nc:
        ups = NC.upstream_sets(nc['segId'][:].astype(int), nc['downSegId'][:].astype(int))
    return {int(g): hrus[hrus.gruId.isin(ups(int(g)))].hruId.astype(int).tolist() for g in gauges.gauge}


def domain_series(out: Path, var: str, upland: bool, hru_area: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily var and domain area per HRU for upland (domType 1, or land HRUs) or glacier (domType > 1) domains:
    area-weighted over the HRU's domains of that kind. Returns (value [day, hru], area [day, hru])."""
    import xarray as xr
    vals, areas = [], []
    for run in ('ice', 'land'):
        for f in sorted((out / run).glob('*_day.nc')):
            with xr.open_dataset(f) as d:
                if var not in d:
                    continue
                v = d[var].values
                t = pd.DatetimeIndex(d.time.values) - pd.Timedelta(days=1)
                hid = d.hruId.values.astype(int)
                if v.ndim == 2:
                    v = v[:, :, None]
                if 'DOMarea' in d:
                    sel = (d.domType.values == 1) if upland else (d.domType.values > 1)
                    a = np.where(sel, d.DOMarea.values, 0.0)
                else:                                   # land: one upland domain, area from hrus.csv
                    if not upland:
                        continue
                    a = np.broadcast_to(hru_area.reindex(hid).to_numpy(float)[None, :, None], v.shape).copy()
                a = np.where(np.isfinite(v) & (v > -999) & (v < 1e8), a, 0.0)     # -9999: fill (e.g. no snow albedo)
                w = a.sum(2)
                with np.errstate(invalid='ignore', divide='ignore'):
                    vals.append(pd.DataFrame(np.where(w > 0, (np.nan_to_num(v) * a).sum(2) / w, np.nan), t, hid))
                areas.append(pd.DataFrame(w, t, hid))
    if not vals:
        return pd.DataFrame(), pd.DataFrame()
    v = pd.concat(vals, axis=1).T.groupby(level=0).first().T
    a = pd.concat(areas, axis=1).T.groupby(level=0).first().T
    return v.sort_index(), a.sort_index()


def read_modis(lamah: Path, lamah_id: int) -> pd.DataFrame:
    f = lamah / '2_timeseries' / 'daily' / 'modis_fractional_snow_cover_and_glacier_albedo' / f'ID_{lamah_id}.csv'
    if not f.exists():
        return pd.DataFrame()
    m = pd.read_csv(f, sep=';')
    m.index = pd.to_datetime(dict(year=m.YYYY, month=m.MM, day=m.DD))
    m = m[['fsca_outside_glaciers', 'glacier_albedo']].apply(pd.to_numeric, errors='coerce')
    m['glacier_albedo'] = m.glacier_albedo / 100            # LamaH gives albedo in %
    return m


def snow_table(out: Path, hrus: pd.DataFrame, gauges: pd.DataFrame, ghru: dict, lamah: Path, win: slice
               ) -> pd.DataFrame:
    ha = hrus.set_index('hruId').area_km2 * 1e6
    swe, area = domain_series(out, 'scalarSWE', True, ha)
    alb, galb_area = domain_series(out, 'scalarSnowAlbedo', False, ha)
    gswe, _ = domain_series(out, 'scalarSWE', False, ha)
    rows = []
    for g in gauges.itertuples():
        m = read_modis(lamah, int(g.lamah_id))
        hs = [h for h in ghru.get(int(g.gauge), []) if h in swe.columns]
        if m.empty or not hs:
            continue
        a = area[hs].loc[win]
        sim = ((swe[hs].loc[win] > SWE_SNOW) * a).sum(1) / a.sum(1) * 100
        df = pd.concat([sim, m.fsca_outside_glaciers[win]], axis=1, keys=['s', 'o']).dropna()
        if len(df) < 365:
            continue
        row = dict(gauge=int(g.gauge), name=g.name, regime=g.regime, n=len(df),
                   fsca_bias=float((df.s - df.o).mean()), fsca_rmse=float(np.sqrt(((df.s - df.o) ** 2).mean())))
        for sname, months in SEASONS.items():
            d = df[df.index.month.isin(months)]
            row[f'fsca_bias_{sname}'] = float((d.s - d.o).mean())
        nyr = len(df) / 365.25
        row['scd_sim'], row['scd_obs'] = float((df.s > 50).sum() / nyr), float((df.o > 50).sum() / nyr)
        hg = [h for h in hs if h in alb.columns and galb_area[h].loc[win].max() > 0]
        if hg and m.glacier_albedo[win].notna().sum() > 30:
            wa = galb_area[hg].loc[win]
            snow = gswe[hg].loc[win] > SWE_SNOW
            sa = (alb[hg].loc[win].where(snow) * wa).sum(1) / (wa.where(snow).sum(1))
            jja = lambda s: s[s.index.month.isin((6, 7, 8))]  # noqa: E731
            d = pd.concat([jja(sa), jja(m.glacier_albedo[win])], axis=1, keys=['s', 'o']).dropna()
            if len(d) > 20:
                row['galb_sim'], row['galb_obs'] = float(d.s.mean()), float(d.o.mean())
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ report
def report(fabric: Path, sub: Path, tag: str, lamah: Path, wy0: int = 2007, wy1: int = 2011) -> dict:
    out = sub / 'simulations' / tag
    win = slice(f'{wy0}-10-01', f'{wy1}-09-30')
    q = pd.read_csv(out / 'q_gauges.csv.gz', index_col=0, parse_dates=True) if (out / 'q_gauges.csv.gz').exists() \
        else None
    if q is None:                                    # NC.evaluate runs: route again from the kept output
        import national_run as NR
        ro = pd.concat([NR.gru_runoff(out / r) for r in NC.RUNS], axis=1)
        ro.index = ro.index - pd.Timedelta(days=1)
        q, _, _ = NR.route(fabric, NC._full_runoff(fabric, ro))
        q.to_csv(out / 'q_gauges.csv.gz')
    q.columns = [int(c) for c in q.columns]
    obs = pd.read_csv(sub / 'obs.csv', index_col=0, parse_dates=True)
    gauges = pd.read_csv(sub / 'gauges.csv')
    hrus = pd.read_csv(sub / 'settings' / 'SUMMA' / 'hrus.csv')
    gt = gauge_table(q, obs, gauges, win)
    st = snow_table(out, hrus, gauges, gauge_hrus(fabric, hrus, gauges), lamah, win)
    res = json.loads((out / 'result.json').read_text()) if (out / 'result.json').exists() else {}
    gt.to_csv(out / 'diag_gauges.csv', index=False)
    st.to_csv(out / 'diag_snow.csv', index=False)
    summ = dict(tag=tag, score=res.get('score'), flow_score=res.get('flow_score'), mb_rmse=res.get('mb_rmse'),
                regimes=res.get('regimes'), mb=res.get('mb'))
    reg = gt.groupby('regime')
    summ['by_regime'] = pd.concat([reg[['mixed', 'kge', 'kge_log', 'r', 'alpha', 'beta']].median(),
                                   reg[[f'beta_{s}' for s in SEASONS]].median(),
                                   pd.DataFrame({f'{k}_err': reg[[f'{k}_sim', f'{k}_obs']].apply(lambda d, k=k: (d[f'{k}_sim'] - d[f'{k}_obs']).median()) for k in SIGS})],
                                  axis=1).round(3).to_dict('index')
    if len(st):
        summ['snow'] = st.drop(columns=['gauge', 'name']).groupby('regime').median(numeric_only=True).round(2) \
            .to_dict('index')
    (out / 'diag.json').write_text(json.dumps(summ, indent=1, default=float))
    (out / 'diag.md').write_text(markdown(summ, gt, st))
    return summ


def md_table(df: pd.DataFrame, index: bool = True) -> str:
    """Markdown table without the tabulate dependency (3 significant digits)."""
    d = df.reset_index() if index else df
    cell = lambda v: (f'{v:.3g}' if isinstance(v, (float, np.floating)) and np.isfinite(v)  # noqa: E731
                      else '' if isinstance(v, (float, np.floating)) else str(v))
    rows = [' | '.join(map(str, d.columns)), ' | '.join(['---'] * d.shape[1])]
    rows += [' | '.join(cell(v) for v in r) for r in d.itertuples(index=False)]
    return '\n'.join(f'| {r} |' for r in rows)


def markdown(summ: dict, gt: pd.DataFrame, st: pd.DataFrame) -> str:
    f = lambda v: '' if v is None or (isinstance(v, float) and not np.isfinite(v)) else f'{v:.3g}'  # noqa: E731
    L = [f"# Diagnostics: {summ['tag']}", '',
         f"score {f(summ['score'])} = flow {f(summ['flow_score'])} - 0.1 x mb RMSE {f(summ['mb_rmse'])}", '',
         '## By regime (medians; *_err = sim - obs)', '']
    br = pd.DataFrame(summ['by_regime']).T
    L += [md_table(br), '']
    if summ.get('mb'):
        mb = pd.DataFrame(summ['mb'])
        L += ['## Glacier mass balance (m w.e.)', '',
              md_table(mb.pivot_table(index='cap', columns='wy', values=['mb_sim', 'mb_obs'])), '']
    if 'snow' in summ:
        L += ['## Snow cover (MODIS fSCA outside glaciers, % points; scd = days > 50 %/yr; galb = JJA glacier '
              'albedo)', '', md_table(pd.DataFrame(summ['snow']).T), '']
    cols = ['gauge', 'name', 'regime', 'mixed', 'kge', 'kge_log', 'r', 'alpha', 'beta', 'beta_DJF', 'beta_JJA',
            'bfi_sim', 'bfi_obs', 'rec_k_sim', 'rec_k_obs', 'centroid_sim', 'centroid_obs']
    L += ['## Gauges, worst first', '', md_table(gt.sort_values('mixed')[cols], index=False), '']
    if len(st):
        L += ['## Snow per gauge', '', md_table(st.drop(columns=['n']), index=False), '']
    return '\n'.join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    for a in ('fabric', 'sub'):
        ap.add_argument(a, type=Path)
    ap.add_argument('tag')
    ap.add_argument('lamah', type=Path)
    a = ap.parse_args()
    s = report(a.fabric, a.sub, a.tag, a.lamah)
    print(json.dumps({k: s[k] for k in ('tag', 'score', 'flow_score', 'mb_rmse')}, default=float))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
