"""Upstream-gauge constraints and GRU-group parameter multipliers (Tungnaá tributary calibration).

Both are driven by a JSON spec named in the environment variable ``SYMFLUENCE_SUMMA_TRIB_SPEC``
(inherited by calibration worker processes); without it nothing here is active.

Spec keys (all optional)::

    "jgk": {"obs_csv": path (timestamp,value_m3s), "reach": 34, "start": "2008-07-01",
            "end": "2010-05-31", "scale": 1.0}
        -> JGK_SCORE = KGE of complete-month mean flows (months with every obs day present).
    "jdk": {"gru": 31, "area_km2": 50.88, "months": [2, 3], "period": [start, end],
            "band": [4.5, 7.0], "zero": [2.25, 10.5]}
        -> JDK_FLOW = mean simulated daily flow in ``months`` over ``period`` from the GRU's
           averageRoutedRunoff (m/s) x area; JDK_SCORE = 1 inside band, linear to 0 at zero.
    "group_multipliers": {"<pseudo_param>": {"param": "aquiferBaseflowRate", "grus": [34],
                          "bounds": [0.1, 10], "log": true}}
        -> after trialParams.nc is written, ``param`` is multiplied by the pseudo-parameter
           on the HRUs (or GRUs, for GRU-dimensioned parameters) of the listed GRUs.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from symfluence.core.exceptions import ValidationError

SPEC_ENV = 'SYMFLUENCE_SUMMA_TRIB_SPEC'


@lru_cache(maxsize=4)
def _read_spec(path: str) -> dict:
    return json.loads(Path(path).read_text())


def load_spec() -> dict:
    path = os.environ.get(SPEC_ENV)
    return _read_spec(path) if path else {}


def group_multiplier_specs() -> Dict[str, dict]:
    return dict(load_spec().get('group_multipliers', {}))


def apply_group_multipliers(settings_dir: Path, params: Dict, logger=None) -> bool:
    """Scale parameters in trialParams.nc on the configured GRU groups (call after it is written)."""
    import netCDF4 as nc

    specs = {k: v for k, v in group_multiplier_specs().items() if k in params}
    if not specs:
        return True
    settings_dir = Path(settings_dir)
    with nc.Dataset(settings_dir / 'attributes.nc') as a:
        hru2gru = dict(zip(np.asarray(a['hruId'][:]).astype(int).tolist(),
                           np.asarray(a['hru2gruId'][:]).astype(int).tolist()))
    with nc.Dataset(settings_dir / 'trialParams.nc', 'r+') as ds:
        hru_ids = np.asarray(ds['hruId'][:]).astype(int)
        gru_ids = np.asarray(ds['gruId'][:]).astype(int) if 'gruId' in ds.variables else None
        for name, s in specs.items():
            mult = float(np.atleast_1d(np.asarray(params[name], dtype='f8'))[0])
            if not np.isfinite(mult) or mult <= 0:
                raise ValidationError(f'group multiplier {name}={mult}')
            var = ds[s['param']]
            if var.dimensions == ('hru',):
                idx = np.flatnonzero([hru2gru[int(h)] in s['grus'] for h in hru_ids])
            elif var.dimensions == ('gru',) and gru_ids is not None:
                idx = np.flatnonzero(np.isin(gru_ids, s['grus']))
            else:
                raise ValidationError(f"{s['param']} has dims {var.dimensions}; group multiplier needs hru or gru")
            if not len(idx):
                raise ValidationError(f'group multiplier {name}: no units in GRUs {s["grus"]}')
            values = np.asarray(var[:], dtype='f8')
            values[idx] = values[idx] * mult
            var[:] = values
        ds.sync()
    if logger:
        logger.debug(f'Applied group multipliers {list(specs)}')
    return True


def kge(s, o) -> Dict[str, float]:
    r = float(np.corrcoef(s, o)[0, 1])
    alpha = float(np.std(s) / np.std(o))
    beta = float(np.mean(s) / np.mean(o))
    return dict(KGE=1 - float(np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)), r=r, alpha=alpha, beta=beta)


def band_score(x: float, band, zero) -> float:
    lo, hi = band
    zlo, zhi = zero
    if lo <= x <= hi:
        return 1.0
    if x < lo:
        return float(max(0.0, (x - zlo) / (lo - zlo)))
    return float(max(0.0, (zhi - x) / (zhi - hi)))


SEASONS = {'DJF': (12, 1, 2), 'MAM': (3, 4, 5), 'JJA': (6, 7, 8), 'SON': (9, 10, 11)}


def jgk_metrics(daily_sim, spec: dict) -> Dict[str, float]:
    import pandas as pd

    obs = pd.read_csv(spec['obs_csv'], parse_dates=['timestamp']).set_index('timestamp')['value_m3s']
    obs.index = obs.index.normalize()
    obs = obs.loc[spec['start']:spec['end']]
    sim = daily_sim.reindex(obs.index) * float(spec.get('scale', 1.0))
    if sim.isna().any():
        raise ValidationError(f'JGK: simulation missing {int(sim.isna().sum())} obs days')
    month = obs.index.to_period('M')
    counts = obs.groupby(month).count()
    complete = counts[counts == counts.index.days_in_month].index
    o = obs.groupby(month).mean().loc[complete]
    s = sim.groupby(month).mean().loc[complete]
    out = {f'JGK_{k}': v for k, v in kge(s.values, o.values).items()}
    out['JGK_SCORE'] = out['JGK_KGE']
    out['JGK_N_MONTHS'] = float(len(complete))
    for name, months in SEASONS.items():
        m = np.isin(o.index.month, months)
        out[f'JGK_RATIO_{name}'] = float(s[m].mean() / o[m].mean())
    return out


def jdk_metrics(gru_runoff_ms, spec: dict) -> Dict[str, float]:
    """gru_runoff_ms: daily-or-finer series of the GRU's averageRoutedRunoff (m/s)."""
    q = gru_runoff_ms.resample('D').mean() * float(spec['area_km2']) * 1e6
    a, b = spec['period']
    q = q.loc[a:b]
    sel = q[np.isin(q.index.month, spec.get('months', [2, 3]))]
    if sel.empty:
        raise ValidationError('JDK: no simulated days in the late-winter window')
    flow = float(sel.mean())
    return {'JDK_FLOW': flow, 'JDK_SCORE': band_score(flow, spec['band'], spec['zero'])}


def series_from_outputs(summa_dir: Path, mizuroute_dir: Optional[Path], spec: dict):
    import pandas as pd
    import xarray as xr

    jgk_daily = gru_q = None
    if 'jgk' in spec:
        if mizuroute_dir is None:
            raise ValidationError('JGK needs routed output')
        f = sorted(Path(mizuroute_dir).glob('*.nc'))
        if not f:
            raise ValidationError(f'JGK: no mizuRoute output in {mizuroute_dir}')
        with xr.open_dataset(f[0]) as ds:
            axis = next(x for x in ds.IRFroutedRunoff.dims if x != 'time')
            ids = ds.reachID.values if 'reachID' in ds else ds.segId.values
            k = int(np.flatnonzero(ids == int(spec['jgk']['reach']))[0])
            jgk_daily = ds.IRFroutedRunoff.isel({axis: k}).to_series().resample('D').mean()
    if 'jdk' in spec:
        f = sorted(Path(summa_dir).glob('*timestep.nc'))
        if not f:
            raise ValidationError(f'JDK: no SUMMA timestep output in {summa_dir}')
        with xr.open_dataset(f[0]) as ds:
            g = int(np.flatnonzero(ds.gruId.values.astype(int) == int(spec['jdk']['gru']))[0])
            gru_q = ds.averageRoutedRunoff.isel(gru=g).to_series()
        gru_q.index = pd.to_datetime(gru_q.index)
    return jgk_daily, gru_q


def tributary_metrics(summa_dir: Path, mizuroute_dir: Optional[Path], spec: Optional[dict] = None) -> Dict[str, float]:
    spec = load_spec() if spec is None else spec
    if not ('jgk' in spec or 'jdk' in spec or spec.get('gauges')):
        return {}
    out: Dict[str, float] = {}
    if 'jgk' in spec or 'jdk' in spec:
        jgk_daily, gru_q = series_from_outputs(summa_dir, mizuroute_dir, spec)
        if jgk_daily is not None:
            out.update(jgk_metrics(jgk_daily, spec['jgk']))
        if gru_q is not None:
            out.update(jdk_metrics(gru_q, spec['jdk']))
    for g in spec.get('gauges', []):
        # extra gauge scored like JGK (complete-month KGE) at a mizuRoute reach x area scale
        daily = reach_daily(mizuroute_dir, int(g['reach']))
        out.update({k.replace('JGK_', f"{g['name']}_", 1): v for k, v in jgk_metrics(daily, g).items()})
    return out


def reach_daily(mizuroute_dir: Optional[Path], reach: int):
    import xarray as xr

    if mizuroute_dir is None:
        raise ValidationError('gauge scoring needs routed output')
    f = sorted(Path(mizuroute_dir).glob('*.nc'))
    if not f:
        raise ValidationError(f'no mizuRoute output in {mizuroute_dir}')
    with xr.open_dataset(f[0]) as ds:
        axis = next(x for x in ds.IRFroutedRunoff.dims if x != 'time')
        ids = ds.reachID.values if 'reachID' in ds else ds.segId.values
        k = int(np.flatnonzero(ids == reach)[0])
        return ds.IRFroutedRunoff.isel({axis: k}).to_series().resample('D').mean()


def log_trial(params, metrics) -> None:
    """Append one JSON line (params + scalar metrics) per trial to the spec's ``trial_log``; never raises."""
    try:
        path = load_spec().get('trial_log')
        if not path:
            return
        import time

        def scal(v):
            a = np.atleast_1d(np.asarray(v, dtype='f8'))
            return float(a[0]) if a.size else None
        rec = {'t': time.time(), 'pid': os.getpid(),
               'params': {k: scal(v) for k, v in params.items()},
               'metrics': {k: float(v) for k, v in metrics.items()
                           if isinstance(v, (int, float, np.floating)) and np.isfinite(v)}}
        with open(path, 'a') as f:
            f.write(json.dumps(rec) + '\n')
    except (OSError, TypeError, ValueError):
        pass
