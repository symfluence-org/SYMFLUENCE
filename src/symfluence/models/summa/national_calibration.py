# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""National SUMMA calibration on a gauge sub-model (ADR 0015 open item 3, ADR 0017).

A whole-country evaluation costs ~300 CPU-h for five years, so the search runs on a self-contained sub-model: the
GRUs upstream of the calibration gauges (HYPE's cal set, ADR 0013, up to a cost limit), cut out of the national
settings (attributes, trial parameters, the national run's state on 1 Oct 2006) with their own forcing. SUMMA GRUs
are independent columns, so the sub-model reproduces the national run on those GRUs exactly. Runoff from the
sub-model GRUs (zero elsewhere) is routed with dRoute on the whole fabric and scored at the gauges.

Parameters are uniform values (as the Tungnaá priors), searched by sequential DDS in [0, 1] (log space where the
range spans decades). Objective: the mean over the three regimes (glacier, spring-fed, direct-runoff) of the median
`mixed` = (KGE + log-KGE)/2 over the regime's calibration gauges, WY2008-2011 (WY2007 spin-up).

Round 2 (ADR 0017 next steps; `--param-set r2`): the soil and aquifer parameters take one value on Holocene-lava units
(`lava` column of hrus.csv, `classes` command) and another elsewhere, so the spring-fed rivers are not traded against the
direct-runoff ones; `--mb-weight` subtracts weight x RMSE (m w.e.) of the sub-model's annual glacier mass balance per ice
cap against VÍ's (`mb_obs.json`); `--x0` starts from a previous round's best; `--timeout-h` fails a stalled evaluation
(time paused for a forecast cycle does not count).

`calibrate` resumes from <sub_domain>/calib/history.jsonl, and only if the search is the same one: parameters, bounds,
mass-balance weight, window and input files are recorded in calib/setup.json. Move calib/ away before a new round.

    # Mac (the 3-h CARRA archive is here): build the sub-model and its forcing, then copy it to the server
    python national_calibration.py build <fabric> <national_domain> <sub_domain> <gauge_costs.csv> <lamah_root> \\
        <carra_3h_dir> [--cost-max 250] [--wy0 2007 --wy1 2011]
    # server: cut the settings from the national ones there, then calibrate
    python national_calibration.py cut <national_domain> <sub_domain> [--init-tag WY2002-2006]
    python national_calibration.py calibrate <fabric> <sub_domain> --exe .. --procs 20 --n-iter 120
    # round 2: lava classes and glacier mass balance in the sub-model, then calibrate from round 1's best
    python national_calibration.py classes <sub_domain> <lava_frac.csv> <glacier_mb_vi.json> [--lava-min 0.3]
    python national_calibration.py calibrate <fabric> <sub_domain> --exe .. --param-set r2 --mb-weight 0.1 \\
        --x0 <round-1 best.json> --timeout-h 8
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from symfluence.core.exceptions import ConfigurationError, ValidationError
except ImportError:  # standalone remote-host execution
    ConfigurationError = KeyError  # type: ignore[misc,assignment]
    ValidationError = ValueError  # type: ignore[misc,assignment]

sys.path.insert(0, str(Path(__file__).parent))
import national as N  # noqa: E402
import national_run as NR  # noqa: E402

logger = logging.getLogger(__name__)
RUNS = ('ice', 'land')
REGIMES = ('glacier', 'spring-fed', 'direct-runoff')
# CPU cost of an ice HRU relative to a land HRU (national run, WY2002-2006: 31 vs 8.5 CPU-s per HRU-year)
ICE_RATE = 3.6
FAIL_SCORE = -10.0


@dataclass
class Param:
    name: str
    lo: float
    hi: float
    log: bool = False
    dim: str = 'hru'
    cls: str | None = None          # None: every HRU; 'lava' / 'other': the HRUs of that class only

    @property
    def key(self) -> str:
        return self.name if self.cls is None else f'{self.name}@{self.cls}'

    def value(self, u: float) -> float:
        """Physical value of the unit-interval coordinate u."""
        if self.log:
            return float(np.exp(np.log(self.lo) + u * (np.log(self.hi) - np.log(self.lo))))
        return float(self.lo + u * (self.hi - self.lo))

    def unit(self, v: float) -> float:
        v = min(max(v, self.lo), self.hi)
        if self.log:
            return float((np.log(v) - np.log(self.lo)) / (np.log(self.hi) - np.log(self.lo)))
        return float((v - self.lo) / (self.hi - self.lo))


# within localParamInfo/basinParamInfo bounds; narrowed where the full range is not physical for Iceland
PARAMS = [
    Param('k_soil', 1e-6, 1e-2, log=True),
    Param('theta_sat', 0.35, 0.65),
    Param('aquiferBaseflowRate', 1e-9, 1e-5, log=True),
    Param('aquiferBaseflowExp', 1.0, 5.0),
    Param('aquiferScaleFactor', 0.1, 2.0),         # Tungnaá prior 0.99 (localParamInfo bound 0.5)
    Param('qSurfScale', 1.0, 100.0, log=True),
    Param('albedoMax', 0.70, 0.90),
    Param('albedoMinSpring', 0.30, 0.70),
    Param('albedoDecayRate', 1e5, 5e6, log=True),
    Param('tempCritRain', 272.16, 274.16),
    Param('frozenPrecipMultip', 0.7, 1.5),
    Param('glacierTempReduction', 0.0, 4.0),
    Param('routingGammaShape', 2.0, 5.0, dim='gru'),
    Param('routingGammaScale', 1e3, 1e5, log=True, dim='gru'),
]
SOIL = ('k_soil', 'theta_sat', 'aquiferBaseflowRate', 'aquiferBaseflowExp', 'aquiferScaleFactor', 'qSurfScale')
# round 2: the soil/aquifer parameters per lava class (Holocene lava >= --lava-min of the unit), the rest uniform
PARAMS_R2 = [Param(p.name, p.lo, p.hi, p.log, p.dim, cls) for cls in ('lava', 'other') for p in PARAMS
             if p.name in SOIL] + [p for p in PARAMS if p.name not in SOIL]
PARAM_SETS = {'r1': PARAMS, 'r2': PARAMS_R2}
# VÍ ice caps by unit centroid (lat, lat, lon, lon); checked first to last
ICE_CAPS = {'Hofsjökull': (64.65, 65.00, -19.30, -18.45), 'Langjökull': (64.40, 64.90, -20.70, -19.60),
            'Vatnajökull': (63.90, 64.90, -19.10, -15.10)}


# ------------------------------------------------------------------------------------------------ scores
# as hype/national_calibration.py (not imported: that module needs the symfluence package)
def read_lamah(root: Path, path: str) -> pd.Series:
    d = pd.read_csv(Path(root) / 'D_gauges' / path.split('D_gauges/')[-1], sep=';')
    q = pd.Series(d.qobs.to_numpy(float), pd.to_datetime(dict(year=d.YYYY, month=d.MM, day=d.DD)))
    return q.where(q >= 0)


def kge(sim: np.ndarray, obs: np.ndarray) -> float:
    m = np.isfinite(sim) & np.isfinite(obs)
    if m.sum() < 365:
        return np.nan
    s, o = sim[m], obs[m]
    r = np.corrcoef(s, o)[0, 1]
    return 1 - np.sqrt((r - 1) ** 2 + (s.std() / o.std() - 1) ** 2 + (s.mean() / o.mean() - 1) ** 2)


def kge_log(sim: np.ndarray, obs: np.ndarray) -> float:
    """KGE of log flows (offset 1 % of the mean observed flow): weights low flows and baseflow."""
    eps = 0.01 * np.nanmean(obs)
    return kge(np.log(np.asarray(sim, float) + eps), np.log(np.asarray(obs, float) + eps))


# ------------------------------------------------------------------------------------------------ sub-model
def upstream_sets(ids: np.ndarray, toid: np.ndarray):
    up: dict = {}
    for a, t in zip(ids.astype(int), toid.astype(int)):
        up.setdefault(t, []).append(a)

    def ups(u: int) -> set:
        out, stack = set(), [int(u)]
        while stack:
            x = stack.pop()
            if x not in out:
                out.add(x)
                stack += up.get(x, [])
        return out
    return ups


def select_gauges(fabric: Path, costs: pd.DataFrame, cost_max: float) -> tuple[pd.DataFrame, set]:
    """Calibration gauges (set == 'cal', cost = land HRUs + 4 x ice HRUs <= cost_max) and the union of their
    upstream units."""
    dv = N._table(fabric, 'divides')
    ups = upstream_sets(dv.id.to_numpy(), dv.toid.fillna(0).to_numpy())
    g = costs[(costs.set == 'cal') & (costs.cost <= cost_max)].copy()
    units = set().union(*[ups(int(u)) for u in g.gauge])
    return g.reset_index(drop=True), units


def build(a) -> int:
    """Mac side: gauges, HRU table, observations and forcing of the sub-model in <sub_domain>."""
    sub = Path(a.sub_domain)
    costs = pd.read_csv(a.gauge_costs)
    g, units = select_gauges(Path(a.fabric), costs, a.cost_max)
    hrus = pd.read_csv(Path(a.national_domain) / 'settings' / 'SUMMA' / 'hrus.csv')
    h = hrus[hrus.gruId.isin(units)].reset_index(drop=True)      # national order kept (= attribute order)
    (sub / 'settings' / 'SUMMA').mkdir(parents=True, exist_ok=True)
    h.to_csv(sub / 'settings' / 'SUMMA' / 'hrus.csv', index=False)
    g.to_csv(sub / 'gauges.csv', index=False)
    # observations: LamaH-Ice daily discharge at each gauge
    link = pd.read_csv(Path(a.national_domain) / 'calibration' / 'national_v1' / 'gauges.csv').set_index('lamah_id')
    ts_daily = link['ts_daily'].to_dict()
    obs = pd.DataFrame({int(r.gauge): read_lamah(Path(a.lamah_root), ts_daily[r.lamah_id])
                        for r in g.itertuples()})
    obs[f'{a.wy0 - 1}-10-01':f'{a.wy1}-09-30'].to_csv(sub / 'obs.csv')
    for wy in range(a.wy0, a.wy1 + 1):
        N.write_forcing(Path(a.fabric), sub, Path(a.carra_3h), wy, hrus=h)
    info = dict(gauges=len(g), regimes=g.regime.value_counts().to_dict(), units=len(units),
                hrus={r: int((h.run == r).sum()) for r in RUNS}, wy=[a.wy0, a.wy1], cost_max=a.cost_max)
    (sub / 'build.json').write_text(json.dumps(info, indent=1))
    logger.info('sub-model: %s', info)
    return 0


def classes(a) -> int:
    """Round 2 inputs in <sub_domain>: hrus.csv `lava` (unit Holocene lava fraction >= --lava-min) and mb_obs.json
    (VÍ annual glacier mass balance, from calibration/glacier_mb_vi.json)."""
    sub = Path(a.sub_domain)
    f = sub / 'settings' / 'SUMMA' / 'hrus.csv'
    h = pd.read_csv(f)
    lv = pd.read_csv(a.lava_csv).set_index('id').iloc[:, 0]
    h['lava'] = h.gruId.map(lv).fillna(0).to_numpy() >= a.lava_min
    h.to_csv(f, index=False)
    shutil.copy2(a.mb_json, sub / 'mb_obs.json')
    ice = h[h.run == 'ice']
    names: list = [ice_cap(r.latitude, r.longitude) for r in ice.itertuples()]
    caps = pd.Series(names).value_counts(dropna=False)
    info = dict(lava_min=a.lava_min, lava_hrus={r: int(h.lava[h.run == r].sum()) for r in RUNS},
                lava_area_frac=round(float(h.area_km2[h.lava].sum() / h.area_km2.sum()), 3),
                ice_hrus_by_cap={str(k): int(v) for k, v in caps.items()})
    (sub / 'classes.json').write_text(json.dumps(info, indent=1))
    logger.info('classes: %s', info)
    return 0


def _isel(path: Path, out: Path, hru_i: np.ndarray, gru_i: np.ndarray) -> None:
    import xarray as xr
    with xr.open_dataset(path, decode_times=False, mask_and_scale=False) as ds:
        sel = {k: v for k, v in (('hru', hru_i), ('gru', gru_i)) if k in ds.dims}
        d = ds.isel(sel).load()
    for v in d.variables.values():
        v.encoding = {k: x for k, x in v.encoding.items() if k in ('dtype', '_FillValue')}
    fmt = 'NETCDF4_CLASSIC' if 'classic' in (d.encoding.get('format', '') or '').lower() else 'NETCDF4'
    d.to_netcdf(out, format=fmt)


def cut(a) -> int:
    """Server side: settings/SUMMA/<run>/ of the sub-model from the national ones there (same decisions, tables,
    parameters; attributes, trial parameters and the initial state subset to the sub-model GRUs)."""
    import xarray as xr
    nat, sub = Path(a.national_domain) / 'settings' / 'SUMMA', Path(a.sub_domain) / 'settings' / 'SUMMA'
    h = pd.read_csv(sub / 'hrus.csv')
    for run in RUNS:
        src, dst = nat / run, sub / run
        dst.mkdir(parents=True, exist_ok=True)
        for f in src.iterdir():
            if f.suffix in ('.txt', '.TBL') and not f.name.startswith(('fileManager', 'forcing_')):
                shutil.copy2(f, dst / f.name)
        with xr.open_dataset(src / 'attributes.nc') as at:
            hid, gid = at.hruId.values.astype(int), at.gruId.values.astype(int)
        keep = h[h.run == run]
        hru_i = np.flatnonzero(np.isin(hid, keep.hruId))
        gru_i = np.flatnonzero(np.isin(gid, keep.gruId))
        if not np.array_equal(hid[hru_i], keep.hruId.to_numpy()):
            raise ValidationError(f'{run}: sub-model HRU order differs from the national attributes')
        _isel(src / 'attributes.nc', dst / 'attributes.nc', hru_i, gru_i)
        _isel(src / 'trialParams.nc', dst / 'trialParams_base.nc', hru_i, gru_i)
        _isel(src / f'restart_{run}_{a.init_tag}.nc', dst / 'init.nc', hru_i, gru_i)
        logger.info('%s: %d GRUs, %d HRUs', run, len(gru_i), len(hru_i))
    return 0


# ------------------------------------------------------------------------------------------------ evaluation
def write_params(sub: Path, x: np.ndarray, params=PARAMS) -> dict:
    """settings/SUMMA/<run>/trialParams.nc = the base file with each parameter set to its value: uniformly, or on
    the HRUs of its class (hrus.csv `lava`; the HRU order is the attributes' order)."""
    import xarray as xr
    if len(x) != len(params):
        raise ValidationError(f'{len(x)} values for {len(params)} parameters')
    vals = {p.key: p.value(u) for p, u in zip(params, x)}
    h = pd.read_csv(sub / 'settings' / 'SUMMA' / 'hrus.csv') if any(p.cls for p in params) else None
    for run in RUNS:
        d = sub / 'settings' / 'SUMMA' / run
        tp = xr.load_dataset(d / 'trialParams_base.nc')
        if h is not None:
            lava = h.loc[h.run == run, 'lava'].to_numpy(bool)
            if len(lava) != tp.sizes['hru']:
                raise ValidationError(f'{run}: hrus.csv has {len(lava)} HRUs, trialParams {tp.sizes["hru"]}')
        for p in params:
            n = tp.sizes[p.dim]
            if p.cls is None:
                tp[p.name] = ((p.dim,), np.full(n, vals[p.key]))
                continue
            v = tp[p.name].values.astype(float).copy() if p.name in tp else np.full(n, np.nan)
            v[lava if p.cls == 'lava' else ~lava] = vals[p.key]
            tp[p.name] = ((p.dim,), v)
        tmp = d / 'trialParams.tmp.nc'
        tp.to_netcdf(tmp)
        tmp.rename(d / 'trialParams.nc')
    return vals


class Pauser:
    """Stops this calibration's SUMMA processes (SIGSTOP) while a forecast cycle runs on the host and continues
    them after (SIGCONT), so the live forecast keeps its timing. `clock` stands still while they are stopped."""

    def __init__(self, marker: str, busy_pattern: str = r'landslikan_forecast\.(cli|summa_cycle)', every: float = 15):
        self.marker, self.busy, self.every = marker, busy_pattern, every
        self.stopped, self._halt = False, threading.Event()
        self._paused_s, self._since = 0.0, None       # finished pauses; start of the current one
        self._lock = threading.Lock()
        self._held: set = set()                       # processes sent SIGSTOP in this pause
        self.t = threading.Thread(target=self._loop, daemon=True)

    def _pids(self, pattern: str) -> list:
        r = subprocess.run(['pgrep', '-f', pattern], capture_output=True, text=True)
        return [int(p) for p in r.stdout.split() if int(p) != os.getpid()]

    def _signal(self, sig) -> None:
        pids = set(self._pids(self.marker))
        if sig == signal.SIGSTOP:
            self._held |= pids
        else:       # also those that no longer match: a child stopped between fork and exec has a new command line
            pids |= self._held
            self._held = set()
        for p in pids:
            try:
                os.kill(p, sig)
            except (ProcessLookupError, PermissionError):
                pass

    @property
    def paused_s(self) -> float:
        """Seconds paused so far, the current pause included."""
        with self._lock:
            return self._paused_s + (time.monotonic() - self._since if self._since is not None else 0.0)

    def clock(self) -> float:
        """Seconds (from an arbitrary start) that pass only while the calibration may run."""
        with self._lock:
            return (time.monotonic() if self._since is None else self._since) - self._paused_s

    def _resume(self) -> None:
        self._signal(signal.SIGCONT)
        with self._lock:
            self.stopped = False
            self._paused_s += time.monotonic() - self._since
            self._since = None

    def _check(self) -> None:
        busy = bool(self._pids(self.busy))
        if busy and not self.stopped:
            with self._lock:
                self.stopped, self._since = True, time.monotonic()
            self._signal(signal.SIGSTOP)
            logger.info('forecast cycle running: calibration paused')
        elif not busy and self.stopped:
            self._resume()
            logger.info('calibration continued')
        elif self.stopped:
            self._signal(signal.SIGSTOP)      # blocks started after the pause

    def _loop(self) -> None:
        failed = False
        while not self._halt.wait(self.every):
            try:
                self._check()
                failed = False
            except OSError as e:              # e.g. no process to spare for pgrep; a dead thread never continues
                if not failed:
                    logger.warning('pause check failed: %s', e)
                failed = True

    def __enter__(self):
        self.t.start()
        return self

    def __exit__(self, *exc):
        self._halt.set()
        self.t.join()
        if self.stopped:
            self._resume()


def procs_split(h: pd.DataFrame, procs: int) -> dict:
    cost = {'ice': ICE_RATE * (h.run == 'ice').sum(), 'land': float((h.run == 'land').sum())}
    n_ice = int(np.clip(round(procs * cost['ice'] / (cost['ice'] + cost['land'])), 1, procs - 1))
    return {'ice': n_ice, 'land': procs - n_ice}


def mixed_scores(q: pd.DataFrame, obs: pd.DataFrame, gauges: pd.DataFrame, win: slice) -> pd.DataFrame:
    rows = []
    for g in gauges.itertuples():
        u = int(g.gauge)
        if u not in q.columns or str(u) not in obs.columns:
            continue
        df = pd.concat([q[u][win], obs[str(u)][win]], axis=1, keys=['s', 'o']).dropna()
        if len(df) < 2 * 365:
            continue
        k, kl = kge(df.s.to_numpy(), df.o.to_numpy()), kge_log(df.s.to_numpy(), df.o.to_numpy())
        rows.append(dict(gauge=u, name=g.name, regime=g.regime, kge=k, kge_log=kl, mixed=(k + kl) / 2,
                         bias=df.s.mean() / df.o.mean(), n=len(df)))
    return pd.DataFrame(rows)


def objective(sc: pd.DataFrame) -> tuple[float, dict]:
    med = {r: float(sc.loc[sc.regime == r, 'mixed'].median()) for r in REGIMES if (sc.regime == r).any()}
    return float(np.mean(list(med.values()))), med


def ice_cap(lat: float, lon: float) -> str | None:
    for name, (la0, la1, lo0, lo1) in ICE_CAPS.items():
        if la0 <= lat <= la1 and lo0 <= lon <= lo1:
            return name
    return None


def glacier_mb(ice_out: Path, hrus: pd.DataFrame, wys: range) -> pd.DataFrame:
    """Annual specific mass balance (m w.e.) of the sub-model's glacier domains per VÍ ice cap and water year:
    change over the year of glacier-domain SWE + glacier ice (scalarGlceWE), weighted by glacier area at the start
    of the year. Daily output is stamped at the end of the day: the value stamped 1 Oct closes the water year."""
    import xarray as xr
    cap = {int(r.hruId): ice_cap(r.latitude, r.longitude) for r in hrus[hrus.run == 'ice'].itertuples()}
    acc: dict = {}
    for f in sorted(Path(ice_out).glob('*_day.nc')):
        with xr.open_dataset(f) as d:
            glac = (d.domType.values > 1)                              # 1: upland; glacier domains above
            t = pd.DatetimeIndex(d.time.values)
            caps = np.array([cap.get(int(h)) for h in d.hruId.values], dtype=object)
            w = d.scalarSWE.values + d.scalarGlceWE.values                       # kg m-2, (time, hru, dom)
            for wy in wys:
                i0, i1 = t.get_indexer([pd.Timestamp(f'{wy - 1}-10-01'), pd.Timestamp(f'{wy}-10-01')],
                                       method='nearest')
                a = d.DOMarea.values[i0]
                ok = glac & (a > 0) & np.isfinite(w[i0]) & np.isfinite(w[i1]) & (np.abs(w[i0]) < 1e8)
                dm = (w[i1] - w[i0]) / 1000.0
                for c in set(caps) - {None}:
                    m = ok & (caps == c)[:, None]
                    s = acc.setdefault((c, wy), [0.0, 0.0])
                    s[0] += float((dm * a)[m].sum())
                    s[1] += float(a[m].sum())
    return pd.DataFrame([dict(cap=c, wy=wy, mb_sim=v[0] / v[1], area_km2=v[1] / 1e6)
                         for (c, wy), v in sorted(acc.items()) if v[1] > 0])


def mb_penalty(mb: pd.DataFrame, obs: dict) -> tuple[float, pd.DataFrame]:
    """RMSE (m w.e.) of simulated vs VÍ annual mass balance over the ice caps and years both have."""
    mb = mb.copy()
    mb['mb_obs'] = [obs.get(c, {}).get(str(wy), np.nan) for c, wy in zip(mb.cap, mb.wy)]
    ok = mb.dropna(subset=['mb_sim', 'mb_obs'])
    return (float(np.sqrt(((ok.mb_sim - ok.mb_obs) ** 2).mean())) if len(ok) else np.nan), mb


@dataclass
class Setup:
    fabric: Path
    sub: Path
    exe: Path
    procs: int
    wy0: int
    wy1: int
    spinup: int = 1
    niceness: int = 19
    timeout_s: float | None = None
    params: tuple = tuple(PARAMS)
    mb_weight: float = 0.0


def mb_years(s: Setup) -> range:
    """Water years of the mass-balance term: the window after the spin-up."""
    return range(s.wy0 + s.spinup, s.wy1 + 1)


def read_mb_obs(s: Setup) -> dict:
    """VÍ's annual balances {cap: {year: ba}}; an error if none is for an ice cap of the sub-model and a scored
    year, since every evaluation would then fail on a missing mass-balance term."""
    f = s.sub / 'mb_obs.json'
    if not f.exists():
        raise ValidationError(f'--mb-weight {s.mb_weight} needs {f}: run the `classes` command first')
    obs = json.loads(f.read_text())['ba']
    h = pd.read_csv(s.sub / 'settings' / 'SUMMA' / 'hrus.csv')
    caps = {c for r in h[h.run == 'ice'].itertuples() if (c := ice_cap(r.latitude, r.longitude))}
    have = [(c, wy) for c in caps for wy in mb_years(s)
            if (v := obs.get(c, {}).get(str(wy))) is not None and np.isfinite(v)]
    if not have:
        raise ValidationError(
            f'--mb-weight {s.mb_weight}: {f} has no glacier mass balance to compare with. Sub-model ice caps: '
            f'{sorted(caps) or "none"}; scored water years: {s.wy0 + s.spinup}-{s.wy1}; observed: '
            f'{ {c: f"{min(v)}-{max(v)}" for c, v in obs.items() if v} }. Use --mb-weight 0 or fix the observations.')
    return obs


def evaluate(s: Setup, x: np.ndarray, tag: str, keep: bool = False) -> dict:
    """Run the sub-model with parameters x, route, score. Returns {score, regimes, seconds, scores (DataFrame)}."""
    t0 = time.time()
    mb_obs = read_mb_obs(s) if s.mb_weight else {}
    vals = write_params(s.sub, x, s.params)
    h = pd.read_csv(s.sub / 'settings' / 'SUMMA' / 'hrus.csv')
    out = s.sub / 'simulations' / tag
    shutil.rmtree(out, ignore_errors=True)
    forcing = {r: [f'{r}_WY{wy}.nc' for wy in range(s.wy0, s.wy1 + 1)] for r in RUNS}
    res = dict(tag=tag, params=vals, score=FAIL_SCORE, regimes={})
    try:
        with Pauser(str(s.sub / 'settings' / 'SUMMA')) as pz:
            run = NR.run_both(s.sub, 'cal', f'{s.wy0 - 1}-10-01 03:00', f'{s.wy1}-10-01 00:00', forcing, out,
                              {r: 'init.nc' for r in RUNS}, procs_split(h, s.procs), exe=s.exe,
                              niceness=s.niceness, merge=False, timeout_s=s.timeout_s,
                              clock=pz.clock)
        res['run'] = {r: {k: v for k, v in d.items() if k != 'restart'} for r, d in run.items()}
        res['paused_s'] = round(pz.paused_s)
        ro = pd.concat([NR.gru_runoff(out / r) for r in RUNS], axis=1)
        ro.index = ro.index - pd.Timedelta(days=1)          # daily output stamped at the end of the day
        t1 = time.time()
        q, mb, _ = NR.route(s.fabric, _full_runoff(s.fabric, ro))
        res['route_s'] = round(time.time() - t1)
        res['mass_balance_rel'] = float(mb.get('relative_residual', np.nan))
        obs = pd.read_csv(s.sub / 'obs.csv', index_col=0, parse_dates=True)
        g = pd.read_csv(s.sub / 'gauges.csv')
        sc = mixed_scores(q, obs, g, slice(f'{s.wy0 - 1 + s.spinup}-10-01', f'{s.wy1}-09-30'))
        score_val, regimes = objective(sc)
        res['flow_score'] = score_val
        if s.mb_weight:
            mb = glacier_mb(out / 'ice', h, mb_years(s))
            rmse, mb = mb_penalty(mb, mb_obs)
            res['mb_rmse'], res['mb'] = rmse, mb.round(3).to_dict('records')
            if not np.isfinite(rmse):
                res['error'] = 'no simulated mass balance for the observed ice caps and years'
            score_val = score_val - s.mb_weight * rmse
        res['score'], res['regimes'] = score_val, regimes
        res['scores'] = sc
        if not np.isfinite(score_val):
            res['score'] = FAIL_SCORE
    except Exception as e:  # noqa: BLE001  (a parameter set SUMMA cannot run scores FAIL_SCORE)
        logger.warning('%s failed: %s', tag, e)
        res['error'] = repr(e)[:500]
    finally:
        if not keep:
            shutil.rmtree(out, ignore_errors=True)
    res['seconds'] = round(time.time() - t0)
    return res


_UNITS: dict = {}


def _full_runoff(fabric: Path, ro: pd.DataFrame) -> pd.DataFrame:
    """Sub-model GRU runoff on every fabric unit (zero outside the sub-model), as dRoute needs."""
    if fabric not in _UNITS:
        import netCDF4
        with netCDF4.Dataset(Path(fabric) / 'droute' / 'topology.nc') as nc:
            _UNITS[fabric] = nc['segId'][:].astype(int)
    seg = _UNITS[fabric]
    full = pd.DataFrame(0.0, index=ro.index, columns=seg)
    full[ro.columns] = ro.to_numpy()
    return full


# ------------------------------------------------------------------------------------------------ search
def dds_step(best: np.ndarray, it: int, n_it: int, rng: np.random.Generator, r: float = 0.2) -> np.ndarray:
    """One DDS candidate (Tolson & Shoemaker 2007) in [0, 1]^d, reflecting at the bounds."""
    d = len(best)
    p = max(1.0 - np.log(it + 1) / np.log(n_it + 1), 1.0 / d)
    sel = rng.random(d) < p
    if not sel.any():
        sel[rng.integers(d)] = True
    x = best.copy()
    x[sel] += r * rng.standard_normal(sel.sum())
    x = np.where(x < 0, -x, x)
    x = np.where(x > 1, 2 - x, x)
    return np.clip(x, 0, 1)


def prior_x(sub: Path, params=PARAMS, x0: dict | None = None) -> np.ndarray:
    """The starting point: `x0` ({name or name@class: value}, e.g. a previous round's best `params`; a class
    parameter missing there takes its plain name's value), else the national run's values."""
    import xarray as xr
    tp = xr.load_dataset(sub / 'settings' / 'SUMMA' / 'land' / 'trialParams_base.nc')
    lo_hi_mid = []
    for p in params:
        if x0 is not None and (p.key in x0 or p.name in x0):
            lo_hi_mid.append(p.unit(float(x0.get(p.key, x0.get(p.name)))))
            continue
        v = float(tp[p.name].values.ravel()[0]) if p.name in tp else None
        if v is None:      # not in the template's trial parameters: localParamInfo default
            v = _default(sub, p.name)
        lo_hi_mid.append(p.unit(v))
    return np.array(lo_hi_mid)


def _default(sub: Path, name: str) -> float:
    for f in ('localParamInfo.txt', 'basinParamInfo.txt'):
        for line in (sub / 'settings' / 'SUMMA' / 'land' / f).read_text().splitlines():
            m = re.match(rf'\s*{name}\s*\|\s*([-+0-9.eEdD]+)', line)
            if m:
                return float(m.group(1).replace('d', 'e').replace('D', 'e'))
    raise ConfigurationError(name)


def search_setup(s: Setup) -> dict:
    """What makes two evaluations comparable: parameters (in the order of x), objective and input files."""
    st = s.sub / 'settings' / 'SUMMA'
    files = [s.sub / 'gauges.csv', s.sub / 'obs.csv', st / 'hrus.csv']
    files += [st / r / f for r in RUNS for f in ('trialParams_base.nc', 'init.nc')]
    files += [s.sub / 'mb_obs.json'] if s.mb_weight else []
    return dict(params=[dict(key=p.key, lo=p.lo, hi=p.hi, log=p.log, dim=p.dim) for p in s.params],
                mb_weight=s.mb_weight, wy0=s.wy0, wy1=s.wy1, spinup=s.spinup,
                inputs={str(f.relative_to(s.sub)): hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else None
                        for f in files})


def setup_differences(old: dict, new: dict) -> list:
    """Differences between two `search_setup`s, in words."""
    a, b = [p['key'] for p in old['params']], [p['key'] for p in new['params']]
    out = []
    if a != b:
        out.append(f'parameters: the history has {len(a)}, this run {len(b)} (only in the history: '
                   f'{[k for k in a if k not in b]}, only in this run: {[k for k in b if k not in a]})')
    byk = {p['key']: p for p in old['params']}
    out += [f'{p["key"]}: the history has {byk[p["key"]]}, this run {p}' for p in new['params']
            if p['key'] in byk and byk[p['key']] != p]
    out += [f'{k}: the history has {old.get(k)}, this run {new[k]}' for k in ('mb_weight', 'wy0', 'wy1', 'spinup')
            if old.get(k) != new[k]]
    oi, ni = old.get('inputs', {}), new['inputs']
    out += [f'{f}: changed since the search began' for f in ni if f in oi and oi[f] != ni[f]]
    return out


def history_differences(hist: list, s: Setup) -> list:
    """What the evaluations themselves say against continuing them with setup s (all there is to go by in a history
    without setup.json): parameter keys, the values the bounds give, and the mass-balance term of the score."""
    keys = [p.key for p in s.params]
    for e in hist:
        at = f'evaluation {e.get("it", "?")}'
        k = e.get('param_set') or list(e.get('params', {})) or None
        if len(e['x']) != len(keys) or (k is not None and k != keys):
            return [f'parameters: {at} has {len(e["x"])}, this run {len(keys)} (only in the history: '
                    f'{[q for q in k or [] if q not in keys]}, only in this run: '
                    f'{[q for q in keys if k is not None and q not in k]})']
        for p, u in zip(s.params, e['x']):
            v = e.get('params', {}).get(p.key)
            if v is not None and not np.isclose(v, p.value(u), rtol=1e-9, atol=0):
                return [f'{p.key}: {at} has {v:.6g}, the bounds of this run give {p.value(u):.6g}']
        rmse = e.get('mb_rmse')
        if rmse is None and (e.get('error') or e['score'] <= FAIL_SCORE):
            continue                                    # failed before that term: says nothing about the objective
        if (rmse is not None) != bool(s.mb_weight):
            return [f'mb_weight: {at} was scored {"with" if rmse is not None else "without"} the glacier '
                    f'mass-balance term, this run has {s.mb_weight}']
        if rmse and np.isfinite(rmse) and e['score'] > FAIL_SCORE and 'flow_score' in e:
            if not np.isclose(e['flow_score'] - s.mb_weight * rmse, e['score'], rtol=0, atol=1e-9):
                return [f'mb_weight: {at} was scored with {(e["flow_score"] - e["score"]) / rmse:.6g}, this run has '
                        f'{s.mb_weight}']
    return []


def check_resume(s: Setup, hist: list, seed: int, x0: dict | None) -> None:
    """Refuse to continue a history made with another setup, else record this one in calib/setup.json. The seed and
    x0 only choose where the search goes, not what a score means: a change is allowed, with a warning."""
    f = s.sub / 'calib' / 'setup.json'
    new = search_setup(s)
    if hist:
        old = json.loads(f.read_text()) if f.exists() else None
        diff = (setup_differences(old, new) if old else []) or history_differences(hist, s)
        if diff:
            raise ValidationError(
                f'{f.parent / "history.jsonl"} ({len(hist)} evaluations) is from a different search:\n  '
                + '\n  '.join(diff) + f'\nTo start a new search, move {f.parent} away first (e.g. to calib_r1; an --x0 '
                'file in it moves too). To continue the old one, use its options and input files.')
        if old:
            if x0 is not None and x0 != old.get('x0'):
                logger.warning('--x0 differs from the one this search started from: ignored, it only sets evaluation 0')
            if seed != old.get('seed'):
                logger.warning('continuing with seed %s, the search began with %s', seed, old.get('seed'))
            return
        logger.warning('%s has no setup.json: parameters and objective agree as far as its entries show, but not '
                       'checked: window (this run: WY%d-%d, %d spin-up), input files, x0. Recording the present setup.',
                       f.parent, s.wy0, s.wy1, s.spinup)
        new['note'] = f'recorded at evaluation {len(hist)}; window, inputs, seed and x0 before that are not known'
    tmp = f.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(new, seed=seed, x0=x0), indent=1, default=float))
    tmp.rename(f)


def calibrate(s: Setup, n_iter: int, seed: int = 1, x0: dict | None = None) -> dict:
    """Sequential DDS from the prior (or x0); resumes from <sub>/calib/history.jsonl if that is the same search
    (`check_resume`; n_iter may change)."""
    if s.mb_weight:
        read_mb_obs(s)
    cal = s.sub / 'calib'
    cal.mkdir(exist_ok=True)
    hist_f = cal / 'history.jsonl'
    hist = [json.loads(x) for x in hist_f.read_text().splitlines()] if hist_f.exists() else []
    check_resume(s, hist, seed, x0)
    rng = np.random.default_rng([seed, len(hist)])    # a resumed search continues with a fresh stream
    best = max(hist, key=lambda e: e['score']) if hist else None
    for it in range(len(hist), n_iter):
        x = prior_x(s.sub, s.params, x0) if best is None else dds_step(np.array(best['x']), it, n_iter, rng)
        res = evaluate(s, x, f'e{it:04d}')
        sc = res.pop('scores', None)
        res.update(it=it, x=[float(v) for v in x], param_set=[p.key for p in s.params])
        if sc is not None and len(sc):
            sc.to_csv(cal / f'scores_e{it:04d}.csv', index=False)
        with open(hist_f, 'a') as f:
            f.write(json.dumps(res, default=float) + '\n')
        if best is None or res['score'] > best['score']:
            best = res
            (cal / 'best.json').write_text(json.dumps(best, indent=1, default=float))
        logger.info('it %d: %.3f %s (best %.3f, %d s)', it, res['score'],
                    {k: round(v, 2) for k, v in res['regimes'].items()}, best['score'], res['seconds'])
    return best if best is not None else {}


def main() -> int:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    b = sp.add_parser('build')
    for k in ('fabric', 'national_domain', 'sub_domain', 'gauge_costs', 'lamah_root', 'carra_3h'):
        b.add_argument(k)
    b.add_argument('--cost-max', type=float, default=250)
    cl = sp.add_parser('classes')
    cl.add_argument('sub_domain')
    cl.add_argument('lava_csv')
    cl.add_argument('mb_json')
    cl.add_argument('--lava-min', type=float, default=0.3)
    c = sp.add_parser('cut')
    c.add_argument('national_domain')
    c.add_argument('sub_domain')
    c.add_argument('--init-tag', default='WY2002-2006')
    k = sp.add_parser('calibrate')
    k.add_argument('fabric')
    k.add_argument('sub_domain')
    k.add_argument('--n-iter', type=int, default=120)
    k.add_argument('--seed', type=int, default=1)
    e = sp.add_parser('evaluate', help='one run with the prior (or --x json) and keep its output')
    e.add_argument('fabric')
    e.add_argument('sub_domain')
    e.add_argument('--x')
    e.add_argument('--tag', default='prior')
    for p in (b, k, e):
        p.add_argument('--wy0', type=int, default=2007)
        p.add_argument('--wy1', type=int, default=2011)
    for p in (k, e):
        p.add_argument('--exe', required=True)
        p.add_argument('--procs', type=int, default=20)
        p.add_argument('--nice', type=int, default=19)
        p.add_argument('--param-set', choices=sorted(PARAM_SETS), default='r1')
        p.add_argument('--mb-weight', type=float, default=0.0, help='score -= weight x glacier MB RMSE (m w.e.)')
        p.add_argument('--x0', help="starting values: a best.json (its 'params') or a JSON {name: value} file")
        p.add_argument('--timeout-h', type=float, help='kill a SUMMA block running longer and fail the evaluation')
    a = ap.parse_args()
    if a.cmd == 'build':
        return build(a)
    if a.cmd == 'cut':
        return cut(a)
    if a.cmd == 'classes':
        return classes(a)
    x0 = None
    if a.x0:
        j = json.loads(Path(a.x0).read_text())
        x0 = j.get('params', j)
    s = Setup(Path(a.fabric), Path(a.sub_domain), Path(a.exe), a.procs, a.wy0, a.wy1, niceness=a.nice,
              timeout_s=a.timeout_h * 3600 if a.timeout_h else None, params=tuple(PARAM_SETS[a.param_set]),
              mb_weight=a.mb_weight)
    if a.cmd == 'evaluate':
        x = np.array(json.loads(a.x)) if a.x else prior_x(s.sub, s.params, x0)
        res = evaluate(s, x, a.tag, keep=True)
        sc = res.pop('scores', None)
        if sc is not None:
            sc.to_csv(s.sub / f'scores_{a.tag}.csv', index=False)
            print(sc.round(3).to_string())
        print(json.dumps(res, indent=1, default=float))
        return 0
    best = calibrate(s, a.n_iter, a.seed, x0)
    print(json.dumps(best, indent=1, default=float))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
