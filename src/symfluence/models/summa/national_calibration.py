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

    # Mac (the 3-h CARRA archive is here): build the sub-model and its forcing, then copy it to the server
    python national_calibration.py build <fabric> <national_domain> <sub_domain> <gauge_costs.csv> <lamah_root> \\
        <carra_3h_dir> [--cost-max 250] [--wy0 2007 --wy1 2011]
    # server: cut the settings from the national ones there, then calibrate
    python national_calibration.py cut <national_domain> <sub_domain> [--init-tag WY2002-2006]
    python national_calibration.py calibrate <fabric> <sub_domain> --exe .. --procs 20 --n-iter 120
"""
from __future__ import annotations

import argparse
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
    """settings/SUMMA/<run>/trialParams.nc = the base file with each parameter set uniformly to its value."""
    import xarray as xr
    vals = {p.name: p.value(u) for p, u in zip(params, x)}
    for run in RUNS:
        d = sub / 'settings' / 'SUMMA' / run
        tp = xr.load_dataset(d / 'trialParams_base.nc')
        for p in params:
            n = tp.sizes[p.dim]
            tp[p.name] = ((p.dim,), np.full(n, vals[p.name]))
        tmp = d / 'trialParams.tmp.nc'
        tp.to_netcdf(tmp)
        tmp.rename(d / 'trialParams.nc')
    return vals


class Pauser:
    """Stops this calibration's SUMMA processes (SIGSTOP) while a forecast cycle runs on the host and continues
    them after (SIGCONT), so the live forecast keeps its timing."""

    def __init__(self, marker: str, busy_pattern: str = r'landslikan_forecast\.(cli|summa_cycle)', every: float = 15):
        self.marker, self.busy, self.every = marker, busy_pattern, every
        self.stopped, self._halt = False, threading.Event()
        self.paused_s = 0.0
        self.t = threading.Thread(target=self._loop, daemon=True)

    def _pids(self, pattern: str) -> list:
        r = subprocess.run(['pgrep', '-f', pattern], capture_output=True, text=True)
        return [int(p) for p in r.stdout.split() if int(p) != os.getpid()]

    def _signal(self, sig) -> None:
        for p in self._pids(self.marker):
            try:
                os.kill(p, sig)
            except ProcessLookupError:
                pass

    def _loop(self) -> None:
        t0 = None
        while not self._halt.wait(self.every):
            busy = bool(self._pids(self.busy))
            if busy and not self.stopped:
                self._signal(signal.SIGSTOP)
                self.stopped, t0 = True, time.time()
                logger.info('forecast cycle running: calibration paused')
            elif not busy and self.stopped:
                self._signal(signal.SIGCONT)
                self.stopped = False
                self.paused_s += time.time() - t0
                logger.info('calibration continued')
            elif self.stopped:
                self._signal(signal.SIGSTOP)      # blocks started after the pause

    def __enter__(self):
        self.t.start()
        return self

    def __exit__(self, *exc):
        self._halt.set()
        self.t.join()
        if self.stopped:
            self._signal(signal.SIGCONT)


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
    timeout_s: float = 4 * 3600


def evaluate(s: Setup, x: np.ndarray, tag: str, keep: bool = False) -> dict:
    """Run the sub-model with parameters x, route, score. Returns {score, regimes, seconds, scores (DataFrame)}."""
    t0 = time.time()
    vals = write_params(s.sub, x)
    h = pd.read_csv(s.sub / 'settings' / 'SUMMA' / 'hrus.csv')
    out = s.sub / 'simulations' / tag
    shutil.rmtree(out, ignore_errors=True)
    forcing = {r: [f'{r}_WY{wy}.nc' for wy in range(s.wy0, s.wy1 + 1)] for r in RUNS}
    res = dict(tag=tag, params=vals, score=FAIL_SCORE, regimes={})
    try:
        with Pauser(str(s.sub / 'settings' / 'SUMMA')) as pz:
            run = NR.run_both(s.sub, 'cal', f'{s.wy0 - 1}-10-01 03:00', f'{s.wy1}-10-01 00:00', forcing, out,
                              {r: 'init.nc' for r in RUNS}, procs_split(h, s.procs), exe=s.exe,
                              niceness=s.niceness, merge=False)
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


def prior_x(sub: Path, params=PARAMS) -> np.ndarray:
    """The national run's (Tungnaá) values as the starting point."""
    import xarray as xr
    tp = xr.load_dataset(sub / 'settings' / 'SUMMA' / 'land' / 'trialParams_base.nc')
    lo_hi_mid = []
    for p in params:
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


def calibrate(s: Setup, n_iter: int, seed: int = 1) -> dict:
    """Sequential DDS from the prior; resumes from <sub>/calib/history.jsonl."""
    cal = s.sub / 'calib'
    cal.mkdir(exist_ok=True)
    hist_f = cal / 'history.jsonl'
    hist = [json.loads(x) for x in hist_f.read_text().splitlines()] if hist_f.exists() else []
    rng = np.random.default_rng([seed, len(hist)])    # a resumed search continues with a fresh stream
    best = max(hist, key=lambda e: e['score']) if hist else None
    for it in range(len(hist), n_iter):
        x = prior_x(s.sub) if best is None else dds_step(np.array(best['x']), it, n_iter, rng)
        res = evaluate(s, x, f'e{it:04d}')
        sc = res.pop('scores', None)
        res.update(it=it, x=[float(v) for v in x])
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
    a = ap.parse_args()
    if a.cmd == 'build':
        return build(a)
    if a.cmd == 'cut':
        return cut(a)
    s = Setup(Path(a.fabric), Path(a.sub_domain), Path(a.exe), a.procs, a.wy0, a.wy1, niceness=a.nice)
    if a.cmd == 'evaluate':
        x = np.array(json.loads(a.x)) if a.x else prior_x(s.sub)
        res = evaluate(s, x, a.tag, keep=True)
        sc = res.pop('scores', None)
        if sc is not None:
            sc.to_csv(s.sub / f'scores_{a.tag}.csv', index=False)
            print(sc.round(3).to_string())
        print(json.dumps(res, indent=1, default=float))
        return 0
    best = calibrate(s, a.n_iter, a.seed)
    print(json.dumps(best, indent=1, default=float))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
