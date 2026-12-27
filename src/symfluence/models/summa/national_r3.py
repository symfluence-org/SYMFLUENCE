# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""Round 3 of the national SUMMA calibration: hypothesis-driven, on transfer-function coefficients (ADR 0019).

The sub-model is round 2's (`national_calibration.py cut`/`classes`: 41 calibration gauges, WY2007-2011 with the
summa_cal1 WY2002-2006 state). Its parameters come from `transfer_functions.parameters` on the HRU attributes
(`hru_attributes.py`), never from per-HRU values. A run can rerun only the domain(s) a hypothesis touches (`runs`)
and reuse the other domain's output from an earlier run (`reuse`). Glacier and snow hypotheses then cost only the
ice run, and soil hypotheses only the land run.

    python national_r3.py prepare <sub> <national hru_attributes.csv>
    python national_r3.py run <fabric> <sub> <tag> [--coeffs g.json] [--runs ice,land] [--reuse <tag>] \\
        [--procs 9 --blocks 36] [--wy0 2007 --wy1 2011] [--keep]
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from symfluence.core.exceptions import FileOperationError, ValidationError
except ImportError:  # standalone remote-host execution
    FileOperationError = FileNotFoundError  # type: ignore[misc,assignment]
    ValidationError = ValueError  # type: ignore[misc,assignment]

if __package__:
    from . import national_calibration as NC
    from . import national_run as NR
    from . import transfer_functions as T
else:  # run as a script: the files lie side by side
    sys.path.insert(0, str(Path(__file__).parent))
    import national_calibration as NC  # type: ignore[no-redef]
    import national_run as NR  # type: ignore[no-redef]
    import transfer_functions as T  # type: ignore[no-redef]

logger = logging.getLogger(__name__)
RUNS = NC.RUNS
EXTRA_OUTPUT = ['scalarSnowAlbedo']       # MODIS albedo diagnostics (daily mean)
GRU_PARAMS = ('routingGammaShape', 'routingGammaScale')
# the server's patched summa-glacier (restart checks, snow/glacier compaction fixes), built on the Mac as -srv
EXE = NR.EXE.parents[2] / 'summa-glacier-srv' / 'bin' / 'summa.exe'
if not EXE.exists():
    EXE = NR.EXE
# -srv plus a calibratable Sellers soil-resistance slope (patches/soil_resist_slope.patch; ADR 0019 A2)
EXE_ET = NR.EXE.parents[2] / 'summa-glacier-et' / 'bin' / 'summa.exe'
ET_OUTPUT = ['scalarGroundEvaporation', 'scalarCanopyTranspiration', 'scalarCanopyEvaporation',
             'scalarSoilResistance', 'scalarLatHeatGround']


def attrs_path(sub: Path) -> Path:
    return sub / 'settings' / 'SUMMA' / 'hru_attrs_r3.csv'


def prepare(sub: Path, national_attrs: Path) -> pd.DataFrame:
    """Join the sub-model's hrus.csv with the national HRU attributes; add the round-3 output variables."""
    h = pd.read_csv(sub / 'settings' / 'SUMMA' / 'hrus.csv')
    a = pd.read_csv(national_attrs)
    m = h.merge(a, on='hruId', how='left', validate='one_to_one')
    if m.n_cells.isna().any():
        raise ValidationError(f'{int(m.n_cells.isna().sum())} sub-model HRUs missing from {national_attrs}')
    m.to_csv(attrs_path(sub), index=False)
    for run in RUNS:
        oc = sub / 'settings' / 'SUMMA' / run / 'outputControl.txt'
        txt = oc.read_text()
        add = [v for v in EXTRA_OUTPUT if v not in txt]
        if add:
            oc.write_text(txt.rstrip('\n') + '\n' + ''.join(f'{v} | day\n' for v in add))
    logger.info('prepared %s: %d HRUs, outputs + %s', sub, len(m), EXTRA_OUTPUT)
    return m


def write_trial(sub: Path, g: dict, name: str = 'trialParams.nc') -> tuple[pd.DataFrame, list]:
    """settings/SUMMA/<run>/<name> from the coefficients g (missing keys: defaults). Raises on a HARD check."""
    import xarray as xr
    a = pd.read_csv(attrs_path(sub))
    p, gru = T.parameters(a, g)
    msgs = T.check(p, g)
    hard = [m for m in msgs if m.startswith('HARD')]
    if hard:
        raise ValidationError('; '.join(hard))
    cols = [c for c in p.columns if c != 'ice_cap']
    for run in RUNS:
        d = sub / 'settings' / 'SUMMA' / run
        tp = xr.load_dataset(d / 'trialParams_base.nc')
        sel = (a.run == run).to_numpy()
        if not (tp.hruId.values == a.hruId[sel].to_numpy()).all():
            raise ValidationError(f'{run}: trialParams HRU order differs from hrus.csv')
        for c in cols:
            tp[c] = (('hru',), p.loc[sel, c].to_numpy(float))
        gsel = gru.set_index('gruId').loc[tp.gruId.values]
        for c in GRU_PARAMS:
            tp[c] = (('gru',), gsel[c].to_numpy(float))
        tmp = d / f'{name}.tmp'
        tp.to_netcdf(tmp, format='NETCDF4')
        tmp.rename(d / name)
    return p, msgs


def scaled_forcing(sub: Path, names: list, factor: float) -> list:
    """Copies of forcing files with pptrate x factor (the `rain_mult` coefficient); returns their names.
    With frozenPrecipMultip divided by the same factor, only rainfall changes."""
    import xarray as xr
    if factor == 1.0:
        return names
    d = sub / 'forcing' / 'SUMMA'
    out = []
    for n in names:
        new = n.replace('.nc', f'_rm{factor:g}.nc')
        if not (d / new).exists():
            with xr.open_dataset(d / n) as f:
                f = f.load()
            f['pptrate'] = f.pptrate * np.float32(factor)
            tmp = d / f'{new}.tmp'
            f.to_netcdf(tmp, format='NETCDF4', encoding={'pptrate': {'zlib': True, 'dtype': 'float32'}})
            tmp.rename(d / new)
        out.append(new)
    return out


def run(fabric: Path, sub: Path, tag: str, g: dict, runs=RUNS, reuse: str | None = None, procs: int = 9,
        n_blocks: dict | None = None, wy0: int = 2007, wy1: int = 2011, exe: Path = EXE, niceness: int = 10,
        timeout_s: float | None = 8 * 3600, mb_weight: float = 0.1, keep: bool = True) -> dict:
    """One round-3 run: write parameters, run `runs` (others from simulations/<reuse>), route, score.
    Returns the record for the ledger (scores DataFrame under 'scores', not JSON)."""
    t0 = time.time()
    trial = f'trialParams_{tag}.nc'            # one file per run: runs can go side by side
    p, msgs = write_trial(sub, g, trial)
    if 'soilResistSlope' in p.columns and exe == EXE:
        if not EXE_ET.exists():
            raise FileOperationError(f'soil_resist_slope needs the summa-glacier-et build: {EXE_ET}')
        exe = EXE_ET
    out = sub / 'simulations' / tag
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    for r in RUNS:
        if r not in runs:
            src = sub / 'simulations' / reuse / r
            if not src.exists():
                raise FileOperationError(f'{r} output to reuse not found: {src}')
            (out / r).symlink_to(src.resolve())
    h = pd.read_csv(sub / 'settings' / 'SUMMA' / 'hrus.csv')
    rm = float({**T.defaults(), **g}['rain_mult'])
    forcing = {r: scaled_forcing(sub, [f'{r}_WY{wy}.nc' for wy in range(wy0, wy1 + 1)], rm) for r in runs}
    split = NC.procs_split(h, procs) if len(runs) == 2 else {runs[0]: procs}
    prior = {}
    for r in runs:
        f = next(iter(sorted((sub / 'simulations').glob(f'*/{r}/blocks_{r}_*.json'))), None)
        if f is not None:
            prior[r] = json.loads(f.read_text())
    res = dict(tag=tag, coeffs={**T.defaults(), **g}, runs=list(runs), reuse=reuse, soft=msgs)
    run_info = NR.run_both(sub, tag, f'{wy0 - 1}-10-01 03:00', f'{wy1}-10-01 00:00', forcing, out,
                           {r: 'init.nc' for r in runs}, split, exe=exe, niceness=niceness, merge=False,
                           timeout_s=timeout_s, n_blocks=n_blocks, prior_s=prior, trial=trial)
    res['run'] = {r: {k: v for k, v in d.items() if k != 'restart'} for r, d in run_info.items()}
    ro = pd.concat([NR.gru_runoff(out / r) for r in RUNS], axis=1)
    ro.index = ro.index - pd.Timedelta(days=1)
    q, mb, _ = NR.route(fabric, NC._full_runoff(fabric, ro))
    q.to_csv(out / 'q_gauges.csv.gz')
    res['mass_balance_rel'] = float(mb.get('relative_residual', np.nan))
    obs = pd.read_csv(sub / 'obs.csv', index_col=0, parse_dates=True)
    gauges = pd.read_csv(sub / 'gauges.csv')
    sc = NC.mixed_scores(q, obs, gauges, slice(f'{wy0}-10-01', f'{wy1}-09-30'))
    flow, regimes = NC.objective(sc)
    gmb = NC.glacier_mb(out / 'ice', h, range(wy0 + 1, wy1 + 1))
    rmse, gmb = NC.mb_penalty(gmb, json.loads((sub / 'mb_obs.json').read_text())['ba'])
    res.update(flow_score=flow, regimes=regimes, mb_rmse=rmse, mb=gmb.round(3).to_dict('records'),
               score=flow - mb_weight * rmse, seconds=round(time.time() - t0))
    res['scores'] = sc
    if not keep:
        for r in runs:
            shutil.rmtree(out / r, ignore_errors=True)
    return res


def main() -> int:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('prepare')
    p.add_argument('sub', type=Path)
    p.add_argument('national_attrs', type=Path)
    r = sp.add_parser('run')
    r.add_argument('fabric', type=Path)
    r.add_argument('sub', type=Path)
    r.add_argument('tag')
    r.add_argument('--coeffs', type=Path)
    r.add_argument('--runs', default='ice,land')
    r.add_argument('--reuse')
    r.add_argument('--procs', type=int, default=9)
    r.add_argument('--blocks', type=int, help='blocks per run (default: procs)')
    r.add_argument('--wy0', type=int, default=2007)
    r.add_argument('--wy1', type=int, default=2011)
    r.add_argument('--exe', type=Path, default=EXE)
    a = ap.parse_args()
    if a.cmd == 'prepare':
        prepare(a.sub, a.national_attrs)
        return 0
    g = json.loads(a.coeffs.read_text()) if a.coeffs else {}
    runs = tuple(a.runs.split(','))
    res = run(a.fabric, a.sub, a.tag, g, runs, a.reuse, a.procs, {x: a.blocks for x in runs} if a.blocks else None,
              a.wy0, a.wy1, a.exe)
    sc = res.pop('scores')
    sc.to_csv(a.sub / 'simulations' / a.tag / 'scores.csv', index=False)
    (a.sub / 'simulations' / a.tag / 'result.json').write_text(json.dumps(res, indent=1, default=str))
    logger.info('%s: score %.3f (flow %.3f, mb rmse %.2f) %s', a.tag, res['score'], res['flow_score'],
                res['mb_rmse'], res['regimes'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
