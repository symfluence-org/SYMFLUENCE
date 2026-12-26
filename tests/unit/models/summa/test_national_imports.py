# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>
"""The national modules import as package modules in any order, and the SUMMA ones run as copied scripts on a host
without symfluence (national_remote.py, ADR 0015)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import symfluence.models.summa
from symfluence.models.summa import national_calibration as nc

SUMMA = Path(symfluence.models.summa.__file__).parent
MODELS = SUMMA.parent
MODULES = sorted(f'symfluence.models.{f.parent.name}.{f.stem}' for f in MODELS.glob('*/national*.py'))
BARE = {m.rsplit('.', 1)[1] for m in MODULES}
STANDALONE = ('national.py', 'national_run.py', 'national_scores.py', 'national_calibration.py')
CHECK = """
import importlib, sys
path = list(sys.path)
for m in sys.argv[2:]:
    importlib.import_module(m)
assert sys.path == path, 'sys.path changed'
bare = set(sys.argv[1].split(',')) & set(sys.modules)
assert not bare, f'imported outside the package: {bare}'
"""


def python(*args, cwd=None, path=str(MODELS.parents[1])):
    env = dict(os.environ, PYTHONPATH=path)
    return subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, cwd=cwd, env=env,
                          timeout=150)


def test_every_national_module_is_covered():
    assert len(MODULES) == 15 and {m.split('.')[2] for m in MODULES} == {'summa', 'hype', 'modflow', 'clmparflow'}


@pytest.mark.parametrize('module', MODULES)
def test_imports_alone_in_a_fresh_interpreter(module):
    r = python('-c', CHECK, ','.join(BARE), module)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize('order', [1, -1])
def test_imports_together_in_any_order(order):
    r = python('-c', CHECK, ','.join(BARE), *MODULES[::order])
    assert r.returncode == 0, r.stderr


# ---------------------------------------------------------------- standalone
@pytest.fixture
def host(tmp_path):
    """A directory with the copied files, and a runner for which `import symfluence` fails."""
    code, no = tmp_path / 'code', tmp_path / 'no_symfluence'
    code.mkdir(), no.mkdir()
    for f in STANDALONE:
        shutil.copy2(SUMMA / f, code / f)
    (no / 'symfluence.py').write_text('raise ImportError("symfluence is not installed here")\n')

    def run(*args):
        return python(*args, cwd=code, path=str(no))
    assert 'not installed here' in run('-c', 'import symfluence').stderr
    return run


def make_exe(path, body):
    path.write_text('#!/bin/sh\n' + body)
    path.chmod(0o755)
    return path


posix = pytest.mark.skipif(sys.platform == 'win32', reason='shell script stands in for SUMMA')


@pytest.mark.parametrize('module', [f[:-3] for f in STANDALONE])
def test_copied_modules_import_without_symfluence(host, module):
    r = host('-c', f'import {module}, sys; assert "symfluence" not in sys.modules')
    assert r.returncode == 0, r.stderr


def test_copied_national_run_needs_only_national(host, tmp_path):
    for f in STANDALONE[2:]:
        (tmp_path / 'code' / f).unlink()
    r = host('national_run.py', '--help')
    assert r.returncode == 0, r.stderr


def test_remote_script_runs_from_its_directory():
    r = python(SUMMA / 'national_remote.py', '--help')
    assert r.returncode == 0 and '--remote-code' in r.stdout, r.stderr


@posix
def test_chunk_command_on_a_host(host, tmp_path):
    dom = tmp_path / 'domain'
    st, out = dom / 'settings' / 'SUMMA', dom / 'simulations' / 'v' / 'SUMMA' / 'land'
    (st / 'land').mkdir(parents=True), out.mkdir(parents=True), (dom / 'forcing' / 'SUMMA').mkdir(parents=True)
    pd.DataFrame(dict(hruId=range(1, 6), gruId=range(1, 6), run='land')).to_csv(st / 'hrus.csv', index=False)
    (dom / 'forcing' / 'SUMMA' / 'land_WY2007.nc').write_text('')
    for ids in ([1, 2], [3, 4, 5]):                 # what SUMMA would write at the end
        xr.Dataset({'hruId': ('hru', np.array(ids)), 'gruId': ('gru', np.array(ids))}).to_netcdf(
            out / f'land_WY2007-2007_restart_2007100100_G{ids[0]:05d}-{ids[-1]:05d}.nc')
    exe = make_exe(tmp_path / 'summa.exe', 'echo "$@"; echo finished simulation successfully\n')
    cmd = ('national_run.py', 'chunk', '-', dom, 'v', 2007, 2007, '--runs', 'land', '--procs-land', 2, '--nice', 1)
    r = host(*cmd, '--exe', exe)
    assert r.returncode == 0, r.stderr
    done = json.loads((out.parent / 'done_land_WY2007-2007.json').read_text())
    assert done['land']['blocks'] == 2 and done['land']['restart'] == 'restart_land_WY2007-2007.nc'
    assert '-g 3 3 -r e -m' in (out / 'land_WY2007-2007_G00003.log').read_text()
    assert not (dom / 'forcing' / 'SUMMA' / 'land_WY2007.nc').exists()
    r = host(*cmd, '--exe', make_exe(tmp_path / 'bad.exe', 'exit 3\n'))
    assert r.returncode != 0 and 'blocks failed' in (out.parent / 'failed_land_WY2007-2007.txt').read_text()


@pytest.mark.skipif(not Path('/proc/self/stat').exists(), reason='needs /proc')
def test_hoststatus_command(host):
    r = host('national_run.py', 'hoststatus', '-', '-')
    assert r.returncode == 0 and set(json.loads(r.stdout)) == {'ncpu', 'busy_other', 'jobs'}, r.stderr


@posix
@pytest.mark.skipif(shutil.which('pgrep') is None, reason='needs pgrep')
def test_calibrate_command_on_a_host(host, tmp_path):
    """SUMMA fails here, so the evaluation is a failed one; the second command asks for another search."""
    sub = tmp_path / 'sub'
    st = sub / 'settings' / 'SUMMA'
    for run in nc.RUNS:
        (st / run).mkdir(parents=True)
        xr.Dataset({p.name: ((p.dim,), np.full(2, p.value(0.5))) for p in nc.PARAMS}).to_netcdf(
            st / run / 'trialParams_base.nc')
    pd.DataFrame(dict(hruId=range(4), gruId=range(4), run=['ice', 'ice', 'land', 'land'], lava=False)).to_csv(
        st / 'hrus.csv', index=False)
    cmd = ('national_calibration.py', 'calibrate', tmp_path, sub, '--procs', 2, '--n-iter', 1, '--timeout-h', 1,
           '--exe', make_exe(tmp_path / 'summa.exe', 'exit 3\n'))
    r = host(*cmd)
    assert r.returncode == 0, r.stderr
    e, = [json.loads(x) for x in (sub / 'calib' / 'history.jsonl').read_text().splitlines()]
    assert e['score'] == nc.FAIL_SCORE and 'blocks failed' in e['error'] and len(e['x']) == 14
    r = host(*cmd, '--param-set', 'r2')
    assert r.returncode != 0 and 'is from a different search' in r.stderr and 'move' in r.stderr
