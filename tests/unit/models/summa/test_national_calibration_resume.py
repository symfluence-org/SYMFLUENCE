# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>
"""National SUMMA calibration: what a search may be resumed with, and the mass-balance observations it needs."""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from symfluence.core.exceptions import ValidationError
from symfluence.models.summa import national_calibration as nc

MB = {'ba': {'Vatnajökull': {'2008': -0.6, '2009': -0.3, '2010': None}}}


@pytest.fixture
def sub(tmp_path):
    st = tmp_path / 'settings' / 'SUMMA'
    for run in nc.RUNS:
        (st / run).mkdir(parents=True)
        xr.Dataset({p.name: ((p.dim,), np.full(2, p.value(0.5))) for p in nc.PARAMS}).to_netcdf(
            st / run / 'trialParams_base.nc')
        (st / run / 'init.nc').write_bytes(b'state')
    pd.DataFrame(dict(hruId=[101, 201, 301, 401], gruId=[1, 2, 3, 4], run=['ice', 'ice', 'land', 'land'],
                      latitude=64.4, longitude=-17.0, lava=[False, False, True, False])).to_csv(
        st / 'hrus.csv', index=False)
    (tmp_path / 'gauges.csv').write_text('gauge,name,regime\n1,a,glacier\n')
    (tmp_path / 'obs.csv').write_text(',1\n2008-10-01,1.0\n')
    (tmp_path / 'mb_obs.json').write_text(json.dumps(MB))
    return tmp_path


def setup(sub, params='r1', **kw):
    return nc.Setup(sub, sub, sub / 'summa.exe', 4, 2007, 2011, params=tuple(nc.PARAM_SETS[params]), **kw)


@pytest.fixture
def runs(monkeypatch):
    """Replaces the SUMMA run: records each x and scores it like `evaluate` does."""
    calls = []

    def evaluate(s, x, tag, keep=False):
        calls.append(np.array(x))
        flow = 1.0 - float(np.sum((x - 0.3) ** 2))
        res = dict(tag=tag, params={p.key: p.value(u) for p, u in zip(s.params, x, strict=True)}, score=flow,
                   flow_score=flow, regimes={}, seconds=0)
        if s.mb_weight:
            res.update(mb_rmse=0.7, score=flow - s.mb_weight * 0.7)
        return res
    monkeypatch.setattr(nc, 'evaluate', evaluate)
    return calls


def forget_setup(sub, *keys):
    """A history from before setup.json; `keys` dropped from its entries too."""
    (sub / 'calib' / 'setup.json').unlink()
    f = sub / 'calib' / 'history.jsonl'
    es = [json.loads(x) for x in f.read_text().splitlines()]
    f.write_text(''.join(json.dumps({k: v for k, v in e.items() if k not in keys}) + '\n' for e in es))


def refused(sub, s, match, n_iter=8, **kw):
    before = (sub / 'calib' / 'history.jsonl').read_bytes()
    with pytest.raises(ValidationError, match=match) as e:
        nc.calibrate(s, n_iter, **kw)
    assert (sub / 'calib' / 'history.jsonl').read_bytes() == before
    assert 'move' in str(e.value)


def warnings_in(caplog) -> list:
    """Records of WARNING and above: info logging may be on, depending on the tests run before."""
    return [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_same_search_resumes_and_n_iter_may_change(sub, runs, caplog):
    nc.calibrate(setup(sub), 3)
    with caplog.at_level(logging.WARNING):
        nc.calibrate(setup(sub), 5)
        best = nc.calibrate(setup(sub), 4)          # already finished
    assert len(runs) == 5 and not warnings_in(caplog)
    hist = [json.loads(x) for x in (sub / 'calib' / 'history.jsonl').read_text().splitlines()]
    assert best['score'] == max(e['score'] for e in hist)


def test_resumed_candidates_are_those_of_the_unchecked_search(sub, runs):
    """The check must not touch the random stream: seed and history length alone set the next candidate."""
    nc.calibrate(setup(sub), 2)
    hist = [json.loads(x) for x in (sub / 'calib' / 'history.jsonl').read_text().splitlines()]
    nc.calibrate(setup(sub), 3)
    want = nc.dds_step(np.array(max(hist, key=lambda e: e['score'])['x']), 2, 3, np.random.default_rng([1, 2]))
    np.testing.assert_array_equal(runs[-1], want)


@pytest.mark.parametrize('n_iter', [3, 8])
@pytest.mark.parametrize('legacy', [None, (), ('param_set',), ('param_set', 'params')])
def test_other_parameters_refused(sub, runs, n_iter, legacy):
    nc.calibrate(setup(sub), 3)
    if legacy is not None:
        forget_setup(sub, *legacy)
    refused(sub, setup(sub, 'r2'), '14, this run 20', n_iter)
    assert len(runs) == 3


@pytest.mark.parametrize('legacy', [False, True])
@pytest.mark.parametrize('old, new', [(0.0, 0.1), (0.1, 0.0), (0.1, 0.2)])
def test_other_mb_weight_refused(sub, runs, legacy, old, new):
    nc.calibrate(setup(sub, mb_weight=old), 3)
    if legacy:
        forget_setup(sub)
    refused(sub, setup(sub, mb_weight=new), 'mb_weight')


@pytest.mark.parametrize('legacy', [False, True])
def test_other_bounds_refused(sub, runs, legacy):
    nc.calibrate(setup(sub), 2)
    if legacy:
        forget_setup(sub)
    s = setup(sub)
    s.params = (nc.Param('k_soil', 1e-7, 1e-2, log=True), *s.params[1:])
    refused(sub, s, 'k_soil')


def test_other_order_window_or_input_refused(sub, runs):
    nc.calibrate(setup(sub), 2)
    s = setup(sub)
    s.params = s.params[::-1]
    refused(sub, s, 'parameters')
    s = setup(sub)
    s.wy1 = 2010
    refused(sub, s, 'wy1: the history has 2011, this run 2010')
    (sub / 'settings' / 'SUMMA' / 'ice' / 'init.nc').write_bytes(b'other state')
    refused(sub, setup(sub), 'init.nc: changed')


def test_seed_and_x0_only_warn(sub, runs, caplog):
    nc.calibrate(setup(sub), 2, x0={'k_soil': 1e-4})
    nc.calibrate(setup(sub), 3, x0={'k_soil': 1e-4})
    nc.calibrate(setup(sub), 4)
    assert not warnings_in(caplog)
    nc.calibrate(setup(sub), 5, seed=2, x0={'k_soil': 1e-5})
    assert '--x0 differs' in caplog.text and 'seed 2' in caplog.text


def test_legacy_history_warns_once_then_is_guarded(sub, runs, caplog):
    nc.calibrate(setup(sub, 'r2', mb_weight=0.1), 2)
    forget_setup(sub)
    f = sub / 'calib' / 'history.jsonl'
    # evaluations that failed say nothing about the objective, whichever step failed
    e = json.loads(f.read_text().splitlines()[0])
    e.pop('mb_rmse')
    lines = [json.dumps(dict(e, score=nc.FAIL_SCORE, error='x')),
             json.dumps(dict({k: v for k, v in e.items() if k != 'flow_score'}, score=nc.FAIL_SCORE))]
    f.write_text(f.read_text() + ''.join(x + '\n' for x in lines))
    nc.calibrate(setup(sub, 'r2', mb_weight=0.1), 5)
    assert len(runs) == 3 and 'no setup.json' in caplog.text
    assert 'evaluation 4' in json.loads((sub / 'calib' / 'setup.json').read_text())['note']
    caplog.clear()
    nc.calibrate(setup(sub, 'r2', mb_weight=0.1), 6)
    assert not warnings_in(caplog)


def test_setup_without_evaluations_is_replaced(sub, runs):
    (sub / 'calib').mkdir()
    nc.check_resume(setup(sub), [], 1, None)
    nc.calibrate(setup(sub, 'r2'), 1)
    assert len(json.loads((sub / 'calib' / 'setup.json').read_text())['params']) == 20


def test_write_params_needs_one_value_per_parameter(sub):
    with pytest.raises(ValidationError, match='14 values for 20'):
        nc.write_params(sub, np.full(14, 0.5), nc.PARAMS_R2)
    assert not (sub / 'settings' / 'SUMMA' / 'ice' / 'trialParams.nc').exists()


@pytest.mark.parametrize('obs', [None, {}, {'Hofsjökull': {'2008': -1.0}}, {'Vatnajökull': {'2007': -1.0, '2012': 1.0}},
                                 {'Vatnajökull': {'2009': None, '2010': float('nan')}}])
def test_mb_weight_without_observations_fails_early(sub, monkeypatch, obs):
    f = sub / 'mb_obs.json'
    f.unlink() if obs is None else f.write_text(json.dumps({'ba': obs}))
    monkeypatch.setattr(nc.NR, 'run_both', lambda *a, **k: pytest.fail('SUMMA started'))
    s = setup(sub, mb_weight=0.1)
    with pytest.raises(ValidationError, match='mb-weight 0.1'):
        nc.calibrate(s, 3)
    assert not (sub / 'calib').exists()
    with pytest.raises(ValidationError, match='mb-weight 0.1'):
        nc.evaluate(s, np.full(14, 0.5), 'prior')
    assert nc.mb_years(s) == range(2008, 2012)


def test_mb_observations_with_overlap_are_accepted(sub):
    assert nc.read_mb_obs(setup(sub, mb_weight=0.1)) == MB['ba']
