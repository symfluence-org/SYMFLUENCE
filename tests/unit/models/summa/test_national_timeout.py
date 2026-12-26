# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>
"""The time limit of a national SUMMA block: paused time does not count, and nothing is left running."""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid

import pandas as pd
import pytest

from symfluence.core.exceptions import ModelExecutionError
from symfluence.models.summa import national_calibration as nc

pytestmark = pytest.mark.skipif(sys.platform == 'win32' or shutil.which('pgrep') is None,
                                reason='needs POSIX signals and pgrep')
NR = nc.NR
# ~1 s of work in steps, so that a stopped process does not get on with it
WORK = 'i=0; while [ $i -lt 10 ]; do sleep 0.1; i=$((i+1)); done; echo finished simulation successfully\n'


@pytest.fixture
def domain(tmp_path):
    st = tmp_path / 'settings' / 'SUMMA'
    (st / 'land').mkdir(parents=True)
    pd.DataFrame(dict(hruId=range(1, 6), gruId=range(1, 6), run='land')).to_csv(st / 'hrus.csv', index=False)
    return tmp_path


def exe(domain, body):
    f = domain / 'summa.exe'
    f.write_text('#!/bin/sh\n' + body)
    f.chmod(0o755)
    return f


def chunk(domain, body, timeout_s, **kw):
    return NR.run_chunk(domain, 'land', 'cal', '2006-10-01 03:00', '2007-10-01 00:00', ['land_WY2007.nc'],
                        domain / 'out', 'init.nc', 2, exe=exe(domain, body), niceness=5, timeout_s=timeout_s, **kw)


def running(domain):
    r = subprocess.run(['pgrep', '-f', str(domain)], capture_output=True, text=True)
    return r.stdout.split()


@pytest.fixture
def forecast():
    """Starts a stand-in for a forecast cycle of the given length; its pattern finds no other process."""
    name, procs = f'busy_{uuid.uuid4().hex}', []

    def start(seconds):
        procs.append(subprocess.Popen(['/bin/sh', '-c', f'sleep {seconds}; : {name}']))
    start.pattern = name
    yield start
    for p in procs:
        p.kill()
        p.wait()


def pauser(domain, forecast):
    return nc.Pauser(str(domain / 'settings' / 'SUMMA'), forecast.pattern, every=0.1)


def test_finishes_within_limit(domain):
    assert [r[2] for r in chunk(domain, WORK, 60)] == [0, 0]
    assert [r[2] for r in chunk(domain, WORK, None)] == [0, 0]


def test_stalled_block_is_killed(domain):
    t = time.monotonic()
    with pytest.raises(ModelExecutionError, match='2 blocks failed'):
        chunk(domain, 'while :; do :; done\n', 0.5)
    assert time.monotonic() - t < 10 and not running(domain)
    assert 'KILLED: block ran longer' in next((domain / 'out').glob('*.log')).read_text()


def test_children_of_a_wrapper_are_killed(domain):
    (domain / 'child.sh').write_text('while :; do sleep 0.1; done\n')
    with pytest.raises(ModelExecutionError):
        chunk(domain, f'/bin/sh {domain}/child.sh\necho back\n', 0.5)
    assert not running(domain)


def test_stopped_process_is_killed(domain):
    p = subprocess.Popen(['nice', '-n', '5', '/bin/sh', '-c', f'while :; do sleep 0.1; done; : {domain}'])
    os.kill(p.pid, signal.SIGSTOP)
    NR._kill_tree(p)
    assert p.returncode == -signal.SIGKILL and not running(domain)


def test_error_while_waiting_leaves_nothing_running(domain):
    def broken():
        raise RuntimeError('clock')
    with pytest.raises(RuntimeError, match='clock'):
        chunk(domain, 'while :; do :; done\n', 5, clock=broken)
    assert not running(domain)


def test_paused_time_does_not_count(domain, forecast):
    forecast(5)
    with pauser(domain, forecast) as pz:
        t = time.monotonic()
        res = chunk(domain, WORK, 4.5, clock=pz.clock)
        wall = time.monotonic() - t
    assert [r[2] for r in res] == [0, 0]
    assert wall > 4.5 and pz.paused_s > 3 and not pz.stopped


def test_wall_clock_would_have_killed_it(domain, forecast):
    forecast(4)
    with pauser(domain, forecast), pytest.raises(ModelExecutionError):
        chunk(domain, WORK, 2.0)
    assert not running(domain)              # killed although stopped


def test_blocks_started_during_a_pause(domain, forecast):
    forecast(5)
    with pauser(domain, forecast) as pz:
        while not pz.stopped:
            time.sleep(0.02)
        assert [r[2] for r in chunk(domain, WORK, 4.0, clock=pz.clock)] == [0, 0]
    assert pz.paused_s > 4.0


def test_every_stopped_process_is_continued(domain, monkeypatch):
    sent, found = [], [[10, 11], [11, 12], [12]]
    pz = nc.Pauser('marker')
    monkeypatch.setattr(pz, '_pids', lambda pattern: found.pop(0))
    monkeypatch.setattr(nc.os, 'kill', lambda p, sig: sent.append((sig, p)))
    pz._signal(signal.SIGSTOP)
    pz._signal(signal.SIGSTOP)
    pz._signal(signal.SIGCONT)              # 10 and 11 no longer match
    assert sorted(p for sig, p in sent if sig == signal.SIGCONT) == [10, 11, 12]


def test_stall_is_still_found_after_a_pause(domain, forecast):
    forecast(1)
    with pauser(domain, forecast) as pz, pytest.raises(ModelExecutionError):
        chunk(domain, 'while :; do :; done\n', 1.0, clock=pz.clock)
    assert not running(domain)


def test_clock_stands_still_and_leaving_continues_the_blocks(domain, forecast):
    forecast(30)
    p = subprocess.Popen(['/bin/sh', '-c', f'{WORK.strip()}; : {domain}/settings/SUMMA'], stdout=subprocess.DEVNULL)
    with pauser(domain, forecast) as pz:
        while not pz.stopped:
            time.sleep(0.02)
        c, s = pz.clock(), pz.paused_s
        time.sleep(0.3)
        assert pz.clock() == c and pz.paused_s >= s + 0.3
    assert p.wait(timeout=20) == 0
    assert not pz.stopped and c <= pz.clock() < c + 5


def test_failed_check_does_not_end_the_pauser(domain, monkeypatch):
    pz, n, seen = nc.Pauser(str(domain), 'x', every=0.02), [], threading.Event()

    def check():
        n.append(1)
        if len(n) < 3:
            raise BlockingIOError('fork')
        seen.set()
    monkeypatch.setattr(pz, '_check', check)
    with pz:
        assert seen.wait(5)
