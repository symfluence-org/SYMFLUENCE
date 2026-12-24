# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""Gauge observations and scores shared by the national calibrations (HYPE, MODFLOW 6, SUMMA; ADRs 0013, 0014, 0017).

Needs only numpy and pandas: `national_calibration.py` runs on hosts without symfluence with this file beside it.
`symfluence.core.metrics.kge` is not used because of that, and because its sample standard deviation (ddof 1) and input
cleaning would change the calibrations' scores in the last digits and in short records.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd


def read_lamah(root: Path, path: str) -> pd.Series:
    """LamaH-Ice daily discharge (m3/s); negative values are missing."""
    d = pd.read_csv(Path(root) / 'D_gauges' / path.split('D_gauges/')[-1], sep=';')
    q = pd.Series(d.qobs.to_numpy(float), pd.to_datetime(dict(year=d.YYYY, month=d.MM, day=d.DD)))
    return q.where(q >= 0)


def upstream_sets(ids: np.ndarray, toid: np.ndarray) -> Callable[[int], set[int]]:
    """A function giving a unit's upstream units, itself included."""
    up: dict[int, list] = {}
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


def kge(sim: np.ndarray, obs: np.ndarray, min_n: int = 365) -> float:
    """KGE over the steps both have; NaN with fewer than min_n of them or a constant series."""
    m = np.isfinite(sim) & np.isfinite(obs)
    s, o = sim[m], obs[m]
    if len(o) < min_n or o.std() == 0 or s.std() == 0:
        return np.nan
    r = np.corrcoef(s, o)[0, 1]
    return float(1 - np.sqrt((r - 1) ** 2 + (s.std() / o.std() - 1) ** 2 + (s.mean() / o.mean() - 1) ** 2))


def kge_log(sim: np.ndarray, obs: np.ndarray) -> float:
    """KGE of log flows (offset 1 % of the mean observed flow): weights low flows and baseflow."""
    eps = 0.01 * np.nanmean(obs)
    return kge(np.log(np.asarray(sim, float) + eps), np.log(np.asarray(obs, float) + eps))
