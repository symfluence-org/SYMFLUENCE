"""REGIME_SCORE: monthly-volume composite component for SUMMA calibration."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from symfluence.core.exceptions import EvaluationError
from symfluence.models.summa.calibration.worker_impl.worker_orchestration import (
    _composite_score,
    regime_score,
)

PERIOD = ('2013-10-01', '2016-09-30')


def _obs():
    t = pd.date_range('2012-10-01', '2017-09-30', freq='D')
    return pd.Series(50 + 40 * np.sin(2 * np.pi * (t.dayofyear - 100) / 365.25) ** 2, index=t)


def test_perfect_regime_scores_one():
    obs = _obs()
    r = regime_score(obs, obs, PERIOD)
    assert r['REGIME_SCORE'] == pytest.approx(1.0)
    assert r['REGIME_RMS'] == pytest.approx(0.0)
    assert len([k for k in r if k.startswith('REGIME_RATIO_')]) == 12


def test_uniform_bias_and_scale():
    obs = _obs()
    r = regime_score(obs * 1.1, obs, PERIOD, scale=0.2)
    assert r['REGIME_RMS'] == pytest.approx(0.1)
    assert r['REGIME_SCORE'] == pytest.approx(0.5)


def test_seasonal_shift_penalised_even_with_zero_volume_bias():
    obs = _obs()
    sim = obs.copy()
    may, aug = sim.index.month == 5, sim.index.month == 8
    sim[may] *= 0.85
    sim[aug] += (obs[may].mean() * 0.15) * may.sum() / aug.sum()  # move May volume into August
    r = regime_score(sim, obs, PERIOD)
    assert r['REGIME_RATIO_05'] == pytest.approx(0.85)
    assert r['REGIME_RATIO_08'] > 1
    assert r['REGIME_SCORE'] < 1


def test_period_and_subdaily_input():
    obs = _obs()
    sim3h = obs.resample('3h').ffill()
    sim3h[sim3h.index < '2013-10-01'] *= 3  # outside the period: ignored
    assert regime_score(sim3h, obs, PERIOD)['REGIME_SCORE'] == pytest.approx(1.0, abs=1e-6)


def test_missing_months_raise():
    obs = _obs()
    with pytest.raises(EvaluationError):
        regime_score(obs[obs.index.month != 2], obs[obs.index.month != 2], PERIOD)


def test_composite_uses_regime_component():
    m = {'KGE': 0.9, 'GLACIER_SCORE': 0.8, 'REGIME_SCORE': 0.5}
    w = {'KGE': 0.6, 'GLACIER_SCORE': 0.2, 'REGIME_SCORE': 0.2}
    assert _composite_score(m, w) == pytest.approx(0.6 * 0.9 + 0.2 * 0.8 + 0.2 * 0.5)
