"""Guard against future-weather leakage in the Sog response experiment."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="module")
def benchmark():
    pytest.importorskip("sklearn")
    pytest.importorskip("scipy")
    path = Path(__file__).resolve().parents[3] / "scripts/sog_response_benchmark.py"
    spec = importlib.util.spec_from_file_location("sog_response_benchmark", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def forcing(module, days=800):
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(index=pd.date_range("1991-01-01", periods=days))
    for zone in module.ZONES:
        frame[f"P_{zone}"] = rng.uniform(0, 0.5, days)
        frame[f"T_{zone}"] = rng.uniform(-5, 10, days)
    return frame


def test_future_forcing_cannot_change_past_predictions(benchmark):
    frame = forcing(benchmark)
    original = benchmark.features(frame)
    frame.iloc[400:] += 100
    perturbed = benchmark.features(frame)
    pd.testing.assert_frame_equal(original.iloc[:400], perturbed.iloc[:400])
    assert not original.iloc[400:].equals(perturbed.iloc[400:])


def test_prefix_and_full_run_have_identical_states(benchmark):
    frame = forcing(benchmark)
    pd.testing.assert_frame_equal(benchmark.features(frame.iloc[:400]), benchmark.features(frame).iloc[:400])


def test_snow_storage_conserves_mass(benchmark):
    frame = forcing(benchmark, days=3)
    for zone in benchmark.ZONES:
        frame[f"P_{zone}"] = [1.0, 0.0, 0.0]
        frame[f"T_{zone}"] = [-2.0, 2.0, 10.0]
    x = benchmark.features(frame)
    np.testing.assert_allclose(x.topo79_swe_dd4, [24, 16, 0])
    # Recover liquid inputs from the reservoir recurrence.
    routed = x.topo79_liquid_dd4_tau1.to_numpy()
    a = np.exp(-1)
    liquid = (routed - a * np.r_[0, routed[:-1]]) / (1 - a)
    np.testing.assert_allclose(liquid, [0, 8, 16], atol=1e-12)


def test_moment_adjustment_uses_training_statistics(benchmark):
    adjusted = benchmark.adjusted([6.0, 7.0], [1.0, 2.0, 3.0], [10.0, 12.0, 14.0], 1.0)
    np.testing.assert_allclose(adjusted, [20.0, 22.0])
