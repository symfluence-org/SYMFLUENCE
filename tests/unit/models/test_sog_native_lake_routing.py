"""Native lake-coupling conservation and downstream-flow invariants."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def campaign():
    pytest.importorskip("droute")
    pytest.importorskip("netCDF4")
    path = Path(__file__).resolve().parents[3] / "scripts/sog_raven_fuse_campaign.py"
    spec = importlib.util.spec_from_file_location("sog_native_campaign", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_native_lake_holds_constant_equilibrium(campaign):
    q, budget = campaign.route_lake(np.full(100, 100.0), np.full(100, 7.0), 2.0, 1.5)
    np.testing.assert_allclose(q, 107.0, atol=1e-8)
    assert abs(budget["lake_volume_residual_m3"]) < 0.1


def test_local_runoff_bypasses_lake_and_keeps_its_date(campaign):
    local = np.linspace(0, 30, 100)
    q, _ = campaign.route_lake(np.full(100, 100.0), local, 2.0, 1.5)
    np.testing.assert_allclose(q - 100.0, local, atol=1e-8)


def test_storage_damps_pulse_and_conserves_volume(campaign):
    inflow = np.full(100, 100.0)
    inflow[20:25] = 400.0
    shallow, balance = campaign.route_lake(inflow, np.zeros(100), 0.5, 1.5)
    deep, _ = campaign.route_lake(inflow, np.zeros(100), 8.0, 1.5)
    assert 100 < deep.max() < shallow.max() < 400
    assert deep.min() >= 0
    assert abs(balance["lake_volume_residual_m3"]) < 0.1


def test_future_inflows_do_not_change_past_outflows(campaign):
    original = np.full(100, 100.0)
    changed = original.copy()
    changed[50:] = 400
    a, _ = campaign.route_lake(original, np.zeros(100), 2.0, 1.5)
    b, _ = campaign.route_lake(changed, np.zeros(100), 2.0, 1.5)
    np.testing.assert_array_equal(a[:50], b[:50])
