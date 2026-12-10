# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""Regression tests for optimizer setup-dir initialization (CWatM, PCR-GLOBWB)."""
from __future__ import annotations

import logging
from pathlib import Path

import pytest

from symfluence.models.cwatm.calibration.optimizer import CWatMModelOptimizer
from symfluence.models.pcrglobwb.calibration.optimizer import PCRGLOBWBModelOptimizer

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "optimizer_cls,model_name,setup_attr",
    [
        (CWatMModelOptimizer, "CWATM", "cwatm_setup_dir"),
        (PCRGLOBWBModelOptimizer, "PCRGLOBWB", "pcrglobwb_setup_dir"),
    ],
)
def test_optimizer_passes_valid_settings_dir_to_parameter_manager(
    tmp_path: Path, optimizer_cls, model_name: str, setup_attr: str
):
    """Parameter manager must receive a real settings Path, never None."""
    config = {
        "SYMFLUENCE_DATA_DIR": str(tmp_path),
        "DOMAIN_NAME": "test_basin",
        "EXPERIMENT_ID": "exp_1",
        "HYDROLOGICAL_MODEL": model_name,
        "OPTIMIZATION_ALGORITHM": "DDS",
    }
    logger = logging.getLogger(f"test_{model_name.lower()}_opt")
    opt = optimizer_cls(config, logger)

    expected_dir = tmp_path / "domain_test_basin" / "settings" / model_name
    assert getattr(opt, setup_attr) == expected_dir
    assert opt.param_manager.settings_dir == expected_dir
