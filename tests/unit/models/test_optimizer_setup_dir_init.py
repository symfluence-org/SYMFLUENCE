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


def test_worker_final_evaluation_shared_split_sample(tmp_path: Path):
    """BaseModelOptimizer._run_worker_final_evaluation scores calib + eval periods."""
    from symfluence.models.wrfhydro.calibration.optimizer import WRFHydroModelOptimizer

    config = {
        "SYMFLUENCE_DATA_DIR": str(tmp_path),
        "DOMAIN_NAME": "test_basin",
        "EXPERIMENT_ID": "exp_split",
        "HYDROLOGICAL_MODEL": "WRFHYDRO",
        "OPTIMIZATION_ALGORITHM": "DDS",
        "CALIBRATION_PERIOD": "2010-01-01, 2012-12-31",
        "EVALUATION_PERIOD": "2013-01-01, 2015-12-31",
    }
    logger = logging.getLogger("test_wrfhydro_split")
    opt = WRFHydroModelOptimizer(config, logger)
    calls = []
    opt._run_model_for_final_evaluation = lambda out_dir: True  # type: ignore[method-assign]

    def fake_metrics(out_dir, cfg, **kwargs):
        calls.append(cfg.get("CALIBRATION_PERIOD"))
        return {"kge": 0.82 if len(calls) == 1 else 0.75}

    opt.worker.calculate_metrics = fake_metrics  # type: ignore[method-assign]
    result = opt.run_final_evaluation({"REFKDT": 2.0})

    assert result is not None
    assert result["success"] is True
    assert result["calibration_metrics"] == {"KGE_Calib": 0.82}
    assert result["evaluation_metrics"] == {"KGE_Eval": 0.75}
    assert calls == ["2010-01-01, 2012-12-31", "2013-01-01, 2015-12-31"]
