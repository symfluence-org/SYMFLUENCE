# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""Wflow Model Optimizer."""
from __future__ import annotations

from pathlib import Path

from symfluence.core.calibration.optimizers.base_model_optimizer import BaseModelOptimizer
from symfluence.core.registries import R

from .worker import WflowWorker  # noqa: F401


@R.optimizers.add('WFLOW')
class WflowModelOptimizer(BaseModelOptimizer):
    """Wflow-specific optimizer using the unified BaseModelOptimizer framework."""

    MODEL_NAME = 'WFLOW'
    SETUP_DIR_ATTR = 'wflow_setup_dir'

    def _get_final_file_manager_path(self) -> Path:
        config_file = self._get_config_value(
            lambda: self.config.model.wflow.config_file,
            dict_key='WFLOW_CONFIG_FILE',
        )
        return self.wflow_setup_dir / config_file

    def _create_parameter_manager(self):
        from .parameter_manager import WflowParameterManager
        return WflowParameterManager(self.config, self.logger, self.wflow_setup_dir)

    def _run_model_for_final_evaluation(self, output_dir: Path) -> bool:
        return self.worker.run_model(self.config_dict, self.wflow_setup_dir, output_dir, final_evaluation=True)
