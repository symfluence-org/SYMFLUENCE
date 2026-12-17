# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""
WATFLOOD Model Optimizer.

WATFLOOD-specific optimizer inheriting from BaseModelOptimizer.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from symfluence.core.calibration.optimizers.base_model_optimizer import BaseModelOptimizer
from symfluence.core.registries import R

from .worker import WATFLOODWorker  # noqa: F401


@R.optimizers.add('WATFLOOD')
class WATFLOODModelOptimizer(BaseModelOptimizer):
    """WATFLOOD-specific optimizer using the unified BaseModelOptimizer framework."""

    MODEL_NAME = 'WATFLOOD'
    SETUP_DIR_ATTR = 'watflood_setup_dir'
    USE_WORKER_FINAL_EVALUATION = True

    def _default_setup_dir(self) -> Path:
        return self.project_dir / 'WATFLOOD_input' / 'settings'

    def _get_final_file_manager_path(self) -> Path:
        par_file = self._get_config_value(lambda: self.config.model.watflood.par_file, dict_key='WATFLOOD_PAR_FILE')
        basin_path = self.watflood_setup_dir / 'basin' / par_file
        if basin_path.exists():
            return basin_path
        return self.watflood_setup_dir / par_file

    def _create_parameter_manager(self):
        from .parameter_manager import WATFLOODParameterManager
        return WATFLOODParameterManager(self.config, self.logger, self.watflood_setup_dir)

    def _run_model_for_final_evaluation(self, output_dir: Path) -> bool:
        best_result = self.get_best_result()
        best_params = best_result.get('params')
        if not best_params:
            self.logger.warning("No best parameters found")
            return False

        self.worker.apply_parameters(best_params, self.watflood_setup_dir)
        success = self.worker.run_model(self.config, self.watflood_setup_dir, output_dir)

        if success:
            output_dir.mkdir(parents=True, exist_ok=True)
            for pattern in ['*.tb0', '*.csv']:
                for f in self.watflood_setup_dir.glob(pattern):
                    if f.is_file():
                        shutil.copy2(f, output_dir / f.name)

        return success
