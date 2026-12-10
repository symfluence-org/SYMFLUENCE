# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""
WRF-Hydro Model Optimizer

WRF-Hydro-specific optimizer inheriting from BaseModelOptimizer.
"""
from __future__ import annotations

from pathlib import Path

from symfluence.core.calibration.optimizers.base_model_optimizer import BaseModelOptimizer
from symfluence.core.registries import R

from .worker import WRFHydroWorker  # noqa: F401 - Import to trigger worker registration


@R.optimizers.add('WRFHYDRO')
class WRFHydroModelOptimizer(BaseModelOptimizer):
    """WRF-Hydro-specific optimizer using the unified BaseModelOptimizer framework."""

    MODEL_NAME = 'WRFHYDRO'
    SETUP_DIR_ATTR = 'wrfhydro_setup_dir'
    USE_WORKER_FINAL_EVALUATION = True

    def _get_final_file_manager_path(self) -> Path:
        """Get path to WRF-Hydro hydro namelist file."""
        hydro_namelist = self._get_config_value(
            lambda: self.config.model.wrfhydro.hydro_namelist,
            dict_key='WRFHYDRO_HYDRO_NAMELIST',
        )
        return self.wrfhydro_setup_dir / hydro_namelist

    def _create_parameter_manager(self):
        """Create WRF-Hydro parameter manager."""
        from .parameter_manager import WRFHydroParameterManager
        return WRFHydroParameterManager(self.config, self.logger, self.wrfhydro_setup_dir)

    def _run_model_for_final_evaluation(self, output_dir: Path) -> bool:
        """Run WRF-Hydro for final evaluation using best parameters."""
        best_result = self.get_best_result()
        best_params = best_result.get('params')
        if not best_params:
            self.logger.warning("No best parameters found for final evaluation")
            return False

        self.worker.apply_parameters(best_params, self.wrfhydro_setup_dir)
        success = self.worker.run_model(self.config, self.wrfhydro_setup_dir, output_dir)
        if success:
            self.logger.info(f"WRF-Hydro final evaluation output in {output_dir}")
        return success
