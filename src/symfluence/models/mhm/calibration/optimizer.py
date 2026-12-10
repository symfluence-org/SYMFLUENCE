# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""
mHM Model Optimizer

mHM-specific optimizer inheriting from BaseModelOptimizer.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from symfluence.core.calibration.optimizers.base_model_optimizer import BaseModelOptimizer
from symfluence.core.registries import R

from .worker import MHMWorker  # noqa: F401 - Import to trigger worker registration


@R.optimizers.add('MHM')
class MHMModelOptimizer(BaseModelOptimizer):
    """mHM-specific optimizer using the unified BaseModelOptimizer framework."""

    MODEL_NAME = 'MHM'
    SETUP_DIR_ATTR = 'mhm_setup_dir'
    USE_WORKER_FINAL_EVALUATION = True

    def _get_final_file_manager_path(self) -> Path:
        """Get path to mHM namelist file."""
        namelist_file = self._get_config_value(
            lambda: self.config.model.mhm.namelist_file,
            dict_key='MHM_NAMELIST_FILE',
        )
        return self.mhm_setup_dir / namelist_file

    def _create_parameter_manager(self):
        """Create mHM parameter manager."""
        from .parameter_manager import MHMParameterManager
        return MHMParameterManager(self.config, self.logger, self.mhm_setup_dir)

    def _check_routing_needed(self) -> bool:
        """Determine if external routing is needed for mHM."""
        routing_integration = self._get_config_value(
            lambda: None, default='none', dict_key='MHM_ROUTING_INTEGRATION'
        )
        global_routing = self._get_config_value(
            lambda: self.config.model.routing_model, default='none', dict_key='ROUTING_MODEL'
        )
        return (routing_integration.lower() == 'mizuroute' or
                global_routing.lower() == 'mizuroute')

    def _run_model_for_final_evaluation(self, output_dir: Path) -> bool:
        """Run mHM for final evaluation using best parameters."""
        best_result = self.get_best_result()
        best_params = best_result.get('params')
        if not best_params:
            self.logger.warning("No best parameters found for final evaluation")
            return False

        self.worker.apply_parameters(best_params, self.mhm_setup_dir)
        success = self.worker.run_model(self.config, self.mhm_setup_dir, output_dir)

        if success:
            output_dir.mkdir(parents=True, exist_ok=True)
            mhm_output = self.mhm_setup_dir / 'output'
            if mhm_output.exists():
                for f in mhm_output.glob('*'):
                    if f.is_file():
                        shutil.copy2(f, output_dir / f.name)
            self.logger.info(f"Copied mHM outputs to {output_dir}")

        return success
