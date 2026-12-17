# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""
PRMS Model Optimizer

PRMS-specific optimizer inheriting from BaseModelOptimizer.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from symfluence.core.calibration.optimizers.base_model_optimizer import BaseModelOptimizer
from symfluence.core.registries import R

from .worker import PRMSWorker  # noqa: F401 - Import to trigger worker registration


@R.optimizers.add('PRMS')
class PRMSModelOptimizer(BaseModelOptimizer):
    """PRMS-specific optimizer using the unified BaseModelOptimizer framework."""

    MODEL_NAME = 'PRMS'
    SETUP_DIR_ATTR = 'prms_setup_dir'
    USE_WORKER_FINAL_EVALUATION = True

    def _get_final_file_manager_path(self) -> Path:
        """Get path to PRMS control file."""
        control_file = self._get_config_value(
            lambda: self.config.model.prms.control_file,
            dict_key='PRMS_CONTROL_FILE',
        )
        return self.prms_setup_dir / control_file

    def _create_parameter_manager(self):
        """Create PRMS parameter manager."""
        from .parameter_manager import PRMSParameterManager
        return PRMSParameterManager(self.config, self.logger, self.prms_setup_dir)

    def _check_routing_needed(self) -> bool:
        """Determine if external routing is needed for PRMS."""
        routing_model = self._get_config_value(
            lambda: self.config.model.routing_model,
            default='none',
            dict_key='ROUTING_MODEL',
        )
        return routing_model.lower() not in ('none', '', 'n/a')

    def _run_model_for_final_evaluation(self, output_dir: Path) -> bool:
        """Run PRMS for final evaluation using best parameters."""
        best_result = self.get_best_result()
        best_params = best_result.get('params')
        if not best_params:
            self.logger.warning("No best parameters found for final evaluation")
            return False

        self.worker.apply_parameters(best_params, self.prms_setup_dir)
        success = self.worker.run_model(self.config, self.prms_setup_dir, output_dir)

        if success:
            output_dir.mkdir(parents=True, exist_ok=True)
            for pattern in ['statvar*', '*.csv']:
                for f in self.prms_setup_dir.glob(pattern):
                    if f.is_file():
                        shutil.copy2(f, output_dir / f.name)
            self.logger.info(f"Copied PRMS outputs to {output_dir}")

        return success
