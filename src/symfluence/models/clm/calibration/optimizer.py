# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""
CLM Model Optimizer

CLM-specific optimizer inheriting from BaseModelOptimizer.
"""
from __future__ import annotations

from pathlib import Path

from symfluence.core.calibration.optimizers.base_model_optimizer import BaseModelOptimizer
from symfluence.core.registries import R

from .worker import CLMWorker  # noqa: F401 - Import to trigger worker registration


@R.optimizers.add('CLM')
class CLMModelOptimizer(BaseModelOptimizer):
    """CLM-specific optimizer using the unified BaseModelOptimizer framework."""

    MODEL_NAME = 'CLM'
    SETUP_DIR_ATTR = 'clm_setup_dir'
    DEFAULT_FILE_MANAGER_NAME = 'user_nl_clm'

    def _create_parameter_manager(self):
        """Create CLM parameter manager."""
        from .parameter_manager import CLMParameterManager
        return CLMParameterManager(self.config, self.logger, self.clm_setup_dir)

    def _apply_best_parameters_for_final(self, best_params) -> bool:
        """Skip — _run_model_for_final_evaluation handles param application."""
        return True

    def _run_model_for_final_evaluation(self, output_dir: Path) -> bool:
        """Run CLM for final evaluation using best parameters."""
        best_result = self.get_best_result()
        best_params = best_result.get('params')
        if not best_params:
            self.logger.warning("No best parameters found for final evaluation")
            return False

        import shutil
        final_settings = output_dir / 'settings' / 'CLM'
        final_settings.mkdir(parents=True, exist_ok=True)
        for f in self.clm_setup_dir.iterdir():
            if f.is_file():
                shutil.copy2(f, final_settings / f.name)

        self.worker.apply_parameters(best_params, final_settings, config=self.config)
        return self.worker.run_model(self.config, final_settings, output_dir)
