# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""
VIC Model Optimizer

VIC-specific optimizer inheriting from BaseModelOptimizer.
"""
from __future__ import annotations

from pathlib import Path

from symfluence.core.calibration.optimizers.base_model_optimizer import BaseModelOptimizer
from symfluence.core.registries import R

from .worker import VICWorker  # noqa: F401 - Import to trigger worker registration


@R.optimizers.add('VIC')
class VICModelOptimizer(BaseModelOptimizer):
    """VIC-specific optimizer using the unified BaseModelOptimizer framework."""

    MODEL_NAME = 'VIC'
    SETUP_DIR_ATTR = 'vic_setup_dir'

    def _get_final_file_manager_path(self) -> Path:
        """Get path to VIC global parameter file."""
        global_file = self._get_config_value(
            lambda: self.config.model.vic.global_param_file,
            dict_key='VIC_GLOBAL_PARAM_FILE',
        )
        return self.vic_setup_dir / global_file

    def _create_parameter_manager(self):
        """Create VIC parameter manager."""
        from .parameter_manager import VICParameterManager
        return VICParameterManager(self.config, self.logger, self.vic_setup_dir)

    def _check_routing_needed(self) -> bool:
        """Determine if routing is needed for VIC."""
        routing_integration = self._get_config_value(
            lambda: None, default='none', dict_key='VIC_ROUTING_INTEGRATION'
        )
        global_routing = self._get_config_value(
            lambda: self.config.model.routing_model, default='none', dict_key='ROUTING_MODEL'
        )
        return (routing_integration.lower() == 'mizuroute' or
                global_routing.lower() == 'mizuroute')

    def _run_model_for_final_evaluation(self, output_dir: Path) -> bool:
        """Run VIC for final evaluation using best parameters."""
        best_result = self.get_best_result()
        best_params = best_result.get('params')
        if not best_params:
            self.logger.warning("No best parameters found for final evaluation")
            return False

        self.worker.apply_parameters(best_params, self.vic_setup_dir)
        return self.worker.run_model(self.config, self.vic_setup_dir, output_dir)
