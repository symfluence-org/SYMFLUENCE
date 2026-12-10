# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""
SWAT Model Optimizer

SWAT-specific optimizer inheriting from BaseModelOptimizer.
"""
from __future__ import annotations

from pathlib import Path

from symfluence.core.calibration.optimizers.base_model_optimizer import BaseModelOptimizer
from symfluence.core.registries import R

from .worker import SWATWorker  # noqa: F401 - Import to trigger worker registration


@R.optimizers.add('SWAT')
class SWATModelOptimizer(BaseModelOptimizer):
    """SWAT-specific optimizer using the unified BaseModelOptimizer framework."""

    MODEL_NAME = 'SWAT'
    SETUP_DIR_ATTR = 'swat_settings_dir'
    USE_WORKER_FINAL_EVALUATION = True

    def _init_model_paths(self) -> None:
        super()._init_model_paths()
        self.swat_forcing_dir = self.project_dir / 'data' / 'forcing' / 'SWAT_input'

    def _get_final_file_manager_path(self) -> Path:
        """Get path to SWAT settings directory."""
        return self.swat_settings_dir

    def _create_parameter_manager(self):
        """Create SWAT parameter manager."""
        from .parameter_manager import SWATParameterManager
        return SWATParameterManager(self.config, self.logger, self.swat_settings_dir)

    def _check_routing_needed(self) -> bool:
        """Determine if routing is needed for SWAT."""
        routing_integration = self._get_config_value(
            lambda: None, default='none', dict_key='SWAT_ROUTING_INTEGRATION'
        )
        return routing_integration.lower() != 'none'

    def _run_model_for_final_evaluation(self, output_dir: Path) -> bool:
        """Run SWAT for final evaluation using best parameters.

        Assembles a complete TxtInOut (settings + forcing) in output_dir,
        applies the best parameters there, and runs SWAT.
        """
        best_result = self.get_best_result()
        best_params = best_result.get('params')
        if not best_params:
            self.logger.warning("No best parameters found for final evaluation")
            return False

        max_retries = int(self._get_config_value(lambda: None, default=10, dict_key='SWAT_FINAL_EVAL_RETRIES'))
        if hasattr(self.config, 'to_dict'):
            eval_config = self.config.to_dict()
        elif isinstance(self.config, dict):
            eval_config = self.config.copy()
        else:
            eval_config = dict(self.config)
        eval_config['SWAT_MAX_RETRIES'] = max_retries

        self.worker.apply_parameters(best_params, output_dir, config=eval_config)
        return self.worker.run_model(eval_config, output_dir, output_dir)
