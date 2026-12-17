# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""
ParFlow Model Optimizer

ParFlow-specific optimizer inheriting from BaseModelOptimizer.
Calibrates van Genuchten parameters, saturated hydraulic conductivity,
Manning's roughness, and domain geometry via DDS or other algorithms.
"""
from __future__ import annotations

from pathlib import Path

from symfluence.core.calibration.optimizers.base_model_optimizer import BaseModelOptimizer
from symfluence.core.registries import R

from .targets import ParFlowStreamflowTarget  # noqa: F401 - triggers target registration
from .worker import ParFlowWorker  # noqa: F401 - triggers worker registration


@R.optimizers.add('PARFLOW')
class ParFlowModelOptimizer(BaseModelOptimizer):
    """ParFlow-specific optimizer using the unified BaseModelOptimizer framework."""

    MODEL_NAME = 'PARFLOW'
    SETUP_DIR_ATTR = 'parflow_setup_dir'

    def _get_final_file_manager_path(self) -> Path:
        """ParFlow uses .pfidb files, not a file manager."""
        pfidb_files = list(self.parflow_setup_dir.glob('*.pfidb'))
        if pfidb_files:
            return pfidb_files[0]
        return self.parflow_setup_dir / 'parflow_run.pfidb'

    def _create_parameter_manager(self):
        """Create ParFlow parameter manager."""
        from .parameter_manager import ParFlowParameterManager
        return ParFlowParameterManager(self.config, self.logger, self.parflow_setup_dir)

    def _setup_parallel_dirs(self) -> None:
        """Setup ParFlow-specific parallel directories."""
        algorithm = self._get_config_value(
            lambda: self.config.optimization.algorithm,
            dict_key='ITERATIVE_OPTIMIZATION_ALGORITHM',
        ).lower()
        base_dir = self._resolve_sim_base_dir(algorithm)
        self.parallel_dirs = self.setup_parallel_processing(base_dir, 'PARFLOW', self.experiment_id)
        if self.parflow_setup_dir.exists():
            self.copy_base_settings(self.parflow_setup_dir, self.parallel_dirs, 'PARFLOW')

    def _run_model_for_final_evaluation(self, output_dir: Path) -> bool:
        """Run ParFlow for final evaluation using best parameters."""
        best_result = self.get_best_result()
        best_params = best_result.get('params')
        if not best_params:
            self.logger.warning("No best parameters found for final evaluation")
            return False
        return self.worker.run_model(self.config, self.parflow_setup_dir, output_dir, params=best_params)

    def _update_file_manager_for_final_run(self) -> None:
        """ParFlow doesn't use a file manager."""
        pass

    def _restore_file_manager_for_optimization(self) -> None:
        """ParFlow doesn't use a file manager."""
        pass


# Backward compatibility alias
ParFlowOptimizer = ParFlowModelOptimizer
