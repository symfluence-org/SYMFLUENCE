# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""
CLMParFlow Model Optimizer

CLMParFlow-specific optimizer inheriting from BaseModelOptimizer.
Calibrates van Genuchten parameters, saturated hydraulic conductivity,
Manning's roughness, Snow-17 snow parameters, and routing parameters
via DDS or other algorithms.
"""
from __future__ import annotations

from pathlib import Path

from symfluence.core.calibration.optimizers.base_model_optimizer import BaseModelOptimizer
from symfluence.core.registries import R

from .targets import CLMParFlowStreamflowTarget  # noqa: F401 - triggers target registration
from .worker import CLMParFlowWorker  # noqa: F401 - triggers worker registration


@R.optimizers.add('CLMPARFLOW')
class CLMParFlowModelOptimizer(BaseModelOptimizer):
    """CLMParFlow-specific optimizer using the unified BaseModelOptimizer framework."""

    MODEL_NAME = 'CLMPARFLOW'
    SETUP_DIR_ATTR = 'clmparflow_setup_dir'

    def _get_final_file_manager_path(self) -> Path:
        """CLMParFlow uses .pfidb files, not a file manager."""
        pfidb_files = list(self.clmparflow_setup_dir.glob('*.pfidb'))
        if pfidb_files:
            return pfidb_files[0]
        return self.clmparflow_setup_dir / 'clmparflow_run.pfidb'

    def _create_parameter_manager(self):
        """Create CLMParFlow parameter manager."""
        from .parameter_manager import CLMParFlowParameterManager
        return CLMParFlowParameterManager(self.config, self.logger, self.clmparflow_setup_dir)

    def _setup_parallel_dirs(self) -> None:
        """Setup CLMParFlow-specific parallel directories."""
        algorithm = self._get_config_value(
            lambda: self.config.optimization.algorithm,
            dict_key='ITERATIVE_OPTIMIZATION_ALGORITHM',
        ).lower()
        base_dir = self._resolve_sim_base_dir(algorithm)
        self.parallel_dirs = self.setup_parallel_processing(base_dir, 'CLMPARFLOW', self.experiment_id)
        if self.clmparflow_setup_dir.exists():
            self.copy_base_settings(self.clmparflow_setup_dir, self.parallel_dirs, 'CLMPARFLOW')

    def _run_model_for_final_evaluation(self, output_dir: Path) -> bool:
        """Run CLMParFlow for final evaluation using best parameters."""
        best_result = self.get_best_result()
        best_params = best_result.get('params')
        if not best_params:
            self.logger.warning("No best parameters found for final evaluation")
            return False
        return self.worker.run_model(self.config, self.clmparflow_setup_dir, output_dir, params=best_params)

    def _update_file_manager_for_final_run(self) -> None:
        """CLMParFlow doesn't use a file manager."""
        pass

    def _restore_file_manager_for_optimization(self) -> None:
        """CLMParFlow doesn't use a file manager."""
        pass
