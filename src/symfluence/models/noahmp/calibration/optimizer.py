# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""
Noah-MP Model Optimizer.

Noah-MP-specific optimizer inheriting from BaseModelOptimizer.
"""
from __future__ import annotations

from pathlib import Path

from symfluence.core.calibration.optimizers.base_model_optimizer import BaseModelOptimizer
from symfluence.core.registries import R

from .parameter_manager import NoahMPParameterManager  # noqa: F401 — trigger registration
from .worker import NoahMPWorker  # noqa: F401 — Import to trigger worker registration


@R.optimizers.add('NOAHMP')
class NoahMPModelOptimizer(BaseModelOptimizer):
    """Noah-MP-specific optimizer using the unified BaseModelOptimizer framework."""

    MODEL_NAME = 'NOAHMP'
    SETUP_DIR_ATTR = 'noahmp_setup_dir'
    DEFAULT_FILE_MANAGER_NAME = 'namelist.input'

    def _init_model_paths(self) -> None:
        super()._init_model_paths()
        self.noahmp_sim_dir = self.project_dir / 'simulations' / 'NOAHMP'

    def _create_parameter_manager(self):
        return NoahMPParameterManager(self.config, self.logger, self.noahmp_setup_dir)

    def _run_model_for_final_evaluation(self, output_dir: Path) -> bool:
        import re

        best_result = self.get_best_result()
        best_params = best_result.get('params')
        if not best_params:
            self.logger.warning("No best parameters found for final evaluation")
            return False

        nl_path = self.noahmp_setup_dir / 'namelist.input'
        if nl_path.exists():
            content = nl_path.read_text()
            new_output = output_dir / 'output.nc'
            content = re.sub(
                r"output_filename\s*=\s*\"[^\"]*\"",
                f'output_filename    = "{new_output}"',
                content,
            )
            nl_path.write_text(content)

        self.worker.apply_parameters(best_params, self.noahmp_setup_dir, config=self.config)
        return self.worker.run_model(self.config, self.noahmp_setup_dir, output_dir)

    def _setup_parallel_dirs(self) -> None:
        algorithm = self._get_config_value(
            lambda: self.config.optimization.algorithm,
            dict_key='ITERATIVE_OPTIMIZATION_ALGORITHM',
        ).lower()
        base_dir = self._resolve_sim_base_dir(algorithm)
        self.parallel_dirs = self.setup_parallel_processing(base_dir, 'NOAHMP', self.experiment_id)
        if self.noahmp_setup_dir.exists():
            self.copy_base_settings(self.noahmp_setup_dir, self.parallel_dirs, 'NOAHMP')
