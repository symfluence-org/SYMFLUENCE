# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""Base Model Optimizer

Abstract base class providing unified optimization infrastructure for all hydrological
models. Implements template method pattern to delegate model-specific operations while
centralizing algorithm execution, parallel processing, results tracking, and final
evaluation workflows.

Mixin Components:
    ConfigurableMixin, ParallelExecutionMixin, ResultsTrackingMixin,
    RetryExecutionMixin, GradientOptimizationMixin

Abstract Methods (Must Implement in Subclass):
    _get_model_name() -> str
    _run_model_for_final_evaluation(output_dir) -> bool
    _get_final_file_manager_path() -> Path

Optional Overrides:
    _create_parameter_manager(), _create_calibration_target(), _create_worker(),
    _apply_best_parameters_for_final(), _get_settings_directory()
"""
from __future__ import annotations

import atexit
import json
import logging
import random
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from symfluence.core import ConfigurableMixin
from symfluence.core.constants import ModelDefaults
from symfluence.core.exceptions import OptimizationError, require_not_none
from symfluence.core.provenance import config_sha256, get_active_provenance, record_calibration, resolve_seed

from ..budget import CalibrationBudget, resolve_budget
from ..mixins import GradientOptimizationMixin, ParallelExecutionMixin, ResultsTrackingMixin, RetryExecutionMixin
from ..mixins.parallel.local_scratch_manager import LocalScratchManager
from ..workers.base_worker import BaseWorker
from .algorithms import ALGORITHM_REGISTRY, algorithm_slug, get_algorithm
from .component_factory import OptimizerComponentFactory
from .evaluators import PopulationEvaluator, TaskBuilder
from .final_evaluation import FinalEvaluationOrchestrator, FinalResultsSaver
from .lifecycle import adjust_end_time_for_forcing, fallback_simulation_dir
from .metrics_tracker import EvaluationMetricsTracker
from .resume import (
    CalibrationCheckpointer,
    CalibrationResumeError,
    load_resume_state,
    make_fingerprint,
    resume_state_path,
    to_jsonable,
)
from .run_lock import RunDirectoryLock

if TYPE_CHECKING:
    from symfluence.core.config.models import SymfluenceConfig


class BaseModelOptimizer(
    ConfigurableMixin,
    ParallelExecutionMixin,
    ResultsTrackingMixin,
    RetryExecutionMixin,
    GradientOptimizationMixin,
    ABC
):
    """Abstract base class for model-specific optimizers.

    Implements template method pattern providing unified optimization across all
    hydrological models. Uses mixins for parallel execution, results tracking,
    retry logic, and gradient-based optimization.

    Subclasses must implement: _get_model_name(), _run_model_for_final_evaluation(),
    _get_final_file_manager_path(). Components (param_manager, worker,
    calibration_target) are created via overridable factory methods with
    registry-based defaults.
    """

    # Default algorithm parameters
    DEFAULT_ITERATIONS = 100
    DEFAULT_POPULATION_SIZE = 30
    DEFAULT_PENALTY_SCORE = ModelDefaults.PENALTY_SCORE

    # Declarative subclass metadata — set these on subclasses to avoid
    # overriding __init__, _get_model_name, _get_final_file_manager_path,
    # _check_routing_needed, or run_final_evaluation with boilerplate.
    MODEL_NAME: Optional[str] = None
    SETUP_DIR_ATTR: Optional[str] = None
    DEFAULT_FILE_MANAGER_NAME: Optional[str] = None
    USE_WORKER_FINAL_EVALUATION: bool = False

    def __init__(
        self,
        config: Union['SymfluenceConfig', Dict[str, Any]],
        logger: logging.Logger,
        optimization_settings_dir: Optional[Path] = None,
        reporting_manager: Optional[Any] = None
    ):
        """
        Initialize the model optimizer.

        Args:
            config: Configuration (typed SymfluenceConfig or legacy dict)
            logger: Logger instance
            optimization_settings_dir: Optional path to optimization settings
            reporting_manager: ReportingManager instance
        """
        from symfluence.core.config.coercion import coerce_config
        self._config = coerce_config(config, warn=True)

        self.logger = logger
        self.reporting_manager = reporting_manager

        # DREAM samples a formal posterior by default: the objective every
        # worker computes becomes the Box-Cox AR(1) log-likelihood.
        self._config_before_likelihood = self._config
        self._config = self._apply_dream_likelihood(self._config)

        if isinstance(self._config, dict):
            self.logger.warning(
                "Configuration could not be fully validated — running with "
                "raw dict. Some typed config accessors may return defaults "
                "instead of configured values. Set SYMFLUENCE_STRICT_CONFIG=true "
                "to surface the underlying validation error."
            )

        # Setup paths using typed config accessors
        # Note: dict_key enables fallback for legacy dict-based configs
        self.data_dir = Path(self._get_config_value(
            lambda: self.config.system.data_dir, default='.',
            dict_key='SYMFLUENCE_DATA_DIR'
        ))
        self.domain_name = self._get_config_value(
            lambda: self.config.domain.name, default='default',
            dict_key='DOMAIN_NAME'
        )
        self.project_dir = self.data_dir / f"domain_{self.domain_name}"
        # Note: experiment_id is provided by ConfigMixin property

        # Optimization settings directory
        if optimization_settings_dir is not None:
            self.optimization_settings_dir = Path(optimization_settings_dir)
        else:
            model_name = self._get_model_name()
            self.optimization_settings_dir = (
                self.project_dir / 'settings' / model_name
            )

        # Model-specific setup directory & path hooks (runs before component
        # creation so _create_parameter_manager can rely on self.<model>_setup_dir).
        self._init_model_paths()

        # Results directory - now includes model name to avoid overwrites between models
        algorithm = self._get_config_value(
            lambda: self.config.optimization.algorithm,
            dict_key='ITERATIVE_OPTIMIZATION_ALGORITHM',
        ).lower()
        model_name = self._get_model_name()
        self.results_dir = (
            self.project_dir / 'optimization' / model_name /
            f"{algorithm}_{self.experiment_id}"
        )
        self.results_dir.mkdir(parents=True, exist_ok=True)

        # Initialize results tracking
        self.__init_results_tracking__()

        # Composed helpers (must be created before model-specific components)
        self._factory = OptimizerComponentFactory(self.config, self.logger, self.project_dir)

        # Create model-specific components
        self.param_manager = self._create_parameter_manager()
        self._setup_forcing_correction()
        self.calibration_target = self._create_calibration_target()
        self.worker = self._create_worker()
        self._check_formal_likelihood_support()

        # Algorithm parameters (using typed config with dict_key fallback)
        self.max_iterations = self._get_config_value(
            lambda: self.config.optimization.iterations, default=self.DEFAULT_ITERATIONS,
            dict_key='NUMBER_OF_ITERATIONS'
        )
        self.population_size = self._get_config_value(
            lambda: self.config.optimization.population_size, default=self.DEFAULT_POPULATION_SIZE,
            dict_key='POPULATION_SIZE'
        )
        self.target_metric = self._get_config_value(
            lambda: self.config.optimization.metric,
            dict_key='OPTIMIZATION_METRIC',
        )

        # Random seed. An unset RANDOM_SEED is replaced by a drawn, logged
        # seed so every stochastic run is regenerable (setting RANDOM_SEED to
        # the recorded value reproduces it); a configured seed is unchanged.
        configured_seed = self._get_config_value(
            lambda: self.config.system.random_seed, dict_key='RANDOM_SEED'
        )
        self.random_seed, self.random_seed_source = resolve_seed(
            configured_seed, self.logger, context="calibration")
        self._set_random_seeds(self.random_seed)
        self._n_population_evaluations = 0

        # Parallel processing state
        self.parallel_dirs: Dict[int, Dict[str, Any]] = {}
        self.default_sim_dir = self.results_dir  # Initialize with results_dir as fallback
        self._scratch_manager: Optional[LocalScratchManager] = None
        self._original_project_dir: Optional[Path] = None
        # Setup directories if NUM_PROCESSES is set, regardless of count (for isolation)
        num_processes = self._get_config_value(
            lambda: self.config.system.num_processes, default=1,
            dict_key='NUM_PROCESSES'
        )
        if num_processes >= 1:
            self._setup_parallel_dirs()

        # Active checkpoint/resume driver during run_optimization (resume.py)
        self._resume_checkpointer: Optional[CalibrationCheckpointer] = None

        # Runtime config overrides (for algorithm-specific settings like Adam/LBFGS)
        self._runtime_overrides: Dict[str, Any] = {}

        # Algorithm registry
        self._registry = ALGORITHM_REGISTRY

        # Lazy-initialized components
        self._task_builder: Optional[TaskBuilder] = None
        self._population_evaluator: Optional[PopulationEvaluator] = None
        self._final_evaluation_runner: Optional[Any] = None
        self._results_saver: Optional[FinalResultsSaver] = None

        # Composed helpers (factory created earlier, before component creation)
        self._metrics_tracker = EvaluationMetricsTracker(
            self.max_iterations, self.logger, self.format_elapsed_time
        )
        self._final_orchestrator: Optional[FinalEvaluationOrchestrator] = None

    # =========================================================================
    # Lazy-initialized component properties
    # =========================================================================

    @property
    def task_builder(self) -> TaskBuilder:
        """Lazy-initialized task builder."""
        if self._task_builder is None:
            self._task_builder = TaskBuilder(
                config=self.config,
                project_dir=self.project_dir,
                domain_name=self.domain_name,
                optimization_settings_dir=self.optimization_settings_dir,
                default_sim_dir=self.default_sim_dir,
                parallel_dirs=self.parallel_dirs,
                num_processes=self.num_processes,
                target_metric=self.target_metric,
                param_manager=self.param_manager,
                logger=self.logger
            )
            if hasattr(self, 'summa_exe_path'):
                self._task_builder.set_summa_exe_path(self.summa_exe_path)
        return require_not_none(self._task_builder, "task_builder", OptimizationError)

    @property
    def population_evaluator(self) -> PopulationEvaluator:
        """Lazy-initialized population evaluator."""
        if self._population_evaluator is None:
            self._population_evaluator = PopulationEvaluator(
                task_builder=self.task_builder,
                worker=self.worker,
                execute_batch=self.execute_batch,
                use_parallel=self.use_parallel,
                num_processes=self.num_processes,
                model_name=self._get_model_name(),
                logger=self.logger,
                metrics_tracker=self._metrics_tracker
            )
        return require_not_none(self._population_evaluator, "population_evaluator", OptimizationError)

    @property
    def results_saver(self) -> FinalResultsSaver:
        """Lazy-initialized results saver."""
        if self._results_saver is None:
            self._results_saver = FinalResultsSaver(
                results_dir=self.results_dir,
                experiment_id=self.experiment_id,
                domain_name=self.domain_name,
                logger=self.logger
            )
        return require_not_none(self._results_saver, "results_saver", OptimizationError)

    @property
    def final_orchestrator(self) -> FinalEvaluationOrchestrator:
        """Lazy-initialized final evaluation orchestrator."""
        if self._final_orchestrator is None:
            self._final_orchestrator = FinalEvaluationOrchestrator(
                config=self.config,
                logger=self.logger,
                optimization_settings_dir=self.optimization_settings_dir,
                results_saver=self.results_saver,
            )
        return self._final_orchestrator

    def _visualize_progress(self, algorithm: str) -> None:
        """Helper to visualize optimization progress if reporting manager available."""
        if self.reporting_manager:
            calibration_variable = self._get_config_value(
                lambda: self.config.optimization.calibration_variable,
                dict_key='CALIBRATION_VARIABLE',
            )
            # Plots go into this run's results directory. They used to go to
            # ``<display name>_<experiment>`` next to it, a sibling directory
            # whenever the algorithm's display name differs from the
            # configured spelling (e.g. 'asyncdds_x' beside 'async_dds_x').
            self.reporting_manager.visualize_optimization_progress(
                self._iteration_history,
                self.results_dir,
                calibration_variable,
                self.target_metric
            )

            calibrate_depth = self._get_config_value(
                lambda: self.config.model.summa.calibrate_depth,
                dict_key='CALIBRATE_DEPTH',
            )
            if calibrate_depth:
                self.reporting_manager.visualize_optimization_depth_parameters(
                    self._iteration_history,
                    self.results_dir
                )

    # =========================================================================
    # Default factory methods using registry-based discovery
    # =========================================================================

    def _create_parameter_manager_default(self):
        """Default factory for parameter managers using registry discovery.

        Delegates to OptimizerComponentFactory for registry lookup and
        instantiation.  Override _create_parameter_manager() if a
        non-standard constructor is needed.
        """
        return self._factory.create_parameter_manager(self._get_model_name())

    def _create_worker_default(self) -> BaseWorker:
        """Default factory for workers using registry discovery.

        Delegates to OptimizerComponentFactory.
        """
        return self._factory.create_worker(self._get_model_name())

    def _create_calibration_target_default(self):
        """Default factory for calibration targets using centralized factory.

        Delegates to OptimizerComponentFactory.
        """
        model_name = self._get_model_name()
        target_type = str(self._get_config_value(
            lambda: self.config.optimization.target,
            dict_key='OPTIMIZATION_TARGET',
        )).lower()
        return self._factory.create_calibration_target(model_name, target_type)

    def _get_settings_directory(self) -> Path:
        """Get model settings directory. Delegates to OptimizerComponentFactory."""
        return self._factory.get_settings_directory(self._get_model_name())

    # =========================================================================
    # Declarative hooks & defaults (subclasses set class attrs or override)
    # =========================================================================

    def _default_setup_dir(self) -> Path:
        """Default model settings directory (overridable for custom layouts)."""
        return self.project_dir / 'settings' / self._get_model_name()

    def _init_model_paths(self) -> None:
        """Populate model-specific setup-dir attribute before component creation."""
        if self.SETUP_DIR_ATTR:
            setattr(self, self.SETUP_DIR_ATTR, self._default_setup_dir())

    def _get_model_name(self) -> str:
        """Return the name of the model being optimized."""
        if self.MODEL_NAME:
            return self.MODEL_NAME
        raise NotImplementedError(
            f"{type(self).__name__} must set MODEL_NAME or override _get_model_name()"
        )

    def _check_routing_needed(self) -> bool:
        """Return whether external routing (e.g. mizuRoute) is needed."""
        return False

    def _run_model_for_final_evaluation(self, output_dir: Path) -> bool:
        """Run the model for final evaluation using the worker by default."""
        setup_dir = (
            getattr(self, self.SETUP_DIR_ATTR, None)
            if self.SETUP_DIR_ATTR else None
        ) or self.optimization_settings_dir
        best_result = self.get_best_result()
        best_params = best_result.get('params')
        if best_params:
            self.worker.apply_parameters(best_params, setup_dir, config=self.config)
        return self.worker.run_model(self.config, setup_dir, output_dir)

    def _get_final_file_manager_path(self) -> Path:
        """Get path to the file manager used for final evaluation."""
        if self.DEFAULT_FILE_MANAGER_NAME:
            setup_dir = (
                getattr(self, self.SETUP_DIR_ATTR, None)
                if self.SETUP_DIR_ATTR else None
            ) or self.optimization_settings_dir
            return setup_dir / self.DEFAULT_FILE_MANAGER_NAME
        raise NotImplementedError(
            f"{type(self).__name__} must set DEFAULT_FILE_MANAGER_NAME or override "
            "_get_final_file_manager_path()"
        )


    def _load_best_previous_params(self) -> Optional[Dict[str, float]]:
        """Load best parameters from previous optimization runs (warm-start).

        Scans sibling run directories for best_params.json files and returns
        the parameters from the run with the highest score.  Prefers runs
        that used the same optimization metric to avoid comparing scores
        across incompatible metrics (e.g. KGE vs COMPOSITE).  Accepts partial
        matches when at least 50% of expected parameters are present —
        missing parameters are filled with log-aware midpoints from the
        parameter manager.
        """
        import json
        parent_dir = self.results_dir.parent
        if not parent_dir.exists():
            return None

        # Get current model's expected parameter names for validation
        expected_params = set(self.param_manager.all_param_names)
        min_overlap = max(1, len(expected_params) // 2)  # 50% threshold

        # Determine current metric for same-metric preference
        current_metric = self._get_config_value(
            lambda: self.config.optimization.metric,
            dict_key='OPTIMIZATION_METRIC',
        )

        # Collect all valid candidates grouped by metric match
        same_metric_best: Dict[str, Any] = {'score': -float('inf'), 'params': None, 'run': None, 'missing': set()}
        other_metric_best: Dict[str, Any] = {'score': -float('inf'), 'params': None, 'run': None, 'missing': set()}

        for run_dir in parent_dir.iterdir():
            if not run_dir.is_dir() or run_dir == self.results_dir:
                continue
            for f in run_dir.iterdir():
                if f.name.endswith('_best_params.json'):
                    try:
                        data = json.loads(f.read_text(encoding='utf-8'))
                        score = data.get('best_score', -float('inf'))
                        params = data.get('best_params')
                        run_metric = data.get('metric')  # may be None for legacy runs
                        if not params:
                            continue
                        loaded_keys = set(params.keys())
                        overlap = expected_params & loaded_keys
                        missing = expected_params - loaded_keys
                        if len(overlap) < min_overlap:
                            self.logger.debug(
                                f"Skipping {run_dir.name}: insufficient "
                                f"overlap ({len(overlap)}/{len(expected_params)}, "
                                f"need {min_overlap})"
                            )
                            continue

                        # Categorise by metric match
                        metrics_match = (
                            run_metric is not None
                            and run_metric.upper() == current_metric.upper()
                        )
                        target = same_metric_best if metrics_match else other_metric_best
                        if score > target['score']:
                            target['score'] = score
                            target['params'] = params
                            target['run'] = run_dir.name
                            target['missing'] = missing
                    except (json.JSONDecodeError, OSError):
                        continue

        # Prefer same-metric runs; fall back to cross-metric only if none
        if same_metric_best['params'] is not None:
            best_score = same_metric_best['score']
            best_params = same_metric_best['params']
            best_run = same_metric_best['run']
            best_missing = same_metric_best['missing']
            if other_metric_best['params'] is not None and other_metric_best['score'] > best_score:
                self.logger.info(
                    f"Ignoring higher-scoring {other_metric_best['run']} "
                    f"(score={other_metric_best['score']:.4f}, different metric) "
                    f"in favour of same-metric run {best_run} "
                    f"(score={best_score:.4f}, metric={current_metric})"
                )
        elif other_metric_best['params'] is not None:
            best_score = other_metric_best['score']
            best_params = other_metric_best['params']
            best_run = other_metric_best['run']
            best_missing = other_metric_best['missing']
            self.logger.warning(
                f"No same-metric ({current_metric}) runs found; "
                f"warm-starting from {best_run} which used a different metric "
                f"(score={best_score:.4f})"
            )
        else:
            best_params = None
            best_run = None
            best_missing = set()

        if best_params is not None:
            # Fill missing parameters with raw file values (not midpoints).
            # These params weren't calibrated in the previous run, so their
            # file values represent what the model was actually running with
            # when it achieved its best score.
            if best_missing:
                try:
                    defaults = self.param_manager.get_initial_parameters(
                        skip_boundary_check=True
                    ) or {}
                except TypeError:
                    # Model's param manager doesn't support the kwarg
                    defaults = self.param_manager.get_initial_parameters() or {}
                filled: Dict[str, float] = {}
                for p in sorted(best_missing):
                    if p in defaults:
                        val = defaults[p]
                        try:
                            val = float(val)
                        except (TypeError, ValueError):
                            import numpy as np
                            val = float(np.asarray(val).flat[0])
                        best_params[p] = val
                        filled[p] = val
                    else:
                        # Fallback: midpoint from bounds
                        bounds = self.param_manager.param_bounds.get(p, {'min': 0.1, 'max': 10.0})
                        transform = bounds.get('transform', 'linear')
                        if transform == 'log' and bounds['min'] > 0:
                            import numpy as np
                            mid = float(np.exp((np.log(bounds['min']) + np.log(bounds['max'])) / 2))
                        else:
                            mid = float((bounds['min'] + bounds['max']) / 2)
                        best_params[p] = mid
                        filled[p] = mid
                self.logger.info(
                    f"Warm-starting from {best_run} ({current_metric}={best_score:.4f}); "
                    f"filled {len(filled)} missing params: "
                    + ", ".join(f"{k}={v:.4g}" for k, v in filled.items())
                )
            else:
                self.logger.info(
                    f"Warm-starting from {best_run} ({current_metric}={best_score:.4f})"
                )
            # Only return expected params (drop any extra from previous run)
            return {k: v for k, v in best_params.items() if k in expected_params}
        return None

    def _setup_forcing_correction(self) -> None:
        """Hand the shared FORCING_CORRECTION plan to the parameter manager.

        No-op unless FORCING_CORRECTION_MODE is set. Writes the resolved plan
        to ``forcing_correction.json`` in the results directory; the values at
        the best parameter set are added when the optimization finishes.
        """
        from symfluence.core.calibration import forcing_correction as fc

        plan = fc.build_plan(
            self.config, self._get_model_name(), project_dir=self.project_dir,
            domain_name=self.domain_name, log=self.logger)
        if plan is None:
            return
        enable = getattr(self.param_manager, 'enable_forcing_correction', None)
        if enable is None:
            if not (plan.fixed or plan.calibrated or plan.superseded_native_names()):
                return  # nothing to apply for this model
            raise OptimizationError(
                f"FORCING_CORRECTION is set but the {self._get_model_name()} parameter "
                "manager does not support it")
        conflicts = fc.conflicting_settings(self.config, self.param_manager.all_param_names, plan)
        dropped = enable(plan)
        if conflicts:
            self.logger.warning(
                f"FORCING_CORRECTION_MODE={plan.mode} supersedes per-model forcing corrections "
                f"for {self._get_model_name()}: {', '.join(conflicts)}"
                + (f"; dropped from calibration: {', '.join(dropped)}" if dropped else ''))
        self.logger.info(
            f"Forcing correction ({plan.mode}) for {self._get_model_name()}: "
            f"fixed={plan.fixed} calibrated={plan.calibrated_param_names}")
        fc.write_report(self.results_dir / fc.REPORT_NAME, plan)

    def _write_forcing_correction_report(self, best_params: Optional[Dict[str, Any]]) -> None:
        """Record the forcing-correction values applied at ``best_params``."""
        plan = getattr(self.param_manager, 'forcing_correction', None)
        if plan is None:
            return
        from symfluence.core.calibration import forcing_correction as fc
        try:
            fc.write_report(self.results_dir / fc.REPORT_NAME, plan, best_params or {})
        except (OSError, TypeError, ValueError) as e:
            self.logger.warning(f"Could not write the forcing-correction report: {e}")

    def _create_parameter_manager(self):
        """
        Create the model-specific parameter manager.

        Default implementation uses registry-based discovery via
        _create_parameter_manager_default(). Override if:
        - Non-standard constructor signature needed
        - Pre-initialization logic required
        - Custom path resolution needed

        Examples of when to override:
        - FUSE: Needs fuse_sim_dir computed before super().__init__()
        - SUMMA: Uses summa_settings_dir instead of generic settings_dir
        - GR: Uses gr_setup_dir instead of generic settings_dir

        Returns:
            Parameter manager instance
        """
        return self._create_parameter_manager_default()

    def _create_calibration_target(self):
        """
        Create the model-specific calibration target.

        Default implementation uses centralized factory via
        _create_calibration_target_default(). Override rarely needed as
        the factory handles registry lookup and fallbacks.

        Returns:
            Calibration target instance
        """
        return self._create_calibration_target_default()

    def _create_worker(self) -> BaseWorker:
        """
        Create the model-specific worker.

        Default implementation uses registry-based discovery via
        _create_worker_default(). Override rarely needed as all workers
        use the same constructor signature.

        Returns:
            Worker instance
        """
        return self._create_worker_default()

    # =========================================================================
    # Utility methods
    # =========================================================================

    #: Objective a formal-likelihood DREAM run calibrates against.
    FORMAL_LIKELIHOOD_METRIC = 'LOGLIK_BC_AR1'
    _STREAMFLOW_TARGETS = frozenset({'streamflow', 'flow', 'discharge', 'q'})

    def _apply_dream_likelihood(self, config: Any) -> Any:
        """Return ``config`` with OPTIMIZATION_METRIC = LOGLIK_BC_AR1 for formal DREAM.

        Applies when ITERATIVE_OPTIMIZATION_ALGORITHM is DREAM, DREAM_LIKELIHOOD
        is ``formal`` (the default) and the target is streamflow. COMPOSITE_METRIC
        is cleared, since a weighted sum of scores is not a likelihood.
        """
        algorithm = str(self._get_config_value(
            lambda: config.optimization.algorithm,
            dict_key='ITERATIVE_OPTIMIZATION_ALGORITHM') or '').upper()
        if algorithm != 'DREAM':
            return config
        mode = str(self._get_config_value(
            lambda: config.optimization.dream.likelihood,
            dict_key='DREAM_LIKELIHOOD') or 'formal').lower()
        metric = str(self._get_config_value(
            lambda: config.optimization.metric, dict_key='OPTIMIZATION_METRIC') or 'KGE').upper()
        if mode != 'formal':
            self.logger.warning(
                f"DREAM_LIKELIHOOD: informal -- DREAM will use exp({metric} / "
                "DREAM_TEMPERATURE) as a pseudo-likelihood. The resulting samples are "
                "not a Bayesian posterior; set DREAM_LIKELIHOOD: formal for one."
            )
            return config
        target = str(self._get_config_value(
            lambda: config.optimization.target, dict_key='OPTIMIZATION_TARGET') or 'streamflow').lower()
        if target not in self._STREAMFLOW_TARGETS:
            self.logger.warning(
                f"DREAM_LIKELIHOOD: formal is defined for streamflow; OPTIMIZATION_TARGET "
                f"'{target}' keeps the informal objective {metric} (not a Bayesian posterior)."
            )
            return config
        formal = self.FORMAL_LIKELIHOOD_METRIC
        if metric != formal:
            self.logger.warning(
                f"DREAM with DREAM_LIKELIHOOD: formal calibrates against the Box-Cox AR(1) "
                f"log-likelihood ({formal}) instead of OPTIMIZATION_METRIC={metric}. "
                "Set DREAM_LIKELIHOOD: informal to keep the old (non-Bayesian) behaviour."
            )
        if isinstance(config, dict):
            return {**config, 'OPTIMIZATION_METRIC': formal, 'COMPOSITE_METRIC': None}
        optimization = config.optimization.model_copy(
            update={'metric': formal, 'composite_metric': None})
        return config.model_copy(update={'optimization': optimization})

    def _check_formal_likelihood_support(self) -> None:
        """Pre-flight: fall back to informal DREAM when the worker cannot score the likelihood.

        Without this a worker that cannot produce LOGLIK_BC_AR1 would score
        every DREAM proposal as failed.
        """
        original = self._config_before_likelihood
        if self._config is original:
            return
        supports = getattr(self.worker, 'supports_formal_likelihood', None)
        if supports is None or supports(self._config):
            return
        self.logger.warning(
            f"{type(self.worker).__name__} cannot compute the formal likelihood "
            f"{self.FORMAL_LIKELIHOOD_METRIC} for this configuration (e.g. multi-gauge "
            "or non-streamflow scoring). DREAM falls back to DREAM_LIKELIHOOD: informal "
            "on the configured OPTIMIZATION_METRIC -- the samples are NOT a Bayesian "
            "posterior."
        )
        self._config = self._with_informal_dream(original)
        self.worker = self._create_worker()

    @staticmethod
    def _with_informal_dream(config: Any) -> Any:
        """``config`` with DREAM_LIKELIHOOD = informal."""
        if isinstance(config, dict):
            return {**config, 'DREAM_LIKELIHOOD': 'informal'}
        dream = config.optimization.dream.model_copy(update={'likelihood': 'informal'})
        optimization = config.optimization.model_copy(update={'dream': dream})
        return config.model_copy(update={'optimization': optimization})

    def _get_nsga2_objective_names(self) -> List[str]:
        """Resolve NSGA-II objective metric names in priority order."""
        primary_metric = self._get_config_value(
            lambda: self.config.optimization.nsga2.primary_metric, default=self.target_metric
        )
        secondary_metric = self._get_config_value(
            lambda: self.config.optimization.nsga2.secondary_metric, default=self.target_metric
        )
        return [str(primary_metric).upper(), str(secondary_metric).upper()]

    def _nsga2_objective_setup(self) -> Tuple[List[str], bool]:
        """Objective names and whether NSGA-II evaluates them as objectives.

        ``NSGA2_MULTI_TARGET`` means two calibration *targets* (e.g.
        streamflow + groundwater depth). Two different *metrics* on the single
        OPTIMIZATION_TARGET are also a genuine two-objective problem and are
        evaluated as such. With neither, only the OPTIMIZATION_METRIC score
        exists: NSGA-II then runs (and reports itself as) single-objective on
        that metric instead of copying the score into an ``obj2_*`` column.

        Returns:
            (objective_names, multiobjective)
        """
        multi_target = bool(self._get_config_value(
            lambda: self.config.optimization.nsga2.multi_target,
            dict_key='NSGA2_MULTI_TARGET',
        ))
        objective_names = self._get_nsga2_objective_names()
        if multi_target or len(set(objective_names)) > 1:
            return objective_names, True
        return [str(self.target_metric).upper()], False

    def _get_moead_objective_names(self) -> List[str]:
        """Resolve MOEA/D objective metric names in priority order."""
        primary_metric = self._get_config_value(
            lambda: self.config.optimization.moead.primary_metric, default=self.target_metric,
            dict_key='MOEAD_PRIMARY_METRIC'
        )
        secondary_metric = self._get_config_value(
            lambda: self.config.optimization.moead.secondary_metric, default=self.target_metric,
            dict_key='MOEAD_SECONDARY_METRIC'
        )
        return [str(primary_metric).upper(), str(secondary_metric).upper()]

    def _supports_multi_objective(self) -> bool:
        """Check if this model supports multi-objective optimization (NSGA-II).

        All models support multi-objective optimization. SUMMA workers return
        explicit 'objectives' lists; JAX/in-memory workers return 'metrics'
        dicts from which objectives are extracted by name (e.g., KGE, NSE).

        Returns:
            True if multi-objective is supported, False otherwise.
        """
        return True

    def _get_config_initial_guess(self) -> Optional[Dict[str, Any]]:
        """Get and validate a config-specified optimizer initial guess."""
        initial_guess = self._get_config_value(
            lambda: self.config.optimization.initial_guess,
            default=None,
            dict_key='INITIAL_GUESS',
        )
        if not initial_guess:
            return None
        if not isinstance(initial_guess, dict):
            raise ValueError(
                "INITIAL_GUESS must be a dictionary of parameter names to values"
            )

        unknown_params = sorted(
            set(initial_guess) - set(self.param_manager.all_param_names)
        )
        if unknown_params:
            raise ValueError(
                "INITIAL_GUESS contains unknown parameters: "
                + ", ".join(unknown_params)
            )

        return dict(initial_guess)

    def _complete_initial_guess(self, initial_guess: Dict[str, Any]) -> Dict[str, Any]:
        """Overlay a (possibly partial) INITIAL_GUESS on the model defaults.

        Parameters the guess does not list start from the model's default /
        initial value (``param_manager.get_initial_parameters()``), exactly as
        they would without an INITIAL_GUESS. They used to be put at the middle
        of their bounds, so naming one parameter silently moved all the
        others. Only parameters with neither a guess nor a default start at
        mid-range, and those are named in the log.
        """
        all_names = list(self.param_manager.all_param_names)
        unlisted = [name for name in all_names if name not in initial_guess]
        if not unlisted:
            return dict(initial_guess)

        defaults: Dict[str, Any] = {}
        try:
            defaults = dict(self.param_manager.get_initial_parameters() or {})
        except (KeyError, AttributeError, ValueError, OSError) as e:
            self.logger.warning(
                f"Could not read model default parameters to complete INITIAL_GUESS: {e}"
            )

        merged = {name: defaults[name] for name in unlisted if name in defaults}
        merged.update(initial_guess)
        from_defaults = [name for name in unlisted if name in defaults]
        no_default = [name for name in unlisted if name not in defaults]
        if from_defaults:
            self.logger.info(
                f"INITIAL_GUESS lists {len(initial_guess)} of {len(all_names)} parameters; "
                f"using model defaults for: {', '.join(from_defaults)}"
            )
        if no_default:
            self.logger.info(
                "No INITIAL_GUESS value and no model default for: "
                f"{', '.join(no_default)} - starting these at the middle of their bounds"
            )
        return merged

    def _log_calibration_alignment(self) -> None:
        """Log basic calibration alignment info before optimization starts."""
        try:
            # Check if this is a multivariate target
            if hasattr(self.calibration_target, 'variables') and self.calibration_target.variables:
                # Multivariate calibration: check each variable's observed data
                from symfluence.core.modeling.evaluation_registry import EvaluationRegistry

                all_found = True
                for var in self.calibration_target.variables:
                    evaluator = EvaluationRegistry.get_evaluator(
                        var, self.config, self.logger, self.project_dir, target=var
                    )
                    if evaluator and hasattr(evaluator, '_load_observed_data'):
                        obs = evaluator._load_observed_data()
                        if obs is None or obs.empty:
                            self.logger.warning(f"Calibration check: no observed data found for {var}")
                            all_found = False
                        else:
                            self.logger.info(f"Calibration check: {var} has {len(obs)} observed data points")

                if not all_found:
                    self.logger.warning("Some variables in multivariate calibration lack observed data")
                return

            # Single-target calibration
            if not hasattr(self.calibration_target, '_load_observed_data'):
                return

            obs = self.calibration_target._load_observed_data()
            if obs is None or obs.empty:
                self.logger.warning("Calibration check: no observed data found")
                return

            if not isinstance(obs.index, pd.DatetimeIndex):
                obs.index = pd.to_datetime(obs.index)

            calib_period = self.calibration_target._parse_date_range(
                self._get_config_value(lambda: self.config.domain.calibration_period, default='')
            )
            obs_period = obs.copy()
            if calib_period[0] and calib_period[1]:
                obs_period = obs_period[(obs_period.index >= calib_period[0]) & (obs_period.index <= calib_period[1])]

            eval_timestep = str(self._get_config_value(
                lambda: self.config.optimization.calibration_timestep,
                dict_key='CALIBRATION_TIMESTEP',
            )).lower()
            if eval_timestep != 'native' and hasattr(self.calibration_target, '_resample_to_timestep'):
                obs_period = self.calibration_target._resample_to_timestep(obs_period, eval_timestep)

            sim_start = self._get_config_value(lambda: self.config.domain.time_start)
            sim_end = self._get_config_value(lambda: self.config.domain.time_end)
            overlap = obs_period
            if sim_start and sim_end:
                sim_start = pd.Timestamp(sim_start)
                sim_end = pd.Timestamp(sim_end)
                overlap = obs_period[(obs_period.index >= sim_start) & (obs_period.index <= sim_end)]

            self.logger.debug(
                "Calibration data check | timestep=%s | obs=%d | calib_window=%d | overlap_with_sim=%d",
                eval_timestep,
                len(obs),
                len(obs_period),
                len(overlap)
            )
        except (KeyError, IndexError, TypeError, ValueError) as e:
            self.logger.debug(f"Calibration alignment check failed: {e}")

    def _apply_calibration_budget(self, algorithm: Any, n_params: int) -> CalibrationBudget:
        """Resolve CALIBRATION_BUDGET_MODE and set the algorithm's iteration count.

        ``fixed`` (default) leaves NUMBER_OF_ITERATIONS untouched;
        ``per_parameter`` scales the evaluation budget with ``n_params`` (see
        :mod:`symfluence.core.calibration.budget`).
        """
        budget = resolve_budget(
            mode=self._get_config_value(lambda: self.config.optimization.budget_mode, default='fixed',
                                        dict_key='CALIBRATION_BUDGET_MODE'),
            n_params=n_params,
            iterations=algorithm.max_iterations,
            algorithm_name=algorithm.name,
            population_size=algorithm.population_size,
            evaluations_per_parameter=self._get_config_value(
                lambda: self.config.optimization.evaluations_per_parameter, default=100,
                dict_key='EVALUATIONS_PER_PARAMETER'),
            min_evaluations=self._get_config_value(
                lambda: self.config.optimization.budget_min_evaluations, default=100,
                dict_key='CALIBRATION_BUDGET_MIN_EVALUATIONS'),
            max_evaluations=self._get_config_value(
                lambda: self.config.optimization.budget_max_evaluations,
                dict_key='CALIBRATION_BUDGET_MAX_EVALUATIONS'),
        )
        if budget.mode == 'per_parameter':
            algorithm.max_iterations = budget.iterations
            self.max_iterations = budget.iterations
            self._metrics_tracker.max_iterations = budget.iterations
            self.logger.info(
                f"Per-parameter budget: {budget.evaluations_per_parameter} evaluations x "
                f"{n_params} parameters -> {budget.target_evaluations} evaluations "
                f"= {budget.iterations} {algorithm.name} iterations "
                f"(~{budget.evaluations_per_iteration} evaluations each)"
            )
        return budget

    def _record_calibration_conditions(self, file_slug: str, algorithm: Any,
                                       budget: CalibrationBudget) -> Optional[Path]:
        """Write ``<experiment>_<algo>_calibration_conditions.json`` and add it to provenance.

        Carries what a fair multi-model comparison must report per member:
        algorithm, seed (and whether it was drawn), budget, evaluations
        actually used, number and names of calibrated parameters, and the
        resolved config hash. ``symfluence ensemble`` reads it.
        """
        crash = self.get_crash_stats()
        used = int(crash.get('total_evaluations', 0)) + int(getattr(self, '_n_population_evaluations', 0))
        info: Dict[str, Any] = {
            'model': self._get_model_name(),
            'experiment_id': self.experiment_id,
            'algorithm': algorithm.name,
            'random_seed': self.random_seed,
            'random_seed_source': self.random_seed_source,
            'n_params': budget.n_params,
            'param_names': list(self.param_manager.all_param_names),
            'budget': budget.to_dict(),
            'evaluations_used': used if used > 0 else len(self._iteration_history),
            'metric': self.target_metric,
        }
        try:
            info['resolved_config_sha256'] = config_sha256(self.config)
        except (TypeError, ValueError, AttributeError) as e:
            self.logger.debug(f"Could not hash resolved config: {e}")
        record_calibration(get_active_provenance(), info)
        path = Path(self.results_dir) / f"{self.experiment_id}_{file_slug}_calibration_conditions.json"
        try:
            with open(path, 'w', encoding='utf-8') as fh:
                json.dump(info, fh, indent=2, default=str)
        except OSError as e:
            self.logger.warning(f"Could not write calibration conditions: {e}")
            return None
        return path

    def _set_random_seeds(self, seed: int) -> None:
        """Set random seeds for reproducibility."""
        random.seed(seed)
        np.random.seed(seed)

    def _adjust_end_time_for_forcing(self, end_time_str: str) -> str:
        """Adjust end time to align with forcing data timestep."""
        try:
            forcing_timestep_seconds = self._get_config_value(
                lambda: self.config.forcing.time_step_size,
                dict_key='FORCING_TIME_STEP_SIZE',
            )
            adjusted = adjust_end_time_for_forcing(end_time_str, forcing_timestep_seconds)
            if adjusted != end_time_str:
                self.logger.info(
                    "Adjusted end time from %s to %s for %sh forcing",
                    end_time_str,
                    adjusted,
                    forcing_timestep_seconds / 3600,
                )
            return adjusted

        except (ValueError, TypeError) as e:
            self.logger.warning(f"Could not adjust end time: {e}")
            return end_time_str

    def _resolve_sim_base_dir(self, algorithm: str) -> Path:
        """Resolve the base simulation directory, activating local scratch if configured.

        When USE_LOCAL_SCRATCH is enabled and SLURM_TMPDIR is available,
        settings, forcing, and observation data are copied to node-local
        storage via LocalScratchManager.  Results are staged back to the
        permanent filesystem during cleanup().

        Subclass overrides of ``_setup_parallel_dirs`` should call this instead
        of hardcoding ``self.project_dir / 'simulations' / ...`` so that every
        model benefits from scratch redirection on HPC.

        Returns the ``base_dir`` that should be passed to
        ``setup_parallel_processing()``.
        """
        permanent_base = self.project_dir / 'simulations' / f'run_{algorithm}'

        use_local_scratch = self._get_config_value(
            lambda: self.config.system.use_local_scratch,
            dict_key='USE_LOCAL_SCRATCH',
        )

        self._scratch_base_dir = None
        self._permanent_base_dir = permanent_base

        if use_local_scratch:
            mgr = LocalScratchManager(
                config=self.config,
                logger=self.logger,
                project_dir=self.project_dir,
                algorithm_name=algorithm,
            )
            if mgr.use_scratch and mgr.setup_scratch_space():
                self._scratch_manager = mgr
                scratch_project = mgr.get_effective_project_dir()
                base_dir = scratch_project / 'simulations' / f'run_{algorithm}'
                base_dir.mkdir(parents=True, exist_ok=True)
                self._scratch_base_dir = base_dir
                self._original_project_dir = self.project_dir
                self.project_dir = scratch_project
                self.logger.info(
                    f"USE_LOCAL_SCRATCH enabled — project_dir redirected to "
                    f"node-local storage: {self.project_dir}"
                )
            else:
                self.logger.warning(
                    "USE_LOCAL_SCRATCH requested but scratch setup failed or "
                    "SLURM_TMPDIR unavailable. Using standard filesystem."
                )
                base_dir = permanent_base
        else:
            base_dir = permanent_base

        try:
            base_dir.mkdir(parents=True, exist_ok=True)
        except PermissionError:
            fallback = fallback_simulation_dir(tempfile.gettempdir(), self.domain_name, algorithm)
            fallback.mkdir(parents=True, exist_ok=True)
            self.logger.warning(
                f"Simulations directory not writable: {base_dir}. "
                f"Falling back to scratch: {fallback}"
            )
            base_dir = fallback

        return base_dir

    def _setup_parallel_dirs(self) -> None:
        """Setup parallel processing directories."""
        algorithm = self._get_config_value(
            lambda: self.config.optimization.algorithm,
            dict_key='ITERATIVE_OPTIMIZATION_ALGORITHM',
        ).lower()

        base_dir = self._resolve_sim_base_dir(algorithm)

        # Claim the run directory before staging anything into it. These
        # directories are keyed by domain + algorithm only, so a second
        # process would re-stage settings over a live run's files (and its
        # cleanup() would delete them) — see issue #329.
        self._run_lock = RunDirectoryLock(
            base_dir, self.experiment_id, self.logger, model=self._get_model_name()
        )
        if self._run_lock.acquire():
            atexit.register(self._run_lock.release)

        self.parallel_dirs = self.setup_parallel_processing(
            base_dir,
            self._get_model_name(),
            self.experiment_id
        )

        if not self.use_parallel and self.parallel_dirs:
            self.default_sim_dir = self.parallel_dirs[0].get('sim_dir', self.results_dir)
        else:
            self.default_sim_dir = self.results_dir

    # =========================================================================
    # Evaluation methods
    # =========================================================================

    def log_iteration_progress(
        self,
        algorithm_name: str,
        iteration: int,
        best_score: float,
        secondary_score: Optional[float] = None,
        secondary_label: Optional[str] = None,
        n_improved: Optional[int] = None,
        population_size: Optional[int] = None,
        crash_stats: Optional[Dict[str, Any]] = None,
        unit: str = 'evals',
        total: Optional[int] = None,
        force: bool = False
    ) -> None:
        """Log optimization progress. Delegates to EvaluationMetricsTracker."""
        self._metrics_tracker.log_iteration_progress(
            algorithm_name, iteration, best_score,
            secondary_score=secondary_score, secondary_label=secondary_label,
            n_improved=n_improved, population_size=population_size,
            crash_stats=crash_stats, unit=unit, total=total, force=force
        )

    def log_initial_population(
        self,
        algorithm_name: str,
        population_size: int,
        best_score: float
    ) -> None:
        """Log initial population completion. Delegates to EvaluationMetricsTracker."""
        self._metrics_tracker.log_initial_population(algorithm_name, population_size, best_score)

    def _evaluate_solution(
        self,
        normalized_params: np.ndarray,
        *,
        proc_id: int = 0
    ) -> float:
        """
        Evaluate a normalized parameter set.

        Args:
            normalized_params: Normalized parameters [0, 1]
            proc_id: Process ID whose directories the evaluation uses
                (keyword-only, so that an iteration counter cannot be passed
                in its place)

        Returns:
            Fitness score
        """
        score = self.population_evaluator.evaluate_solution(normalized_params, proc_id=proc_id)
        self._metrics_tracker.track_evaluation(score)
        return score

    def get_crash_stats(self) -> Dict[str, Any]:
        """Return crash rate statistics. Delegates to EvaluationMetricsTracker."""
        return self._metrics_tracker.get_crash_stats()

    def _create_gradient_callback(self) -> Optional[Callable]:
        """Create native gradient callback if worker supports autodiff.

        Returns:
            Callable (x_normalized -> (loss, gradient)) or None if unsupported.
        """
        # Check if worker supports native gradients
        if not hasattr(self, 'worker') or self.worker is None:
            return None

        if not hasattr(self.worker, 'supports_native_gradients'):
            return None

        if not self.worker.supports_native_gradients():
            return None

        # Get optimization metric from config
        # Uses self.target_metric which is set in __init__ from config.optimization.metric
        # This matches _extract_primary_score in base_worker.py to ensure FD and native
        # gradient paths optimize the same objective
        metric = self.target_metric.lower()

        # Get parameter names and bounds for gradient transformation
        param_names = self.param_manager.all_param_names
        bounds = self.param_manager.get_parameter_bounds()

        # Scale factors for the gradient chain rule
        # d(loss)/d(x_norm) = d(loss)/d(x_phys) * d(x_phys)/d(x_norm), where
        # d(x_phys)/d(x_norm) is (upper - lower) for linear bounds and
        # x_phys * (ln upper - ln lower) for 'transform: log' bounds (so it
        # depends on the point; see denormalize_derivative).
        # A parameter present in all_param_names but absent from bounds (no
        # calibration range, e.g. SAC-SMA's PXADJ) is held fixed: denormalize()
        # already skips it, so its scale factor is 0.0 — the chain rule then
        # zeroes its normalized gradient and the optimiser never moves it,
        # matching the gradient-free path that logs "No bounds, skipping".
        from symfluence.core.calibration.parameters.base_parameter_manager import (
            denormalize_derivative,
        )

        def scale_factors_at(x_normalized: np.ndarray) -> np.ndarray:
            return np.array([
                denormalize_derivative(bounds[name], float(x_normalized[i]))
                if name in bounds else 0.0
                for i, name in enumerate(param_names)
            ])

        def gradient_callback(x_normalized: np.ndarray) -> Tuple[float, np.ndarray]:
            """
            Compute loss and gradient for normalized parameters.

            Args:
                x_normalized: Parameters in [0,1] normalized space

            Returns:
                Tuple of (loss, gradient_normalized) where:
                - loss: Scalar loss value (negative of metric, for minimization)
                - gradient_normalized: Gradient in normalized [0,1] space
            """
            # Denormalize to physical parameters
            params_dict = self.param_manager.denormalize_parameters(x_normalized)

            # Call worker's evaluate_with_gradient
            loss, grad_dict = self.worker.evaluate_with_gradient(params_dict, metric)

            if grad_dict is None:
                raise RuntimeError(
                    f"Worker returned None gradient despite supporting native gradients. "
                    f"Check {self.worker.__class__.__name__}.evaluate_with_gradient() implementation."
                )

            # Convert gradient dict to array (same order as param_names).
            # Boundless params were skipped by denormalize_parameters, so the
            # worker never saw them and grad_dict omits them; default to 0.0 so
            # the array stays aligned with param_names. Their scale factor is
            # also 0.0, so the normalized gradient is 0 and they stay fixed.
            grad_physical = np.array([grad_dict.get(name, 0.0) for name in param_names])

            # Transform gradient from physical to normalized space via chain rule
            grad_normalized = grad_physical * scale_factors_at(x_normalized)

            return loss, grad_normalized

        self.logger.info(
            f"Native gradient callback created for {self._get_model_name()} "
            f"({len(param_names)} parameters)"
        )
        return gradient_callback

    def _get_gradient_mode(self) -> str:
        """
        Get gradient computation mode from configuration.

        Returns:
            One of: 'auto', 'native', 'finite_difference'
            - 'auto': Use native gradients if available, else finite differences
            - 'native': Require native gradients (error if unavailable)
            - 'finite_difference': Always use FD (useful for comparison/debugging)
        """
        return self._get_config_value(lambda: self.config.optimization.gradient_mode, dict_key='GRADIENT_MODE')

    def _evaluate_population(
        self,
        population: np.ndarray,
        iteration: int = 0
    ) -> np.ndarray:
        """Evaluate a population of normalized parameter sets in parallel.

        Args:
            population: Array shape (n_individuals, n_parameters) in [0, 1]
            iteration: Current generation number

        Returns:
            Array shape (n_individuals,) with fitness scores
        """
        base_seed = self.random_seed if hasattr(self, 'random_seed') else None
        self._n_population_evaluations = getattr(self, '_n_population_evaluations', 0) + len(population)
        return self.population_evaluator.evaluate_population(
            population, iteration, base_random_seed=base_seed
        )

    def evaluate_design(self, design: np.ndarray, batch_size: Optional[int] = None) -> np.ndarray:
        """Evaluate a sampling design (e.g. a sensitivity design) with real model runs.

        Each row of ``design`` is a normalized [0, 1] parameter set; rows are
        evaluated in batches through the same worker / parallel machinery as a
        calibration population, so every point is a model run scored on the
        calibration period with the configured objective.

        Args:
            design: Array ``(n_runs, n_params)`` in [0, 1].
            batch_size: Rows per parallel batch (default: the larger of
                POPULATION_SIZE and NUM_PROCESSES).

        Returns:
            Scores ``(n_runs,)`` in maximisation convention; NaN for failed runs.
        """
        from symfluence.core.metrics.penalty import is_penalty

        design = np.atleast_2d(np.asarray(design, dtype=float))
        if design.shape[1] != len(self.param_manager.all_param_names):
            raise ValueError(
                f"Design has {design.shape[1]} columns but the model has "
                f"{len(self.param_manager.all_param_names)} calibration parameters"
            )
        n_proc = int(self._get_config_value(
            lambda: self.config.system.num_processes, dict_key='NUM_PROCESSES') or 1)
        size = int(batch_size or max(int(self.population_size), n_proc, 1))
        scores = np.empty(design.shape[0])
        n_batches = (design.shape[0] + size - 1) // size
        for b in range(n_batches):
            rows = slice(b * size, min((b + 1) * size, design.shape[0]))
            scores[rows] = self._evaluate_population(design[rows], b)
            self.logger.info(
                f"Design batch {b + 1}/{n_batches}: {rows.stop}/{design.shape[0]} runs evaluated")
        scores = scores.astype(float)
        scores[is_penalty(scores, self.DEFAULT_PENALTY_SCORE)] = np.nan
        return scores

    def _evaluate_population_objectives(
        self,
        population: np.ndarray,
        objective_names: List[str],
        iteration: int = 0
    ) -> np.ndarray:
        """Evaluate population for multiple objectives (NSGA-II/MOEA-D).

        Args:
            population: Array shape (n_individuals, n_parameters) in [0, 1]
            objective_names: List of metric names to extract (e.g., ['KGE', 'NSE'])
            iteration: Current generation number

        Returns:
            Array shape (n_individuals, n_objectives)
        """
        base_seed = self.random_seed if hasattr(self, 'random_seed') else None
        return self.population_evaluator.evaluate_population_objectives(
            population, objective_names, iteration, base_random_seed=base_seed
        )

    # =========================================================================
    # Algorithm implementations
    # =========================================================================

    def _save_pareto_front(self, result: Dict[str, Any], algorithm_name: str) -> Optional[Path]:
        """Save Pareto front from multi-objective optimization results.

        Args:
            result: Algorithm result dict containing 'pareto_front' and 'pareto_objectives'
            algorithm_name: Name of the algorithm

        Returns:
            Path to saved Pareto front CSV, or None if saving failed
        """
        import pandas as pd

        pareto_solutions = result.get('pareto_front')
        pareto_objectives = result.get('pareto_objectives')

        if pareto_solutions is None or pareto_objectives is None:
            return None

        if len(pareto_solutions) == 0:
            self.logger.warning("Pareto front is empty, nothing to save")
            return None

        # Build records with objectives and parameters
        records = []
        param_names = self.param_manager.all_param_names

        for i, (solution, objectives) in enumerate(zip(pareto_solutions, pareto_objectives)):
            record = {'solution_id': i}

            # Add objectives
            for j, obj in enumerate(objectives):
                record[f'obj_{j}'] = obj

            # Add denormalized parameters
            params_dict = self.param_manager.denormalize_parameters(solution)
            plan = getattr(self.param_manager, 'forcing_correction', None)
            if plan is not None:
                params_dict = {**params_dict, **plan.common_values_from_native(params_dict)}
            for param_name in param_names:
                val = params_dict.get(param_name)
                if isinstance(val, (list, np.ndarray)):
                    val = val[0] if len(val) > 0 else None
                record[param_name] = val

            records.append(record)

        df = pd.DataFrame(records)

        # Generate filename (sanitize algorithm name for filesystem)
        safe_algorithm = algorithm_name.lower().replace('/', '_')
        filename = f"{self.experiment_id}_{safe_algorithm}_pareto_front.csv"
        pareto_path = self.results_dir / filename

        df.to_csv(pareto_path, index=False)
        self.logger.info(f"Saved Pareto front ({len(records)} solutions) to {pareto_path}")

        return pareto_path

    def _run_default_only(self, algorithm_name: str) -> Path:
        """
        Run a single default evaluation when no parameters are configured.
        """
        self.start_timing()
        self.logger.info(
            f"No parameters configured for {self._get_model_name()} - running default evaluation only"
        )

        score = self.DEFAULT_PENALTY_SCORE
        # Fixed shared forcing corrections still apply with nothing calibrated
        plan = getattr(self.param_manager, 'forcing_correction', None)
        default_params: Dict[str, Any] = plan.to_native({}) if plan is not None else {}
        final_result = self.run_final_evaluation(default_params)
        self._write_forcing_correction_report(default_params)
        if final_result and isinstance(final_result, dict):
            metrics = final_result.get('final_metrics', {})
            score = metrics.get(self.target_metric, self.DEFAULT_PENALTY_SCORE)

            self.record_iteration(0, score, {})
            self.update_best(score, {}, 0)
            self.save_best_params(algorithm_name)
        # Save results
        results_path = self.save_results(algorithm_name, standard_filename=True)
        if results_path is None:
            raise OptimizationError(f"Failed to save results for {algorithm_name} default evaluation")
        return results_path

    def _build_algorithm_callbacks(self, algorithm_name: str = 'optimization') -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Build callback functions and kwargs dict for algorithm.optimize().

        Args:
            algorithm_name: Algorithm name used for checkpoint file naming.

        Returns:
            Tuple of (callbacks_dict, kwargs_dict) where callbacks_dict contains
            the core function bindings and kwargs_dict contains additional settings.
        """
        checkpoint_interval = self._get_config_value(
            lambda: self.config.optimization.checkpoint_interval,
            dict_key='CHECKPOINT_INTERVAL',
        )

        def evaluate_solution(normalized_params, step_id=0):
            # The algorithm contract is ``evaluate_solution(x, step_id)``: the
            # second argument is the algorithm's own iteration/step counter
            # (Nelder-Mead, simulated annealing, Bayesian optimisation and
            # single-objective MOEA/D pass it). It is NOT a process id — it
            # used to be forwarded as one, which pointed those evaluations at
            # another process's directories, or at the non-parallel defaults
            # once the counter exceeded the number of processes. Single
            # evaluations run in this process and always use process 0.
            del step_id
            return self._evaluate_solution(normalized_params, proc_id=0)

        def evaluate_population(population, iteration=0):
            return self._evaluate_population(population, iteration)

        def denormalize_params(normalized):
            return self.param_manager.denormalize_parameters(normalized)

        def save_checkpoint(iteration: int):
            checkpointer = getattr(self, "_resume_checkpointer", None)
            if checkpointer is not None and checkpointer.replaying:
                # Resuming: the files already hold this state.
                return
            try:
                self.save_results(algorithm_name, standard_filename=True)
                self.save_best_params(algorithm_name)
                self.logger.debug(f"Checkpoint saved at iteration {iteration}")
            except Exception as e:  # noqa: BLE001 — must-not-raise contract
                self.logger.warning(f"Checkpoint save failed at iteration {iteration}: {e}")
            if checkpointer is not None:
                # Outside the try: a resume replay that diverged must stop the
                # run (CalibrationResumeError), not be logged and ignored.
                try:
                    checkpointer.on_checkpoint(iteration)
                except OSError as e:
                    self.logger.warning(
                        f"Resume-state save failed at iteration {iteration}: {e}"
                    )

        def record_iteration(iteration, score, params, additional_metrics=None):
            checkpointer = getattr(self, "_resume_checkpointer", None)
            if checkpointer is not None and checkpointer.skip_record():
                # Resuming: this row was restored from the checkpoint.
                return
            crash_stats = self.get_crash_stats()
            merged = dict(additional_metrics or {}, **{
                'crash_count': crash_stats['crash_count'],
                'crash_rate': crash_stats['crash_rate'],
            })
            self.record_iteration(iteration, score, params, additional_metrics=merged)

        def update_best(score, params, iteration):
            self.update_best(score, params, iteration)
            # Algorithms record the current iteration before updating the
            # best solution. Persist both only after that update, otherwise
            # an improving checkpoint has a current CSV but stale best JSON.
            if iteration > 0 and iteration % checkpoint_interval == 0:
                save_checkpoint(iteration)

        def log_progress(alg_name, iteration, best_score, n_improved=None, pop_size=None,
                         secondary_score=None, secondary_label=None, unit='evals',
                         total=None, force=False):
            self.log_iteration_progress(
                alg_name, iteration, best_score,
                secondary_score=secondary_score, secondary_label=secondary_label,
                n_improved=n_improved, population_size=pop_size,
                unit=unit, total=total, force=force
            )

        callbacks = {
            'evaluate_solution': evaluate_solution,
            'evaluate_population': evaluate_population,
            'denormalize_params': denormalize_params,
            'record_iteration': record_iteration,
            'update_best': update_best,
            'log_progress': log_progress,
        }

        kwargs = {
            'log_initial_population': self.log_initial_population,
            'num_processes': self.num_processes if hasattr(self, 'num_processes') else 1,
            'results_dir': self.results_dir,
            'experiment_id': self.experiment_id,
        }

        return callbacks, kwargs

    # =========================================================================
    # Checkpoint / resume
    # =========================================================================

    def _load_resume_state(self, algorithm: Any, state_path: Path) -> Optional[Dict[str, Any]]:
        """Load the resume state for ``--resume`` / CALIBRATION_RESUME.

        Returns None (start a new run) when there is no checkpoint; raises
        :class:`CalibrationResumeError` when the algorithm cannot be resumed.
        """
        if not getattr(algorithm, 'supports_resume', True):
            raise CalibrationResumeError(
                f"{algorithm.name} does not support calibration resume. Start a new run "
                "without --resume (CALIBRATION_RESUME: false)."
            )
        if not state_path.is_file():
            self.logger.warning(
                f"CALIBRATION_RESUME is set but there is no resume state at {state_path}; "
                "starting a new calibration."
            )
            return None
        state = load_resume_state(state_path)
        self.logger.info(
            f"Resuming {algorithm.name} calibration from {state_path}: "
            f"{state.get('n_evaluations')} evaluations, iteration {state.get('iteration')}, "
            f"written {state.get('written')}"
            + (" (run had completed)" if state.get('complete') else "")
        )
        return state

    def _resume_fingerprint(self, algorithm: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """What a checkpoint is only valid for: parameter space and objective."""
        calibration_period = self._get_config_value(
            lambda: self.config.domain.calibration_period,
            default=None,
            dict_key='CALIBRATION_PERIOD',
        )
        return make_fingerprint({
            'algorithm': algorithm.name,
            'model': self._get_model_name(),
            'parameters': list(self.param_manager.all_param_names),
            'bounds': self.param_manager.get_parameter_bounds(),
            'metric': self.target_metric,
            'objective_names': kwargs.get('objective_names'),
            'calibration_period': calibration_period,
            # Only a configured seed is part of the fingerprint; a drawn one is
            # restored from the resume state (see _restore_drawn_seed).
            'random_seed': (int(self.random_seed)
                            if getattr(self, 'random_seed_source', 'config') == 'config'
                            and self.random_seed is not None else None),
            'population_size': self.population_size,
            'budget': self._fingerprint_budget(),
            'likelihood': self._fingerprint_likelihood(algorithm),
            # Shared forcing correction (mode, fixed values, prior, bounds):
            # a fixed multiplier or prior change alters the objective without
            # changing the calibrated parameter list.
            'forcing_correction': self._fingerprint_forcing_correction(),
        })

    def _fingerprint_likelihood(self, algorithm: Any) -> Optional[Dict[str, Any]]:
        """DREAM likelihood settings for the resume fingerprint (None for other algorithms).

        The formal Box-Cox AR(1) objective depends on these without any change to
        OPTIMIZATION_METRIC, so a resumed DREAM run must use the same ones.
        """
        if str(getattr(algorithm, 'name', '')).upper() != 'DREAM':
            return None
        opt = lambda: self.config.optimization  # noqa: E731
        return {
            'dream_likelihood': self._get_config_value(
                lambda: opt().dream.likelihood, default='formal', dict_key='DREAM_LIKELIHOOD'),
            'dream_temperature': self._get_config_value(
                lambda: opt().dream.temperature, default=1.0, dict_key='DREAM_TEMPERATURE'),
            'box_cox_lambda': self._get_config_value(
                lambda: opt().likelihood_box_cox_lambda, default=0.3,
                dict_key='LIKELIHOOD_BOX_COX_LAMBDA'),
            'ar1_phi': self._get_config_value(
                lambda: opt().likelihood_ar1_phi, dict_key='LIKELIHOOD_AR1_PHI'),
            'sigma': self._get_config_value(
                lambda: opt().likelihood_sigma, dict_key='LIKELIHOOD_SIGMA'),
            'epsilon': self._get_config_value(
                lambda: opt().likelihood_epsilon, dict_key='LIKELIHOOD_EPSILON'),
        }
    def _fingerprint_forcing_correction(self) -> Optional[Dict[str, Any]]:
        """Forcing-correction part of the resume fingerprint (None when off)."""
        plan = getattr(self.param_manager, 'forcing_correction', None)
        return plan.to_dict() if plan is not None else None

    def _fingerprint_budget(self) -> Any:
        """Budget part of the resume fingerprint ('fixed' or the per-parameter budget)."""
        budget = getattr(self, '_calibration_budget', None)
        if budget is None or budget.mode != 'per_parameter':
            return 'fixed'
        return budget.to_dict()

    def _restore_drawn_seed(self, resumed_state: Optional[Dict[str, Any]]) -> None:
        """On resume of an unseeded run, reuse the seed the original run drew.

        The drawn seed is stored as the algorithm's run entropy
        (``rng.entropy`` in the resume state), the same field a standalone
        unseeded algorithm records, so the resumed run replays exactly.
        """
        if not resumed_state or getattr(self, 'random_seed_source', 'config') != 'drawn':
            return
        entropy = (resumed_state.get('rng') or {}).get('entropy')
        if entropy is None:
            return
        self.random_seed = int(entropy)
        self._set_random_seeds(self.random_seed)
        self.logger.info(f"Calibration resume: reusing the original run's drawn seed {self.random_seed}")

    def _resume_snapshot(self) -> Dict[str, Any]:
        """Optimizer-side state stored with each resume checkpoint."""
        return to_jsonable({
            'best': {
                'score': self.best_score,
                'iteration': self.best_iteration,
                'params': self.best_params,
            },
            'crash_counters': {
                'total_evaluations': self._metrics_tracker._total_evaluations,
                'crash_count': self._metrics_tracker._crash_count,
                'last_crash_warning': self._metrics_tracker._last_crash_warning,
            },
            'history': self._iteration_history,
        })

    def _restore_from_resume_state(self, state: Dict[str, Any]) -> None:
        """Restore the history and crash counters before the replay."""
        self._iteration_history = list(state.get('history', []))
        counters = state.get('crash_counters') or {}
        tracker = self._metrics_tracker
        tracker._total_evaluations = int(counters.get('total_evaluations', 0))
        tracker._crash_count = int(counters.get('crash_count', 0))
        tracker._last_crash_warning = int(counters.get('last_crash_warning', 0))
        self.logger.info(
            f"Replaying {len(state.get('evaluations', []))} logged evaluation requests "
            "(no model runs) to restore the algorithm state"
        )

    def run_optimization(self, algorithm_name: str) -> Path:
        """Run optimization using a specified algorithm from the registry.

        Reaps the persistent MPI worker pool before returning. The pool is
        created lazily inside ``execute_batch`` and outlives every individual
        batch by design, so this is the only point that knows the run is over.
        Without it the ranks survive the interpreter, are re-parented to init,
        and keep consuming a core each — sequential calibrations then pile up
        pools until the machine is oversubscribed (a 14-run scaling sweep left
        57 stale ranks on 16 cores, and its timings measured contention rather
        than scaling).

        Deliberately NOT routed through ``cleanup()``: that also deletes the
        per-process directories, which are shared across optimizers for the same
        domain + algorithm, and doing so mid-run once broke a live calibration
        while the workflow still reported success (issue #329).

        Args:
            algorithm_name: Algorithm name (case-insensitive)

        Returns:
            Path to results JSON file
        """
        # Arm the eval watchdog for the whole run: a single evaluation that
        # wedges indefinitely (JAX/XLA compile or gc/finalizer deadlock, seen on
        # Windows) would otherwise freeze the run for days. It self-terminates
        # the process so the orchestrator re-spawns the config. beat()s come from
        # the population evaluator on every evaluation.
        from symfluence.core.calibration.eval_watchdog import get_watchdog
        watchdog = get_watchdog(self.logger)
        watchdog.arm()
        try:
            return self._run_optimization_impl(algorithm_name)
        finally:
            watchdog.disarm()
            try:
                self._shutdown_mpi_strategy()
            except Exception as exc:  # noqa: BLE001 — cleanup must not mask the run
                self.logger.warning(f"MPI worker shutdown failed: {exc}")

    def _run_optimization_impl(self, algorithm_name: str) -> Path:
        """Body of :meth:`run_optimization`; see that method for the contract."""
        self.start_timing()
        self.logger.info(f"Starting {algorithm_name.upper()} optimization for {self._get_model_name()}")
        self._log_calibration_alignment()

        # One canonical slug names every result file of this run (checkpoints,
        # best params, Pareto front, final evaluation) -- see algorithm_slug.
        file_slug = algorithm_slug(algorithm_name)

        resume_requested = bool(self._get_config_value(
            lambda: self.config.optimization.calibration_resume,
            default=False,
            dict_key='CALIBRATION_RESUME',
        ))
        state_path = resume_state_path(self.results_dir, self.experiment_id, file_slug)
        self._resume_checkpointer = None

        n_params = len(self.param_manager.all_param_names)

        # Get algorithm instance from registry
        algorithm = get_algorithm(algorithm_name, self.config, self.logger) if n_params else None

        resumed_state = None
        if resume_requested and algorithm is not None:
            resumed_state = self._load_resume_state(algorithm, state_path)
            self._restore_drawn_seed(resumed_state)

        if resumed_state is None:
            # A restarted run must not overwrite the previous run's results at
            # its first checkpoint: move them aside first.
            self.rotate_previous_results()

        if algorithm is None:
            return self._run_default_only(file_slug)

        # The algorithm draws from this run's (configured, or drawn and
        # recorded) seed. A drawn seed is also kept as the algorithm's run
        # entropy, which the resume state stores (rng.entropy) so a resumed
        # unseeded run replays with the same seed.
        algorithm.random_seed = self.random_seed
        if getattr(self, 'random_seed_source', 'config') == 'drawn':
            algorithm._run_entropy = int(self.random_seed)
        budget = self._apply_calibration_budget(algorithm, n_params)
        self._calibration_budget = budget

        # Build callbacks and kwargs for the algorithm
        callbacks, kwargs = self._build_algorithm_callbacks(file_slug)

        # Seed optimization using INITIAL_GUESS, previous best parameters, then defaults.
        # Warm-starting from previous runs is opt-in (SKIP_WARM_START defaults to true):
        # it seeds the search from whatever experiments happen to exist in the domain's
        # optimization directory, which makes results depend on machine history.
        skip_warm_start = self._get_config_value(
            lambda: self.config.optimization.skip_warm_start,
            dict_key='SKIP_WARM_START',
        )
        initial_params_dict = self._get_config_initial_guess()
        try:
            if initial_params_dict:
                self.logger.info(
                    "Using config-specified INITIAL_GUESS for optimization seeding"
                )
                initial_params_dict = self._complete_initial_guess(initial_params_dict)
            elif skip_warm_start:
                self.logger.info(
                    "Warm-start disabled (default) — starting from model default initial "
                    "parameters. Set SKIP_WARM_START: false to seed from previous runs."
                )
                initial_params_dict = self.param_manager.get_initial_parameters()
            else:
                initial_params_dict = self._load_best_previous_params()
                if initial_params_dict is None:
                    initial_params_dict = self.param_manager.get_initial_parameters()
                    if initial_params_dict:
                        self.logger.debug("Using initial parameter guess for optimization seeding")
            if initial_params_dict:
                initial_guess = self.param_manager.normalize_parameters(initial_params_dict)
                kwargs['initial_guess'] = initial_guess
                self.logger.info(
                    f"Initial guess prepared: {len(initial_guess)} params, "
                    f"mean={initial_guess.mean():.4f}, "
                    f"sample: {list(initial_params_dict.items())[:3]}"
                )
            else:
                self.logger.warning("No initial parameter guess available (dict was None/empty)")
        except (KeyError, AttributeError, ValueError) as e:
            self.logger.warning(f"Failed to prepare initial parameter guess: {e}")

        # Guard multi-objective algorithms: only SUMMA supports multi-objective
        if algorithm_name.lower() in ['nsga2', 'nsga-ii', 'moead', 'moea-d', 'moea_d']:
            if not self._supports_multi_objective():
                raise OptimizationError(
                    f"{algorithm_name.upper()} multi-objective optimization is not supported for {self._get_model_name()}. "
                    f"Only SUMMA models have the worker infrastructure to return multiple objectives. "
                    f"Use single-objective algorithms like DDS, PSO, DE, or SCE-UA instead."
                )

        # For NSGA-II, add multi-objective support
        if algorithm_name.lower() in ['nsga2', 'nsga-ii']:
            kwargs['evaluate_population_objectives'] = self._evaluate_population_objectives
            kwargs['objective_names'], kwargs['multiobjective'] = self._nsga2_objective_setup()

        # For MOEA/D, add multi-objective support only when explicitly enabled
        if algorithm_name.lower() in ['moead', 'moea-d', 'moea_d']:
            moead_multi = bool(self._get_config_value(
                lambda: self.config.optimization.moead.multi_target,
                dict_key='MOEAD_MULTI_TARGET',
            ))
            kwargs['multiobjective'] = moead_multi
            if moead_multi:
                kwargs['evaluate_population_objectives'] = self._evaluate_population_objectives
                kwargs['objective_names'] = self._get_moead_objective_names()

        # For gradient-based algorithms (Adam, L-BFGS), add native gradient support
        if algorithm_name.lower() in ['adam', 'lbfgs']:
            gradient_callback = self._create_gradient_callback()
            gradient_mode = self._get_gradient_mode()

            if gradient_callback is not None:
                kwargs['compute_gradient'] = gradient_callback
                self.logger.info(
                    f"Native gradient support enabled for {algorithm_name.upper()} "
                    f"(mode: {gradient_mode})"
                )
            else:
                self.logger.info(
                    f"Using finite-difference gradients for {algorithm_name.upper()} "
                    f"(native gradients not available for {self._get_model_name()})"
                )

            kwargs['gradient_mode'] = gradient_mode

        # Apply runtime overrides set by the convenience methods (run_adam /
        # run_lbfgs). These map algorithm-specific keys onto the generic
        # 'steps'/'lr' kwargs the algorithms consume. Only one gradient
        # algorithm runs per call, so there is no key collision in practice.
        override_map = {
            'ADAM_STEPS': 'steps', 'LBFGS_STEPS': 'steps',
            'ADAM_LR': 'lr', 'LBFGS_LR': 'lr',
        }
        for override_key, kwarg_name in override_map.items():
            value = self._runtime_overrides.get(override_key)
            if value is not None:
                kwargs[kwarg_name] = value

        if (budget.mode == 'per_parameter' and 'steps' not in kwargs
                and algorithm_name.lower() in ('adam', 'lbfgs')):
            kwargs['steps'] = budget.iterations

        # Checkpoint/resume: log every evaluation so the run can be replayed
        # (see optimizers/resume.py), and on resume restore the history.
        checkpointer = CalibrationCheckpointer(
            state_path,
            self._resume_fingerprint(algorithm, kwargs),
            algorithm,
            self.logger,
            snapshot_extra=self._resume_snapshot,
            resumed_state=resumed_state,
        )
        checkpointer.wrap(callbacks, kwargs)
        if resumed_state is not None:
            self._restore_from_resume_state(resumed_state)
        self._resume_checkpointer = checkpointer

        # Run the algorithm
        try:
            result = algorithm.optimize(
                n_params=n_params,
                **callbacks,
                **kwargs
            )
        finally:
            self._resume_checkpointer = None
        try:
            checkpointer.on_complete(self.best_iteration)
        except OSError as e:
            self.logger.warning(f"Final resume-state save failed: {e}")
        self._record_calibration_conditions(file_slug, algorithm, budget)

        # Save results
        results_path = self.save_results(file_slug, standard_filename=True)
        self.save_best_params(file_slug)
        self._write_forcing_correction_report(result.get('best_params'))
        self._visualize_progress(file_slug)

        # Save Pareto front for multi-objective algorithms
        if result.get('pareto_objectives') is not None and result.get('pareto_front') is not None:
            self._save_pareto_front(result, file_slug)

        self.logger.info(f"{algorithm.name} completed in {self.format_elapsed_time()}")

        # Posterior (DREAM) / behavioural (GLUE) samples: persist them and build
        # scored predictive intervals. Runs before the final evaluation so the
        # model is left with the best parameters applied.
        if result.get('posterior_samples') is not None or result.get('behavioral_samples') is not None:
            from .uncertainty import UncertaintyPostprocessor
            UncertaintyPostprocessor(self).run(result, file_slug)

        # Run final evaluation on full period
        if result.get('best_params'):
            final_result = self.run_final_evaluation(result['best_params'])
            if final_result:
                self._save_final_evaluation_results(final_result, file_slug)

        return results_path  # type: ignore[return-value]

    # =========================================================================
    # Algorithm convenience methods - delegate to run_optimization()
    # =========================================================================

    def run_dds(self) -> Path:
        """Run Dynamically Dimensioned Search (DDS) optimization."""
        return self.run_optimization('dds')

    def run_pso(self) -> Path:
        """Run Particle Swarm Optimization (PSO)."""
        return self.run_optimization('pso')

    def run_de(self) -> Path:
        """Run Differential Evolution (DE) optimization."""
        return self.run_optimization('de')

    def run_sce(self) -> Path:
        """Run Shuffled Complex Evolution (SCE-UA) optimization."""
        return self.run_optimization('sce-ua')

    def run_async_dds(self) -> Path:
        """Run Asynchronous Parallel DDS optimization."""
        return self.run_optimization('async_dds')

    def run_nsga2(self) -> Path:
        """Run NSGA-II multi-objective optimization."""
        return self.run_optimization('nsga2')

    def run_cmaes(self) -> Path:
        """Run CMA-ES (Covariance Matrix Adaptation Evolution Strategy) optimization."""
        return self.run_optimization('cmaes')

    def run_dream(self) -> Path:
        """Run DREAM (DiffeRential Evolution Adaptive Metropolis) optimization."""
        return self.run_optimization('dream')

    def run_glue(self) -> Path:
        """Run GLUE (Generalized Likelihood Uncertainty Estimation) analysis."""
        return self.run_optimization('glue')

    def run_basin_hopping(self) -> Path:
        """Run Basin Hopping global optimization."""
        return self.run_optimization('basin_hopping')

    def run_nelder_mead(self) -> Path:
        """Run Nelder-Mead simplex optimization."""
        return self.run_optimization('nelder_mead')

    def run_ga(self) -> Path:
        """Run Genetic Algorithm (GA) optimization."""
        return self.run_optimization('ga')

    def run_bayesian_opt(self) -> Path:
        """Run Bayesian Optimization with Gaussian Process surrogate."""
        return self.run_optimization('bayesian_opt')

    def run_moead(self) -> Path:
        """Run MOEA/D (Multi-Objective Evolutionary Algorithm based on Decomposition)."""
        return self.run_optimization('moead')

    def run_simulated_annealing(self) -> Path:
        """Run Simulated Annealing optimization."""
        return self.run_optimization('simulated_annealing')

    def run_abc(self) -> Path:
        """Run Approximate Bayesian Computation (ABC-SMC) for likelihood-free inference."""
        return self.run_optimization('abc')

    def run_adam(self, steps: Optional[int] = None, lr: Optional[float] = None) -> Path:
        """
        Run Adam gradient-based optimization.

        Args:
            steps: Number of optimization steps. If None, resolved from config
                   (ADAM_STEPS, then NUMBER_OF_ITERATIONS).
            lr: Learning rate. If None, resolved from config (ADAM_LR).

        Returns:
            Path to results file
        """
        # Only override config when an explicit value is supplied, so config
        # keys (ADAM_STEPS / NUMBER_OF_ITERATIONS / ADAM_LR) still take effect.
        if steps is not None:
            self._runtime_overrides['ADAM_STEPS'] = steps
        if lr is not None:
            self._runtime_overrides['ADAM_LR'] = lr
        return self.run_optimization('adam')

    def run_lbfgs(self, steps: Optional[int] = None, lr: Optional[float] = None) -> Path:
        """
        Run L-BFGS gradient-based optimization.

        Args:
            steps: Maximum number of steps. If None, resolved from config
                   (LBFGS_STEPS, then NUMBER_OF_ITERATIONS).
            lr: Initial step size. If None, resolved from config (LBFGS_LR).

        Returns:
            Path to results file
        """
        # Only override config when an explicit value is supplied, so config
        # keys (LBFGS_STEPS / NUMBER_OF_ITERATIONS / LBFGS_LR) still take effect.
        if steps is not None:
            self._runtime_overrides['LBFGS_STEPS'] = steps
        if lr is not None:
            self._runtime_overrides['LBFGS_LR'] = lr
        return self.run_optimization('lbfgs')

    # =========================================================================
    # Final Evaluation
    # =========================================================================

    def run_final_evaluation(self, best_params: Dict[str, float]) -> Optional[Dict[str, Any]]:
        """Run final evaluation with best parameters over full experiment period.

        Evaluates the model on both calibration and evaluation windows, then restores
        settings for reproducibility. Subclasses may override for custom behavior or
        set ``USE_WORKER_FINAL_EVALUATION = True`` to score via ``self.worker``.

        Args:
            best_params: Best parameters from optimization (physical units)

        Returns:
            Dict with 'final_metrics', 'calibration_metrics', 'evaluation_metrics',
            'success', 'best_params', or None if failed
        """
        if self.USE_WORKER_FINAL_EVALUATION:
            return self._run_worker_final_evaluation(best_params)

        self.logger.info("=" * 60)
        self.logger.info("RUNNING FINAL EVALUATION")
        self.logger.info("=" * 60)
        self.logger.info("Running model with best parameters over full simulation period...")

        try:
            # Update file manager for full period
            self._update_file_manager_for_final_run()

            # Apply best parameters directly
            if not self._apply_best_parameters_for_final(best_params):
                self.logger.error("Failed to apply best parameters for final evaluation")
                return None

            # Setup output directory
            final_output_dir = self.results_dir / 'final_evaluation'
            final_output_dir.mkdir(parents=True, exist_ok=True)

            # Update file manager output path
            self._update_file_manager_output_path(final_output_dir)

            # Run model directly using specific hook
            if not self._run_model_for_final_evaluation(final_output_dir):
                self.logger.error(f"{self._get_model_name()} run failed during final evaluation")
                return None

            # Calculate metrics for both periods (calibration_only=False)
            metrics = self.calibration_target.calculate_metrics(
                final_output_dir,
                calibration_only=False
            ) or {}

            # Extract period-specific metrics
            calib_metrics = self._extract_period_metrics(metrics, 'Calib')
            eval_metrics = self._extract_period_metrics(metrics, 'Eval')

            # Fallback: the generic calibration target can fail to produce a
            # usable held-out evaluation slice for some models on this generic
            # optimizer path. FUSE returns nothing at all (calculate_metrics is
            # empty because of output-format / time-index quirks, so no JSON is
            # ever saved); HEC-HMS reaches the saver but with empty metric
            # dicts. When the target did NOT yield both a calibration and an
            # evaluation slice, recompute them directly from the produced
            # ``final_evaluation/`` output using the same daily align-and-slice
            # recipe the calibration iterations used. This guarantees the
            # evaluation score is a genuine out-of-sample slice to
            # EVALUATION_PERIOD, never a copy of the calibration score.
            eval_configured = bool(self._get_config_value(
                lambda: self.config.domain.evaluation_period,
                default='', dict_key='EVALUATION_PERIOD'
            ))
            if not calib_metrics or (eval_configured and not eval_metrics):
                recomputed = self._recompute_final_eval_windows(final_output_dir)
                if recomputed:
                    if not calib_metrics and recomputed.get('Calib'):
                        calib_metrics = recomputed['Calib']
                    if not eval_metrics and recomputed.get('Eval'):
                        eval_metrics = recomputed['Eval']
                    # Reflect the recomputed windows in the saved final_metrics
                    # without clobbering anything the target already provided.
                    for k, v in recomputed.get('Calib', {}).items():
                        metrics.setdefault(f'Calib_{k}', v)
                    for k, v in recomputed.get('Eval', {}).items():
                        metrics.setdefault(f'Eval_{k}', v)

            if not calib_metrics and not eval_metrics:
                self.logger.error("Failed to calculate final evaluation metrics")
                return None

            # Independent test period: reported only, never used for selection
            test_metrics = self._extract_period_metrics(metrics, 'Test')
            period_warning = metrics.get('period_warning')

            # Log detailed results
            self._log_final_evaluation_results(
                calib_metrics, eval_metrics, test_metrics, period_warning
            )

            final_result = {
                'final_metrics': metrics,
                'calibration_metrics': calib_metrics,
                'evaluation_metrics': eval_metrics,
                'test_metrics': test_metrics,
                'period_warning': period_warning,
                'success': True,
                'best_params': best_params
            }

            return final_result

        except (IOError, OSError, ValueError, RuntimeError) as e:
            self.logger.error(f"Error in final evaluation: {e}")
            import traceback
            self.logger.error(f"Traceback: {traceback.format_exc()}")
            return None
        finally:
            # Restore optimization settings
            self._restore_model_decisions_for_optimization()
            self._restore_file_manager_for_optimization()

    def _recompute_final_eval_windows(
        self, final_output_dir: Path
    ) -> Optional[Dict[str, Dict[str, float]]]:
        """Recompute calibration- and evaluation-window metrics from output.

        Fallback for when ``calibration_target.calculate_metrics(
        calibration_only=False)`` does not return a usable held-out evaluation
        slice (observed for FUSE and HEC-HMS on the generic optimizer path).
        Reads the simulated and observed daily series with the calibration
        target's own readers, then slices each independently to
        CALIBRATION_PERIOD and EVALUATION_PERIOD — the verified
        ``align_and_filter``-twice recipe used by
        ``repro_status/backfill_final_eval.py`` — so the evaluation score is a
        genuine out-of-sample slice, not a copy of the calibration score.

        Returns a mapping like ``{'Calib': {'KGE': ...}, 'Eval': {'KGE': ...}}``
        with unprefixed metric names (matching ``_extract_period_metrics``
        output), or None if the series could not be read. Never raises — this
        runs on the live optimization path and must not abort a completed run.
        """
        target = self.calibration_target
        # Only the streamflow-style evaluators expose the reader/slicer hooks
        # this recompute relies on; bail out cleanly for any other target.
        required = (
            'get_simulation_files', 'extract_simulated_data',
            '_load_observed_data', '_calculate_period_metrics',
            '_parse_date_range',
        )
        if not all(hasattr(target, attr) for attr in required):
            return None
        try:
            sim_files = target.get_simulation_files(final_output_dir)
            if not sim_files:
                self.logger.debug(
                    "Final-eval fallback: no simulation files under "
                    f"{final_output_dir}"
                )
                return None
            sim = target.extract_simulated_data(sim_files)
            obs = target._load_observed_data()
            if sim is None or obs is None or len(sim) == 0 or len(obs) == 0:
                return None

            # Daily-normalise both series (matches the verified backfill recipe
            # and sidesteps the sub-daily / hour-offset index intersection gaps
            # that can leave the generic metric path with zero overlap).
            sim = self._final_eval_daily_series(sim)
            obs = self._final_eval_daily_series(obs)

            periods = {
                'Calib': self._get_config_value(
                    lambda: self.config.domain.calibration_period,
                    default='', dict_key='CALIBRATION_PERIOD'),
                'Eval': self._get_config_value(
                    lambda: self.config.domain.evaluation_period,
                    default='', dict_key='EVALUATION_PERIOD'),
            }
            out: Dict[str, Dict[str, float]] = {}
            for prefix, period_str in periods.items():
                if not period_str:
                    continue
                period = target._parse_date_range(period_str)
                if not (period[0] and period[1]):
                    continue
                prefixed = target._calculate_period_metrics(
                    obs, sim, period, prefix
                )
                # Strip the "Calib_"/"Eval_" prefix so the shape matches
                # _extract_period_metrics (which returns unprefixed names).
                stripped = {
                    k.replace(f'{prefix}_', ''): v
                    for k, v in (prefixed or {}).items()
                }
                if stripped:
                    out[prefix] = stripped
            if out:
                self.logger.info(
                    f"Final-eval metrics recomputed from output: {out}"
                )
            return out or None
        except Exception as e:  # noqa: BLE001 — resilience in final eval
            self.logger.warning(f"Final-eval window recompute failed: {e}")
            return None

    @staticmethod
    def _final_eval_daily_series(series: Any) -> Any:
        """Normalise a streamflow series to a tz-naive daily-mean series.

        Matches the verified backfill recipe: resampling to daily and dropping
        any timezone sidesteps the sub-daily / hour-offset index-intersection
        gaps that otherwise leave the generic metric path with no overlap.

        Returns the series unchanged when its index is not date-like (e.g. a
        purely positional RangeIndex) — coercing integer positions to datetimes
        would fabricate a nonsensical 1970-epoch index and collapse the series.
        """
        import pandas as pd

        s = series.copy()
        if not isinstance(s.index, pd.DatetimeIndex):
            # Never coerce a numeric/positional index — that maps ints to
            # nanoseconds-since-epoch and destroys the series.
            if pd.api.types.is_numeric_dtype(s.index):
                return s
            try:
                s.index = pd.to_datetime(s.index)
            except (ValueError, TypeError):
                return s
        if not isinstance(s.index, pd.DatetimeIndex):
            return s
        if s.index.tz is not None:
            s.index = s.index.tz_localize(None)
        return s.resample('D').mean()

    def _extract_period_metrics(self, all_metrics: Dict, period_prefix: str) -> Dict:
        """Extract metrics for a specific period. Delegates to FinalEvaluationOrchestrator."""
        return self.final_orchestrator.extract_period_metrics(all_metrics, period_prefix)

    def _log_final_evaluation_results(
        self,
        calib_metrics: Dict,
        eval_metrics: Dict,
        test_metrics: Optional[Dict] = None,
        period_warning: Optional[str] = None,
    ) -> None:
        """Log final evaluation results. Delegates to FinalEvaluationOrchestrator."""
        self.final_orchestrator.log_results(calib_metrics, eval_metrics, test_metrics, period_warning)

    def _run_worker_final_evaluation(self, best_params: Dict[str, float]) -> Optional[Dict[str, Any]]:
        """Split-sample final evaluation scored directly through ``self.worker``.

        Shared by models whose final evaluation executes ``_run_model_for_final_evaluation``
        and scores both ``CALIBRATION_PERIOD`` and ``EVALUATION_PERIOD`` via
        ``self.worker.calculate_metrics``.
        """
        model_name = self._get_model_name()
        self.logger.info("=" * 60)
        self.logger.info(f"RUNNING {model_name} FINAL EVALUATION")
        self.logger.info("=" * 60)

        try:
            final_output_dir = self.results_dir / 'final_evaluation'
            final_output_dir.mkdir(parents=True, exist_ok=True)

            if not self._run_model_for_final_evaluation(final_output_dir):
                self.logger.error(f"{model_name} run failed during final evaluation")
                return None

            cal_config = self.config.to_dict() if hasattr(self.config, 'to_dict') else dict(self.config)
            cal_raw = self.worker.calculate_metrics(
                final_output_dir, cal_config, sim_dir=final_output_dir
            )
            cal_kge = cal_raw.get('kge', cal_raw.get('KGE', -999)) if cal_raw else -999
            if not cal_raw or cal_kge <= -999:
                self.logger.error("Failed to calculate calibration-period metrics")
                return None

            calib_metrics = {"KGE_Calib": cal_kge}
            self.logger.info(f"Calibration period KGE: {cal_kge:.4f}")

            eval_metrics: Dict[str, float] = {}
            eval_period = self._get_config_value(
                lambda: self.config.domain.evaluation_period,
                default='',
                dict_key='EVALUATION_PERIOD',
            )
            if eval_period and ',' in str(eval_period):
                eval_cfg = self.config.to_dict() if hasattr(self.config, 'to_dict') else dict(self.config)
                eval_cfg['CALIBRATION_PERIOD'] = eval_period
                eval_raw = self.worker.calculate_metrics(
                    final_output_dir, eval_cfg, sim_dir=final_output_dir
                )
                eval_kge = eval_raw.get('kge', eval_raw.get('KGE', -999)) if eval_raw else -999
                if eval_raw and eval_kge > -999:
                    eval_metrics = {"KGE_Eval": eval_kge}
                    self.logger.info(f"Evaluation period KGE: {eval_kge:.4f}")
                else:
                    self.logger.warning("Evaluation-period metrics could not be computed")
            else:
                self.logger.info("No EVALUATION_PERIOD configured; skipping split-sample validation")

            return {
                'final_metrics': cal_raw,
                'calibration_metrics': calib_metrics,
                'evaluation_metrics': eval_metrics,
                'success': True,
                'best_params': best_params,
            }
        except Exception as e:  # noqa: BLE001 — calibration resilience
            self.logger.error(f"Error in final evaluation: {e}", exc_info=True)
            return None

    def _update_file_manager_for_final_run(self) -> None:
        """Update file manager for full experiment period. Delegates to FinalEvaluationOrchestrator."""
        self.final_orchestrator.update_file_manager_for_final_run(
            self._get_final_file_manager_path()
        )


    def _restore_model_decisions_for_optimization(self) -> None:
        """Restore model decisions. Delegates to FinalEvaluationOrchestrator."""
        self.final_orchestrator.restore_model_decisions()

    def _restore_file_manager_for_optimization(self) -> None:
        """Restore file manager to calibration period. Delegates to FinalEvaluationOrchestrator."""
        self.final_orchestrator.restore_file_manager(self._get_final_file_manager_path())

    def _apply_best_parameters_for_final(self, best_params: Dict[str, float]) -> bool:
        """Apply best parameters for final evaluation."""
        # Calibration tasks carry the soil depths loaded at startup (TaskBuilder);
        # without them the worker silently skips the depth update, so the final
        # run would use uncalibrated depths.
        extra = {}
        original_depths = getattr(self.param_manager, 'original_depths', None)
        if original_depths is not None:
            extra['original_depths'] = np.asarray(original_depths).tolist()
        try:
            return self.worker.apply_parameters(
                best_params,
                self.optimization_settings_dir,
                config=self.config,
                **extra
            )
        except (ValueError, IOError, RuntimeError) as e:
            self.logger.error(f"Error applying parameters for final evaluation: {e}")
            return False

    def _update_file_manager_output_path(self, output_dir: Path) -> None:
        """Update file manager output path. Delegates to FinalEvaluationOrchestrator."""
        self.final_orchestrator.update_file_manager_output_path(
            self._get_final_file_manager_path(), output_dir
        )

    def _save_final_evaluation_results(
        self,
        final_result: Dict[str, Any],
        algorithm: str
    ) -> None:
        """
        Save final evaluation results to JSON file.

        Args:
            final_result: Final evaluation results dictionary
            algorithm: Algorithm name (e.g., 'PSO', 'DDS')
        """
        self.final_orchestrator.save_results(final_result, algorithm)

    # =========================================================================
    # Cleanup
    # =========================================================================

    def cleanup(self) -> None:
        """Cleanup parallel processing directories and temporary files.

        Deleting the per-process directories is skipped unless this instance
        holds the run lock. The directories are shared by every optimizer for
        the same domain + algorithm, this method has no in-tree callers, and
        an external script that merely constructed an optimizer once deleted
        a live calibration's settings mid-run — every later evaluation failed
        while the workflow still reported success (issue #329).
        """
        self._shutdown_mpi_strategy()

        # Stage results from local scratch back to permanent storage
        if getattr(self, '_scratch_manager', None) is not None:
            self._scratch_manager.stage_results_back()
            if self._original_project_dir is not None:
                self.project_dir = self._original_project_dir

        if self.parallel_dirs:
            lock = getattr(self, '_run_lock', None)
            if lock is not None and not lock.owned:
                self.logger.warning(
                    "Skipping cleanup of %s: this optimizer does not hold the "
                    "run lock, so another process may be using these "
                    "directories. Deleting them would corrupt that run.",
                    self.project_dir / 'simulations',
                )
            else:
                self.cleanup_parallel_processing(self.parallel_dirs)

        lock = getattr(self, '_run_lock', None)
        if lock is not None:
            lock.release()
