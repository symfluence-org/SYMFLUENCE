# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""Final-evaluation window recomputation and Pareto-front CSV export helpers."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


def final_eval_daily_series(series: Any) -> Any:
    """Normalise a streamflow series to a tz-naive daily-mean series.

    Returns the series unchanged when its index is not date-like (e.g. a
    positional RangeIndex).
    """
    import pandas as pd

    s = series.copy()
    if not isinstance(s.index, pd.DatetimeIndex):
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


def recompute_final_eval_windows(
    target: Any,
    final_output_dir: Path,
    calibration_period: str,
    evaluation_period: str,
    logger: logging.Logger,
) -> Optional[Dict[str, Dict[str, float]]]:
    """Recompute calibration- and evaluation-window metrics from output files."""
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
            logger.debug(f"Final-eval fallback: no simulation files under {final_output_dir}")
            return None
        sim = target.extract_simulated_data(sim_files)
        obs = target._load_observed_data()
        if sim is None or obs is None or len(sim) == 0 or len(obs) == 0:
            return None

        sim = final_eval_daily_series(sim)
        obs = final_eval_daily_series(obs)

        out: Dict[str, Dict[str, float]] = {}
        for prefix, period_str in (('Calib', calibration_period), ('Eval', evaluation_period)):
            if not period_str:
                continue
            period = target._parse_date_range(period_str)
            if not (period[0] and period[1]):
                continue
            prefixed = target._calculate_period_metrics(obs, sim, period, prefix)
            stripped = {
                k.replace(f'{prefix}_', ''): v
                for k, v in (prefixed or {}).items()
            }
            if stripped:
                out[prefix] = stripped
        if out:
            logger.info(f"Final-eval metrics recomputed from output: {out}")
        return out or None
    except Exception as e:  # noqa: BLE001 — resilience in final eval
        logger.warning(f"Final-eval window recompute failed: {e}")
        return None


def save_pareto_front(
    result: Dict[str, Any],
    algorithm_name: str,
    param_manager: Any,
    results_dir: Path,
    experiment_id: str,
    logger: logging.Logger,
) -> Optional[Path]:
    """Save Pareto front from multi-objective optimization results to CSV."""
    import pandas as pd

    pareto_solutions = result.get('pareto_front')
    pareto_objectives = result.get('pareto_objectives')

    if pareto_solutions is None or pareto_objectives is None:
        return None
    if len(pareto_solutions) == 0:
        logger.warning("Pareto front is empty, nothing to save")
        return None

    records = []
    param_names = param_manager.all_param_names
    plan = getattr(param_manager, 'forcing_correction', None)

    for i, (solution, objectives) in enumerate(zip(pareto_solutions, pareto_objectives)):
        record: Dict[str, Any] = {'solution_id': i}
        for j, obj in enumerate(objectives):
            record[f'obj_{j}'] = obj

        params_dict = param_manager.denormalize_parameters(solution)
        if plan is not None:
            params_dict = {**params_dict, **plan.common_values_from_native(params_dict)}
        for param_name in param_names:
            val = params_dict.get(param_name)
            if isinstance(val, (list, np.ndarray)):
                val = val[0] if len(val) > 0 else None
            record[param_name] = val
        records.append(record)

    df = pd.DataFrame(records)
    safe_algorithm = algorithm_name.lower().replace('/', '_')
    pareto_path = results_dir / f"{experiment_id}_{safe_algorithm}_pareto_front.csv"
    df.to_csv(pareto_path, index=False)
    logger.info(f"Saved Pareto front ({len(records)} solutions) to {pareto_path}")
    return pareto_path
