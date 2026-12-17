# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""Warm-start and initial-guess completion helpers for calibration optimizers."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


def load_best_previous_params(
    results_dir: Path,
    param_manager: Any,
    current_metric: str,
    logger: logging.Logger,
) -> Optional[Dict[str, float]]:
    """Load best parameters from sibling optimization runs (warm-start).

    Scans sibling run directories for ``*_best_params.json`` files and returns
    the parameters from the highest-scoring run, preferring runs that used the
    same optimization metric. Accepts partial matches (>= 50% overlap) and fills
    missing parameters from ``param_manager.get_initial_parameters()`` or
    transform-aware bound midpoints.
    """
    parent_dir = results_dir.parent
    if not parent_dir.exists():
        return None

    expected_params = set(param_manager.all_param_names)
    min_overlap = max(1, len(expected_params) // 2)

    same_metric_best: Dict[str, Any] = {'score': -float('inf'), 'params': None, 'run': None, 'missing': set()}
    other_metric_best: Dict[str, Any] = {'score': -float('inf'), 'params': None, 'run': None, 'missing': set()}

    for run_dir in parent_dir.iterdir():
        if not run_dir.is_dir() or run_dir == results_dir:
            continue
        for f in run_dir.iterdir():
            if not f.name.endswith('_best_params.json'):
                continue
            try:
                data = json.loads(f.read_text(encoding='utf-8'))
                score = data.get('best_score', -float('inf'))
                params = data.get('best_params')
                run_metric = data.get('metric')
                if not params:
                    continue
                loaded_keys = set(params.keys())
                overlap = expected_params & loaded_keys
                missing = expected_params - loaded_keys
                if len(overlap) < min_overlap:
                    logger.debug(
                        f"Skipping {run_dir.name}: insufficient "
                        f"overlap ({len(overlap)}/{len(expected_params)}, need {min_overlap})"
                    )
                    continue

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

    if same_metric_best['params'] is not None:
        best_score = same_metric_best['score']
        best_params = same_metric_best['params']
        best_run = same_metric_best['run']
        best_missing = same_metric_best['missing']
        if other_metric_best['params'] is not None and other_metric_best['score'] > best_score:
            logger.info(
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
        logger.warning(
            f"No same-metric ({current_metric}) runs found; "
            f"warm-starting from {best_run} which used a different metric "
            f"(score={best_score:.4f})"
        )
    else:
        return None

    if best_missing:
        try:
            defaults = param_manager.get_initial_parameters(skip_boundary_check=True) or {}
        except TypeError:
            defaults = param_manager.get_initial_parameters() or {}
        filled: Dict[str, float] = {}
        for p in sorted(best_missing):
            if p in defaults:
                val = defaults[p]
                try:
                    val = float(val)
                except (TypeError, ValueError):
                    val = float(np.asarray(val).flat[0])
                best_params[p] = val
                filled[p] = val
            else:
                bounds = param_manager.param_bounds.get(p, {'min': 0.1, 'max': 10.0})
                transform = bounds.get('transform', 'linear')
                if transform == 'log' and bounds['min'] > 0:
                    mid = float(np.exp((np.log(bounds['min']) + np.log(bounds['max'])) / 2))
                else:
                    mid = float((bounds['min'] + bounds['max']) / 2)
                best_params[p] = mid
                filled[p] = mid
        logger.info(
            f"Warm-starting from {best_run} ({current_metric}={best_score:.4f}); "
            f"filled {len(filled)} missing params: "
            + ", ".join(f"{k}={v:.4g}" for k, v in filled.items())
        )
    else:
        logger.info(f"Warm-starting from {best_run} ({current_metric}={best_score:.4f})")

    return {k: v for k, v in best_params.items() if k in expected_params}


def complete_initial_guess(
    initial_guess: Dict[str, Any],
    param_manager: Any,
    logger: logging.Logger,
) -> Dict[str, Any]:
    """Overlay a (possibly partial) INITIAL_GUESS on the model defaults."""
    all_names = list(param_manager.all_param_names)
    unlisted = [name for name in all_names if name not in initial_guess]
    if not unlisted:
        return dict(initial_guess)

    defaults: Dict[str, Any] = {}
    try:
        defaults = dict(param_manager.get_initial_parameters() or {})
    except (KeyError, AttributeError, ValueError, OSError) as e:
        logger.warning(
            f"Could not read model default parameters to complete INITIAL_GUESS: {e}"
        )

    merged = {name: defaults[name] for name in unlisted if name in defaults}
    merged.update(initial_guess)
    from_defaults = [name for name in unlisted if name in defaults]
    no_default = [name for name in unlisted if name not in defaults]
    if from_defaults:
        logger.info(
            f"INITIAL_GUESS lists {len(initial_guess)} of {len(all_names)} parameters; "
            f"using model defaults for: {', '.join(from_defaults)}"
        )
    if no_default:
        logger.info(
            "No INITIAL_GUESS value and no model default for: "
            f"{', '.join(no_default)} - starting these at the middle of their bounds"
        )
    return merged
