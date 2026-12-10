"""Native HYPE outlet-lake calibration, with fixed calibrated MODFLOW recharge.

Uses the existing feature/mf6-lake-to-hype implementation. Only gratk/gratp
change: HYPE's land recharge is checked against the original run every time,
so the original MODFLOW calculation can be reused exactly. No statistical
correction, observed-flow predictor, or ensemble is fitted.

PYTHONPATH=/Users/darri/repos/SYMFLUENCE-lake2hype/src .venv/bin/python \
    scripts/sog_hype_lake_calibration.py --max-evaluations 40
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from symfluence.core.config.models import SymfluenceConfig
from symfluence.models.hype.calibration.worker import HYPEWorker
from symfluence.models.hype.config_manager import HYPEConfigManager
from symfluence.models.modflow.basin_model import MF6BasinParams, read_budget
from symfluence.models.modflow.land_adapters import adapter_options, get_land_adapter

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "output/sogid_groundwater"


def score(s, o):
    paired = pd.concat([s.rename("s"), o.rename("o")], axis=1).dropna()
    s, o = paired.s.to_numpy(), paired.o.to_numpy()
    r = np.corrcoef(s, o)[0, 1]
    a, b = s.std() / o.std(), s.mean() / o.mean()
    return {
        "KGE": float(1 - np.sqrt((r - 1) ** 2 + (a - 1) ** 2 + (b - 1) ** 2)),
        "r": float(r),
        "alpha": float(a),
        "beta": float(b),
        "NSE": float(1 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2)),
        "RMSE": float(np.sqrt(np.mean((s - o) ** 2))),
        "days": len(s),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-evaluations", type=int, default=40)
    parser.add_argument("--output", type=Path, default=STUDY / "native_hype_lake")
    args = parser.parse_args()
    out = args.output.resolve()
    if (out / "trials.csv").exists():
        raise FileExistsError(f"Use a fresh output directory to preserve trial history: {out}")
    settings, result = out / "settings/HYPE", out / "simulation/HYPE"
    settings.mkdir(parents=True, exist_ok=True)
    result.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.WARNING)
    log = logging.getLogger("sog_native_lake")
    config_path = STUDY / "code/config_SOG_LAKE_HYPE_V5CAL.yaml"
    config = SymfluenceConfig.from_file(config_path, use_env=False).to_dict(flatten=True)
    project = Path(config["SYMFLUENCE_DATA_DIR"]) / f"domain_{config['DOMAIN_NAME']}"
    source = project / "optimization/COUPLED_GW/dds_sog_hype_mf6_v5cal"
    final = source / "final_evaluation"
    for path in (project / "settings/HYPE").glob("*.txt"):
        shutil.copy2(path, settings / path.name)
    best = json.loads((source / "sog_hype_mf6_v5cal_dds_best_params.json").read_text())["best_params"]
    land = {k: v for k, v in best.items() if k not in MF6BasinParams.NAMES}
    land.update(gratk=100.0, gratp=1.5)
    # Explicit bounds also support the existing lake worktree whose BOUND_SET
    # omitted these parameters despite having catalogue entries for them.
    config["HYPE_PARAM_BOUNDS"] = {
        **(config.get("HYPE_PARAM_BOUNDS") or {}),
        "gratk": [1.0, 1000.0],
        "gratp": [1.0, 5.0],
    }
    adapter = get_land_adapter("HYPE", adapter_options(config))
    budget = read_budget(final / "MODFLOW", "1992-10-01")
    lake = (budget.lake + budget.lake_seepage) / 86400.0
    bypass = (budget.discharge - budget.lake - budget.lake_seepage) / 86400.0
    adapter.route_lake_flux(settings, 64, lake)
    adapter.set_output_dir(settings, result)
    # Reduce output volume only; retain recharge to prove cache validity.
    info = (settings / "info.txt").read_text().splitlines()
    info = ["timeoutput variable COUT\tAQIN" if line.startswith("timeoutput variable") else line for line in info]
    (settings / "info.txt").write_text("\n".join(info) + "\n")
    generator = HYPEConfigManager(config, log, settings)
    worker = HYPEWorker(config=config, logger=log)
    reference = pd.read_csv(STUDY / "logs/sog_hype_mf6_v5cal_daily.csv", index_col=0, parse_dates=True)
    obs = reference.Q_obs
    baseline_recharge = adapter.read_recharge(final / "HYPE", settings)
    lake.rename("lake_inflow_m3s").to_csv(out / "fixed_lake_flux.csv")
    bypass.rename("bypass_m3s").to_csv(out / "fixed_bypass.csv")
    # Native two-parameter rating calibration on WY1993–2008 only.
    protocol = {
        "model": "HYPE + MODFLOW 6",
        "varying": ["gratk", "gratp"],
        "bounds": config["HYPE_PARAM_BOUNDS"],
        "fixed_land_parameters": land,
        "source_experiment": str(source),
        "max_evaluations": args.max_evaluations,
        "selection_period": ["1992-10-01", "2008-09-30"],
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2))
    rows, cache = [], {}
    winner = {"KGE": -np.inf}

    def evaluate(x):
        params = {"gratk": float(10 ** x[0]), "gratp": float(x[1])}
        key = (round(params["gratk"], 6), round(params["gratp"], 6))
        if key in cache:
            return cache[key]
        started = time.monotonic()
        generator.write_par_file(params={**land, **params})
        if not worker.run_model(config, settings, result):
            raise RuntimeError("Native HYPE failed; inspect isolated simulation logs")
        recharge = adapter.read_recharge(result, settings)
        if not recharge.index.equals(baseline_recharge.index) or not recharge.columns.equals(baseline_recharge.columns):
            raise AssertionError("Recharge axes changed; cannot reuse MODFLOW")
        max_change = float(np.max(abs(recharge.to_numpy() - baseline_recharge.to_numpy())))
        if max_change > 1e-10:
            raise AssertionError(f"Recharge changed ({max_change}); cannot reuse MODFLOW")
        q = (adapter.read_fast_flow(result, settings) + bypass).rename("Q_sim")
        metrics = score(q.loc["1992-10-01":"2008-09-30"], obs.loc["1992-10-01":"2008-09-30"])
        if not rows:
            mismatch = float((q - reference.Q_sim).abs().max())
            if mismatch > 0.02:
                raise AssertionError(f"Baseline replay mismatch {mismatch} m3/s; refusing calibration")
            print(f"Baseline replay max error {mismatch:.6g} m3/s", flush=True)
            q.to_csv(out / "baseline_daily.csv")
        row = {
            "trial": len(rows),
            **params,
            **metrics,
            "recharge_max_change_m_per_day": max_change,
            "seconds": time.monotonic() - started,
        }
        rows.append(row)
        pd.DataFrame(rows).to_csv(out / "trials.csv", index=False)
        if metrics["KGE"] > winner["KGE"]:
            winner.update({**params, **metrics})
            q.to_frame().join(obs).to_csv(out / "best_daily.csv")
            shutil.copy2(settings / "par.txt", out / "best_par.txt")
            (out / "best_params.json").write_text(json.dumps(winner, indent=2))
        print(f"Trial {len(rows)}: {params}; cal KGE={metrics['KGE']:.6f}; best={winner['KGE']:.6f}", flush=True)
        cache[key] = 1 - metrics["KGE"]
        return cache[key]

    evaluate(np.array([2.0, 1.5]))
    minimize(
        evaluate,
        np.array([2.0, 1.5]),
        method="Powell",
        bounds=[(0.0, 3.0), (1.0, 5.0)],
        options={"maxfev": args.max_evaluations, "xtol": 0.02, "ftol": 1e-4},
    )
    # Winner is frozen on calibration scores before comparison-period scoring.
    best_daily = pd.read_csv(out / "best_daily.csv", index_col=0, parse_dates=True).Q_sim
    scores = []
    for name, q in (("original_v5", reference.Q_sim), ("native_lake_calibrated", best_daily)):
        for period, start, end in (("cal", "1992-10-01", "2008-09-30"), ("comparison", "2008-10-01", "2024-09-30")):
            scores.append({"model": name, "period": period, **score(q.loc[start:end], obs.loc[start:end])})
    scores = pd.DataFrame(scores)
    scores.to_csv(out / "scores.csv", index=False)
    print(scores.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
