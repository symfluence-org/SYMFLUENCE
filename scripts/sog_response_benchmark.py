"""Causal snow/reservoir response benchmark; select entirely within WY1993–2008.

Run with .venv/bin/python scripts/sog_response_benchmark.py. No observed-flow
lags or calibrated member predictions enter the model. Existing simulations are
read only after selection, for comparison. This is a statistical discharge model,
not a mass-balanced groundwater simulator or a replacement for MODFLOW.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import joblib
import numpy as np
import pandas as pd
from scipy.signal import lfilter
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "output/sogid_groundwater"
OUT = STUDY / "response_benchmark"
ZONES = ("topo79", "plateauP", "iceG", "laketopo")


def features(f):
    """Fixed causal response basis; every state uses forcing up to that day only."""
    out = {}
    for zone in ZONES:
        p = f[f"P_{zone}"].to_numpy() * 24
        t = f[f"T_{zone}"].to_numpy()
        inputs = {"precip": p, "temperature": t, "positive_temperature": np.maximum(t, 0)}
        for factor in (2.0, 4.0, 6.0):
            store = 0.0
            liquid, swe = [], []
            for rain, temp in zip(p, t):
                snow_fraction = np.clip((1 - temp) / 2, 0, 1)
                store += rain * snow_fraction
                melt = min(store, factor * max(temp, 0))
                store -= melt
                liquid.append(rain * (1 - snow_fraction) + melt)
                swe.append(store)
            inputs[f"liquid_dd{factor:g}"] = np.asarray(liquid)
            out[f"{zone}_swe_dd{factor:g}"] = swe
        for key, values in inputs.items():
            for tau in (1, 3, 7, 14, 30, 60, 120, 240, 480):
                a = np.exp(-1 / tau)
                out[f"{zone}_{key}_tau{tau}"] = lfilter([1 - a], [1, -a], values)
    phase = 2 * np.pi * (f.index.dayofyear.to_numpy() - 1) / 365.25
    for harmonic in (1, 2, 3):
        out[f"sin{harmonic}"] = np.sin(harmonic * phase)
        out[f"cos{harmonic}"] = np.cos(harmonic * phase)
    return pd.DataFrame(out, index=f.index)


def metrics(s, o):
    s, o = np.asarray(s), np.asarray(o)
    r = np.corrcoef(s, o)[0, 1]
    alpha, beta = s.std() / o.std(), s.mean() / o.mean()
    return {
        "KGE": float(1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)),
        "r": float(r),
        "alpha": float(alpha),
        "beta": float(beta),
        "NSE": float(1 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2)),
        "RMSE": float(np.sqrt(np.mean((s - o) ** 2))),
        "days": len(o),
    }


def estimator(spec):
    if spec["kind"] == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=spec["alpha"]))
    return HistGradientBoostingRegressor(
        max_iter=250,
        learning_rate=0.05,
        max_leaf_nodes=spec["leaves"],
        l2_regularization=20,
        min_samples_leaf=60,
        early_stopping=False,
        random_state=42,
    )


def adjusted(raw, fit_raw, fit_y, strength):
    # Training moments only: optional compensation for MSE's variance shrinkage.
    scale = (np.std(fit_y) / np.std(fit_raw)) ** strength
    return np.maximum(0, (raw - np.mean(fit_raw)) * scale + np.mean(fit_y))


def predict_artifact(bundle, forcing):
    """Replay a fitted artifact using weather alone, including its warm-up history."""
    x = features(forcing).loc[:, bundle["protocol"]["input_features"]]
    simulations = []
    for member in bundle["members"]:
        raw = member["model"].predict(x)
        scale = (member["target_std"] / member["fit_std"]) ** member["strength"]
        simulations.append(np.maximum(0, (raw - member["fit_mean"]) * scale + member["target_mean"]))
    return pd.Series(np.mean(simulations, axis=0), index=forcing.index, name="response_model")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--blend",
        action="store_true",
        help="Also select equal pairs of the best response per estimator, on calibration folds only",
    )
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument(
        "--predict", type=Path, help="Replay a trusted saved model without reading observations or refitting"
    )
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    f = pd.read_csv(STUDY / "data/zone_forcing_daily.csv", index_col=0, parse_dates=True)
    if args.predict:
        predict_artifact(joblib.load(args.predict), f).to_csv(out / "prediction.csv")
        return
    obs_path = (
        ROOT.parent
        / "SYMFLUENCE_data/domain_SOG_EXT_SUMMA/data/observations/streamflow/preprocessed/SOG_EXT_SUMMA_streamflow_processed.csv"
    )
    y = pd.read_csv(obs_path, index_col=0, parse_dates=True).iloc[:, 0].reindex(f.index)
    x = features(f)
    valid = y.notna() & np.isfinite(x).all(axis=1)
    cal = valid & (x.index >= "1992-10-01") & (x.index < "2008-10-01")
    folds = [("1998-10-01", "2002-10-01"), ("2002-10-01", "2005-10-01"), ("2005-10-01", "2008-10-01")]
    specs = [{"kind": "ridge", "alpha": a} for a in (10, 100, 1000, 10000)] + [
        {"kind": "boost", "leaves": n} for n in (4, 8, 15)
    ]
    rows, predictions = [], {}
    for i, spec in enumerate(specs):
        fold_preds = {s: [] for s in (0.0, 0.5, 1.0)}
        for start, end in folds:
            tr = cal & (x.index < start)
            va = valid & (x.index >= start) & (x.index < end)
            model = estimator(spec).fit(x.loc[tr], y.loc[tr])
            fit_raw, raw = model.predict(x.loc[tr]), model.predict(x.loc[va])
            for strength in fold_preds:
                pred = adjusted(raw, fit_raw, y.loc[tr], strength)
                fold_preds[strength].append(pd.Series(pred, index=x.index[va]))
        for strength, parts in fold_preds.items():
            pred = pd.concat(parts)
            fold_scores = [metrics(p, y.loc[p.index])["KGE"] for p in parts]
            key = f"{i}_{strength}"
            predictions[key] = pred
            rows.append(
                {
                    "key": key,
                    **spec,
                    "strength": strength,
                    "mean_fold_KGE": float(np.mean(fold_scores)),
                    "worst_fold_KGE": float(min(fold_scores)),
                    "fold_KGE": json.dumps(fold_scores),
                }
            )
        print(spec, "CV KGE", [round(rows[-3 + j]["mean_fold_KGE"], 4) for j in range(3)], flush=True)
    base_cv = pd.DataFrame(rows).sort_values("mean_fold_KGE", ascending=False)
    recipe = {r["key"]: [(int(r["key"].split("_")[0]), r["strength"])] for r in rows}
    if args.blend:
        # Seven estimator representatives; variance adjustment selected on CV.
        representatives = base_cv.assign(base=base_cv.key.str.split("_").str[0]).drop_duplicates("base")
        keys = representatives.key.tolist()
        for i, left in enumerate(keys):
            for right in keys[i + 1 :]:
                key = f"blend_{left}_{right}"
                pred = (predictions[left] + predictions[right]) / 2
                fold_scores = [
                    metrics(
                        pred.loc[start : pd.Timestamp(end) - pd.Timedelta(days=1)],
                        y.reindex(pred.loc[start : pd.Timestamp(end) - pd.Timedelta(days=1)].index),
                    )["KGE"]
                    for start, end in folds
                ]
                predictions[key] = pred
                recipe[key] = recipe[left] + recipe[right]
                rows.append(
                    {
                        "key": key,
                        "kind": "equal_pair",
                        "strength": np.nan,
                        "mean_fold_KGE": float(np.mean(fold_scores)),
                        "worst_fold_KGE": float(min(fold_scores)),
                        "fold_KGE": json.dumps(fold_scores),
                    }
                )
    cv = pd.DataFrame(rows).sort_values("mean_fold_KGE", ascending=False)
    cv.to_csv(out / "selection.csv", index=False)
    chosen = cv.iloc[0]
    fitted, simulations, selected = [], [], []
    for number, strength in recipe[chosen["key"]]:
        spec = specs[number]
        model = estimator(spec).fit(x.loc[cal], y.loc[cal])
        fit_raw = model.predict(x.loc[cal])
        simulations.append(adjusted(model.predict(x), fit_raw, y.loc[cal], strength))
        selected.append({**spec, "strength": float(strength)})
        fitted.append(
            {
                "model": model,
                "fit_mean": float(fit_raw.mean()),
                "fit_std": float(fit_raw.std()),
                "target_mean": float(y.loc[cal].mean()),
                "target_std": float(y.loc[cal].std(ddof=0)),
                "strength": float(strength),
            }
        )
    prediction = pd.Series(np.mean(simulations, axis=0), index=x.index, name="response_model")
    protocol = {
        "selected": selected,
        "selection_mean_fold_KGE": float(chosen.mean_fold_KGE),
        "folds": folds,
        "training_end": "2008-09-30",
        "input_features": list(x.columns),
        "observed_flow_inputs": False,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "forcing_sha256": hashlib.sha256((STUDY / "data/zone_forcing_daily.csv").read_bytes()).hexdigest(),
        "observations_sha256": hashlib.sha256(obs_path.read_bytes()).hexdigest(),
    }
    # Persist selection before looking at the comparison-period labels or scores.
    (out / "frozen_protocol.json").write_text(json.dumps(protocol, indent=2))
    joblib.dump({"members": fitted, "protocol": protocol}, out / "model.joblib")
    predictions[chosen["key"]].rename("out_of_fold").to_csv(out / "validation_daily.csv")
    old = pd.read_csv(STUDY / "ensemble_20261102/members_daily.csv", index_col=0, parse_dates=True)
    comparison = pd.concat(
        [y.rename("observed"), prediction, old["ENSEMBLE (mean)"].rename("existing_ensemble")], axis=1
    )
    comparison.to_csv(out / "daily.csv")
    scores = []
    for period, start, end in (("calibration", "1992-10-01", "2008-09-30"), ("comparison", "2008-10-01", "2024-09-30")):
        common = comparison.loc[start:end].dropna()
        for name in ("response_model", "existing_ensemble"):
            scores.append({"period": period, "model": name, **metrics(common[name], common.observed)})
    scores = pd.DataFrame(scores)
    scores.to_csv(out / "scores.csv", index=False)
    print(scores.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
