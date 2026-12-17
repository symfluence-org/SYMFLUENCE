"""Report paired Sog model diagnostics without fitting or selecting a model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sog_response_benchmark import metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--candidate", choices=("response_model", "five_family_ensemble"), default="response_model")
    args = parser.parse_args()
    out = args.directory
    daily = pd.read_csv(out / "daily.csv", index_col=0, parse_dates=True)
    daily["five_family_ensemble"] = 0.8 * daily.existing_ensemble + 0.2 * daily.response_model
    if args.candidate == "five_family_ensemble":
        out = out / "five_family_ensemble"
        out.mkdir(exist_ok=True)
        daily.to_csv(out / "daily.csv")
    calibration = daily.loc["1992-10-01":"2008-09-30"].dropna()
    common = daily.loc["2008-10-01":"2024-09-30"].dropna()
    columns = [args.candidate, "existing_ensemble"]
    low, high = calibration.observed.quantile([0.1, 0.9])
    regimes = {"all": common, "low_flow": common[common.observed <= low], "high_flow": common[common.observed >= high]}
    rows = []
    for regime, frame in regimes.items():
        for col in columns:
            rows.append(
                {
                    "regime": regime,
                    "model": col,
                    "MAE": (frame[col] - frame.observed).abs().mean(),
                    "bias_m3s": (frame[col] - frame.observed).mean(),
                    **metrics(frame[col], frame.observed),
                }
            )
    pd.DataFrame(rows).to_csv(out / "regime_scores.csv", index=False)
    pd.DataFrame(rows).query("regime == 'all'").to_csv(out / "scores.csv", index=False)
    water_year = common.index.year + (common.index.month >= 10)
    groups = [g for _, g in common.groupby(water_year)]
    annual = []
    for year, frame in common.groupby(water_year):
        for col in columns:
            annual.append({"WY": year, "model": col, **metrics(frame[col], frame.observed)})
    annual = pd.DataFrame(annual)
    annual.to_csv(out / "annual_scores.csv", index=False)
    # Paired resampling of whole water years preserves within-year dependence.
    rng = np.random.default_rng(42)
    deltas = []
    for _ in range(2000):
        frame = pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        scores = [metrics(frame[c], frame.observed) for c in columns]
        deltas.append([scores[0][key] - scores[1][key] for key in ("KGE", "NSE", "RMSE")])
    intervals = {
        key: list(np.quantile(np.array(deltas)[:, i], [0.025, 0.5, 0.975]))
        for i, key in enumerate(("KGE", "NSE", "RMSE"))
    }
    (out / "paired_water_year_bootstrap.json").write_text(
        json.dumps(
            {
                "method": "2000 paired whole-water-year resamples; seed 42; response minus ensemble",
                "intervals_2.5_50_97.5_percent": intervals,
                "evaluation_first_valid": str(common.index.min().date()),
                "evaluation_last_valid": str(common.index.max().date()),
                "common_days": len(common),
                "water_years": len(groups),
                "low_threshold_m3s_from_calibration": low,
                "high_threshold_m3s_from_calibration": high,
            },
            indent=2,
        )
    )
    colors = {args.candidate: "#007c91", "existing_ensemble": "#df8b22"}
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), constrained_layout=True)
    selected_year = 2017
    frame = common.loc[f"{selected_year - 1}-10-01" : f"{selected_year}-09-30"]
    axes[0].plot(frame.index, frame.observed, color="#202633", lw=1, label="Observed")
    for col in columns:
        axes[0].plot(frame.index, frame[col], color=colors[col], lw=1.4, label=col.replace("_", " "))
    axes[0].set(title="WY2017: daily flow", ylabel="Discharge (m³/s)")
    axes[0].legend(frameon=False, ncol=3)
    for col in columns:
        a = annual[annual.model == col]
        axes[1].plot(a.WY, a.KGE, "o-", color=colors[col], label=col)
    axes[1].axhline(0, color="#999999", lw=0.7)
    axes[1].set(title="Skill by water year (WY2021 is partial)", ylabel="KGE", xlabel="Water year")
    for col in columns:
        monthly = (common[col] - common.observed).groupby(common.index.month).mean()
        axes[2].plot(monthly.index, monthly, "o-", color=colors[col])
    axes[2].axhline(0, color="#999999", lw=0.7)
    axes[2].set(title="Seasonal bias across the comparison period", xlabel="Month", ylabel="Bias (m³/s)")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.2)
    title = "Five-family ensemble" if args.candidate == "five_family_ensemble" else "Frozen response model"
    fig.suptitle(f"Sog at Ásgarður: {title.lower()} versus existing ensemble", fontsize=14)
    fig.savefig(out / "comparison.png", dpi=160)
    plt.close(fig)
    print(pd.DataFrame(rows).to_string(index=False))
    print(json.dumps(intervals, indent=2))


if __name__ == "__main__":
    main()
