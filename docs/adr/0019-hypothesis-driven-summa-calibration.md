# 0019 Hypothesis-driven SUMMA calibration with LLM reasoning (round 3)

**Date:** 2026-12-24 · **Status: Proposed** · Follows ADR 0017 (round 1, DDS) and its round-2 section (DDS with
lava classes and a glacier mass-balance term, running on the server since 2026-12-20).

## Context

Round 1 calibrated 14 uniform SUMMA parameters by DDS on a 41-gauge sub-model. It improved the national
mixed score from 0.39 to 0.52 (WY2010–2024). It also cut the glacier runoff bias, but did so by storing snow on the
ice caps: modelled mass balances are positive where observations are negative. Round 2 adds a lava/other soil split
and a mass-balance penalty. After 19 evaluations its best (it 7) shows the limits of a blind search over a fixed
structure:

- **Structural error that no parameter value can fix.** In it 7, Hofsjökull melts too little (2010: −1.70 vs
  −3.10 m w.e.) while Vatnajökull melts too much (2008: −1.83 vs −0.63). Every glacier parameter is uniform, so DDS
  can only trade one ice cap against the other.
- **Few parameters matter.** Over the first 18 runs, flow score correlates −0.90 with `qSurfScale@other`, and
  glacier RMSE correlates +0.78 with `glacierTempReduction`. Most other parameters show little signal, yet DDS
  spends evaluations on them.
- **Physically inconsistent proposals.** `theta_sat` below the soil table's `critSoilTranspire` (0.383) makes SUMMA
  refuse to start: 4 of 100 round-1 runs and 1 of 19 so far in round 2. Soil parameters are calibrated
  independently of each other and of the soil they describe.
- **One number hides the diagnosis.** DDS sees only a scalar score. The information that says *why* a run is
  worse is thrown away: which gauges, which season, high or low flows, recession or volume.
- **Compute is wasted.** Every evaluation reruns both the ice and land domains (~4.5 h + ~1 h). This happens even
  when only a soil parameter changed. And the ice run ends with hours of a single straggler block: the server's
  load average sits at 1.0 for the last few hours of every evaluation.

A hydrologist calibrating by hand works differently. They read the residuals, form a hypothesis ("spring-fed rivers
are too flashy because surface runoff on lava is too high"), change the parameters that hypothesis implicates,
predict what should happen and check. Expert reasoning of this kind is now available from a large language model
(LLM), with the patience to keep a complete, auditable record. This ADR designs a calibration around that loop,
built so the result can be defended as science and not only as a better score.

## Decision

**Calibrate by iterated, pre-registered hypotheses proposed by an LLM. Parameters come from physically constrained
transfer functions, runs are scored on many variables, and held-out data stay hidden from the reasoner.** Round 2
(DDS) keeps running to completion as the control.

### 1. Parameters through transfer functions, not free per-class values

Follow multiscale parameter regionalisation (MPR; Samaniego et al. 2010). HRU parameters are functions of mapped
attributes with a small set of global coefficients γ. The reasoner (and any optimiser) changes γ, never HRU values.
This guarantees spatial consistency and keeps the search space small. Constraints are built in by construction:

| Group | Parameters | Transfer function (initial form) | Attributes |
|---|---|---|---|
| Soil water | `theta_sat`, `fieldCapacity`, `critSoilTranspire`, `critSoilWilting`, `theta_res` | Pedotransfer (Saxton & Rawls 2006), with an andosol correction (low bulk density, high porosity: Arnalds 2015). The ordering `theta_res < wilting < transpire < FC < theta_sat` is enforced by construction, which removes the SUMMA start-up failures | sand, clay, organic carbon, bulk density (SoilGrids 250 m); Icelandic soil class |
| Soil conductivity | `k_soil`, `k_macropore` | log K = PTF(texture) + γ·geology class | as above, plus geology |
| Groundwater / aquifer | `aquiferBaseflowRate`, `aquiferBaseflowExp`, `aquiferScaleFactor` | log rate = γ₀ + γ_geo[class] + γ_s·slope; classes in order of age and permeability: Holocene lava > Upper Pleistocene basalt > older Plio-Pleistocene > Tertiary basalt > sediments | Icelandic geology map (the source of LamaH's `ghraun`, `gbnew`, `gbold` … fractions) |
| Surface runoff | `qSurfScale` | γ₀ + γ_w·wetness + γ_i·impervious + γ_geo[class] | HRL wetness and imperviousness (in `data/raw/rasters`), geology |
| Snow | `albedoMax`, `albedoMinSpring`, `albedoDecayRate`, `tempCritRain`, `frozenPrecipMultip` | uniform, plus an elevation gradient for `frozenPrecipMultip` (precipitation undercatch and orographic error) | elevation |
| Glacier | `glacierTempReduction`, glacier albedo, a glacier precipitation multiplier | **per ice cap** (Vatnajökull, Hofsjökull, Langjökull, Mýrdalsjökull, other) | ice-cap membership (`ICE_CAPS`) |
| Routing | `routingGammaShape`, `routingGammaScale` | γ·f(slope, length) | fabric |

Every coefficient has a physical prior range from the literature, written in a reviewed table before calibration
starts. A coefficient that leaves its range needs a written justification in the ledger (§3).

### 2. Multivariate evaluation and a diagnostic report

Each run produces a structured diagnostic report: a machine-readable JSON file plus a short markdown summary with
maps and plots. This report is what the reasoner reads, not a scalar.

| Variable | Data | Diagnoses |
|---|---|---|
| Discharge, 41 calibration gauges | LamaH-Ice | KGE split into its parts (bias β, variability α, correlation r), log-KGE, per regime and per season |
| Hydrological signatures | from discharge | baseflow index, recession constant, slope of the flow-duration curve, Q5/Q95, flow-centroid timing. These separate soil, groundwater and snow processes |
| Glacier mass balance | VÍ, per ice cap and year | glacier accumulation and melt; sign and magnitude by cap |
| Snow cover | MODIS fSCA, daily, per LamaH catchment (inside and outside glaciers) | snow parameters, independent of runoff |
| Glacier albedo | MODIS, daily, per LamaH catchment | glacier albedo parameters, directly |
| Evapotranspiration (weak check) | ERA5-Land / CARRA `total_et` (LamaH) | flags runs with implausible ET |

The objective stays comparable with round 2 for the head-to-head (§5): flow score − 0.1 × glacier RMSE. The other
variables guide the reasoning. They also form an extra Pareto check: a run that improves the objective but clearly
degrades snow cover or albedo is not accepted as best without a written argument.

### 3. The hypothesis loop

Each iteration:

1. **Read.** The reasoner reads the current best diagnostic report, the ledger and the belief table.
2. **Hypothesise.** It writes one to three hypotheses into the ledger *before running anything*. Each states:
   - the claimed deficiency and the mechanism;
   - the coefficients to change and why;
   - **quantitative predictions**: which gauges, signatures or caps should change, in which direction and roughly
     by how much;
   - a falsification criterion.
3. **Design the runs.** For each hypothesis, a small batch of runs (a test and a contrast, or a three-point sweep),
   using the cheapest model that tests it (§4). A critic subagent reviews the hypotheses and run design for
   leakage, confounding and physical plausibility before anything is submitted.
4. **Run and evaluate.** Then **verdict**: each prediction is scored as confirmed, partly confirmed or refuted
   against what happened. The belief table is updated with the parameter sensitivities and process conclusions.
5. **Adopt or reject.** The new best becomes the base for the next iteration only if it improves the objective
   *and* passes the Pareto check.

The ledger (`ledger.jsonl` plus a rendered notebook) records every hypothesis, prediction, run, verdict and the
reasoning text. The calibration can be audited and replayed. Prediction accuracy is itself a result: it measures
whether the reasoning is real or post-hoc.

**Endgame.** Once hypotheses stop giving gains, a short local DDS polish runs inside the final structure and
coefficient ranges (≤ 20 runs). The ledger then shows what the reasoning achieved and what the polish added.

### 4. Cheap, targeted runs

- **Ice and land run separately.** Glacier and snow-on-ice hypotheses rerun only the ice domain. Soil and
  groundwater hypotheses rerun only the land domain, and reuse cached output from the other domain for routing and
  scoring. A land-only run takes ~1 h instead of ~5.5 h.
- **Rebalance the blocks.** Split the ice GRUs into blocks by measured runtime, not by count, so no single block
  dominates. The target is ice wall time well under 2 h. This helps round 2 too, if restarted.
- **Probe sub-models.** Catchment-specific hypotheses (for example the spring-fed Laxá, Svartá and Ytri-Rangá) run
  only the GRUs upstream of the gauges concerned: minutes, not hours.
- **Screening window.** Two-year screening runs (WY2008–2009, with the WY2002–2006 spin-up state) for
  hypotheses where the direction of change is enough. Promising candidates are confirmed on the full window
  (WY2008–2011).

### 5. Guarding against overfitting by a capable reasoner

- **Held-out gauges stay hidden.** The 29 non-calibration gauges are never shown to the reasoner. Neither is the
  validation period (WY2012–2024). The diagnostic generator removes them, and the scorer for held-out data runs
  only at the end.
- **No per-gauge parameters.** Transfer-function coefficients act on attributes country-wide. A hypothesis cannot
  "fix" a single gauge except by a change that generalises.
- **Equal-budget comparison with DDS.** Round 2 (DDS, 120 evaluations) is the control. Round 3 counts compute in
  full-evaluation equivalents: CPU-hours, with a land-only run worth ~0.2 and a probe much less. Both are scored
  the same way on held-out gauges, the validation period, glacier mass balance and snow cover.
- **Replicability.** The ledger and frozen code let a second, independent reasoner session restart from any
  iteration. Stretch goal: run two reasoner sessions from the same start and compare where they converge.

### 6. Where it runs

- **Reasoning, diagnostics, routing and scoring: on the Mac.** dRoute already runs there (`~/repos/dRoute`
  build).
- **SUMMA runs on both machines.** The Mac has the same `summa-glacier` build as the server (commit b851c3df,
  `SYMFLUENCE_data/installs/summa-glacier/bin/summa.exe`).
  - **The Mac** (Apple M5, 10 cores, 24 GB RAM) takes P1 and the early hypothesis runs while round 2 occupies the
    server. It has fast single cores, which suits the straggler-dominated ice runs and the small probe models.
    Disk is the constraint, so runs keep daily output only and clean up after scoring.
  - **The server** (24 cores) joins through the existing `national_remote` driver (`done_*.json` polling, fetch,
    clean-up, pausing for forecast cycles) once round 2 finishes.

## Phases

| Phase | Work | Server cores |
|---|---|---|
| P0 (now, alongside round 2) | Attribute layers per HRU (SoilGrids, geology, wetness, impervious, ice cap). Transfer-function module with prior table and tests. Diagnostic report generator (signatures, MODIS fSCA/albedo, mass balance). Ledger tooling. Domain splitting, block rebalancing, probe sub-models | none |
| P1 | Benchmark the prior (transfer functions at default γ) and round-2's best through the diagnostics. Sensitivity screen of γ on probes | none (Mac) |
| P2 | Hypothesis loop, ~15–25 iterations | Mac first; the server joins after round 2 finishes (~mid-January) |
| P3 | Endgame polish; held-out and validation scoring; national rerun with the winner; write-up | full |

## Consequences

- More engineering up front: transfer functions, diagnostics, domain splitting. All of it is reusable for later
  models (the national HYPE and ParFlow-CLM calibrations could use the same loop).
- The calibrated parameters become maps with a physical rationale, not uniform values. That is better for
  ungauged prediction and much easier to defend.
- The result is a publishable comparison: LLM hypothesis-driven calibration against DDS at equal budget, with
  prediction accuracy reported as evidence of genuine reasoning.
- Risk: the transfer-function priors are worse than round 2's tuned uniform values at the start. That is
  acceptable, because P1 measures it and the loop starts from wherever the benchmark is best.

## Open questions

1. ~~Data downloads~~ Done 2026-12-24 (approved):
   - SoilGrids 2.0: sand, silt, clay, soc, bdod and cfvo at 6 depths, 79 MB, in `landslikan/data/raw/soilgrids`.
   - NÍ geology 1:600k: units, Holocene lavas and age classes from the NÍ WFS, in `landslikan/data/raw/geology`.
2. ~~Stop round 2 early?~~ No (decided 2026-12-24): it runs to completion as the DDS control.
3. Weighting of snow cover and albedo in the objective, versus using them only as Pareto checks (proposed: checks
   only, so the round-2 comparison stays like-for-like).

## Amendments

### A1 (2026-12-27): water-balance flags on calibration gauges

Iterations 4–6 kept losing on the same few gauges whose simulated volume is far too low (bias β 0.39–0.68), and
no model attribute explained it. The observed runoff ratio does: LamaH-Ice Q/P correlates −0.71 (Spearman) with β.
**Rule:** a non-glacier calibration gauge (glacier fraction < 0.05) with at least 3 years of filtered LamaH discharge
before WY2012, whose runoff ratio over WY≤2011 exceeds 1.4 against *both* RAV-II and ERA5-Land basin precipitation,
is flagged. Its observed runoff exceeds precipitation by more than 40 % in two independent reanalyses, so the
deficit is groundwater import or missing precipitation, which no transfer-function coefficient can close.
Flagged: 254, 538, 1098, 6492, 7268, 7400, 7956, 8692 (`flags.json` in the round-3 domain).

- A first version used LamaH's `water_balance.csv`, which averages full records into the hidden validation
  period. The critic caught this; the ratios were recomputed from daily data for WY≤2011 only. 1098 and 6492 sit
  at the threshold (1.405, 1.407) and are kept because the rule was fixed before the recompute.
- The headline objective is unchanged (all gauges), so round 3 stays comparable with round 2.
- Acceptance adds two conditions: the headline over unflagged gauges must not fall, and no flagged gauge may
  lose more than 0.15. The gauge counts (more up than down, no unflagged loss > 0.15) use unflagged gauges. So a
  run cannot pass on gains at flagged gauges: the rain multiplier's +0.024 headline is +0.001 unflagged.
- No hypothesis may target flagged gauges. Re-scoring iterations 4–6 under the rule changes no verdict.

### A2 (2026-12-27): soil-evaporation resistance as a coefficient

The Sellers (1992) bare-soil resistance `exp(8.25 − 4.225·f)` is hard-coded in `vegNrgFlux.f90`; the Niu
variant (slope 6.0) is a commented-out line. `patches/soil_resist_slope.patch` makes the slope a local parameter
`soilResistSlope` (default 4.225, so unset runs are unchanged). It is built as a separate executable,
`installs/summa-glacier-et` (the server-patched `-srv` source plus this patch), so the forecast and round-2 builds
are untouched. The transfer-function coefficient `soil_resist_slope` (range 2–10) writes the parameter only when
it differs from 4.225, and `national_r3.run` then switches to the `-et` build. Adopting a value would need the
same build on the server before the forecast or a national run could use it.
