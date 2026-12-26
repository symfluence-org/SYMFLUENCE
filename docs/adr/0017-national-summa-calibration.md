# 0017 National SUMMA calibration (Iceland, landslíkan, paradigm 1)

**Date:** 2026-12-20 · **Status: Accepted** (calibrated, full national run 1992–2025 scored) ·
Follows ADR 0015 (open item 3). Code: `models/summa/national_calibration.py`; scoring:
`SYMFLUENCE_data/domain_landslikan/calibration/summa_v2/score_summa_cal1.py`, `scores_summa_cal1.csv`.

## Context

The first national SUMMA run (`summa_v1`, ADR 0015) used the Tungnaá glacier calibration as uniform priors
everywhere. On LamaH-Ice it reached a median mixed score ((KGE + log-KGE)/2) of 0.39 in WY2010–2024, against
0.58 for HYPE + MODFLOW 6 (`national_v3`, ADR 0014). It was good on glacier rivers, poor on direct-runoff rivers
and overestimated glacier runoff by about 20 %. A whole-country evaluation costs ~300 CPU-h per five years, too much
to calibrate directly.

## Decision

**Calibrate uniform parameters on a gauge sub-model, then rerun the whole country with them.**

- Sub-model: the GRUs upstream of HYPE's calibration gauges (ADR 0013 `cal` set) with a cost of at most 250
  (land HRUs + 4 × ice HRUs). That gives 41 gauges (21 direct-runoff, 11 spring-fed, 9 glacier), 850 units and
  1,482 HRUs (355 ice). It is cut out of the national settings and the `summa_v1` state on 1 Oct 2006, with its own
  forcing. SUMMA GRUs are independent columns, so the sub-model reproduces the national run on those GRUs exactly.
  Its runoff is routed with dRoute on the whole fabric.
- Window: WY2008–2011, with WY2007 as spin-up.
- Objective: the mean over the three regimes of the regime's median mixed score at its calibration gauges. Each
  regime counts equally, whatever its number of gauges.
- Search: sequential DDS (Tolson & Shoemaker 2007) over 14 uniform parameters in [0, 1], in log space where the
  range spans decades, starting from the Tungnaá priors. 100 evaluations took about 4 h each on 22 cores, between
  28 Nov and 13 Dec 2026.
- Best: evaluation 87, score **0.605** (prior 0.460). By regime: glacier 0.740, spring-fed 0.577, direct-runoff 0.498.

| parameter | prior | calibrated |
|---|---|---|
| k_soil (m/s) | 3.85e-3 | 1.38e-4 |
| theta_sat | 0.461 | 0.489 |
| aquiferBaseflowRate (m/s) | 2.59e-8 | 9.46e-9 |
| aquiferBaseflowExp | 1.06 | 1.33 |
| aquiferScaleFactor | 0.99 | 0.689 |
| qSurfScale | 1.89 | 1.24 |
| albedoMax | 0.717 | 0.724 |
| albedoMinSpring | 0.459 | 0.406 |
| albedoDecayRate (s) | 2.46e5 | 4.22e6 |
| tempCritRain (K) | 272.54 | 272.36 |
| frozenPrecipMultip | 1.08 | 1.29 |
| glacierTempReduction (K) | 1.70 | 2.89 |
| routingGammaShape | 2.96 | 4.55 |
| routingGammaScale (s) | 41,513 | 23,112 |

**Full national run `summa_cal1`.** WY1992–2025, initialised from the end state of the WY1992–1996 spin-up, with
the same chunking and runner as `summa_v1` (`national_remote.py`, 5-year chunks, 10 ice + 13 land blocks).

- Run time: 14 Dec 09:32 to 18 Dec 21:01 2026.
- Routing: dRoute from `/Users/darri/repos/dRoute` (python + `build/python` core). The wheel in the SYMFLUENCE venv
  lacks `load_hydrofabric` and `LAKE_LEVEL_POOL`. Mass-balance residual 6e-6. Total routed input 5.31e12 m³
  (`summa_v1`: 5.77e12, −8 %).

## Results (daily, LamaH-Ice, 70 gauges, `score_summa_cal1.py`)

`scal` = the 41 SUMMA calibration gauges; `held_out` = the other 29. Not every gauge has three years of data in
every window.

Median mixed score:

| window | set | national_v3 | summa_v1 | summa_cal1 | n |
|---|---|---|---|---|---|
| WY2008–2011 (cal) | all | 0.58 | 0.38 | 0.52 | 56 |
| WY1996–2009 | all | 0.58 | 0.41 | 0.51 | 60 |
| WY2010–2024 | all | 0.58 | 0.39 | **0.52** | 61 |
| WY2010–2024 | scal | 0.58 | 0.38 | 0.56 | 38 |
| WY2010–2024 | held_out | 0.58 | 0.41 | **0.45** | 23 |

WY2010–2024 by regime (median mixed; `held_out` / `scal`):

| regime | national_v3 | summa_v1 | summa_cal1 |
|---|---|---|---|
| glacier | 0.54 / 0.61 | 0.21 / 0.65 | 0.47 / **0.69** |
| direct-runoff | 0.58 / 0.59 | 0.39 / 0.26 | 0.49 / 0.51 |
| spring-fed | 0.41 / 0.58 | **0.50** / 0.45 | 0.39 / 0.52 |

Median bias (sim/obs) in WY2010–2024: glacier 1.19 → **0.96** (`national_v3` 1.07); direct-runoff 0.91 → 1.00;
spring-fed 1.00 → 1.10.

Against `summa_v1` in WY2010–2024 (mixed better or worse by more than 0.02): 26 better / 10 worse of 38 `scal`
gauges, and **15 better / 7 worse of 23 held-out gauges**. Against `national_v3`: 11 / 20 and 4 / 15. The
calibration years and the two independent windows agree to within 0.01, so the gain is not tied to WY2008–2011.

- **Gains:** direct-runoff rivers (median KGE 0.33 → 0.58), glacier volume (the bias is gone) and held-out glacier
  rivers (0.21 → 0.47). Examples: Jökulsá á Fjöllum at Upptyppingar −0.94 → −0.29, Kringilsá 0.15 → 0.66, Austari-Jökulsá
  at Austurbugur 0.39 → 0.79, Smyrlabjargaá −1.90 → −0.89.
- **Losses:** spring-fed rivers. Median KGE is 0.43 → 0.32, although log-KGE improves (0.49 → 0.63). The losses are
  concentrated in lava and lake-outlet rivers already poor in every model: Laxá at Helluvað −1.25 → −4.26, Svartá
  −1.27 → −4.19 (`national_v3` −2.49 and −2.41), Ytri-Rangá −0.22 → −1.87, Tjaldkvísl, Brúará, Seyðisá.
  Jökulsá í Fljótsdal (Eyjabakkafoss) drops to bias 0.65.
- **Trade-off:** with one uniform parameter set, the direct-runoff gains (k_soil 28× lower, so more quick flow)
  come at the cost of the groundwater-fed rivers. HYPE + MODFLOW 6 represents those with an aquifer of its own
  (ADR 0013–0014).

## Incidents in the full run

- **GRU 7978** (block index 577; small low glacier, 740–1050 m, ≈ 17 km² ice) stalled in early August 2001: SUMMA
  kept using 100 % CPU without advancing. It stalled whatever the parameters were (priors, `glacierTempReduction`
  capped at 2.0 or 2.4) and also after a restart on 5 Aug 2001. It ran through from the `summa_v1` state of the
  same GRU. So the trigger is the state this GRU had built up under the calibrated parameters, not the
  parameters themselves.
- Workaround (`run/code/fix_ice_cal1_1997b.py` on the server): GRU 7978 ran WY1997–2000 normally, then WY2001 from
  its `summa_v1` 2001-10-01 state (all other GRUs unchanged). The other GRUs of the stalled block reran in
  sub-blocks.
- Effect: one 43 km² unit for one water year. Its WY2001 runoff and later state are not from a pure calibrated
  history. The stalled outputs are kept in `simulations/summa_cal1/debug_ice2001/`.
- No other chunk stalled. The WY2016 → 2017 ice restart, which needed a manual enthalpy fix in `summa_v1`, started
  cleanly.
- **Firn accumulation** (both runs; structural): the glacier branch never converts old snow to glacier ice, so snow
  piles up without limit in the upper accumulation bands. For example, the summit band of GRU 7977 on Vatnajökull
  had 62 m w.e. by 2001 and 156 m w.e. by 2025 in `summa_v1`. The calibrated `frozenPrecipMultip` (1.29) adds to
  it, and leaves deep snow on low glacier bands (17.6 m w.e. at 900 m in GRU 7977). Runoff is not affected while the
  pack sits in the accumulation zone, but glacier geometry and mass balance are not physical over decades, and
  deep packs on low bands make the solver stiff. This is the likely root of the GRU 7978 stall and of the slow
  ice blocks: the ice chunk WY1997–2001 took 6–16 h per block against 5 h in WY1992–1996.

## Glacier mass balance (checked 2026-12-20)

Annual specific mass balance of the national run's glacier domains (change of SWE + glacier ice, area-weighted, by
ice cap; `national_calibration.glacier_mb`), WY2008–2011, against VÍ's (`calibration/glacier_mb_vi.json`):

| | Vatnajökull 2008 / 2009 / 2010 / 2011 | RMSE, 3 ice caps × 4 years |
|---|---|---|
| VÍ | −0.63 / −0.28 / −2.01 / −0.02 | |
| `summa_v1` | −2.16 / −1.52 / −2.44 / −0.46 | 0.73 m w.e. |
| `summa_cal1` | +0.52 / +0.61 / −0.05 / +1.67 | **2.47 m w.e.** |

The calibration removed the glacier runoff excess (bias 1.19 → 0.96) by **storing mass on the ice caps**. The
higher snowfall multiplier and the lower melt (`glacierTempReduction`, albedo) gave positive balances of +0.5 to
+1.9 m w.e. a year where VÍ measured losses (Hofsjökull and Langjökull likewise). The discharge fit at glacier gauges
is real, but for the wrong reason. Over a few forecast days this does not matter; over decades it does, and it feeds
the firn accumulation above. Round 2 adds the mass balance to the objective.

## Consequences

- **Verdict:** for discharge, calibration makes national SUMMA a credible second paradigm: median 0.52 against 0.39, 0.45 on
  held-out gauges, and glacier rivers on par with or better than HYPE + MODFLOW 6 (median KGE 0.65 against 0.65;
  calibration gauges 0.69 against 0.61). It does not replace HYPE + MODFLOW 6: spring-fed and lava rivers stay
  HYPE's, and overall SUMMA is 0.06 behind. Its glacier mass balance is wrong (above), so `summa_cal1` is a
  discharge model, not a glacier-change model.
- **Forecast:** `summa_cal1` parameters are better than the Tungnaá priors on every regime except held-out
  spring-fed rivers. Adopting them in the live forecast's SUMMA (`~/landslikan_models/run/domain_landslikan`) is a
  separate change (approved 2026-12-20). It needs a restart state from `summa_cal1` (the merged
  `restart_*_WY2022-2025.nc`), advanced to the forecast's first day on the seed forcing of
  `docs/SUMMA_FORECAST.md` (Water.Landslikan_forecast).
- **Next, if SUMMA is pursued:**
  1. Parameters by regime or geology (`lava_frac`, regime classes) instead of one uniform set, to stop trading
     direct-runoff against spring-fed rivers.
  2. Firn densification or a cap on perennial snow converting to glacier ice in the glacier branch, before any
     multi-decade glacier-change claim.
  3. A VÍ glacier mass-balance term in the objective (ADR 0015 open item 3; `calibration/glacier_mb_vi.json`),
     since the 0.96 glacier bias is a discharge fit only.

## Round 2 (prepared 2026-12-20, `feat/summa-calibration-round2`)

- **Parameters (`--param-set r2`, 20):** the six soil and aquifer parameters (`k_soil`, `theta_sat`,
  `aquiferBaseflow*`, `aquiferScaleFactor`, `qSurfScale`) take one value on lava HRUs and another elsewhere. A lava
  HRU is one whose unit is at least 30 % Holocene lava (`calibration/national_v2/lava_frac.csv`); that is 17 % of
  the land area. The snow, glacier and routing parameters stay uniform.
- **Objective:** flow score − 0.1 × RMSE (m w.e.) of the sub-model's annual glacier mass balance per VÍ ice cap,
  WY2008–2011. Weighting: `summa_cal1`'s 2.47 costs 0.25, `summa_v1`'s 0.73 costs 0.07.
- **Start:** round 1's best (class parameters from their uniform value). Initial state: `summa_cal1` on
  1 Oct 2006 (`restart_*_WY2002-2006.nc`), not `summa_v1`.
- **Robustness:** `--timeout-h` kills a SUMMA block that runs longer and scores the evaluation as failed, instead
  of hanging the search on a stalled GRU (`national_run.run_chunk(timeout_s=)`). Time in which the blocks are
  stopped for a forecast cycle does not count.
- **Resuming:** `calibrate` continues `<sub_domain>/calib/history.jsonl` only if it is the same search. Parameters,
  bounds, `--mb-weight`, window and the checksums of the input files are kept in `calib/setup.json`; a difference
  is an error that names it. `--n-iter`, `--seed` and `--x0` may change. Move round 1's `calib/` away (e.g. to
  `calib_r1/`) before starting round 2 in the same sub-domain. A history without `setup.json` is checked by what
  its entries show, with a warning about the rest.
- `--mb-weight` without a VÍ balance for any ice cap and scored year of the sub-model is an error at the start.
- **Code on the server:** `national.py`, `national_run.py`, `national_calibration.py` and `national_scores.py` (new: KGE,
  log-KGE, LamaH-Ice reader and upstream sets, shared with the HYPE and MODFLOW 6 calibrations) in one directory;
  symfluence is not needed there. In the package they import as `symfluence.models.summa.national*`.
