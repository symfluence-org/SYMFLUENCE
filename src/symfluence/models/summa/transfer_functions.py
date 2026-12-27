# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""Transfer functions: SUMMA HRU parameters from mapped attributes and a few global coefficients (ADR 0019).

Round 3 of the national SUMMA calibration changes coefficients γ, never HRU values (multiscale parameter
regionalisation, Samaniego et al. 2010). Inputs per HRU are `hrus.csv` joined with `hru_attributes.csv`
(`hru_attributes.py`). Every coefficient has a physical range and a written rationale (COEFFS). Its default
reproduces round 2's best (ADR 0017, it 7) where a round-2 parameter exists, so a benchmark of the defaults isolates
what the new structure changes.

Soil water: Saxton & Rawls (2006) pedotransfer equations on SoilGrids texture and organic matter, for the 0-100 cm
layer. Porosity is taken from bulk density instead. Icelandic andosols (Arnalds 2015) have bulk densities of
0.4-1.0 g/cm3 and organic matter far beyond the PTF's 8 % range, and porosity = 1 - BD / particle density is direct
there. The retention points (field capacity, wilting) follow the PTF scaled by `ret_scale`. The SUMMA ordering
theta_res < critSoilWilting < critSoilTranspire < fieldCapacity < theta_sat is enforced by construction (`soil`).
That removes the start-up failures of rounds 1-2. All soil parameters are written, so none come from the
Noah-MP soil table.

Groundwater and surface runoff: log-linear in the HRU's hydrogeological class fractions (NÍ 1:600k grouped by age:
Holocene lava, Upper Pleistocene lava, hyaloclastite, Plio-Pleistocene and Tertiary basalt, acid/intrusive,
sediments), plus wetland fraction and imperviousness for `qSurfScale`. SUMMA's infiltrating area is
1 - exp(-qSurfScale (1 - fracCap)), so a larger value means less surface runoff.

Snow: uniform, with an elevation gradient on `frozenPrecipMultip` (undercatch and orographic error in CARRA).
Glacier: `glacierTempReduction` and a precipitation factor per ice cap (rounds 1-2 could only trade
Hofsjökull against Vatnajökull).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

ROCK = ('holo_lava', 'up_lava', 'hyalo', 'plio_pleist', 'tertiary', 'acid_intr', 'sediment')
# ice caps by HRU centroid (lat, lat, lon, lon), first match wins; others -> 'other'
ICE_CAPS = {'Hofsjokull': (64.65, 65.00, -19.30, -18.45), 'Langjokull': (64.40, 64.90, -20.70, -19.60),
            'Myrdalsjokull': (63.50, 63.80, -19.80, -18.70), 'Vatnajokull': (63.90, 64.90, -19.10, -15.10)}
CAPS = tuple(ICE_CAPS) + ('other',)


@dataclass
class Coef:
    default: float
    lo: float
    hi: float
    log: bool = False
    why: str = ''

    def value(self, u: float) -> float:
        if self.log:
            return float(np.exp(np.log(self.lo) + u * (np.log(self.hi) - np.log(self.lo))))
        return float(self.lo + u * (self.hi - self.lo))

    def unit(self, v: float) -> float:
        v = min(max(v, self.lo), self.hi)
        if self.log:
            return float((np.log(v) - np.log(self.lo)) / (np.log(self.hi) - np.log(self.lo)))
        return float((v - self.lo) / (self.hi - self.lo))


def _rock(prefix: str, defaults: dict, lo: float, hi: float, why: str) -> dict:
    return {f'{prefix}_{c}': Coef(defaults[c], lo, hi, why=why) for c in ROCK}


R2_LAVA, R2_OTHER = ('holo_lava',), tuple(c for c in ROCK if c != 'holo_lava')
COEFFS: dict[str, Coef] = {
    # --- soil water
    'ks_mult': Coef(5.6, 0.5, 500.0, log=True,
                    why='saturated conductivity / Saxton-Rawls matrix Ks; Icelandic andosols drain through '
                        'macropores and tephra layers, field Ks above the PTF (default: round 2 best median, 5.6x)'),
    'ret_scale': Coef(1.0, 0.7, 1.6,
                      why='andic soils hold more water at field capacity and wilting than the PTF predicts '
                          '(allophane; Arnalds 2015)'),
    'transp_frac': Coef(0.6, 0.3, 0.9, why='critSoilTranspire = wilting + f (field capacity - wilting)'),
    'por_scale': Coef(1.0, 0.85, 1.1, why='porosity / (1 - BD/particle density): entrapped air, stones'),
    'vgn_n': Coef(1.5, 1.2, 4.0, why='van Genuchten n, uniform (default: the SUMMA default used in rounds 1-2; the '
                                     'PTF value ~1.2 is a hypothesis to test)'),
    'vgn_alpha': Coef(-0.84, -1.0, -0.01, why='van Genuchten alpha [1/m], uniform (SUMMA default, rounds 1-2)'),
    # --- groundwater (log10 of the class's aquiferBaseflowRate [m/s]; aquiferScaleFactor [m])
    **_rock('aqrate', {c: (np.log10(1.517e-8) if c in R2_LAVA else np.log10(5.512e-9)) for c in ROCK}, -10.0, -5.0,
            'log10 aquiferBaseflowRate by rock class; expected order by age: young porous basalt drains a large '
            'store steadily, Tertiary basalt is near-impermeable except fractures'),
    **_rock('aqscale', {c: (0.59 if c in R2_LAVA else 0.92) for c in ROCK}, 0.1, 3.0,
            'aquiferScaleFactor [m] by rock class: baseflow = rate (storage / scale)^exp, so the storage at which '
            'baseflow equals the rate'),
    **_rock('aqexp', {c: (1.251 if c in R2_LAVA else 2.474) for c in ROCK}, 1.0, 5.0,
            'aquiferBaseflowExp by rock class: recession nonlinearity; steady spring flow from young lava '
            'suggests near-linear (low) values'),
    # --- surface runoff (log10 qSurfScale = class value - wet * wet_frac - imp * imperv)
    **_rock('qs', {c: (np.log10(2.417) if c in R2_LAVA else np.log10(1.243)) for c in ROCK}, 0.0, 2.0,
            'log10 qSurfScale by rock class; larger = more infiltration (lavas high)'),
    # --- HRUs without mapped rock (> 95 % glacier or water): own class, R2 'other' defaults. Before ledger it03
    # they took the GRU mean of their neighbours (else Tertiary), so a rock-class change leaked into glacier beds.
    'aqrate_subglac': Coef(np.log10(5.512e-9), -10.0, -5.0, why='log10 aquiferBaseflowRate under ice/water'),
    'aqscale_subglac': Coef(0.92, 0.1, 3.0, why='aquiferScaleFactor [m] under ice/water'),
    'aqexp_subglac': Coef(2.474, 1.0, 5.0, why='aquiferBaseflowExp under ice/water'),
    'qs_subglac': Coef(np.log10(1.243), 0.0, 2.0, why='log10 qSurfScale under ice/water'),
    # --- regolith covariate on dense bedrock (ledger it04): on Plio-Pleistocene and Tertiary basalt the "aquifer"
    # is mostly the soil/regolith interflow store; sandy tephra-rich andosols drain it faster.
    'aqscale_sand': Coef(0.0, -0.5, 0.5, why='log10 change of aquiferScaleFactor per +10 % topsoil sand above 55 %, '
                                             'weighted by the dense-bedrock (Plio-Pleistocene + Tertiary) fraction'),
    'qs_wet': Coef(0.0, 0.0, 1.5, why='saturated wetlands generate saturation-excess runoff: reduces qSurfScale'),
    'qs_imp': Coef(1.0, 0.0, 2.0, why='impervious fraction: reduces qSurfScale (per unit fraction, log10)'),
    'f_impede': Coef(2.0, 0.0, 10.0, why='soil ice impedance: K x 10^(-f_impede theta_ice) on internal and bottom '
                                         'drainage (SUMMA default 2; 0 = no impedance, not range-checked by SUMMA); '
                                         'andosols freeze as porous frost (ledger it04). The frozen-area surface runoff '
                                         'path (soilIceScale/soilIceCV) is disabled in this build: scalarFrozenArea = 0 '
                                         '(soilLiqFlux.f90), so f_impede is the only frozen-soil lever'),
    # --- evaporation (ADR 0019 A2; needs the summa-glacier-et build, patches/soil_resist_slope.patch)
    'soil_resist_slope': Coef(4.225, 2.0, 10.0, why='slope b of the Sellers (1992) bare-soil resistance '
                              'exp(8.25 - b soilEvapFactor) (vegNrgFlux.f90): 4.225 Sellers (hard-coded upstream), '
                              '6.0 Niu et al.; higher = lower resistance on wet soil = more ground evaporation. '
                              'Written to trialParams only when it differs from 4.225'),
    # --- snow
    'albedoMax': Coef(0.7127, 0.70, 0.90, why='fresh snow albedo; MODIS checks'),
    'albedoMinSpring': Coef(0.4065, 0.30, 0.70, why='minimum melt-season snow albedo; MODIS checks'),
    'albedoDecayRate': Coef(1.242e6, 1e5, 5e6, log=True, why='snow albedo decay [s]'),
    'tempCritRain': Coef(272.2, 272.16, 274.16, why='rain/snow threshold on WET-BULB temperature [K], mixed over +-tempRangeTimestep/2; rain only above it, so HIGHER = MORE SNOW (derivforce.f90)'),
    'fpm0': Coef(1.342, 0.7, 1.8, why='frozenPrecipMultip at 500 m: CARRA snowfall undercatch/bias'),
    'fpm_z': Coef(0.0, -0.3, 0.5, why='frozenPrecipMultip gradient per km above 500 m (orographic error)'),
    'rain_mult': Coef(1.0, 0.8, 1.5, why='liquid-precipitation factor (CARRA rain bias; ledger it05). Applied by scaling '
                      'pptrate in the forcing and dividing frozenPrecipMultip by it, so snowfall is unchanged '
                      '(derivforce.f90: rainfall = fracrain pptrate, snowfall = (1 - fracrain) pptrate fpm)'),
    # --- glacier, per ice cap
    **{f'gtr_{c}': Coef(2.374, 0.0, 4.0, why='glacierTempReduction [K] on the ice cap (katabatic cooling)')
       for c in CAPS},
    **{f'gpm_{c}': Coef(1.0, 0.5, 2.0, why='snowfall factor on the ice cap relative to fpm (CARRA precipitation '
                                           'over the cap): separates accumulation from melt. Upper bound 2.0 '
                                           '(was 1.5; ledger it02): reanalysis precipitation on the southern '
                                           'Vatnajokull outlets is known to be too low, and fpm0 now carries less')
       for c in CAPS},
    # --- routing
    'routingGammaShape': Coef(4.617, 2.0, 5.0, why='hillslope routing gamma shape'),
    'routingGammaScale': Coef(2.059e4, 1e3, 1e5, log=True, why='hillslope routing gamma scale [s]'),
}

# soft constraints (written in the ledger if violated): (larger, smaller) coefficient pairs
ORDER = [(f'qs_{a}', f'qs_{b}') for a, b in
         (('holo_lava', 'plio_pleist'), ('up_lava', 'tertiary'), ('plio_pleist', 'tertiary'))] + \
        [(f'aqexp_{b}', f'aqexp_{a}') for a, b in (('holo_lava', 'tertiary'), ('up_lava', 'tertiary'))]
# SUMMA bounds (localParamInfo) the outputs are clipped to
BOUNDS = {'theta_sat': (0.25, 0.85), 'theta_res': (0.001, 0.08), 'vGn_n': (1.2, 4.0), 'vGn_alpha': (-1.0, -0.01),
          'k_soil': (1e-7, 1e-2), 'qSurfScale': (1.0, 100.0), 'aquiferBaseflowRate': (1e-10, 1e-4),
          'aquiferScaleFactor': (0.1, 3.0), 'frozenPrecipMultip': (0.5, 2.5)}
MARGIN = 0.01


def defaults() -> dict:
    return {k: c.default for k, c in COEFFS.items()}


def ice_cap(lat: float, lon: float) -> str:
    for name, (a, b, c, d) in ICE_CAPS.items():
        if a <= lat <= b and c <= lon <= d:
            return name
    return 'other'


def saxton_rawls(sand, clay, om):
    """Saxton & Rawls (2006): fractions sand, clay [0-1], organic matter [%] (capped at 8 %, the fit range).
    Returns theta_33 (field capacity), theta_1500 (wilting), theta_s, B, Ks [m/s], psi_e [kPa]."""
    S, C, OM = np.asarray(sand), np.asarray(clay), np.minimum(np.asarray(om), 8.0)
    t1500t = -0.024 * S + 0.487 * C + 0.006 * OM + 0.005 * S * OM - 0.013 * C * OM + 0.068 * S * C + 0.031
    t1500 = t1500t + (0.14 * t1500t - 0.02)
    t33t = -0.251 * S + 0.195 * C + 0.011 * OM + 0.006 * S * OM - 0.027 * C * OM + 0.452 * S * C + 0.299
    t33 = t33t + (1.283 * t33t ** 2 - 0.374 * t33t - 0.015)
    ts33t = 0.278 * S + 0.034 * C + 0.022 * OM - 0.018 * S * OM - 0.027 * C * OM - 0.584 * S * C + 0.078
    ts33 = ts33t + (0.636 * ts33t - 0.107)
    ts = t33 + ts33 - 0.097 * S + 0.043
    B = (np.log(1500) - np.log(33)) / (np.log(t33) - np.log(t1500))
    lam = 1 / B
    ks = 1930 * np.maximum(ts - t33, 1e-4) ** (3 - lam) / 3.6e6          # mm/h -> m/s
    psiet = -21.67 * S - 27.93 * C - 81.97 * ts33 + 71.12 * S * ts33 + 8.29 * C * ts33 + 14.05 * S * C + 27.16
    psie = np.maximum(psiet + (0.02 * psiet ** 2 - 0.113 * psiet - 0.70), 0.1)
    return dict(t33=t33, t1500=t1500, ts=ts, B=B, ks=ks, psie=psie)


def soil(a: pd.DataFrame, g: dict) -> pd.DataFrame:
    """SUMMA soil water parameters per HRU; NaN attributes (ice, water, gaps) take the median HRU's soil."""
    sand = (a.sand_top.fillna(a.sand_top.median()) / 100).clip(0.02, 0.95)
    clay = (a.clay_top.fillna(a.clay_top.median()) / 100).clip(0.01, 0.6)
    oc = a.soc_top.fillna(a.soc_top.median()).clip(0, 40)
    bd = a.bdod_top.fillna(a.bdod_top.median()).clip(0.3, 1.8)
    om = 1.724 * oc                                                   # organic matter [%]
    sr = saxton_rawls(sand.to_numpy(), clay.to_numpy(), om.to_numpy())
    rho_s = 1 / ((1 - om / 100) / 2.65 + (om / 100) / 1.40)          # particle density of the mineral-organic mix
    lo, hi = BOUNDS['theta_sat']
    ts = np.clip(g['por_scale'] * (1 - bd / rho_s), lo, hi).to_numpy()
    fc = np.clip(g['ret_scale'] * sr['t33'], 0.05, ts - 2 * MARGIN)
    wp = np.clip(g['ret_scale'] * sr['t1500'], 0.02, fc - 2 * MARGIN)
    tr = wp + g['transp_frac'] * (fc - wp)
    res = np.clip(0.5 * wp, *BOUNDS['theta_res'])
    res = np.minimum(res, wp - MARGIN)
    n = np.full(len(a), np.clip(g['vgn_n'], *BOUNDS['vGn_n']))
    alpha = np.full(len(a), np.clip(g['vgn_alpha'], *BOUNDS['vGn_alpha']))   # 1/m, SUMMA's sign convention
    ks = np.clip(g['ks_mult'] * sr['ks'], *BOUNDS['k_soil'])
    return pd.DataFrame({'theta_sat': ts, 'fieldCapacity': fc, 'critSoilTranspire': tr, 'critSoilWilting': wp,
                         'theta_res': res, 'vGn_n': n, 'vGn_alpha': alpha, 'k_soil': ks}, index=a.index)


def rock_mix(a: pd.DataFrame, g: dict, prefix: str) -> np.ndarray:
    """Rock-class-fraction weighted mean of the class coefficients; HRUs without rock (> 95 % ice or water) take
    the `<prefix>_subglac` coefficient (ledger it03; before: the GRU mean, which leaked rock changes into glacier
    beds)."""
    f = a[[f'geo_{c}' for c in ROCK]].fillna(0).to_numpy()
    tot = f.sum(1)
    v = np.array([g[f'{prefix}_{c}'] for c in ROCK])
    mix = np.where(tot > 0.05, (f * v).sum(1) / np.where(tot > 0, tot, 1), np.nan)
    s = pd.Series(mix, index=a.index)
    return s.fillna(g[f'{prefix}_subglac']).to_numpy()


def parameters(a: pd.DataFrame, g: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """HRU and GRU parameter tables from attributes `a` (hrus.csv + hru_attributes.csv) and coefficients g."""
    g = {**defaults(), **(g or {})}
    out = soil(a, g)
    out['aquiferBaseflowRate'] = np.clip(10 ** rock_mix(a, g, 'aqrate'), *BOUNDS['aquiferBaseflowRate'])
    dense = (a.get('geo_plio_pleist', 0) * 1.0 + a.get('geo_tertiary', 0) * 1.0)
    dense = pd.Series(dense, index=a.index).fillna(0).to_numpy()
    sand = pd.Series(a['sand_top'] if 'sand_top' in a else np.nan, index=a.index).fillna(55.0).to_numpy()
    out['aquiferScaleFactor'] = np.clip(rock_mix(a, g, 'aqscale') * 10 ** (g['aqscale_sand'] * dense * (sand - 55) / 10),
                                        *BOUNDS['aquiferScaleFactor'])
    out['aquiferBaseflowExp'] = rock_mix(a, g, 'aqexp')
    lqs = rock_mix(a, g, 'qs') - g['qs_wet'] * a.wet_frac.fillna(0).to_numpy() \
        - g['qs_imp'] * a.imperv.fillna(0).to_numpy() / 100
    out['qSurfScale'] = np.clip(10 ** lqs, *BOUNDS['qSurfScale'])
    for k in ('albedoMax', 'albedoMinSpring', 'albedoDecayRate', 'tempCritRain', 'f_impede'):
        out[k] = g[k]
    if g['soil_resist_slope'] != COEFFS['soil_resist_slope'].default:   # the standard build does not know it
        out['soilResistSlope'] = g['soil_resist_slope']
    cap =[ice_cap(la, lo) for la, lo in zip(a.latitude, a.longitude)]
    icef = (a.ice_km2 / a.area_km2).clip(0, 1).fillna(0).to_numpy()
    fpm = g['fpm0'] + g['fpm_z'] * (a.elevation.to_numpy() - 500) / 1000
    gpm = np.array([g[f'gpm_{c}'] for c in cap])
    # bounds apply to the effective snowfall factor; the forcing carries rain_mult (see national_r3.scaled_forcing)
    out['frozenPrecipMultip'] = np.clip(fpm * (1 + (gpm - 1) * icef), *BOUNDS['frozenPrecipMultip']) / g['rain_mult']
    out['glacierTempReduction'] = [g[f'gtr_{c}'] for c in cap]
    out['ice_cap'] = cap
    gru = pd.DataFrame({'gruId': a.gruId.drop_duplicates().to_numpy()})
    gru['routingGammaShape'], gru['routingGammaScale'] = g['routingGammaShape'], g['routingGammaScale']
    return out, gru


def check(p: pd.DataFrame, g: dict | None = None) -> list[str]:
    """Hard checks on the parameter table (SUMMA would refuse) and soft ones on coefficient order."""
    msg = []
    seq = ['theta_res', 'critSoilWilting', 'critSoilTranspire', 'fieldCapacity', 'theta_sat']
    for lo, hi in zip(seq, seq[1:]):
        bad = int((p[lo] >= p[hi]).sum())
        if bad:
            msg.append(f'HARD: {bad} HRUs with {lo} >= {hi}')
    for k in p.columns:
        if k != 'ice_cap' and not np.isfinite(p[k].to_numpy(float)).all():
            msg.append(f'HARD: non-finite {k}')
    g = {**defaults(), **(g or {})}
    msg += [f'SOFT: {a}={g[a]:.3g} < {b}={g[b]:.3g}' for a, b in ORDER if g[a] < g[b]]
    msg += [f'SOFT: {k}={g[k]:.3g} outside [{c.lo}, {c.hi}]' for k, c in COEFFS.items() if not c.lo <= g[k] <= c.hi]
    return msg


def coef_table() -> str:
    """Markdown table of the coefficients (for the ledger / ADR)."""
    lines = ['| coefficient | default | range | why |', '|---|---|---|---|']
    for k, c in COEFFS.items():
        lines.append(f'| `{k}` | {c.default:.4g} | {c.lo:g}–{c.hi:g}{" (log)" if c.log else ""} | {c.why} |')
    return '\n'.join(lines)
