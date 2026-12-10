"""Isolated native Raven/FUSE + native dRoute lake experiments for Sog.

prepare: snapshot common daily forcing, actual glacier fractions and basin groups.
smoke MODEL: execute calibration-period native model and check lake balance.
run MODEL: SYMFLUENCE DDS calibration followed by a frozen full-period replay.
MODEL is raven, fuse_power, or fuse_parallel. No statistical flow correction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import droute
import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from netCDF4 import Dataset, date2num

from symfluence.core.calibration.optimizers.algorithms.dds import DDSAlgorithm
from symfluence.core.modeling.mixins.pet_calculator import PETCalculatorMixin
from symfluence.core.modeling.model_ready.forcing_reader import forcing_timestep_seconds, open_canonical_forcing
from symfluence.models.raven import native as raven
from symfluence.models.raven.balance import check as raven_balance

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "output/sogid_groundwater"
CAMPAIGN = STUDY / "native_models_20261104"
DATA = ROOT.parent / "SYMFLUENCE_data"
SOURCE = DATA / "domain_SOG_EXT_SUMMA"
HRUS = SOURCE / "shapefiles/catchment/semidistributed/sog/SOG_EXT_SUMMA_HRUs_elevation.shp"
FUSE_BASE = DATA / "domain_Tungnaa_Mariufossar_FUSE_WY2013_2023/settings/FUSE"
FUSE_EXE = ROOT / "output/tungnaa_fuse_opt/native/bin/fuse.exe"
RAVEN_EXE = DATA / "installs/raven/bin/Raven"
CAL = ("1992-10-01", "2008-09-30")
EVAL = ("2008-10-01", "2024-09-30")
START, END = "1991-01-01", "2024-09-30"
LAKE_AREA, LAKE_VOLUME = 78.8e6, 2.8e9
# --target qin3/qin7: calibrate the pre-lake (natural) flow on LV computed inflow (qin_asgardur,
# lake + Úlfljótsvatn storage change added to Q Ásgarður), smoothed with a centred running mean.
QIN_TARGETS = STUDY / "rescore_qin_20261110/targets_qin_daily.csv"
NATURAL, SMOOTH = False, 1


def prep(q):
    """Simulated series as scored: centred running mean matching the target smoothing."""
    return q if SMOOTH == 1 else q.rolling(SMOOTH, center=True).mean()
LAKE_BOUNDS = {"LAKE_ACTIVE_DEPTH": (0.25, 15.0), "LAKE_EXP": (1.0, 4.0)}
FUSE_BOUNDS = {
    "RFERR_MLT": (0.8, 1.8),
    "MAXWATR_1": (25.0, 1500.0),
    "MAXWATR_2": (50.0, 10000.0),
    "FRACTEN": (0.02, 0.98),
    "RTFRAC1": (0.02, 0.98),
    "PERCRTE": (0.1, 1000.0),
    "PERCEXP": (1.0, 20.0),
    "BASERTE": (0.001, 1000.0),
    "QB_POWR": (1.0, 10.0),
    "LOGLAMB": (5.0, 10.0),
    "TISHAPE": (2.0, 5.0),
    "AXV_BEXP": (0.001, 3.0),
    "SAREAMAX": (0.001, 1.0),
    "TIMEDELAY": (0.05, 5.0),
    "MBASE": (0.0, 3.0),
    "MFMAX": (2.3, 12.0),
    "MFMIN": (0.4, 6.0),
    "PXTEMP": (-2.0, 3.0),
    "LAPSE": (-8.0, -3.0),
    "PERCFRAC": (0.02, 0.98),
    "FPRIMQB": (0.02, 0.98),
    "QBRATE_2A": (0.0001, 0.25),
    "QBRATE_2B": (0.0001, 0.25),
    "IFLWRTE": (0.01, 1000.0),
}
LOG_NAMES = {
    "MAXWATR_1",
    "MAXWATR_2",
    "PERCRTE",
    "BASERTE",
    "TIMEDELAY",
    "QBRATE_2A",
    "QBRATE_2B",
    "IFLWRTE",
    "SLOW_K",
    "FAST_K",
    "GLACIER_K",
    "LAKE_ACTIVE_DEPTH",
}


def metrics(sim, obs):
    pair = pd.concat([sim.rename("sim"), obs.rename("obs")], axis=1).dropna()
    if len(pair) < 365:
        raise ValueError("Insufficient overlapping observations")
    s, o = pair.sim.to_numpy(), pair.obs.to_numpy()
    r = np.corrcoef(s, o)[0, 1]
    a, b = s.std() / o.std(), s.mean() / o.mean()
    return dict(
        KGE=float(1 - np.sqrt((r - 1) ** 2 + (a - 1) ** 2 + (b - 1) ** 2)),
        r=float(r),
        alpha=float(a),
        beta=float(b),
        NSE=float(1 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2)),
        RMSE=float(np.sqrt(np.mean((s - o) ** 2))),
        days=len(pair),
    )


def route_lake(upstream, local, depth, exponent):
    """Existing native dRoute reservoir; local Sog flow joins below the lake."""
    up, loc = np.asarray(upstream, float), np.asarray(local, float)
    if up.shape != loc.shape or not np.isfinite(up + loc).all() or min(up.min(), loc.min()) < 0:
        raise ValueError("Invalid lake input")
    net = droute.Network()
    for jid in (0, 1):
        junction = droute.Junction()
        junction.id = jid
        junction.upstream_reach_ids = [] if jid == 0 else [0]
        net.add_junction(junction)
    reach = droute.Reach()
    reach.id, reach.upstream_junction_id, reach.downstream_junction_id = 0, 0, 1
    reach.length, reach.slope, reach.manning_n = 1000.0, 0.001, 0.035
    reach.is_lake, reach.lake_type = True, 0
    reach.lake_area, reach.storage_max = LAKE_AREA, LAKE_VOLUME
    reach.lake_s_dead = LAKE_VOLUME - LAKE_AREA * depth
    reach.lake_q_ref, reach.lake_exp = 500.0, exponent
    reach.lake_q_min, reach.lake_spill_coef = 0.0, 1.0
    net.add_reach(reach)
    net.build_topology()
    config = droute.RouterConfig()
    config.dt, config.num_substeps, config.enable_gradients = 86400.0, 24, False
    router = droute.MuskingumCungeRouter(net, config)
    ref = net.get_reach(0)
    ref.storage = ref.lake_s_dead + LAKE_AREA * depth * min(up[0] / 500.0, 1.0) ** (1 / exponent)
    initial = ref.storage
    q = np.empty(len(up))
    for i, qi in enumerate(up):
        router.set_lateral_inflow(0, float(qi))
        router.route_timestep()
        q[i] = router.get_discharge(0)
    residual = float((up.sum() - q.sum()) * 86400.0 - (ref.storage - initial))
    if abs(residual) > max(0.1, float(up.sum() * 86400.0) * 1e-10):
        raise ValueError(f"dRoute lake volume error: {residual} m3")
    return q + loc, {
        "lake_volume_residual_m3": residual,
        "lake_initial_storage_m3": initial,
        "lake_final_storage_m3": ref.storage,
    }


def prepare():
    out = CAMPAIGN / "inputs"
    if (out / "manifest.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    # Read monthly canonical files sequentially; avoid a very large dask graph
    # and loading meteorological variables these two native models do not use.
    bands = gpd.read_file(HRUS).sort_values("HRU_ID").reset_index(drop=True)
    precipitation, temperature, cadence = [], [], None
    for path in sorted((SOURCE / "data/model_ready/forcings").glob("*.nc")):
        with open_canonical_forcing(path) as ds:
            dt = forcing_timestep_seconds(ds)
            if cadence is not None and cadence != dt:
                raise ValueError("Mixed forcing cadences")
            cadence = dt
            ids = list(np.asarray(ds.hruId.values).reshape(-1))
            indices = [ids.index(int(h)) for h in bands.HRU_ID]
            dates = pd.DatetimeIndex(ds.time.values)
            precipitation.append(pd.DataFrame(ds.precipitation_flux.isel(hru=indices).values * dt, index=dates))
            temperature.append(pd.DataFrame(ds.air_temperature.isel(hru=indices).values - 273.15, index=dates))
    p = pd.concat(precipitation).sort_index().loc[START:END]
    t = pd.concat(temperature).sort_index().loc[START:END]
    expected = pd.date_range(
        START, pd.Timestamp(END) + pd.Timedelta(days=1), freq=pd.Timedelta(seconds=cadence), inclusive="left"
    )
    if not p.index.equals(expected) or not t.index.equals(expected):
        raise ValueError("Forcing has gaps, duplicates, or incomplete coverage")
    mean = t.resample("D").mean()
    pet = np.column_stack(
        [
            PETCalculatorMixin.oudin_pet_numpy(
                mean.iloc[:, i].values, mean.index.dayofyear.values, float(bands.center_lat.iloc[i])
            )
            for i in range(len(bands))
        ]
    )
    forcing = xr.Dataset(
        {
            k: (("time", "hru"), v)
            for k, v in {
                "precip": p.resample("D").sum().values,
                "temp": mean.values,
                "tmin": t.resample("D").min().values,
                "tmax": t.resample("D").max().values,
                "pet": pet,
            }.items()
        },
        coords={"time": mean.index, "hru": bands.HRU_ID.values},
    )
    if any(not np.isfinite(forcing[k]).all() for k in forcing) or (forcing.precip < 0).any():
        raise ValueError("Invalid forcing values")
    ice = gpd.read_file(STUDY / "delineation/ice_outlines.gpkg").to_crs(bands.crs).geometry.union_all()
    bands["ice_fraction"] = [min(1.0, max(0.0, g.intersection(ice).area / g.area)) for g in bands.geometry]
    bands["lake_upstream"] = bands.GRU_ID.astype(int) != 66
    bands.to_file(out / "bands.gpkg", driver="GPKG")
    forcing.to_netcdf(out / "daily_forcing.nc")
    obs_path = SOURCE / "data/observations/streamflow/preprocessed/SOG_EXT_SUMMA_streamflow_processed.csv"
    shutil.copy2(obs_path, out / "observations.csv")
    manifest = dict(
        source_forcing=str(SOURCE / "data/model_ready/forcings"),
        hru_source=str(HRUS),
        area_km2=float(bands.HRU_area.sum() / 1e6),
        upstream_area_km2=float(bands.loc[bands.lake_upstream, "HRU_area"].sum() / 1e6),
        local_area_km2=float(bands.loc[~bands.lake_upstream, "HRU_area"].sum() / 1e6),
        glacier_area_km2=float((bands.HRU_area * bands.ice_fraction).sum() / 1e6),
        days=len(forcing.time),
        calibration=CAL,
        comparison=EVAL,
        observations_sha256=hashlib.sha256(obs_path.read_bytes()).hexdigest(),
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest), flush=True)


class RavenExperiment:
    def __init__(self, work):
        self.work = work
        self.settings = work / "settings"
        self.result = work / "output"
        inputs = CAMPAIGN / "inputs"
        self.bands = gpd.read_file(inputs / "bands.gpkg").sort_values("HRU_ID").reset_index(drop=True)
        self.forcing = xr.load_dataset(inputs / "daily_forcing.nc")
        self.times = pd.DatetimeIndex(self.forcing.time.values)
        self.bounds = dict(raven.BOUNDS, **LAKE_BOUNDS)
        self.bounds.update(PRECIP_CORR=(0.9, 1.8), SOIL_DEPTH=(0.1, 5.0), SLOW_K=(0.0001, 0.08))
        self.initial = dict(raven.DEFAULTS, PRECIP_CORR=1.3, SLOW_K=0.003, LAKE_ACTIVE_DEPTH=2.0, LAKE_EXP=1.5)
        if not (self.settings / "geometry.json").exists():
            raven.setup(self.settings, self.bands, self.forcing, self.bands.ice_fraction.to_numpy(), 100000.0)
        self.base_rvi = (self.settings / "model.rvi").read_text()

    def run(self, params, full=False):
        self.result.mkdir(parents=True, exist_ok=True)
        land_params = {k: v for k, v in params.items() if k not in LAKE_BOUNDS}
        raven.parameters(self.settings, land_params)
        # Raven requires an initialization runoff estimate for multi-basin
        # models even when the two independent basin outlets use ROUTE_NONE.
        with (self.settings / "model.rvp").open("a") as rvp:
            rvp.write("\n:AvgAnnualRunoff 2500\n")
        meta = json.loads((self.settings / "geometry.json").read_text())
        local_ids = {h["id"] for h in meta["hrus"] if not bool(self.bands.lake_upstream.iloc[h["band"]])}
        path = self.settings / "model.rvh"
        text = path.read_text().replace(
            " 1, outlet, -1, NONE, 0, 1", " 1, lake_inflow, -1, NONE, 0, 1\n 2, local_sog, -1, NONE, 0, 1"
        )
        text = text.replace(
            ":EndSubBasinProperties", f" 2, {params['TIME_CONC']}, {params['TIME_CONC'] / 2}\n:EndSubBasinProperties"
        )
        lines, in_hrus = [], False
        for line in text.splitlines():
            if line == ":HRUs":
                in_hrus = True
            elif line == ":EndHRUs":
                in_hrus = False
            elif in_hrus and line.strip() and not line.strip().startswith(":"):
                fields = line.split(",")
                if int(fields[0]) in local_ids:
                    fields[5] = " 2"
                    line = ",".join(fields)
            lines.append(line)
        path.write_text("\n".join(lines) + "\n")
        times = self.times if full else self.times[self.times <= CAL[1]]
        rvi = re.sub(r":Duration \d+", f":Duration {len(times)}", self.base_rvi)
        (self.settings / "model.rvi").write_text(rvi)
        with (self.result / "native.log").open("w") as log:
            completed = subprocess.run(
                [str(RAVEN_EXE), str(self.settings / "model"), "-o", str(self.result)],
                cwd=self.settings,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=300,
            )
        error_path = self.result / "Raven_errors.txt"
        if completed.returncode or (error_path.exists() and "ERROR" in error_path.read_text()):
            raise RuntimeError((error_path.read_text() if error_path.exists() else "")[-2000:])
        balance = raven_balance(self.result, self.settings)
        hydro = pd.read_csv(self.result / "Hydrographs.csv")
        hydro.columns = hydro.columns.str.strip()
        cols = [c for c in hydro if "[m3/s]" in c and "observed" not in c.lower()]
        if len(cols) != 2:
            raise ValueError(f"Expected separately gauged lake/local Raven basins: {cols}")
        dates = pd.to_datetime(hydro.date.astype(str) + " " + hydro.hour.astype(str)) - pd.Timedelta(days=1)
        q = hydro[cols].iloc[1:].to_numpy(float)
        dates = pd.DatetimeIndex(dates.iloc[1:])
        if not dates.equals(times):
            raise ValueError("Raven interval dates differ from forcing")
        if NATURAL:
            return pd.Series(q[:, 0] + q[:, 1], index=dates, name="Q_sim"), balance
        routed, lake_balance = route_lake(q[:, 0], q[:, 1], params["LAKE_ACTIVE_DEPTH"], params["LAKE_EXP"])
        return pd.Series(routed, index=dates, name="Q_sim"), {**balance, **lake_balance}


def fuse_keys(structure):
    names = [
        "RFERR_MLT",
        "MAXWATR_1",
        "FRACTEN",
        "MAXWATR_2",
        "RTFRAC1",
        "PERCRTE",
        "PERCEXP",
        "AXV_BEXP",
        "TIMEDELAY",
        "MBASE",
        "MFMAX",
        "MFMIN",
        "PXTEMP",
        "LAPSE",
    ]
    names += (
        ["BASERTE", "QB_POWR", "LOGLAMB", "TISHAPE"]
        if structure == "power"
        else ["PERCFRAC", "FPRIMQB", "QBRATE_2A", "QBRATE_2B", "IFLWRTE"]
    )
    if structure == "parallel_prms":
        names[names.index("AXV_BEXP")] = "SAREAMAX"
    return names


class FuseExperiment:
    def __init__(self, work, structure, max_lower_storage=10000.0):
        self.work, self.structure = work, structure
        self.settings = work / "settings"
        self.settings.mkdir(parents=True, exist_ok=True)
        inputs = CAMPAIGN / "inputs"
        self.bands = gpd.read_file(inputs / "bands.gpkg").sort_values("HRU_ID").reset_index(drop=True)
        self.forcing = xr.load_dataset(inputs / "daily_forcing.nc")
        self.times = pd.DatetimeIndex(self.forcing.time.values)
        names = fuse_keys(structure)
        self.bounds = {k: FUSE_BOUNDS[k] for k in names} | LAKE_BOUNDS
        if not np.isfinite(max_lower_storage) or max_lower_storage < 10000.0:
            raise ValueError("The capacity sensitivity upper bound must be at least 10000 mm")
        self.bounds["MAXWATR_2"] = (50.0, float(max_lower_storage))
        for name in ("input_info.txt", "fuse_zConstraints_snow.txt", "fuse_zNumerix.txt"):
            shutil.copy2(FUSE_BASE / name, self.settings / name)
        shutil.copy2(FUSE_BASE / "sim_84820b_para_def.nc", self.settings / "trial.nc")
        with Dataset(self.settings / "trial.nc") as d:
            self.initial = {k: float(d[k][0]) for k in names}
        self.initial.update(
            RFERR_MLT=1.3,
            MAXWATR_1=500.0,
            MAXWATR_2=2000.0,
            PERCRTE=10.0,
            PERCEXP=2.0,
            MFMAX=5.0,
            MFMIN=2.0,
            MBASE=0.0,
            LAPSE=-6.5,
            LAKE_ACTIVE_DEPTH=2.0,
            LAKE_EXP=1.5,
        )
        if structure.startswith("parallel"):
            self.initial.update(QBRATE_2A=0.01, QBRATE_2B=0.001, IFLWRTE=1.0)
        decisions = (FUSE_BASE / "fuse_zDecisions_84820b.txt").read_text()
        if structure.startswith("parallel"):
            decisions = decisions.replace("unlimpow_2", "tens2pll_2").replace("intflwnone", "intflwsome")
        if structure == "parallel_prms":
            decisions = decisions.replace("arno_x_vic", "prms_varnt")
        (self.settings / "fuse_zDecisions_trial.txt").write_text(decisions)
        self.regions = [self.bands.lake_upstream.to_numpy(bool), ~self.bands.lake_upstream.to_numpy(bool)]
        self.areas = np.array([self.bands.loc[m, "HRU_area"].sum() / 1e6 for m in self.regions])
        self._write_inputs()

    def _write_inputs(self):
        n = len(self.times)
        longitude = [
            float(np.average(self.bands.loc[m, "center_lon"], weights=self.bands.loc[m, "HRU_area"]))
            for m in self.regions
        ]
        with Dataset(self.settings / "sim_input.nc", "w") as d:
            for k, size in (("time", n), ("latitude", 1), ("longitude", 2)):
                d.createDimension(k, size)
            t = d.createVariable("time", "f8", ("time",))
            t.units, t.calendar = "days since 1991-01-01 00:00:00", "standard"
            t[:] = date2num(self.times.to_pydatetime(), t.units, t.calendar)
            d.createVariable("latitude", "f8", ("latitude",))[:] = [64.2]
            d.createVariable("longitude", "f8", ("longitude",))[:] = longitude
            for key, source in (("precip", "precip"), ("temp", "temp"), ("pet", "pet")):
                values = np.column_stack(
                    [
                        np.average(self.forcing[source].values[:, m], axis=1, weights=self.bands.loc[m, "HRU_area"])
                        for m in self.regions
                    ]
                )
                v = d.createVariable(key, "f4", ("time", "latitude", "longitude"), fill_value=-9999.0)
                v[:] = values[:, None, :]
                v.units = "degC" if key == "temp" else "mm/d"
            d.createVariable("q_obs", "f4", ("time", "latitude", "longitude"), fill_value=-9999.0)[:] = -9999.0
        area, elev, precip = [], [], []
        climate = self.forcing.precip.sel(time=slice(*CAL)).mean("time").values
        for mask in self.regions:
            region = self.bands.loc[mask].sort_values("elev_mean")
            total = region.HRU_area.sum()
            weights = np.zeros((5, len(self.bands)))
            cursor = 0.0
            for idx, h in region.iterrows():
                left, right = cursor, cursor + h.HRU_area
                for band in range(5):
                    weights[band, idx] = max(0.0, min(right, (band + 1) * total / 5) - max(left, band * total / 5))
                cursor = right
            mass = weights.sum(axis=1)
            area.append(mass / total)
            elev.append((weights @ self.bands.elev_mean.to_numpy()) / mass)
            p = weights @ climate
            precip.append(p / p.sum())
        with Dataset(self.settings / "sim_elev_bands.nc", "w") as d:
            for k, size in (("elevation_band", 5), ("latitude", 1), ("longitude", 2)):
                d.createDimension(k, size)
            d.createVariable("latitude", "f8", ("latitude",))[:] = [64.2]
            d.createVariable("longitude", "f8", ("longitude",))[:] = longitude
            d.createVariable("elevation_band", "f8", ("elevation_band",))[:] = np.arange(1, 6)
            for k, a in (("area_frac", area), ("mean_elev", elev), ("prec_frac", precip)):
                d.createVariable(k, "f4", ("elevation_band", "latitude", "longitude"))[:] = np.array(a).T[:, None, :]

    def run(self, params, full=False):
        if params["MFMIN"] > params["MFMAX"]:
            raise ValueError("MFMIN exceeds MFMAX")
        with Dataset(self.settings / "trial.nc", "r+") as d:
            for k in fuse_keys(self.structure):
                d[k][:] = params[k]
        fm = (FUSE_BASE / "fm_catch.txt").read_text().replace("84820b", "trial")
        fm = (
            fm.replace("'TRUE'", "'FALSE'")
            .replace("'2009-01-01'", repr(START))
            .replace("'2023-12-31'", repr(END if full else CAL[1]))
        )
        fm = fm.replace("'2012-10-01'", repr(CAL[0])).replace("'2016-09-30'", repr(CAL[1]))
        (self.settings / "fm_catch.txt").write_text(fm)
        output = self.settings / "sim_trial_runs_pre.nc"
        output.unlink(missing_ok=True)
        with (self.settings / "native.log").open("w") as log:
            done = subprocess.run(
                [str(FUSE_EXE), "fm_catch.txt", "sim", "run_pre", "trial.nc", "1"],
                cwd=self.settings,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=300,
            )
        if done.returncode or not output.exists():
            raise RuntimeError((self.settings / "native.log").read_text()[-2000:])
        with xr.open_dataset(output, decode_timedelta=False) as d:

            def matrix(name):
                var = d[name]
                for dim in list(var.dims):
                    if dim not in ("time", "latitude", "longitude"):
                        var = var.isel({dim: 0})
                return var.transpose("time", "latitude", "longitude").values.reshape(-1, 2)

            q = matrix("q_routed") * self.areas[None, :] / 86.4
            times = pd.DatetimeIndex(d.time.values)
            if not np.isfinite(q).all() or q.min() < -1e-6:
                raise ValueError("Invalid native FUSE discharge")
            soil = matrix("watr_1") + matrix("watr_2")
            flux = matrix("eff_ppt") - matrix("evap_1") - matrix("evap_2") - matrix("q_instnt")
            residual = flux[1:].sum(axis=0) - (soil[-1] - soil[0])
            relative = abs(residual) / np.maximum(matrix("eff_ppt")[1:].sum(axis=0), 1.0)
            if relative.max() > 0.01:
                raise ValueError(f"FUSE soil budget residual exceeds 1%: {relative}")
        expected = self.times if full else self.times[self.times <= CAL[1]]
        if not times.equals(expected):
            raise ValueError("FUSE interval dates differ from forcing")
        if NATURAL:
            return pd.Series(q[:, 0] + q[:, 1], index=times, name="Q_sim"), {
                "soil_balance_relative_residual": relative.tolist(),
                "soil_balance_residual_mm": residual.tolist(),
            }
        routed, lake_balance = route_lake(q[:, 0], q[:, 1], params["LAKE_ACTIVE_DEPTH"], params["LAKE_EXP"])
        return pd.Series(routed, index=times, name="Q_sim"), {
            **lake_balance,
            "soil_balance_relative_residual": relative.tolist(),
            "soil_balance_residual_mm": residual.tolist(),
        }


def build_experiment(model, output=None, max_lower_storage=10000.0):
    work = (output or CAMPAIGN / model).resolve()
    work.mkdir(parents=True, exist_ok=True)
    return (
        RavenExperiment(work)
        if model == "raven"
        else FuseExperiment(work, model.removeprefix("fuse_"), max_lower_storage)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "smoke", "run", "launch"))
    parser.add_argument("model", nargs="?", choices=("raven", "fuse_power", "fuse_parallel", "fuse_parallel_prms"))
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--seed", type=int, default=137)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path, help="Completed experiment to seed from; bounds and model must match")
    parser.add_argument("--radius", type=float, default=0.2)
    parser.add_argument(
        "--max-lower-storage",
        type=float,
        default=10000.0,
        help="FUSE capacity sensitivity: MAXWATR_2 upper bound in mm",
    )
    parser.add_argument("--objective", choices=("kge", "balanced"), default="kge")
    parser.add_argument("--target", choices=("q", "qin3", "qin7"), default="q",
                        help="q = measured Q Ásgarður through the dRoute lake; qinN = natural flow vs N-day LV inflow")
    parser.add_argument("--initial-params", type=Path)
    parser.add_argument("--structure-transfer", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
        return
    if args.action == "launch":
        work = (args.output or CAMPAIGN / args.model).resolve()
        if not (work / "smoke.json").exists():
            raise RuntimeError("A successful native smoke test is required before launch")
        if (work / "run.json").exists() or (work / "trials.jsonl").exists():
            raise FileExistsError("This experiment has already been launched")
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "run",
            args.model,
            "--iterations",
            str(args.iterations),
            "--seed",
            str(args.seed),
            "--output",
            str(work),
            "--radius",
            str(args.radius),
            "--max-lower-storage",
            str(args.max_lower_storage),
        ]
        command.extend(["--objective", args.objective, "--target", args.target])
        if args.initial_params:
            command.extend(["--initial-params", str(args.initial_params.resolve())])
        if args.structure_transfer:
            command.append("--structure-transfer")
        if args.resume:
            command.extend(["--resume", str(args.resume.resolve())])
        env = dict(os.environ)
        env.update(
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONPATH=str(ROOT / "src"),
            MPLCONFIGDIR="/private/tmp/symfluence-mpl",
        )
        with (work / "calibration.log").open("w") as log:
            child = subprocess.Popen(
                command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
        record = dict(
            command=command, pid=child.pid, iterations=args.iterations, seed=args.seed, calibration=CAL, comparison=EVAL
        )
        (work / "run.json").write_text(json.dumps(record, indent=2))
        print(json.dumps(record), flush=True)
        return
    global NATURAL, SMOOTH
    if args.target != "q":
        NATURAL, SMOOTH = True, int(args.target[3:])
    experiment = build_experiment(args.model, args.output, args.max_lower_storage)
    if NATURAL:
        for k in LAKE_BOUNDS:
            experiment.bounds.pop(k)
    if args.resume:
        prior = json.loads((args.resume / "protocol.json").read_text())
        transfer = args.structure_transfer and prior["model"] == "fuse_parallel" and args.model == "fuse_parallel_prms"
        if (prior["model"] != args.model and not transfer) or not (args.resume / "final_evaluation.json").exists():
            raise ValueError("Resume source must be a completed experiment of the same model")
        current_bounds = {k: list(v) for k, v in experiment.bounds.items()}
        changes = {k for k in current_bounds if current_bounds[k] != prior["bounds"].get(k)}
        if transfer:
            changes.discard("SAREAMAX")
        if changes and not (
            changes == {"MAXWATR_2"} and args.max_lower_storage != 10000.0 and args.model.startswith("fuse_")
        ):
            raise ValueError("Only the explicit FUSE lower-store capacity test may change a resume bound")
        initial = json.loads((args.resume / "frozen_best.json").read_text())["params"]
        experiment.initial.update({k: v for k, v in initial.items() if k in experiment.bounds})
    if args.initial_params:
        initial = json.loads(args.initial_params.read_text())["params"]
        if set(initial) != set(experiment.bounds):
            raise ValueError("Initial parameter names must match active model parameters")
        for k, v in initial.items():
            if not experiment.bounds[k][0] <= v <= experiment.bounds[k][1]:
                raise ValueError(f"Initial parameter outside bounds: {k}")
        experiment.initial.update(initial)
    obs = pd.read_csv(CAMPAIGN / "inputs/observations.csv", index_col=0, parse_dates=True).iloc[:, 0]
    if NATURAL:
        obs = pd.read_csv(QIN_TARGETS, index_col=0, parse_dates=True)[f"qin_{SMOOTH}d"].rename("Q_obs")
    work, bounds = experiment.work, experiment.bounds
    if args.action == "smoke":
        q, diagnostic = experiment.run(experiment.initial)
        result = {"calibration": metrics(prep(q).loc[slice(*CAL)], obs.loc[slice(*CAL)]), "diagnostics": diagnostic}
        (work / "smoke.json").write_text(json.dumps(result, indent=2))
        q.to_csv(work / "smoke_daily.csv")
        print(json.dumps(result, indent=2), flush=True)
        return
    if (work / "trials.jsonl").exists():
        raise FileExistsError("Existing trial history; refusing to overwrite")
    spec = {
        "objective": args.objective,
        "initial_params_source": str(args.initial_params) if args.initial_params else None,
        "model": args.model,
        "native_engine": str(RAVEN_EXE if args.model == "raven" else FUSE_EXE),
        "routing_engine": "none (natural flow scored)" if NATURAL else "native dRoute MuskingumCungeRouter inline lake",
        "target": args.target,
        "bounds": bounds,
        "calibration": CAL,
        "comparison": EVAL,
        "iterations": args.iterations,
        "seed": args.seed,
        "dds_radius": args.radius,
        "resume_source": str(args.resume.resolve()) if args.resume else None,
        "max_lower_storage_mm": args.max_lower_storage if args.model.startswith("fuse_") else None,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (work / "protocol.json").write_text(json.dumps(spec, indent=2))
    shutil.copy2(__file__, work / "executed_source.py")
    names = list(bounds)
    log_mask = np.array([k in LOG_NAMES for k in names])
    low, high = np.array([bounds[k][0] for k in names]), np.array([bounds[k][1] for k in names])
    low = np.where(log_mask, np.log(np.maximum(low, 1e-20)), low)
    high = np.where(log_mask, np.log(np.maximum(high, 1e-20)), high)
    initial = np.array([experiment.initial[k] for k in names])
    initial = np.where(log_mask, np.log(np.maximum(initial, 1e-20)), initial)
    initial = np.clip((initial - low) / (high - low), 0.0, 1.0)

    def decode(x):
        z = low + x * (high - low)
        return {k: float(np.exp(z[i]) if log_mask[i] else z[i]) for i, k in enumerate(names)}

    history, consecutive_failures = [], 0
    best = {"KGE": -np.inf, "objective_score": -np.inf}

    def evaluate(x, process_id):
        nonlocal consecutive_failures
        params = decode(x)
        started = time.monotonic()
        try:
            q, diagnostic = experiment.run(params)
            scored = metrics(prep(q).loc[slice(*CAL)], obs.loc[slice(*CAL)])
            value = scored["KGE"] if args.objective == "kge" else 0.5 * (scored["KGE"] + scored["NSE"])
            consecutive_failures = 0
            error = None
            if value > best["objective_score"]:
                best.update(KGE=scored["KGE"], objective_score=value, params=params, trial=len(history), diagnostics=diagnostic)
                (work / "best_params.json").write_text(json.dumps(best, indent=2))
                q.to_csv(work / "best_calibration_daily.csv")
        except (RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
            value, error = -9999.0, str(exc)
            diagnostic, scored = {}, {}
            consecutive_failures += 1
        row = dict(
            trial=len(history),
            KGE=scored.get("KGE", -9999.0),
            objective_score=value,
            best=best["objective_score"],
            seconds=time.monotonic() - started,
            params=params,
            diagnostics=diagnostic,
            metrics=scored,
            error=error,
        )
        history.append(row)
        with (work / "trials.jsonl").open("a") as log:
            log.write(json.dumps(row) + "\n")
        if len(history) == 1 or len(history) % 10 == 0 or error:
            print(
                f"{args.model} {len(history)}/{args.iterations + 1} best cal {args.objective} {best['objective_score']:.6f} (KGE {best['KGE']:.6f}); error={error}",
                flush=True,
            )
        if consecutive_failures >= 10:
            raise RuntimeError("Ten consecutive rejected evaluations; stopping for diagnosis")
        return value

    logging.basicConfig(level=logging.WARNING)
    np.random.seed(args.seed)
    algorithm = DDSAlgorithm(
        {"NUMBER_OF_ITERATIONS": args.iterations, "RANDOM_SEED": args.seed, "DDS_R": args.radius},
        logging.getLogger(args.model),
    )
    algorithm.optimize(
        n_params=len(names),
        evaluate_solution=evaluate,
        evaluate_population=None,
        denormalize_params=decode,
        record_iteration=lambda *a, **kw: None,
        update_best=lambda *a, **kw: None,
        log_progress=lambda *a, **kw: None,
        initial_guess=initial,
    )
    (work / "frozen_best.json").write_text(json.dumps(best, indent=2))
    q, diagnostics = experiment.run(best["params"], full=True)
    q.to_frame().join(obs.rename("Q_obs")).to_csv(work / "final_daily.csv")
    result = {
        "selected_on": "calibration KGE only" if args.objective == "kge" else "calibration mean of KGE and NSE",
        "best": best,
        "diagnostics": diagnostics,
        "calibration": metrics(prep(q).loc[slice(*CAL)], obs.loc[slice(*CAL)]),
        "evaluation": metrics(prep(q).loc[slice(*EVAL)], obs.loc[slice(*EVAL)]),
    }
    (work / "final_evaluation.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
