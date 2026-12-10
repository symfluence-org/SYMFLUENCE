# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""
Forcing data processing utilities for SUMMA model.

This module contains the SummaForcingProcessor class which handles all forcing data
processing operations including lapse rate corrections, time coordinate fixes,
NaN value handling, and data validation for SUMMA model compatibility.
"""

# Standard library imports
from __future__ import annotations

import gc
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, cast

# Third-party imports
import geopandas as gpd
import numpy as np
import pandas as pd
import psutil
import xarray as xr

from symfluence.core.constants import PhysicalConstants
from symfluence.core.exceptions import FileOperationError, ModelExecutionError
from symfluence.core.modeling.utilities import BaseForcingProcessor
from symfluence.core.modeling.utilities.forcing_repair import (
    NOLEAP_CALENDARS as _NOLEAP_CALENDARS,
    STANDARD_CALENDARS as _STANDARD_CALENDARS,
    ForcingRepairMixin,
)
from symfluence.models.summa.forcing_time import infer_forcing_step_from_filenames

# SUMMA stores file paths in Fortran character(len=256) variables.
SUMMA_PATH_MAX = 256


class SummaForcingProcessor(ForcingRepairMixin, BaseForcingProcessor):
    """
    Processor for SUMMA forcing data with comprehensive quality control and corrections.

    This class handles:
    - Temperature lapse rate corrections
    - Time coordinate standardization for SUMMA compatibility
    - NaN value interpolation and filling
    - Data range validation and clipping
    - Batch processing for memory efficiency
    - Forcing file list generation
    - HRU ID filtering

    Attributes:
        config: Configuration dictionary containing processing parameters
        logger: Logger instance for recording operations
        forcing_basin_path: Path to basin-averaged forcing data
        forcing_summa_path: Path to output SUMMA-compatible forcing data
        intersect_path: Path to catchment intersection shapefiles
        catchment_path: Path to catchment shapefiles
        project_dir: Root project directory
        setup_dir: Path to SUMMA setup/settings directory
        domain_name: Name of the domain being processed
        forcing_dataset: Name of the forcing dataset (e.g., 'era5', 'rdrs')
        data_step: Time step size in seconds
        gruId: Name of GRU ID field in configuration
        hruId: Name of HRU ID field in configuration
        catchment_name: Name of the catchment shapefile
    """

    def __init__(
        self,
        config: Dict[str, Any],
        logger: Any,
        forcing_basin_path: Path,
        forcing_summa_path: Path,
        intersect_path: Path,
        catchment_path: Path,
        project_dir: Path,
        setup_dir: Path,
        domain_name: str,
        forcing_dataset: str,
        data_step: int,
        gruId: str,
        hruId: str,
        catchment_name: str,
        forcing_selector: Optional[Callable[[List[Path]], List[Path]]] = None,
    ):
        """
        Initialize the SUMMA forcing processor.

        Args:
            config: Configuration dictionary with processing parameters
            logger: Logger instance
            forcing_basin_path: Path to input basin-averaged forcing data
            forcing_summa_path: Path to output SUMMA-compatible forcing data
            intersect_path: Path to catchment intersection shapefiles
            catchment_path: Path to catchment shapefiles
            project_dir: Root project directory
            setup_dir: SUMMA settings directory
            domain_name: Domain name for file naming
            forcing_dataset: Forcing dataset identifier
            data_step: Time step size in seconds
            gruId: GRU ID field name
            hruId: HRU ID field name
            catchment_name: Catchment shapefile filename
            forcing_selector: Narrows basin forcing files to this run's HRU
                set (the preprocessor's ``_select_run_forcing``, issue #339)
        """
        super().__init__(
            config=config,
            logger=logger,
            input_path=forcing_basin_path,
            output_path=forcing_summa_path,
            intersect_path=intersect_path,
            catchment_path=catchment_path,
            project_dir=project_dir,
            setup_dir=setup_dir,
            forcing_selector=forcing_selector,
        )
        # Keep original attribute names for backward compatibility
        self.forcing_basin_path = self.input_path
        self.forcing_summa_path = self.output_path
        self.domain_name = domain_name
        self.forcing_dataset = forcing_dataset
        self.data_step = data_step
        self.gruId = gruId
        self.hruId = hruId
        self.catchment_name = catchment_name
        self._source_calendar = 'standard'

    @property
    def model_name(self) -> str:
        """Return model name for logging."""
        return "SUMMA"

    def apply_datastep_and_lapse_rate(self):
        """Apply temperature lapse rate corrections to forcing data.

        Orchestrates file discovery, topology loading, lapse-rate
        pre-calculation, and batch processing of forcing files.

        A basin-averaged file that carries the ``elevation_corrected``
        NetCDF attribute is not lapsed again (see ``_process_single_file``);
        it still goes through the SUMMA-specific fixes (time coordinate
        format, NaN interpolation, data validation).
        """
        self.logger.info("Starting memory-efficient temperature lapse rate and data step application")

        # Names written by this run. Stale leftovers are removed only at the
        # end, against this set, so the leap-day files added after the main
        # batches are not mistaken for stale.
        self._written_forcing_names: set = set()

        if self._forcing_outputs_are_current():
            self.logger.info(
                "SUMMA forcing files are already current — skipping regeneration. "
                "This directory is shared by every experiment on the domain, so "
                "a redundant rewrite would break any run reading it."
            )
            return

        from symfluence.data.preprocessing.resampling.grid_identity import ATTRIBUTE
        forcing_files = self._get_forcing_files()
        self._prepare_forcing_output_dir()
        groups: dict[str | None, list] = {}
        for file in forcing_files:
            with xr.open_dataset(self.forcing_basin_path / file) as ds:
                signature = ds.attrs.get(ATTRIBUTE)
            groups.setdefault(signature, []).append(file)
        for signature, files in groups.items():
            directory = self.intersect_path / signature if signature else self.intersect_path
            intersect_csv = self._find_intersection_file(directory)
            topo_data = self._load_topology_data(intersect_csv)
            lapse_values, lapse_rate = self._precalculate_lapse_corrections(topo_data)
            del topo_data
            self._process_forcing_batches(files, lapse_values, lapse_rate)

        del lapse_values
        gc.collect()

        if self._source_calendar in _NOLEAP_CALENDARS:
            self._insert_noleap_leap_days()

        # Only now that every replacement is in place is it safe to drop
        # leftovers — deleting first is what opened the gap readers died in.
        self._remove_stale_forcing_files(self._written_forcing_names)

        self.logger.info(
            f"Completed processing of {len(forcing_files)} "
            f"{self.forcing_dataset.upper()} forcing files with temperature lapsing"
        )

    # ------------------------------------------------------------------
    # Helpers for apply_datastep_and_lapse_rate
    # ------------------------------------------------------------------

    def _find_intersection_file(self, directory=None):
        """Locate the intersection CSV (or shapefile) for topology weighting."""
        directory = self.intersect_path if directory is None else Path(directory)
        intersect_base = (
            f"{self.domain_name}_"
            f"{self._get_config_value(lambda: self.config.forcing.dataset)}"
            f"_intersected_shapefile"
        )
        intersect_csv = directory / f"{intersect_base}.csv"
        intersect_shp = directory / f"{intersect_base}.shp"

        # Fallback for legacy naming in data bundle
        if not intersect_csv.exists() and not intersect_shp.exists() and self.domain_name == 'bow_banff_minimal':
            legacy_base = (
                f"Bow_at_Banff_lumped_"
                f"{self._get_config_value(lambda: self.config.forcing.dataset)}"
                f"_intersected_shapefile"
            )
            if (directory / f"{legacy_base}.csv").exists():
                intersect_csv = directory / f"{legacy_base}.csv"
                self.logger.debug(f"Using legacy intersection CSV: {intersect_csv.name}")
            elif (directory / f"{legacy_base}.shp").exists():
                intersect_shp = directory / f"{legacy_base}.shp"
                self.logger.debug(f"Using legacy intersection SHP: {intersect_shp.name}")

        # Convert shapefile → CSV if needed
        if not intersect_csv.exists() and intersect_shp.exists():
            self.logger.debug(f"Converting {intersect_shp} to CSV format")
            try:
                shp_df = gpd.read_file(intersect_shp)
                shp_df['weight'] = shp_df['AP1']
                shp_df.to_csv(intersect_csv, index=False)
                self.logger.debug(f"Successfully created {intersect_csv}")
                del shp_df
                gc.collect()
            except Exception as e:  # noqa: BLE001 — wrap-and-raise to domain error
                self.logger.error(f"Failed to convert shapefile to CSV: {str(e)}")
                raise
        elif not intersect_csv.exists() and not intersect_shp.exists():
            hru_id_field = self._get_config_value(lambda: self.config.paths.catchment_hruid, dict_key='CATCHMENT_SHP_HRUID')
            case_name = f"{self.domain_name}_{self._get_config_value(lambda: self.config.forcing.dataset)}"
            remap_file = directory / f"{case_name}_{hru_id_field}_remapping.csv"
            if remap_file.exists():
                self.logger.debug(f"Intersected shapefile missing, falling back to remapping weights: {remap_file.name}")
                intersect_csv = remap_file
            else:
                self.logger.error(f"Missing both intersected shapefile and remapping weights in {directory}")
                self.logger.error(f"Expected intersect base: {intersect_base}")
                self.logger.error(f"Expected remap file: {remap_file.name}")
                raise FileOperationError(f"Neither {intersect_csv} nor {intersect_shp} exist")

        return intersect_csv

    def _load_topology_data(self, intersect_csv):
        """Load intersection CSV with truncated-column handling."""
        self.logger.debug("Loading topology data")
        try:
            sample_df = pd.read_csv(intersect_csv, nrows=0)
            dtype_dict = {}

            # Handle GRU ID (may be truncated to 10 chars by shapefile)
            gru_col = f'S_1_{self.gruId}'
            if gru_col not in sample_df.columns:
                gru_col_truncated = gru_col[:10]
                if gru_col_truncated in sample_df.columns:
                    dtype_dict[gru_col_truncated] = 'int32'
                else:
                    self.logger.warning(f"Column {gru_col} not found in CSV, will try to load without dtype")
            else:
                dtype_dict[gru_col] = 'int32'

            # Handle HRU ID (may be truncated)
            hru_col = f'S_1_{self.hruId}'
            if hru_col not in sample_df.columns:
                hru_col_truncated = hru_col[:10]
                if hru_col_truncated in sample_df.columns:
                    dtype_dict[hru_col_truncated] = 'int32'
                    self.logger.debug(f"Using truncated column name: {hru_col_truncated} (original: {hru_col})")
                else:
                    self.logger.warning(f"Column {hru_col} not found in CSV, will try to load without dtype")
            else:
                dtype_dict[hru_col] = 'int32'

            dtype_dict.update({
                'S_2_ID': 'Int32',
                'S_2_elev_m': 'float32',
                'weight': 'float32',
            })
            if 'S_1_elev_m' in sample_df.columns:
                dtype_dict['S_1_elev_m'] = 'float32'
            elif 'S_1_elev_mean' in sample_df.columns:
                dtype_dict['S_1_elev_mean'] = 'float32'

            topo_data = pd.read_csv(intersect_csv, dtype=dtype_dict)

            # Rename truncated columns back to full names
            rename_dict = {}
            if f'S_1_{self.hruId}' not in topo_data.columns:
                trunc = f'S_1_{self.hruId}'[:10]
                if trunc in topo_data.columns:
                    rename_dict[trunc] = f'S_1_{self.hruId}'
            if f'S_1_{self.gruId}' not in topo_data.columns:
                trunc = f'S_1_{self.gruId}'[:10]
                if trunc in topo_data.columns:
                    rename_dict[trunc] = f'S_1_{self.gruId}'
            if rename_dict:
                self.logger.debug(f"Renaming truncated columns: {rename_dict}")
                topo_data.rename(columns=rename_dict, inplace=True)

            self.logger.debug(f"Loaded topology data: {len(topo_data)} rows, {topo_data.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
            self.logger.debug(f"Columns after rename: {topo_data.columns.tolist()[:15]}")
            self.logger.debug(f"Sample HRU IDs: {topo_data[f'S_1_{self.hruId}'].head(5).tolist()}")
            return topo_data
        except Exception as e:  # noqa: BLE001 — wrap-and-raise to domain error
            self.logger.error(f"Error loading topology data: {str(e)}")
            raise

    def _get_forcing_files(self):
        """Return sorted list of basin forcing file names."""
        forcing_files = [
            f for f in os.listdir(self.forcing_basin_path)
            if f.startswith(f"{self.domain_name}") and f.endswith('.nc')
        ]
        forcing_files.sort()
        # Only the forcing remapped onto this run's HRUs (issue #339).
        forcing_files = [p.name for p in self._select_run_files(
            [self.forcing_basin_path / f for f in forcing_files])]
        self.logger.info(f"Found {len(forcing_files)} forcing files to process")
        if not forcing_files:
            raise FileOperationError(f"No forcing files found in {self.forcing_basin_path}")
        return forcing_files

    def _prepare_forcing_output_dir(self):
        """Create the output directory.

        Deliberately does NOT delete the existing forcing files. This directory
        is shared by every experiment on the domain
        (``{project_dir}/data/forcing/SUMMA_input``, no experiment_id in the
        path), so deleting up front and rewriting one file at a time opened a
        window in which the forcing simply did not exist. A SUMMA run reading
        it during that window dies with a bare ``STOP 1`` and no diagnostic
        output whatsoever — reproduced by timing: a read at 13:43:54 inside a
        13:42:21-13:44:34 rewrite window failed, identical reads after it
        succeeded.

        Files are now replaced atomically as each is regenerated, and anything
        genuinely stale is removed afterwards by
        :meth:`_remove_stale_forcing_files`.
        """
        self.forcing_summa_path.mkdir(parents=True, exist_ok=True)

    def _stale_forcing_prefix(self) -> str:
        return f"{self.domain_name}_{self.forcing_dataset}".lower()

    def _forcing_outputs_are_current(self) -> bool:
        """True when every source file already has a newer SUMMA output.

        Regeneration is the hazard, not the cost: this directory is shared by
        all experiments on the domain, so a run that rewrites forcing another
        run is reading kills it. Skipping when nothing changed removes almost
        every collision, since the repeat work was redundant anyway.

        Conservative by construction — any missing output, or any source
        touched more recently than its output, forces a full regeneration.
        """
        try:
            sources = [
                f for f in os.listdir(self.forcing_basin_path)
                if f.startswith(f"{self.domain_name}") and f.endswith('.nc')
            ]
        except OSError:
            return False
        sources = [p.name for p in self._select_run_files(
            sorted(self.forcing_basin_path / f for f in sources))]
        if not sources:
            return False

        for name in sources:
            out = self.forcing_summa_path / name
            src = self.forcing_basin_path / name
            try:
                if not out.exists() or out.stat().st_mtime < src.stat().st_mtime:
                    return False
            except OSError:
                return False
        return True

    def _remove_stale_forcing_files(self, keep: set) -> None:
        """Drop leftover outputs that this run did not regenerate.

        Runs after the new files are in place, so a concurrent reader never
        sees a gap where its forcing used to be.
        """
        from symfluence.core.modeling.forcing_naming import discretization_key_from_name

        prefix = self._stale_forcing_prefix()
        # The directory is shared by every experiment on the domain, which may
        # run on other HRU sets: only replace outputs of the tokens written here.
        kept_tokens = {discretization_key_from_name(name) for name in keep}
        for existing_file in self.forcing_summa_path.glob("*.nc"):
            if not existing_file.name.lower().startswith(prefix):
                continue
            if existing_file.name in keep:
                continue
            if keep and discretization_key_from_name(existing_file.name) not in kept_tokens:
                continue
            try:
                existing_file.unlink()
                self.logger.debug(f"Removed stale SUMMA forcing file {existing_file}")
            except OSError as exc:
                self.logger.warning(f"Failed to remove stale SUMMA forcing file {existing_file}: {exc}")

    @staticmethod
    def _extract_forcing_date(filename: str) -> Optional[datetime]:
        """Extract datetime token from common forcing filename patterns."""
        import re

        patterns = (
            (r"(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})", "%Y-%m-%d-%H-%M-%S"),
            (r"(\d{6})\.nc$", "%Y%m"),
            (r"(\d{8})\.nc$", "%Y%m%d"),
            (r"_(\d{6})_", "%Y%m"),
        )

        for pattern, fmt in patterns:
            match = re.search(pattern, filename)
            if not match:
                continue
            try:
                return datetime.strptime(match.group(1), fmt)
            except ValueError:
                continue
        return None

    def _precalculate_lapse_corrections(self, topo_data):
        """Pre-calculate per-HRU weighted lapse-rate corrections.

        Returns (lapse_values DataFrame indexed by hruId, lapse_rate in K/m).
        """
        gru_id = f'S_1_{self.gruId}'
        hru_id = f'S_1_{self.hruId}'
        catchment_elev = 'S_1_elev_m'
        forcing_elev = 'S_2_elev_m'
        weights = 'weight'

        raw_lapse = float(self._get_config_value(lambda: self.config.forcing.lapse_rate))
        if abs(raw_lapse) < 0.1:
            lapse_rate_km = raw_lapse * 1000.0
            lapse_rate = raw_lapse
        else:
            lapse_rate_km = raw_lapse
            lapse_rate = raw_lapse / 1000.0

        if raw_lapse < 0:
            self.logger.warning(
                f"Negative LAPSE_RATE ({raw_lapse}) detected. "
                "This will make higher elevations warmer. "
                "Standard lapse rates should be positive in SYMFLUENCE."
            )

        if catchment_elev not in topo_data.columns and 'S_1_elev_mean' in topo_data.columns:
            catchment_elev = 'S_1_elev_mean'

        self.logger.debug(f"Pre-calculating lapse rate corrections (Rate: {lapse_rate_km:.2f} K/km)")

        # Guard the forcing-grid elevation before it enters the lapse term. A forcing
        # cell whose elevation failed to populate lands as 0.0 (unset attribute) or
        # -9999 (elevation-calculator nodata) in the intersection. Trusting it would
        # apply lapse_rate * (0 - S_1_elev) of spurious cooling -- roughly -9 K for a
        # 1400 m site -- freezing the forcing and corrupting snow/SWE. Fall back to the
        # catchment elevation (zero lapse) for such cells so the correction is a no-op
        # rather than a large fabricated bias.
        fe = topo_data[forcing_elev]
        ce = topo_data[catchment_elev]
        invalid_forcing_elev = (
            ~np.isfinite(fe)
            | (fe == 0.0)
            | (fe <= -100.0)
            | ((fe - ce).abs() > 4000.0)
        )
        n_invalid = int(invalid_forcing_elev.sum())
        if n_invalid:
            self.logger.warning(
                f"{n_invalid}/{len(topo_data)} forcing cell(s) have an invalid "
                f"elevation (0, nodata, or implausible vs the catchment); applying "
                f"zero lapse correction for those cells instead of a spurious bias."
            )
            fe = fe.where(~invalid_forcing_elev, ce)

        topo_data['lapse_values'] = (
            topo_data[weights] * lapse_rate * (fe - ce)
        )

        if gru_id == hru_id:
            lapse_values = topo_data.groupby([hru_id])['lapse_values'].sum().reset_index()
        else:
            lapse_values = topo_data.groupby([gru_id, hru_id])['lapse_values'].sum().reset_index()

        lapse_values = lapse_values.sort_values(hru_id).set_index(hru_id)
        self.logger.debug(f"Prepared lapse corrections for {len(lapse_values)} HRUs")
        self.logger.debug(f"Lapse values HRU count: {len(lapse_values)}")
        return lapse_values, lapse_rate

    def _process_forcing_batches(self, forcing_files, lapse_values, lapse_rate):
        """Process forcing files in memory-efficient batches."""
        total_files = len(forcing_files)
        batch_size = self._determine_batch_size(total_files)
        self.logger.debug(f"Processing files in batches of {batch_size}")

        for batch_start in range(0, total_files, batch_size):
            batch_end = min(batch_start + batch_size, total_files)
            batch_files = forcing_files[batch_start:batch_end]

            memory_before = psutil.Process().memory_info().rss / 1024**2
            self.logger.debug(f"Memory usage before batch: {memory_before:.1f} MB")

            for i, file in enumerate(batch_files):
                try:
                    self._process_single_file(file, lapse_values, lapse_rate)
                    if (i + 1) % 10 == 0 or batch_size <= 10:
                        processed_count = batch_start + i + 1
                        self.logger.debug(f"Processed {processed_count}/{total_files} forcing files")
                except Exception as e:  # noqa: BLE001 — wrap-and-raise to domain error
                    self.logger.error(f"Error processing file {file}: {str(e)}")
                    raise

            gc.collect()
            memory_after = psutil.Process().memory_info().rss / 1024**2
            self.logger.debug(
                f"Memory usage after batch: {memory_after:.1f} MB "
                f"(delta: {memory_after - memory_before:+.1f} MB)"
            )

    def _process_single_file(self, file: str, lapse_values: pd.DataFrame, lapse_rate: float):
        """
        Process a single forcing file with comprehensive fixes for SUMMA compatibility.

        Fixes:
        1. Time coordinate format (convert to seconds since reference)
        2. NaN values in forcing data (interpolation)
        3. Data validation and quality checks

        Args:
            file: Filename to process
            lapse_values: Pre-calculated lapse values
            lapse_rate: Lapse rate value
        """
        input_path = self.forcing_basin_path / file
        output_path = self.forcing_summa_path / file

        self.logger.debug(f"Processing file: {file}")

        # Use context manager and process efficiently
        with xr.open_dataset(input_path) as dat:
            # Create a copy to avoid modifying the original
            dat = dat.copy()

            # 0. NORMALIZE LEGACY VARIABLE NAMES TO CFIF
            from symfluence.core.modeling.cfif.variables import normalize_to_cfif
            dat = normalize_to_cfif(dat)

            # 1. FIX TIME COORDINATE FIRST
            dat = self._fix_time_coordinate_comprehensive(dat, file)

            # Find which HRU IDs exist in the forcing data but not in the lapse values
            valid_hru_mask = np.isin(dat['hruId'].values, lapse_values.index)

            # Log and filter invalid HRUs
            if not np.all(valid_hru_mask):
                missing_hrus = dat['hruId'].values[~valid_hru_mask]
                if len(missing_hrus) <= 10:
                    self.logger.warning(f"File {file}: Removing {len(missing_hrus)} HRU IDs without lapse values: {missing_hrus}")
                else:
                    self.logger.warning(f"File {file}: Removing {len(missing_hrus)} HRU IDs without lapse values")

                # Filter the dataset
                dat = dat.sel(hru=valid_hru_mask)

                if len(dat.hru) == 0:
                    raise ModelExecutionError(f"File {file}: No valid HRUs found after filtering")

            # 2. FIX NaN VALUES IN FORCING DATA
            dat = self._fix_nan_values(dat, file)

            # 2a. STANDARDIZE VARIABLE NAMES
            dat = self._standardize_variable_names(dat, file)

            # 2b. ENSURE REQUIRED VARIABLES EXIST
            dat = self._ensure_required_forcing_variables(dat, file)

            # 3. VALIDATE DATA RANGES
            dat = self._validate_and_fix_data_ranges(dat, file)

            # Apply data step (memory efficient - in-place operation)
            dat['data_step'] = self.data_step
            dat.data_step.attrs.update({
                'long_name': 'data step length in seconds',
                'units': 's'
            })

            # Update precipitation units if present
            if 'precipitation_flux' in dat:
                # Handle cases where intermediate remapping (e.g. EASYMORE)
                # might have converted to m/s but SUMMA expects kg m-2 s-1 (mm/s)
                if dat.precipitation_flux.attrs.get('units') == 'm s-1' and float(dat.precipitation_flux.mean()) < 1e-6:
                    self.logger.debug(f"File {file}: Converting pptrate from m s-1 to kg m-2 s-1 (x1000)")
                    dat['precipitation_flux'] = dat['precipitation_flux'] * 1000.0

                dat.precipitation_flux.attrs.update({
                    'units': 'kg m-2 s-1',
                    'long_name': 'Mean total precipitation rate'
                })

                # Apply lapse rate correction efficiently if enabled
            if (self._get_config_value(lambda: self.config.forcing.apply_lapse_rate)
                    and not dat.attrs.get('elevation_corrected', False)):
                # Get lapse values for the HRUs (vectorized operation)
                hru_lapse_values = lapse_values.loc[dat['hruId'].values, 'lapse_values'].values

                # Create correction array more efficiently, handling both (time, hru) and (hru, time)
                if dat['air_temperature'].dims == ('time', 'hru'):
                    lapse_correction = np.broadcast_to(hru_lapse_values[np.newaxis, :], dat['air_temperature'].shape)
                elif dat['air_temperature'].dims == ('hru', 'time'):
                    lapse_correction = np.broadcast_to(hru_lapse_values[:, np.newaxis], dat['air_temperature'].shape)
                else:
                    self.logger.warning(f"Unexpected airtemp dimensions {dat['air_temperature'].dims}, skipping lapse correction")
                    lapse_correction = 0

                # Store original attributes
                tmp_units = dat['air_temperature'].attrs.get('units', 'K')

                # Apply correction (in-place operation)
                if not isinstance(lapse_correction, int):
                    dat['air_temperature'].values += lapse_correction
                dat.air_temperature.attrs['units'] = tmp_units

                # Clean up temporary arrays
                del hru_lapse_values, lapse_correction

            # 4. FINAL VALIDATION BEFORE SAVING
            self._final_validation(dat, file)

            # Ensure hruId is int32 for SUMMA compatibility
            if 'hruId' in dat:
                dat['hruId'] = dat['hruId'].astype('int32')

            # Prepare encoding with time coordinate fix
            encoding: Dict[str, Any] = {
                str(var): {'zlib': True, 'complevel': 1, 'shuffle': True}
                for var in dat.data_vars
            }

            if 'hruId' in dat:
                encoding['hruId'] = {'dtype': 'int32', '_FillValue': None}

            # Ensure time coordinate is properly encoded for SUMMA
            encoding['time'] = {
                'dtype': 'float64',
                'zlib': True,
                'complevel': 1,
                '_FillValue': None
            }

            # Rename CFIF variables to SUMMA-native names for the Fortran executable
            from symfluence.core.modeling.cfif.variables import CFIF_TO_SUMMA_MAPPING
            summa_renames = {k: v for k, v in CFIF_TO_SUMMA_MAPPING.items() if k in dat}
            if summa_renames:
                dat = dat.rename(summa_renames)
                # Update encoding keys to match new variable names
                encoding = {
                    summa_renames.get(k, k): v for k, v in encoding.items()
                }

            # Write beside the target and swap it in atomically. A reader on
            # this shared directory must never observe a partially written
            # forcing file (SUMMA fails on one with a bare STOP 1 and no
            # output at all). os.replace is atomic, so a reader sees either
            # the old file or the new one.
            tmp_path = output_path.with_name(output_path.name + '.tmp')
            dat.to_netcdf(tmp_path, encoding=encoding)

            # Explicit cleanup
            dat.close()
            del dat

            try:
                os.replace(tmp_path, output_path)
                self._written_forcing_names.add(output_path.name)
            except OSError as exc:
                # On Windows the swap fails while another process holds the
                # target open. Say so loudly: silently leaving the old forcing
                # in place would feed the next run stale data.
                tmp_path.unlink(missing_ok=True)
                raise FileOperationError(
                    f"Could not replace forcing file {output_path.name}: {exc}. "
                    f"Another process is likely reading this domain's forcing "
                    f"while it is being regenerated."
                ) from exc


    def _infer_forcing_step_from_filenames(self, forcing_files: List[str]) -> int | None:
        return infer_forcing_step_from_filenames(forcing_files)

    def _determine_batch_size(self, total_files: int) -> int:
        """
        Determine optimal batch size based on available memory and file count.

        Args:
            total_files: Total number of files to process

        Returns:
            Optimal batch size
        """
        try:
            # Get available memory in MB
            available_memory = psutil.virtual_memory().available / 1024**2

            # Conservative estimate: assume each file uses ~50MB during processing
            # (this includes temporary arrays, xarray overhead, etc.)
            estimated_memory_per_file = 50

            # Use at most 70% of available memory for batch processing
            max_memory_for_batch = available_memory * 0.7

            # Calculate batch size based on memory constraint
            memory_based_batch_size = max(1, int(max_memory_for_batch / estimated_memory_per_file))

            # Set reasonable bounds
            min_batch_size = 1
            max_batch_size = min(100, total_files)  # Don't exceed 100 files per batch

            # Choose the most conservative estimate
            batch_size = max(min_batch_size, min(memory_based_batch_size, max_batch_size))

            self.logger.debug(f"Batch size calculation: available_memory={available_memory:.1f}MB, "
                            f"memory_based_size={memory_based_batch_size}, "
                            f"chosen_size={batch_size}")

            return batch_size

        except Exception as e:  # noqa: BLE001 — model execution resilience
            self.logger.warning(f"Could not determine optimal batch size: {str(e)}. Using default.", exc_info=True)
            return min(10, total_files)  # Conservative fallback

    def create_forcing_file_list(self):
        """
        Create a list of forcing files for SUMMA.

        This method performs the following steps:
        1. Determine the forcing dataset from the configuration
        2. Find all relevant forcing files in the SUMMA input directory
        3. Sort the files to ensure chronological order
        4. Write the sorted file list to a text file

        The resulting file list is used by SUMMA to locate and read the forcing data.

        Raises:
            FileNotFoundError: If no forcing files are found.
            IOError: If there are issues writing the file list.
        """
        self.logger.debug("Creating forcing file list")

        forcing_dataset = self._get_config_value(lambda: self.config.forcing.dataset)
        domain_name = self._get_config_value(lambda: self.config.domain.name)
        forcing_path = self.project_forcing_dir / "SUMMA_input"
        file_list_path = (
            self.setup_dir / self._get_config_value(lambda: self.config.model.summa.forcing_list)
        )

        forcing_dataset_upper = forcing_dataset.upper()

        # All datasets we *know* about and expect to behave like the others
        supported_datasets = {
            "CARRA",
            "ERA5",
            "RDRS",
            "CASR",
            "AORC",
            "CONUS404",
            "NEX-GDDP-CMIP6",
            "HRRR",
        }

        if forcing_dataset_upper in supported_datasets:
            prefix = f"{domain_name}_{forcing_dataset}"
        else:
            # Fall back to a generic prefix so future datasets still work,
            # but emit a warning so we notice.
            self.logger.warning(
                "Forcing dataset %s is not in the supported list %s; "
                "using generic prefix '%s_' for SUMMA forcing files.",
                forcing_dataset,
                supported_datasets,
                domain_name,
            )
            prefix = f"{domain_name}_"

        self.logger.debug(
            "Looking for SUMMA forcing files in %s with prefix '%s' and extension '.nc'",
            forcing_path,
            prefix,
        )

        if not forcing_path.exists():
            self.logger.error("Forcing SUMMA_input directory does not exist: %s", forcing_path)
            raise FileOperationError(f"SUMMA forcing directory not found: {forcing_path}")

        forcing_files = [
            f for f in os.listdir(forcing_path)
            if f.startswith(prefix) and f.endswith(".nc")
        ]

        if not forcing_files:
            self.logger.error(
                "No forcing files found for dataset %s in %s (prefix '%s')",
                forcing_dataset,
                forcing_path,
                prefix,
            )
            raise FileOperationError(
                f"No {forcing_dataset} forcing files found in {forcing_path}"
            )

        candidates = [forcing_path / name for name in forcing_files]
        if getattr(self, 'forcing_selector', None) is not None:
            candidates = self._select_run_files(candidates)
        else:
            from symfluence.core.modeling.forcing_naming import select_forcing_files
            candidates = select_forcing_files(
                candidates, self._get_config_value(lambda: self.config.domain.discretization))
        forcing_files = [path.name for path in self._select_forcing_by_time(candidates)]

        self.logger.info(
            "Found %d unique %s forcing files for SUMMA",
            len(forcing_files),
            forcing_dataset,
        )

        # SUMMA joins forcingPath and each listed name into a Fortran
        # character(len=256); a longer path is silently truncated and SUMMA then
        # stops with a FileNotFound on the cut-off name.
        too_long = [n for n in forcing_files if len(f"{forcing_path}/{n}") > SUMMA_PATH_MAX]
        if too_long:
            raise FileOperationError(
                f"SUMMA forcing path is {len(f'{forcing_path}/{too_long[0]}')} characters, over "
                f"SUMMA's {SUMMA_PATH_MAX}-character limit: {forcing_path}/{too_long[0]}. "
                "Use a shorter SYMFLUENCE_DATA_DIR or DOMAIN_NAME.")

        with open(file_list_path, "w", encoding="utf-8") as fobj:
            for fname in forcing_files:
                fobj.write(f"{fname}\n")

        self.logger.debug(
            "Forcing file list created at %s with %d files",
            file_list_path,
            len(forcing_files),
        )

    def _select_forcing_by_time(self, paths):
        """Prefer complete records over contained cache copies using NetCDF time.

        Consolidated CDS files and cache-hash filenames do not carry a single
        parseable date. Filename deduplication can therefore discard the newly
        extended record and silently leave a simulation without its later year.
        """
        records = []
        for path in paths:
            with xr.open_dataset(path) as ds:
                if 'time' not in ds or ds.sizes.get('time', 0) == 0:
                    raise FileOperationError(f'Forcing has no time records: {path}')
                times = pd.DatetimeIndex(ds.time.values)
                first, last = times[0], times[-1]
                if not times.is_monotonic_increasing or not times.is_unique:
                    raise FileOperationError(f'Forcing time is not strictly increasing: {path}')
            records.append((first, last, path, times))
        records.sort(key=lambda item: (item[0], -item[1].value, -len(item[2].name), item[2].name))
        selected: list[tuple[pd.Timestamp, pd.Timestamp, Path, pd.DatetimeIndex]] = []
        for first, last, path, times in records:
            if selected and last <= selected[-1][1] and times.isin(selected[-1][3]).all():
                self.logger.debug(f'Skipping contained forcing record: {path.name}')
                continue
            if selected and first < selected[-1][1]:
                raise FileOperationError(
                    f'Partially overlapping forcing records: {selected[-1][2].name} and {path.name}. '
                    'Consolidate the overlap before creating the SUMMA forcing list.')
            selected.append((first, last, path, times))
        return [item[2] for item in selected]

    def _filter_forcing_hru_ids(self, forcing_hru_ids):
        """
        Filter forcing HRU IDs against catchment shapefile to ensure consistency.

        Args:
            forcing_hru_ids: List or array of HRU IDs from forcing data

        Returns:
            Filtered list of HRU IDs that exist in catchment shapefile
        """
        forcing_hru_ids = list(forcing_hru_ids)
        try:
            shp = gpd.read_file(self.catchment_path / self.catchment_name)
            shp = shp.set_index(self.hruId)
            shp.index = shp.index.astype(int)
            available_hru_ids = set(shp.index.astype(int))
        except Exception as exc:  # noqa: BLE001 — model execution resilience
            self.logger.warning(
                "Unable to filter forcing HRU IDs against catchment shapefile: %s",
                exc,
                exc_info=True,
            )
            return forcing_hru_ids

        missing_hru_ids = [hru_id for hru_id in forcing_hru_ids if hru_id not in available_hru_ids]
        if missing_hru_ids:
            self.logger.warning(
                "Forcing HRU IDs not found in catchment shapefile; filtering missing IDs. "
                "Missing count: %s (showing first 10): %s",
                len(missing_hru_ids),
                missing_hru_ids[:10],
            )
            forcing_hru_ids = [hru_id for hru_id in forcing_hru_ids if hru_id in available_hru_ids]
        if len(forcing_hru_ids) == 0:
            raise ModelExecutionError("No forcing HRU IDs match catchment shapefile HRU IDs.")
        return forcing_hru_ids
