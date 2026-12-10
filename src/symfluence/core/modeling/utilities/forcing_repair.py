# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""Reusable NetCDF forcing-repair, variable-derivation, and validation mixin.

Provides calendar/leap-day repair, time-coordinate standardization, NaN filling,
physical variable derivation (specific humidity, longwave radiation, wind speed),
and physical-range validation for model forcing preprocessors.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, cast

import numpy as np
import pandas as pd
import xarray as xr

from symfluence.core.constants import PhysicalConstants
from symfluence.core.exceptions import ModelExecutionError

# Calendars whose time axis is already standard Gregorian.
STANDARD_CALENDARS = ('standard', 'gregorian', 'proleptic_gregorian')
# Calendars that differ only by omitting Feb 29.
NOLEAP_CALENDARS = ('noleap', '365_day')

# Backward-compatible private aliases
_STANDARD_CALENDARS = STANDARD_CALENDARS
_NOLEAP_CALENDARS = NOLEAP_CALENDARS


class ForcingRepairMixin:
    """Mixin providing NetCDF forcing time repair, NaN filling, and range validation."""

    def _insert_noleap_leap_days(self):
        """
        Insert interpolated Feb 29 forcing files for each leap year in the
        simulation period.  Called after the main batch processing loop when
        the source calendar is ``noleap`` or ``365_day``.

        For every leap year found in the processed forcing date range the
        method:
        1. Locates the processed files that contain the last step of Feb 28
           and the first step of Mar 1.
        2. Extracts those two boundary time-steps.
        3. Linearly interpolates the missing day at the forcing data step
           (24 steps for hourly data, 8 for 3-hourly, ...).
        4. Writes a new NetCDF file with the same encoding / compression as
           the existing files.

        The resulting files are named
        ``{domain}_{dataset}[_remapped_{token}]_leapday_{year}-02-29-00-00-00.nc``
        (with the HRU-set token of the source files, when they carry one) and are
        automatically picked up by ``create_forcing_file_list`` because they
        share the expected prefix.
        """
        import calendar

        self.logger.info("Scanning processed forcing files for leap-day insertion (source calendar: %s)",
                         self._source_calendar)

        # ------------------------------------------------------------------
        # 1. Discover the date range from existing processed files
        # ------------------------------------------------------------------
        prefix = f"{self.domain_name}_{self.forcing_dataset}".lower()
        # Leap-day files from an earlier run are rebuilt below, not read: they
        # must not be mistaken for source data already covering Feb 29.
        processed_files = sorted(
            f for f in os.listdir(self.forcing_summa_path)
            if f.lower().startswith(prefix) and f.endswith('.nc') and '_leapday_' not in f
        )
        # The directory is shared by every experiment on the domain, which may
        # run on other HRU sets (issue #339): read only this run's files.
        written = getattr(self, '_written_forcing_names', None)
        if written:
            processed_files = [f for f in processed_files if f in written]
        else:
            processed_files = [p.name for p in self._select_run_files(
                [self.forcing_summa_path / f for f in processed_files])]

        if not processed_files:
            self.logger.warning("No processed forcing files found – skipping leap-day insertion")
            return

        dates = [self._extract_forcing_date(f) for f in processed_files]
        dates = [d for d in dates if d is not None]

        if not dates:
            self.logger.warning("Could not extract dates from processed filenames – skipping leap-day insertion")
            return

        min_year = min(d.year for d in dates)
        max_year = max(d.year for d in dates)

        leap_years = [y for y in range(min_year, max_year + 1) if calendar.isleap(y)]
        if not leap_years:
            self.logger.info("No leap years in range %d–%d – nothing to insert", min_year, max_year)
            return

        # Reference date used for the seconds-since encoding
        reference_date = pd.Timestamp('1990-01-01 00:00:00')
        inserted = 0

        # The forcing step sets how many steps the missing day holds.
        step = float(self.data_step)
        seconds_per_day = 86400.0
        steps_per_day = int(round(seconds_per_day / step)) if step > 0 else 0
        if steps_per_day < 1 or abs(steps_per_day * step - seconds_per_day) > 1.0:
            raise ModelExecutionError(
                f"Cannot insert leap days into {self._source_calendar} forcing: the data step "
                f"({self.data_step} s) does not divide a day"
            )

        for year in leap_years:
            # The gap left by the source calendar: the last step before
            # Feb 29 00:00 and the first step from Mar 1 00:00.
            feb28_00_sec = (pd.Timestamp(f'{year}-02-28 00:00:00') - reference_date).total_seconds()
            feb29_00_sec = feb28_00_sec + seconds_per_day
            mar01_00_sec = feb29_00_sec + seconds_per_day
            mar02_00_sec = mar01_00_sec + seconds_per_day

            # ------------------------------------------------------------------
            # 2. Find the file(s) containing these boundary time-steps
            # ------------------------------------------------------------------
            boundary_ds = {}    # key: 'feb28' or 'mar01', value: xr.Dataset single-time slice
            boundary_sec: dict[str, float] = {}   # same keys, value: time of that slice (seconds since reference)
            has_feb29 = False
            feb28_source = ''

            for fname in processed_files:
                fpath = self.forcing_summa_path / fname
                try:
                    with xr.open_dataset(fpath, decode_times=False) as ds:
                        time_vals = np.asarray(ds['time'].values, dtype=np.float64)
                        if np.any((time_vals >= feb29_00_sec) & (time_vals < mar01_00_sec)):
                            has_feb29 = True
                            break
                        # Last step of Feb 28
                        candidates = np.flatnonzero((time_vals >= feb28_00_sec) & (time_vals < feb29_00_sec))
                        if candidates.size:
                            idx = int(candidates[np.argmax(time_vals[candidates])])
                            if 'feb28' not in boundary_sec or time_vals[idx] > boundary_sec['feb28']:
                                boundary_ds['feb28'] = ds.isel(time=idx).load()
                                feb28_source = fname
                                boundary_sec['feb28'] = float(time_vals[idx])
                        # First step of Mar 1
                        candidates = np.flatnonzero((time_vals >= mar01_00_sec) & (time_vals < mar02_00_sec))
                        if candidates.size:
                            idx = int(candidates[np.argmin(time_vals[candidates])])
                            if 'mar01' not in boundary_sec or time_vals[idx] < boundary_sec['mar01']:
                                boundary_ds['mar01'] = ds.isel(time=idx).load()
                                boundary_sec['mar01'] = float(time_vals[idx])
                except Exception as exc:  # noqa: BLE001 — model execution resilience
                    self.logger.debug("Could not read %s while scanning for leap-day boundaries: %s", fname, exc, exc_info=True)
                    continue

            if has_feb29:
                self.logger.info("Forcing already covers Feb 29 %d – no leap day to insert", year)
                continue

            if len(boundary_ds) < 2:
                self.logger.warning(
                    "Could not find the last Feb 28 step and/or the first Mar 1 step for %d – "
                    "skipping leap-day insertion for this year (found: %s)",
                    year, list(boundary_ds.keys())
                )
                continue

            # The two boundary steps must be exactly one day plus one step apart.
            gap = boundary_sec['mar01'] - boundary_sec['feb28']
            if abs(gap - (seconds_per_day + step)) > 1.0:
                raise ModelExecutionError(
                    f"Cannot insert the {year} leap day: Feb 28 and Mar 1 forcing are {gap:.0f} s apart, "
                    f"expected one day plus one {self.data_step} s step. The forcing has other gaps "
                    "around the leap day."
                )

            # ------------------------------------------------------------------
            # 3. Interpolate the missing day at the forcing step
            # ------------------------------------------------------------------
            feb29_secs = boundary_sec['feb28'] + step * np.arange(1, steps_per_day + 1, dtype=np.float64)

            ds_feb28 = boundary_ds['feb28']
            ds_mar01 = boundary_ds['mar01']

            # Linear interpolation between the two boundary steps, which are
            # steps_per_day + 1 steps apart: inserted step k (1-based) takes
            # weight k / (steps_per_day + 1) from the Mar 1 step.
            weights = np.arange(1, steps_per_day + 1, dtype=np.float64) / (steps_per_day + 1.0)

            # Build a new dataset
            # Start from the structure of the feb28 slice (has all vars, coords, attrs)
            data_vars = {}
            forcing_vars = [v for v in ds_feb28.data_vars if v != 'data_step']

            for var in forcing_vars:
                v28 = ds_feb28[var].values  # shape: (hru,) or scalar
                v01 = ds_mar01[var].values

                if np.ndim(v28) == 0:
                    # Scalar variable (e.g. hruId) – replicate
                    data_vars[var] = ('hru', np.full(1 if np.ndim(v28) == 0 else len(v28), v28))
                    continue

                # v28 and v01 are 1-D (hru,)
                nhru = len(v28)
                interp: np.ndarray = np.zeros((steps_per_day, nhru), dtype=np.float64)
                for h_idx, w in enumerate(weights):
                    interp[h_idx, :] = (1.0 - w) * v28 + w * v01

                data_vars[var] = (('time', 'hru'), interp)

            # Handle hruId – keep from source
            if 'hruId' in ds_feb28:
                data_vars['hruId'] = ('hru', ds_feb28['hruId'].values.copy())

            # data_step scalar
            data_vars['data_step'] = self.data_step

            coords = {
                'time': ('time', feb29_secs),
                'hru': ('hru', ds_feb28['hru'].values if 'hru' in ds_feb28.coords else np.arange(len(ds_feb28.hru))),
            }

            leap_ds = xr.Dataset(data_vars, coords=coords)

            # Copy variable attributes from source
            for var in leap_ds.data_vars:
                if var in ds_feb28:
                    leap_ds[var].attrs = dict(ds_feb28[var].attrs)

            # Set time attributes
            leap_ds['time'].attrs = {
                'units': 'seconds since 1990-01-01 00:00:00',
                'calendar': 'standard',
                'long_name': 'time',
                'axis': 'T',
            }

            leap_ds['data_step'] = self.data_step
            leap_ds['data_step'].attrs = {
                'long_name': 'data step length in seconds',
                'units': 's',
            }

            # Ensure hruId is int32
            if 'hruId' in leap_ds:
                leap_ds['hruId'] = leap_ds['hruId'].astype('int32')

            # ------------------------------------------------------------------
            # 4. Write the leap-day file
            # ------------------------------------------------------------------
            # Carry the HRU-set token of the files the day was built from, so
            # readers and the stale sweep treat it as part of the same set.
            from symfluence.core.modeling.forcing_naming import discretization_key_from_name
            token = discretization_key_from_name(feb28_source)
            marker = f"remapped_{token}_leapday" if token else "leapday"
            out_name = f"{self.domain_name}_{self.forcing_dataset}_{marker}_{year}-02-29-00-00-00.nc"
            out_path = self.forcing_summa_path / out_name

            encoding: dict[str, dict] = {
                str(v): {'zlib': True, 'complevel': 1, 'shuffle': True}
                for v in leap_ds.data_vars
            }
            if 'hruId' in leap_ds:
                encoding['hruId'] = {'dtype': 'int32', '_FillValue': None}
            encoding['time'] = {
                'dtype': 'float64',
                'zlib': True,
                'complevel': 1,
                '_FillValue': None,
            }

            leap_ds.to_netcdf(out_path, encoding=encoding)
            leap_ds.close()
            # Claim it so the stale sweep does not treat a file this run just
            # created as a leftover.
            getattr(self, '_written_forcing_names', set()).add(out_path.name)
            inserted += 1
            self.logger.debug("Inserted leap-day forcing file: %s", out_name)

        self.logger.info("Leap-day insertion complete: inserted %d leap-day file(s)", inserted)

    @staticmethod
    def _calendar_dates_to_standard(times, calendar: str) -> pd.DatetimeIndex:
        """Map calendar-aware (cftime) dates onto the standard calendar by date label.

        A ``noleap`` / ``365_day`` date exists unchanged in the standard
        calendar; the result simply has no Feb 29, which
        ``_insert_noleap_leap_days`` fills afterwards. Calendars whose dates
        do not map one-to-one (``360_day``, ``julian``, ...) are rejected.
        """
        if calendar not in _STANDARD_CALENDARS + _NOLEAP_CALENDARS:
            raise ModelExecutionError(
                f"Forcing time axis uses the '{calendar}' calendar, whose dates cannot be mapped "
                "date-for-date onto the standard calendar SUMMA uses. Convert the forcing to a "
                "standard calendar first."
            )
        try:
            return pd.DatetimeIndex(pd.to_datetime([t.isoformat() for t in times]))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ModelExecutionError(
                f"Could not express '{calendar}' forcing dates in the standard calendar: {exc}"
            ) from exc

    def _fix_time_coordinate_comprehensive(self, dataset: xr.Dataset, filename: str) -> xr.Dataset:
        """
        Fix time coordinate to ensure SUMMA compatibility using only the data's time coordinate.
        No filename parsing - just uses the actual time data which is always authoritative.

        Args:
            dataset: Input dataset
            filename: Filename for logging

        Returns:
            Dataset with corrected time coordinate
        """
        try:
            # Check if time exists in the dataset
            if 'time' not in dataset.dims and 'time' not in dataset.coords:
                raise ModelExecutionError("Dataset has no 'time' dimension or coordinate")

            # Use bracket notation to access time safely
            time_coord = dataset['time']

            self.logger.debug(f"File {filename}: Original time dtype: {time_coord.dtype}")

            # Detect source calendar before any conversion
            source_calendar = 'standard'
            if 'calendar' in time_coord.attrs:
                source_calendar = time_coord.attrs['calendar']
            elif hasattr(time_coord.values[0], 'calendar'):
                # cftime objects carry their calendar (e.g., DatetimeNoLeap)
                cal = getattr(time_coord.values[0], 'calendar', None)
                if cal:
                    source_calendar = cal
            # NEX-GDDP acquisition handler already converts all calendars
            # (noleap, 360_day, etc.) to standard Gregorian with explicit
            # calendar=standard encoding, so trust the detected calendar here.

            source_calendar = str(source_calendar).lower()
            self._source_calendar = source_calendar
            self.logger.debug(f"File {filename}: Detected source calendar: {source_calendar}")

            is_cftime = time_coord.dtype == object and hasattr(time_coord.values[0], 'calendar')
            numeric_units = (
                time_coord.attrs.get('units', '')
                if np.issubdtype(time_coord.dtype, np.number) else ''
            )

            # Convert any time format to pandas datetime first
            if time_coord.dtype.kind == 'M':  # datetime64
                pd_times = pd.to_datetime(time_coord.values)
            elif is_cftime:
                pd_times = self._calendar_dates_to_standard(time_coord.values, source_calendar)
            elif 'since' in numeric_units and source_calendar not in _STANDARD_CALENDARS:
                # Undecoded offsets in a non-standard calendar: decode them in
                # that calendar. Counting them in the standard calendar would
                # shift every date after the first leap day.
                import cftime
                decoded = cftime.num2date(time_coord.values, numeric_units, calendar=source_calendar)
                pd_times = self._calendar_dates_to_standard(np.atleast_1d(decoded), source_calendar)
            elif np.issubdtype(time_coord.dtype, np.number):
                if 'units' in time_coord.attrs and 'since' in time_coord.attrs['units']:
                    # Parse existing time units to understand the reference and time unit
                    units_str = time_coord.attrs['units']
                    if 'since' in units_str:
                        # Parse the time unit from the units string (e.g., "hours since", "days since")
                        parts = units_str.split()
                        time_unit_str = parts[0].lower() if parts else 'seconds'

                        # Map to pandas unit codes
                        unit_map = {
                            'seconds': 's', 'second': 's',
                            'hours': 'h', 'hour': 'h',
                            'days': 'D', 'day': 'D',
                            'minutes': 'm', 'minute': 'm'
                        }
                        pd_unit = unit_map.get(time_unit_str, 's')

                        reference_str = units_str.split('since ')[1]
                        self.logger.debug(f"File {filename}: Parsing time with unit='{pd_unit}' from '{time_unit_str}'")
                        pd_times = pd.to_datetime(time_coord.values, unit=pd_unit, origin=pd.Timestamp(reference_str))  # type: ignore[call-overload]
                    else:
                        # Assume seconds since unix epoch if no reference given
                        pd_times = pd.to_datetime(time_coord.values, unit='s')
                else:
                    # Try to interpret as seconds since unix epoch
                    pd_times = pd.to_datetime(time_coord.values, unit='s')
            else:
                # Try direct conversion
                pd_times = pd.to_datetime(time_coord.values)

            self.logger.debug(f"File {filename}: Time range from data: {pd_times[0]} to {pd_times[-1]}")

            # Get time step from config
            time_step_seconds = int(self._get_config_value(
                lambda: self.config.forcing.time_step_size,
                dict_key='FORCING_TIME_STEP_SIZE',
            ))

            # Convert to SUMMA's expected format: seconds since 1990-01-01 00:00:00
            reference_date = pd.Timestamp('1990-01-01 00:00:00')
            seconds_since_ref = (pd_times - reference_date).total_seconds().values

            # Ensure perfect integer seconds to avoid floating point precision issues
            seconds_since_ref = np.round(seconds_since_ref).astype(np.int64).astype(np.float64)

            # Replace the time coordinate
            dataset = dataset.assign_coords(time=seconds_since_ref)

            # Ensure time is monotonic
            dataset = dataset.sortby('time')

            # Set proper attributes for SUMMA. The axis above is in the
            # standard calendar whatever the source used, and must say so: a
            # source label such as 'noleap' would make any reader decode
            # these seconds into shifted dates.
            dataset.time.attrs = {
                'units': 'seconds since 1990-01-01 00:00:00',
                'calendar': 'standard',
                'long_name': 'time',
                'axis': 'T'
            }

            self.logger.debug(f"File {filename}: Final time range: {seconds_since_ref[0]:.0f} to {seconds_since_ref[-1]:.0f} seconds")

            # Validate the conversion
            if len(seconds_since_ref) == 0:
                raise ModelExecutionError("Empty time coordinate after conversion")

            if np.any(np.isnan(seconds_since_ref)):
                raise ModelExecutionError("NaN values in converted time coordinate")

            # Check time step consistency (but don't force it - preserve actual data timing)
            if len(seconds_since_ref) > 1:
                time_diffs = np.diff(seconds_since_ref)
                expected_step = time_step_seconds

                # Check if most time steps match expected (allowing for some variability)
                step_matches = np.abs(time_diffs - expected_step) < (expected_step * 0.01)  # 1% tolerance
                match_percentage = np.sum(step_matches) / len(step_matches) * 100

                if match_percentage < 90:
                    self.logger.warning(f"File {filename}: Only {match_percentage:.1f}% of time steps match expected step size")
                    actual_median_step = int(np.median(time_diffs))
                    self.logger.warning(
                        f"File {filename}: Expected step: {expected_step}s, Actual median: {actual_median_step:.0f}s"
                    )
                    if actual_median_step > 0 and abs(actual_median_step - expected_step) > expected_step * 0.01:
                        self.logger.warning(
                            f"File {filename}: Updating data_step from {self.data_step}s to {actual_median_step}s "
                            f"based on actual forcing timestep"
                        )
                        self.data_step = actual_median_step
                else:
                    self.logger.debug(f"File {filename}: Time steps are consistent ({match_percentage:.1f}% match)")

            return dataset

        except Exception as e:  # noqa: BLE001 — wrap-and-raise to domain error
            self.logger.error(f"File {filename}: Error fixing time coordinate: {str(e)}")
            raise ModelExecutionError(f"Cannot fix time coordinate in file {filename}: {str(e)}") from e

    def _fix_nan_values(self, dataset: xr.Dataset, filename: str) -> xr.Dataset:
        """
        Fix NaN values in forcing data through interpolation and filling.
        Handles CASR data pattern where only every 3rd temperature value is valid.

        Args:
            dataset: Input dataset
            filename: Filename for logging

        Returns:
            Dataset with NaN values filled
        """
        forcing_vars = ['air_temperature', 'surface_air_pressure', 'specific_humidity', 'wind_speed', 'precipitation_flux', 'surface_downwelling_longwave_flux', 'surface_downwelling_shortwave_flux']

        for var in forcing_vars:
            if var not in dataset:
                continue

            var_data = dataset[var]

            # Count NaN values
            nan_count = np.isnan(var_data.values).sum()
            total_count = var_data.size

            if nan_count > 0:
                nan_percentage = (nan_count / total_count) * 100

                # Apply interpolation strategy based on variable type
                if var == 'precipitation_flux':
                    # For precipitation, fill NaN with 0 (no precipitation)
                    filled_data = var_data.fillna(0.0)
                    self.logger.debug(f"File {filename}: Filled {var} NaN values with 0")

                elif var in ['surface_downwelling_shortwave_flux']:
                    # For solar radiation, interpolate during day, zero at night
                    filled_data = var_data.interpolate_na(dim='time', method='linear')
                    filled_data = filled_data.ffill(dim='time').bfill(dim='time')
                    filled_data = filled_data.fillna(0.0)
                    self.logger.debug(f"File {filename}: Interpolated {var} NaN values")

                elif var == 'air_temperature' and nan_percentage > 50:
                    # Special handling for CASR temperature pattern (high NaN percentage)

                    # Use scipy cubic interpolation for better results with sparse temperature data
                    try:
                        from scipy import interpolate
                        filled_data = var_data.copy()

                        # Process each HRU separately
                        for hru_idx in range(var_data.shape[-1] if len(var_data.shape) == 2 else 1):
                            if len(var_data.shape) == 2:
                                temp_values = var_data.values[:, hru_idx]
                            else:
                                temp_values = var_data.values

                            # Find valid (non-NaN) indices
                            valid_mask = ~np.isnan(temp_values)
                            valid_indices = np.where(valid_mask)[0]
                            valid_values = temp_values[valid_mask]

                            if len(valid_values) >= 2:
                                # Use cubic for smooth interpolation if enough points, otherwise linear
                                # Avoid extrapolation with cubic as it can produce wild values at boundaries
                                kind = 'cubic' if len(valid_values) >= 4 else 'linear'

                                f = interpolate.interp1d(
                                    valid_indices,
                                    valid_values,
                                    kind=kind,
                                    bounds_error=False,
                                    fill_value=(valid_values[0], valid_values[-1])
                                )

                                # Interpolate all time steps
                                all_indices = np.arange(len(temp_values))
                                interpolated_values = f(all_indices)

                                # Update the data
                                if len(var_data.shape) == 2:
                                    filled_data.values[:, hru_idx] = interpolated_values
                                else:
                                    filled_data.values[:] = interpolated_values
                            else:
                                # Not enough valid values, use default
                                if len(var_data.shape) == 2:
                                    filled_data.values[:, hru_idx] = PhysicalConstants.KELVIN_OFFSET  # 0°C
                                else:
                                    filled_data.values[:] = PhysicalConstants.KELVIN_OFFSET

                        # Clip to reasonable temperature range
                        filled_data = filled_data.clip(min=200.0, max=350.0)

                    except ImportError:
                        self.logger.warning(f"File {filename}: scipy not available, using xarray interpolation")
                        filled_data = var_data.interpolate_na(dim='time', method='linear')
                        filled_data = filled_data.ffill(dim='time').bfill(dim='time')
                        filled_data = filled_data.fillna(PhysicalConstants.KELVIN_OFFSET)
                        filled_data = filled_data.clip(min=200.0, max=350.0)

                    self.logger.debug(f"File {filename}: Applied CASR temperature interpolation")

                elif nan_percentage > 80:  # Only reject if >80% NaN for non-temperature variables
                    self.logger.error(f"File {filename}: Too many NaN values in {var} ({nan_percentage:.1f}%)")
                    raise ModelExecutionError(f"Variable {var} has too many NaN values to interpolate reliably")

                else:
                    # Standard interpolation for other variables
                    filled_data = var_data.interpolate_na(dim='time', method='linear')
                    filled_data = filled_data.ffill(dim='time').bfill(dim='time')

                    # If still NaN, use reasonable defaults
                    if np.any(np.isnan(filled_data.values)):
                        if var == 'air_temperature':
                            default_val = PhysicalConstants.KELVIN_OFFSET  # 0°C in Kelvin
                        elif var == 'surface_air_pressure':
                            default_val = 101325.0  # Standard pressure in Pa
                        elif var == 'specific_humidity':
                            default_val = 0.005  # Reasonable specific humidity
                        elif var == 'wind_speed':
                            default_val = 2.0  # Light wind in m/s
                        elif var == 'surface_downwelling_longwave_flux':
                            default_val = 300.0  # Reasonable longwave radiation
                        else:
                            default_val = 0.0

                        filled_data = filled_data.fillna(default_val)
                        self.logger.warning(f"File {filename}: Used default value {default_val} for remaining {var} NaN values")

                    self.logger.debug(f"File {filename}: Interpolated {var} NaN values")

                # Replace the variable in dataset
                dataset[var] = filled_data

                # Verify no NaN values remain
                remaining_nans = np.isnan(dataset[var].values).sum()
                if remaining_nans > 0:
                    self.logger.error(f"File {filename}: Still have {remaining_nans} NaN values in {var} after fixing")
                    raise ModelExecutionError(f"Failed to remove all NaN values from {var}")

        return dataset

    def _standardize_variable_names(self, dataset: xr.Dataset, filename: str) -> xr.Dataset:
        """
        Standardize variable names to SUMMA conventions.

        Maps common alternative variable names to SUMMA expected names.
        This handles datasets that use non-standard naming conventions.

        Args:
            dataset: Input dataset with potentially non-standard variable names
            filename: Filename for logging

        Returns:
            Dataset with standardized variable names
        """
        # Common variable name aliases that need mapping
        name_mappings = {
            # Pressure variations
            'pressure': 'surface_air_pressure',
            'press': 'surface_air_pressure',
            'sp': 'surface_air_pressure',
            'surface_pressure': 'surface_air_pressure',
            # Humidity variations
            'r2': 'relative_humidity',
            'rh': 'relative_humidity',
            'relative_humidity': 'relative_humidity',
            'rh2m': 'relative_humidity',
            '2m_relative_humidity': 'relative_humidity',
            # Temperature variations
            't2m': 'air_temperature',
            'temp': 'air_temperature',
            'temperature': 'air_temperature',
            '2m_temperature': 'air_temperature',
            # Wind components
            'u10': 'eastward_wind',
            'v10': 'northward_wind',
            'u_component_of_wind': 'eastward_wind',
            'v_component_of_wind': 'northward_wind',
        }

        # Apply mappings for variables that exist
        rename_dict = {}
        for old_name, new_name in name_mappings.items():
            if old_name in dataset and new_name not in dataset:
                rename_dict[old_name] = new_name

        if rename_dict:
            self.logger.debug(f"File {filename}: Renaming variables: {rename_dict}")
            dataset = dataset.rename(rename_dict)

        return dataset

    def _compute_specific_humidity(
        self, T: xr.DataArray, RH: xr.DataArray, P: xr.DataArray
    ) -> xr.DataArray:
        """
        Calculate specific humidity from temperature, relative humidity, and pressure.

        Uses the Magnus approximation formula for saturation vapor pressure.

        Args:
            T: Temperature in Kelvin
            RH: Relative humidity (0-100)
            P: Pressure in Pa

        Returns:
            Specific humidity (kg/kg)
        """
        # Convert to Celsius
        T_celsius = T - 273.15

        # Saturation vapor pressure (Magnus formula)
        es = 611.2 * np.exp(17.67 * T_celsius / (T_celsius + 243.5))

        # Actual vapor pressure
        e = (RH / 100.0) * es

        # Specific humidity
        spechum = (0.622 * e) / (P - 0.378 * e)

        # Set attributes
        spechum.attrs = {
            'units': 'kg kg-1',
            'long_name': 'specific humidity',
            'standard_name': 'specific_humidity'
        }

        return spechum

    def _estimate_longwave_radiation(self, T: xr.DataArray) -> xr.DataArray:
        """
        Estimate incoming longwave radiation from air temperature.

        This is a rough estimate based on air temperature, assuming clear-sky
        conditions. Uses a simplified empirical relationship where LW increases
        with temperature. Should only be used when LWRadAtm is not available.

        Args:
            T: Air temperature in Kelvin

        Returns:
            Estimated longwave radiation (W/m²)
        """
        # Simple empirical relationship: LW ≈ 200 + 0.8*T (W/m²)
        # This gives reasonable values:
        #   T = 273K (0°C):  ~218 W/m² (cold, clear sky)
        #   T = 288K (15°C): ~230 W/m² (moderate)
        #   T = 303K (30°C): ~242 W/m² (warm, clear sky)
        #
        # More sophisticated would be: σ * ε * T^4
        # where ε is atmospheric emissivity (~0.7-0.9 depending on humidity)
        # but we don't have humidity data here

        # Use a more conservative approach: Stefan-Boltzmann with effective emissivity
        # Effective clear-sky emissivity typically ranges from 0.7 to 0.85
        # We'll use 0.75 as a reasonable middle ground
        sigma = 5.67e-8  # Stefan-Boltzmann constant (W m-2 K-4)
        emissivity = 0.75  # Effective atmospheric emissivity for clear sky

        LW = emissivity * sigma * T ** 4

        # Set attributes
        LW.attrs = {
            'units': 'W m-2',
            'long_name': 'estimated incoming longwave radiation',
            'standard_name': 'surface_downwelling_longwave_flux_in_air',
            'note': 'Estimated using simplified clear-sky emissivity (0.75) - use with caution'
        }

        return LW

    def _compute_wind_speed(
        self, u: xr.DataArray, v: xr.DataArray
    ) -> xr.DataArray:
        """
        Calculate wind speed magnitude from u and v components.

        Args:
            u: Eastward wind component (m/s)
            v: Northward wind component (m/s)

        Returns:
            Wind speed magnitude (m/s)
        """
        windspd = cast(xr.DataArray, np.sqrt(u ** 2 + v ** 2))

        # Set attributes
        windspd.attrs = {
            'units': 'm s-1',
            'long_name': 'wind speed',
            'standard_name': 'wind_speed'
        }

        return windspd

    def _ensure_required_forcing_variables(self, dataset: xr.Dataset, filename: str) -> xr.Dataset:
        """
        Ensure all required forcing variables exist in the dataset.

        Some forcing products (e.g., CARRA) can omit variables like LWRadAtm.
        SUMMA expects a full set of forcing variables, so add missing variables
        with reasonable defaults and log a warning.
        """
        # Auto-rename legacy SUMMA-style variable names to CFIF if present
        from symfluence.core.modeling.cfif.variables import normalize_to_cfif
        dataset = normalize_to_cfif(dataset)

        required_vars = ['air_temperature', 'surface_air_pressure', 'specific_humidity', 'wind_speed', 'precipitation_flux', 'surface_downwelling_longwave_flux', 'surface_downwelling_shortwave_flux']
        defaults = {
            'air_temperature': PhysicalConstants.KELVIN_OFFSET,   # 0°C in Kelvin
            'surface_air_pressure': 101325.0, # Standard pressure in Pa
            'specific_humidity': 0.005,    # Reasonable specific humidity
            'wind_speed': 2.0,      # Light wind in m/s
            'precipitation_flux': 0.0,      # No precipitation
            'surface_downwelling_longwave_flux': 300.0,   # Reasonable longwave radiation W/m^2
            'surface_downwelling_shortwave_flux': 0.0      # Default shortwave radiation W/m^2
        }
        units = {
            'air_temperature': 'K',
            'surface_air_pressure': 'Pa',
            'specific_humidity': 'kg/kg',
            'wind_speed': 'm/s',
            'precipitation_flux': 'mm/s',
            'surface_downwelling_longwave_flux': 'W/m2',
            'surface_downwelling_shortwave_flux': 'W/m2'
        }

        # Check for missing required variables and try to compute them
        missing_vars = [var for var in required_vars if var not in dataset]

        if missing_vars:
            # Try to compute missing variables from available data
            computed_vars = []

            for var in missing_vars[:]:  # Use slice to allow modification during iteration
                if var == 'specific_humidity' and 'relative_humidity' in dataset and 'air_temperature' in dataset and 'surface_air_pressure' in dataset:
                    # Compute specific humidity from relative humidity
                    self.logger.debug(f"File {filename}: Computing spechum from relhum, airtemp, airpres")
                    dataset['specific_humidity'] = self._compute_specific_humidity(
                        dataset['air_temperature'],
                        dataset['relative_humidity'],
                        dataset['surface_air_pressure']
                    )
                    missing_vars.remove(var)
                    computed_vars.append(var)

                elif var == 'wind_speed' and 'eastward_wind' in dataset and 'northward_wind' in dataset:
                    # Compute wind speed from components
                    self.logger.debug(f"File {filename}: Computing windspd from windspd_u and windspd_v")
                    dataset['wind_speed'] = self._compute_wind_speed(
                        dataset['eastward_wind'],
                        dataset['northward_wind']
                    )
                    missing_vars.remove(var)
                    computed_vars.append(var)

                elif var == 'surface_downwelling_longwave_flux' and 'air_temperature' in dataset:
                    # Estimate longwave radiation from temperature
                    self.logger.warning(
                        f"File {filename}: LWRadAtm missing - estimating from airtemp. "
                        "This is a rough approximation and may affect model accuracy."
                    )
                    dataset['surface_downwelling_longwave_flux'] = self._estimate_longwave_radiation(dataset['air_temperature'])
                    missing_vars.remove(var)
                    computed_vars.append(var)

            # If still missing variables, raise error
            if missing_vars:
                available_vars = list(dataset.data_vars)
                error_msg = (
                    f"Missing required forcing variables in {filename}: {missing_vars}\n"
                    f"Available variables: {available_vars}\n"
                )

                if computed_vars:
                    error_msg += f"Successfully computed: {computed_vars}\n"

                error_msg += (
                    "\nSUMMA requires the following forcing variables:\n"
                )
                for var in missing_vars:
                    error_msg += f"  - {var} ({units.get(var, 'unknown units')})\n"

                error_msg += (
                    f"\nTo fix this issue:\n"
                    f"1. Ensure your forcing data source provides these variables\n"
                    f"2. Check variable naming conventions in your forcing files\n"
                    f"3. Verify forcing preprocessing pipeline includes all required variables\n"
                    f"\nNote: Previous versions filled missing variables with defaults "
                    f"({', '.join(f'{v}={defaults[v]}' for v in missing_vars[:3])}...), "
                    f"but this can produce physically unrealistic results."
                )
                raise ModelExecutionError(error_msg)

        return dataset

    def _validate_and_fix_data_ranges(self, dataset: xr.Dataset, filename: str) -> xr.Dataset:
        """
        Validate and fix unrealistic data ranges that could cause SUMMA to fail.

        Args:
            dataset: Input dataset
            filename: Filename for logging

        Returns:
            Dataset with validated data ranges
        """
        # Define reasonable ranges for variables
        valid_ranges = {
            'air_temperature': (200.0, 350.0),      # -73°C to 77°C
            'surface_air_pressure': (50000.0, 110000.0), # 50-110 kPa
            'specific_humidity': (0.0, 0.1),          # 0-100 g/kg
            'wind_speed': (0.0, 100.0),        # 0-100 m/s
            'precipitation_flux': (0.0, 0.1),          # 0-360 mm/hr in mm/s
            'surface_downwelling_longwave_flux': (50.0, 600.0),      # Longwave radiation W/m²
            'surface_downwelling_shortwave_flux': (0.0, 1500.0)       # Shortwave radiation W/m²
        }

        # Tolerances for clipping trivially out-of-range values (e.g., interpolation artifacts)
        # Values within this absolute tolerance of the boundary are clipped with a warning
        # Values beyond this tolerance trigger an error
        clip_tolerances = {
            'air_temperature': 1.0,        # 1 K
            'surface_air_pressure': 500.0,      # 500 Pa
            'specific_humidity': 0.001,      # 0.001 kg/kg
            'wind_speed': 0.5,        # 0.5 m/s
            'precipitation_flux': 0.001,      # 0.001 mm/s
            'surface_downwelling_longwave_flux': 10.0,      # 10 W/m²
            'surface_downwelling_shortwave_flux': 10.0,      # 10 W/m²
        }

        out_of_range_errors = []

        for var, (min_val, max_val) in valid_ranges.items():
            if var not in dataset:
                continue

            var_data = dataset[var]
            tolerance = clip_tolerances.get(var, 0.0)

            # Clip values that are trivially out of range (within tolerance)
            below_min_trivial = (var_data < min_val) & (var_data >= min_val - tolerance)
            above_max_trivial = (var_data > max_val) & (var_data <= max_val + tolerance)
            trivial_count = int(below_min_trivial.sum()) + int(above_max_trivial.sum())

            if trivial_count > 0:
                self.logger.warning(
                    f"File {filename}: Clipping {trivial_count} trivially out-of-range "
                    f"{var} values to [{min_val}, {max_val}] (within tolerance {tolerance})"
                )
                dataset[var] = var_data.clip(min=min_val, max=max_val)
                var_data = dataset[var]

            # Check for remaining out-of-range values (beyond tolerance)
            below_min_count = int((var_data < min_val).sum())
            above_max_count = int((var_data > max_val).sum())

            if below_min_count > 0 or above_max_count > 0:
                var_min = float(var_data.min())
                var_max = float(var_data.max())
                var_mean = float(var_data.mean())

                error_details = (
                    f"  {var}: {below_min_count + above_max_count} values out of range [{min_val}, {max_val}]\n"
                    f"    Actual range: [{var_min:.3f}, {var_max:.3f}], mean: {var_mean:.3f}\n"
                )

                # Provide specific guidance based on variable
                if var == 'air_temperature':
                    if var_mean < 100:
                        error_details += "    → Temperature appears to be in °C, expected Kelvin. Add 273.15\n"
                    elif var_max > 350:
                        error_details += "    → Temperature values unrealistically high. Check source data.\n"
                elif var == 'surface_air_pressure':
                    if var_mean < 1000:
                        error_details += "    → Pressure appears to be in hPa or kPa, expected Pa. Multiply by 100 or 1000\n"
                elif var == 'precipitation_flux':
                    if var_max > 0.1:
                        error_details += "    → Precipitation rate too high. Expected mm/s, got mm/day or mm/hour?\n"
                elif var == 'specific_humidity':
                    if var_max > 0.1:
                        error_details += "    → Specific humidity too high. Expected kg/kg, got g/kg? Divide by 1000\n"

                out_of_range_errors.append(error_details)

        if out_of_range_errors:
            error_msg = (
                f"Out-of-range forcing values detected in {filename}:\n\n"
                + "".join(out_of_range_errors) +
                "\nThese values are outside physically realistic ranges and will cause SUMMA to fail or produce incorrect results.\n"
                "Please check:\n"
                "1. Unit conversions in your forcing data pipeline\n"
                "2. Source data quality and processing steps\n"
                "3. Variable naming and mapping conventions\n\n"
                "Note: Previous versions silently clipped out-of-range values, which could hide data issues and invalidate results."
            )
            raise ModelExecutionError(error_msg)

        return dataset

    def _final_validation(self, dataset: xr.Dataset, filename: str):
        """
        Final validation to ensure dataset is ready for SUMMA.

        Args:
            dataset: Dataset to validate
            filename: Filename for logging
        """
        # Check time coordinate
        time_coord = dataset.time

        if not np.issubdtype(time_coord.dtype, np.number):
            raise ModelExecutionError(f"File {filename}: Time coordinate is not numeric after fixing")

        if 'units' not in time_coord.attrs or 'since' not in time_coord.attrs['units']:
            raise ModelExecutionError(f"File {filename}: Time coordinate missing proper units")

        # Check for any remaining NaN values in critical variables
        critical_vars = ['air_temperature', 'surface_air_pressure', 'specific_humidity', 'wind_speed']
        for var in critical_vars:
            if var in dataset:
                nan_count = np.isnan(dataset[var].values).sum()
                if nan_count > 0:
                    raise ModelExecutionError(f"File {filename}: Variable {var} still has {nan_count} NaN values")

        # Check that all arrays have consistent shapes
        expected_shape = (len(dataset.time), len(dataset.hru))
        for var in dataset.data_vars:
            if var not in ['data_step', 'latitude', 'longitude', 'hruId'] and hasattr(dataset[var], 'shape'):
                if dataset[var].shape != expected_shape:
                    self.logger.warning(f"File {filename}: Variable {var} has unexpected shape {dataset[var].shape}, "
                                    f"expected {expected_shape}")

        self.logger.debug(f"File {filename}: Passed final validation for SUMMA compatibility")
