# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""Meteorological forcing acquisition coordinator mixin."""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import xarray as xr

from ._facade import _svc


class ForcingAcquisitionMixin:
    """Coordinates CLOUD, MAF, and protocol-backend forcing acquisition."""

    def _expected_forcing_times(self, dataset: str) -> Optional[pd.DatetimeIndex]:
        start = self._get_config_value(lambda: self.config.domain.time_start, dict_key='EXPERIMENT_TIME_START')
        end = self._get_config_value(lambda: self.config.domain.time_end, dict_key='EXPERIMENT_TIME_END')
        return _svc().expected_forcing_times(dataset, start, end)

    def _cached_forcing_has_expected_times(
        self, cached_file: Path, expected_times: pd.DatetimeIndex
    ) -> bool:
        try:
            with xr.open_dataset(cached_file) as ds:
                if "time" not in ds:
                    return False
                actual_times = pd.to_datetime(ds["time"].values)
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            self.logger.warning(f"Failed to validate cached forcing file {cached_file}: {exc}")
            return False

        if len(actual_times) < len(expected_times):
            return False

        return actual_times[0] <= expected_times[0] and actual_times[-1] >= expected_times[-1]

    def _forcing_request_facts(self, forcing_dataset: str):
        """Window/variables for a forcing request, resolved exactly once.

        Returns ``(window, variables)`` where ``window`` is an ISO-string
        ``(start, end)`` tuple (or ``None``) and ``variables`` a frozenset of
        requested names (or ``None`` = dataset default).
        """
        time_start = self._get_config_value(lambda: self.config.domain.time_start)
        time_end = self._get_config_value(lambda: self.config.domain.time_end)
        dataset_vars_key = f"{forcing_dataset.upper()}_VARS"
        variables = self._get_config_value(lambda: None, default=None, dict_key=dataset_vars_key)
        defaults = None
        if variables is None:
            defaults = self._get_config_value(lambda: self.config.forcing.variables, dict_key='FORCING_VARIABLES')
        return _svc().forcing_request_facts(time_start, time_end, variables, defaults)

    def _maybe_select_protocol_backend(self, forcing_dataset: str):
        """Consult the AcquisitionBackend selector — only once it can matter.

        Returns ``None`` (meaning "use the existing dispatch unchanged")
        unless BOTH hold: (a) at least one non-native backend is registered
        under the protocol (e.g. the cfs plugin's CommunityForcingBackend),
        and (b) the selector resolves the request to that non-native backend.
        Selection honours ``DATA_ACCESS`` priority, per-dataset
        ``<DATASET>_BACKEND`` pins, capability variable/window checks, and the
        parity-gate policy (ungraded datasets refused unless
        ``ALLOW_UNGATED_BACKENDS``). Without a non-native backend installed,
        cloud/community/MAF behavior is bit-identical to the legacy dispatch.
        """
        from symfluence.core.registries import R

        non_native = [k for k in R.acquisition_backends.keys() if k != 'native']
        if not non_native:
            return None

        from symfluence.data.backends.errors import AcquisitionError
        from symfluence.data.backends.selection import select_backend

        window, variables = self._forcing_request_facts(forcing_dataset)
        try:
            backend = select_backend(
                forcing_dataset, self.config,
                variables=variables, window=window, logger=self.logger,
            )
        except AcquisitionError as exc:
            self.logger.info(
                f"Acquisition-backend selection declined for {forcing_dataset} ({exc}); "
                f"using the existing dispatch."
            )
            return None
        if getattr(backend, 'name', 'native') == 'native':
            return None  # native == the existing dispatch below, untouched
        return backend

    def _protocol_backend_cache(self):
        """The raw-forcing cache, configured exactly like the legacy path's."""
        return _svc().RawForcingCache(
            cache_root=self.data_dir / 'cache' / 'raw_forcing',
            max_size_gb=self._get_config_value(
                lambda: None,
                default=3.0, dict_key='FORCING_CACHE_SIZE_GB'),
            ttl_days=self._get_config_value(
                lambda: None,
                default=30, dict_key='FORCING_CACHE_TTL_DAYS'),
            enable_checksum=self._get_config_value(
                lambda: None,
                default=True, dict_key='FORCING_CACHE_CHECKSUM'),
        )

    @staticmethod
    def _declared_schema_for(backend, forcing_dataset: str) -> str:
        """The schema the backend declares for a dataset (capability lookup)."""
        wanted = forcing_dataset.lower()
        try:
            for cap in backend.capabilities():
                if cap.dataset_id.lower() == wanted:
                    return str(cap.schema)
        except (AttributeError, TypeError, ValueError, KeyError, RuntimeError, ImportError):
            pass  # capability probing must never break acquisition; key degrades to 'unknown'
        return 'unknown'

    def _restore_protocol_cache_hit(self, meta: dict, raw_data_dir: Path, cached_file: Path) -> bool:
        """Restore a protocol-path cache entry: raw file + sidecar manifest.

        Returns False when the entry predates manifest-aware caching (treated
        as a miss: without the manifest, downstream schema dispatch would
        silently fall back to the native heuristics path).
        """
        import shutil

        from symfluence.data.backends.contract import (
            MANIFEST_FILENAME,
            validate_manifest,
        )

        payload = meta.get('manifest')
        if not isinstance(payload, dict):
            return False
        dest = raw_data_dir / str(meta.get('original_name') or cached_file.name)
        shutil.copy(cached_file, dest)
        payload = dict(payload)
        payload['paths'] = [str(dest)]
        try:
            validate_manifest(payload)
        except ValueError as exc:
            self.logger.warning(f"Cached acquisition manifest invalid ({exc}); re-acquiring.")
            dest.unlink(missing_ok=True)
            return False
        import json as _json
        (raw_data_dir / MANIFEST_FILENAME).write_text(
            _json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding='utf-8')
        self.logger.info(f"✓ Restored cached protocol-backend forcing to: {dest}")
        return True

    def _acquire_forcing_via_protocol_backend(self, backend, forcing_dataset: str):
        """Acquire forcing through a protocol backend (non-native).

        Builds the :class:`AcquisitionRequest` from config exactly as the
        legacy path resolves bbox/window/variables and lets the backend
        deliver into ``raw_data/``. The declared-schema result (and its
        sidecar manifest, written by the backend) drives downstream dispatch.

        Cache: keyed structurally on (dataset, bbox, window, variables,
        schema, backend) — the schema/backend salt is part of the key, so
        protocol-path entries never collide with the legacy path's
        ``DATA_ACCESS``-salted entries. The sidecar manifest is stored in the
        cache metadata and restored on hit, keeping schema dispatch intact
        for resumed runs.
        """
        import json as _json

        from symfluence.data.backends.contract import (
            AcquisitionRequest,
            CredentialContext,
            build_manifest,
        )

        bbox_str = self._resolve_bounding_box("forcing")
        north, west, south, east = (float(part) for part in bbox_str.split('/'))

        raw_data_dir = _svc().resolve_data_subdir(self.project_dir, 'forcing') / 'raw_data'
        raw_data_dir.mkdir(parents=True, exist_ok=True)

        window, variables = self._forcing_request_facts(forcing_dataset)
        schema = self._declared_schema_for(backend, forcing_dataset)

        cache = self._protocol_backend_cache()
        cache_key = cache.generate_cache_key(
            dataset=forcing_dataset,
            bbox=bbox_str,
            time_start=window[0] if window else '',
            time_end=window[1] if window else '',
            variables=sorted(variables) if variables else None,
            backend=f"{getattr(backend, 'name', 'backend')}:{schema}",
        )

        force_download = self._get_config_value(lambda: self.config.data.force_download, dict_key='FORCE_DOWNLOAD')
        if not force_download:
            cached_file = cache.get(cache_key)
            if cached_file is not None:
                meta_path = cache.cache_root / f"{cache_key}.meta.json"
                try:
                    meta = _json.loads(meta_path.read_text(encoding='utf-8'))
                except (OSError, _json.JSONDecodeError):
                    meta = {}
                if self._restore_protocol_cache_hit(meta, raw_data_dir, cached_file):
                    return None
                self.logger.info(
                    "Cached protocol-backend entry lacks a usable manifest; re-acquiring."
                )

        request = AcquisitionRequest(
            dataset_id=forcing_dataset,
            bbox=(south, west, north, east),
            window=window,
            variables=variables,
            target_dir=raw_data_dir,
            credentials=CredentialContext(),
        )
        result = backend.acquire(request)
        self.logger.info(
            f"✓ Forcing data acquired via '{backend.name}' backend "
            f"(schema={result.schema}, {len(result.paths)} file(s))"
        )
        for warning in result.warnings:
            self.logger.warning(f"Backend '{backend.name}' warning: {warning}")

        # Single-file results are cached with their manifest; multi-file
        # results (e.g. NEX-GDDP per-scenario sets) skip caching, like the
        # legacy path skips directory outputs.
        if len(result.paths) == 1 and str(result.paths[0]).endswith('.nc'):
            try:
                cache.put(cache_key, result.paths[0], metadata={
                    'dataset': forcing_dataset,
                    'bbox': bbox_str,
                    'time_start': window[0] if window else '',
                    'time_end': window[1] if window else '',
                    'backend': getattr(backend, 'name', 'backend'),
                    'schema': str(result.schema),
                    'original_name': Path(result.paths[0]).name,
                    'manifest': build_manifest(result),
                })
            except (OSError, ValueError) as exc:
                self.logger.warning(f"Failed to cache protocol-backend forcing output: {exc}")
        return result

    def acquire_forcings(self):
        """Acquire forcing data for the model simulation."""
        self.logger.info("Starting forcing data acquisition")

        # If forcing_path points to existing data, symlink into raw_data and skip download
        forcing_path = self._get_config_value(
            lambda: self.config.paths.forcing_path, default=None, dict_key='FORCING_PATH')
        if forcing_path and forcing_path != 'default':
            forcing_path = Path(forcing_path)
            if forcing_path.exists():
                nc_files = list(forcing_path.glob('*.nc')) + list(forcing_path.glob('*.nc4'))
                csv_files = list(forcing_path.glob('*.csv'))
                if nc_files or csv_files:
                    raw_data_dir = _svc().resolve_data_subdir(self.project_dir, 'forcing') / 'raw_data'
                    raw_data_dir.mkdir(parents=True, exist_ok=True)
                    existing_raw = list(raw_data_dir.glob('*.nc')) + list(raw_data_dir.glob('*.csv'))
                    if not existing_raw:
                        raw_data_dir.symlink_to(forcing_path) if not raw_data_dir.exists() else None
                        for f in (nc_files + csv_files):
                            link = raw_data_dir / f.name
                            if not link.exists():
                                link.symlink_to(f)
                        self.logger.info(
                            f"✓ Using pre-staged forcing data from forcing_path: {forcing_path} "
                            f"({len(nc_files)} .nc, {len(csv_files)} .csv files symlinked to raw_data/)"
                        )
                    else:
                        self.logger.info(
                            f"✓ Forcing data already exists in raw_data/ ({len(existing_raw)} files), "
                            f"skipping acquisition"
                        )
                    return

        data_access = self._get_config_value(lambda: self.config.domain.data_access, dict_key='DATA_ACCESS').upper()
        forcing_dataset = self._get_config_value(lambda: self.config.forcing.dataset, default='').upper()

        # Compute effective forcing time step locally (never mutate shared config).
        # CARRA/CERRA default to 10800s when the user hasn't explicitly changed
        # from the generic default (3600s).
        configured_ts = self._get_config_value(
            lambda: self.config.forcing.time_step_size,
            dict_key='FORCING_TIME_STEP_SIZE',
        )
        _GENERIC_DEFAULT = 3600
        if forcing_dataset in {"CARRA", "CERRA"} and (not configured_ts or configured_ts == _GENERIC_DEFAULT):
            self._effective_forcing_time_step = 10800
            self.logger.info(
                f"Using effective FORCING_TIME_STEP_SIZE=10800s for {forcing_dataset} "
                f"(configured value was {configured_ts or 'unset'})"
            )
        else:
            self._effective_forcing_time_step = configured_ts or _GENERIC_DEFAULT

        # COMMUNITY consults the AcquisitionBackend selector first (below);
        # datasets no registered non-native backend claims fall through to the
        # same registry-handler pathway as CLOUD, so behavior without protocol
        # backends installed is identical to CLOUD.
        if data_access in ('CLOUD', 'COMMUNITY'):
            self.logger.info(f"{data_access.capitalize()} data access enabled for {forcing_dataset}")

            # ── AcquisitionBackend protocol selection ─────────────────────
            # Consulted only when a NON-native backend has registered under
            # the protocol (e.g. the cfs plugin's CommunityForcingBackend).
            # DATA_ACCESS: community routes eligible datasets through the
            # protocol path; cloud/MAF and <DATASET>_BACKEND: native keep the
            # legacy dispatch below byte-for-byte.
            protocol_backend = self._maybe_select_protocol_backend(forcing_dataset)
            if protocol_backend is not None:
                self._acquire_forcing_via_protocol_backend(protocol_backend, forcing_dataset)
                if self._get_config_value(lambda: self.config.forcing.supplement, dict_key='SUPPLEMENT_FORCING'):
                    self.logger.info("SUPPLEMENT_FORCING enabled - acquiring EM-Earth data")
                    self.acquire_em_earth_forcings()
                return

            if not _svc().check_cloud_access_availability(forcing_dataset, self.logger):
                raise ValueError(
                    f"Dataset '{forcing_dataset}' has no registered acquisition handler "
                    f"(DATA_ACCESS: {data_access.lower()})."
                )

            bbox = self._resolve_bounding_box("forcing")

            raw_data_dir = _svc().resolve_data_subdir(self.project_dir, 'forcing') / 'raw_data'
            raw_data_dir.mkdir(parents=True, exist_ok=True)

            # Initialize cache
            cache_root = self.data_dir / 'cache' / 'raw_forcing'
            cache = _svc().RawForcingCache(
                cache_root=cache_root,
                max_size_gb=self._get_config_value(lambda: None, default=3.0, dict_key='FORCING_CACHE_SIZE_GB'),
                ttl_days=self._get_config_value(lambda: None, default=30, dict_key='FORCING_CACHE_TTL_DAYS'),
                enable_checksum=self._get_config_value(lambda: None, default=True, dict_key='FORCING_CACHE_CHECKSUM')
            )

            # Generate cache key (reuse the bbox resolved above so a point
            # domain's auto-derived bbox ends up in the cache key too).
            time_start = self._get_config_value(lambda: self.config.domain.time_start)
            time_end = self._get_config_value(lambda: self.config.domain.time_end)

            # Check for dataset-specific variable configuration (e.g., HRRR_VARS, AORC_VARS)
            # Fall back to generic FORCING_VARIABLES if not found
            dataset_vars_key = f"{forcing_dataset.upper()}_VARS"
            variables = self._get_config_value(lambda: None, default=None, dict_key=dataset_vars_key)
            if variables is None:
                variables = self._get_config_value(lambda: self.config.forcing.variables, dict_key='FORCING_VARIABLES')

            cache_backend = data_access
            if forcing_dataset == 'CARRA':
                source = self._get_config_value(lambda: self.config.forcing.carra_source, dict_key='CARRA_SOURCE')
                if source != 'cds':
                    cache_backend = f'{data_access}:{source}'
            cache_key = cache.generate_cache_key(
                dataset=forcing_dataset,
                bbox=bbox,
                time_start=time_start,
                time_end=time_end,
                variables=variables if isinstance(variables, list) else None,
                backend=cache_backend,
            )

            # Check cache first
            cached_file = cache.get(cache_key)
            if cached_file and not self._get_config_value(
                lambda: self.config.data.force_download,
                dict_key='FORCE_DOWNLOAD',
            ):
                expected_times = self._expected_forcing_times(forcing_dataset)
                if expected_times is not None and not self._cached_forcing_has_expected_times(
                    cached_file, expected_times
                ):
                    self.logger.warning(
                        f"Cached forcing data {cached_file} does not cover the requested time range; "
                        "re-downloading from source."
                    )
                    cached_file = None

            if cached_file and not self._get_config_value(
                lambda: self.config.data.force_download,
                dict_key='FORCE_DOWNLOAD',
            ):
                self.logger.info(f"✓ Using cached forcing data: {cache_key}")
                # Copy from cache to project directory
                import shutil
                output_file = raw_data_dir / cached_file.name
                shutil.copy(cached_file, output_file)
                self.logger.info(f"✓ Copied cached file to: {output_file}")
            else:
                # Cache miss - download from source
                if cached_file:
                    self.logger.info("FORCE_DOWNLOAD enabled - skipping cache")
                else:
                    self.logger.info("Cache miss - downloading from source")

                try:
                    downloader = _svc().CloudForcingDownloader(self.config, self.logger)
                    output_file = downloader.download_forcing_data(raw_data_dir)
                    self.logger.info(f"✓ Cloud forcing data acquisition completed: {output_file}")

                    # Handle case where output is a directory (e.g. non-aggregated files)
                    if output_file.is_dir():
                        self.logger.info("Output is a directory - skipping single-file caching and visualization")

                        # Find a sample file for visualization
                        sample_files = list(output_file.glob("*.nc"))
                        if sample_files:
                            sample_file = sample_files[0]
                            if self.reporting_manager:
                                self.reporting_manager.visualize_spatial_coverage(sample_file, 'forcing_sample', 'acquisition')

                        self.logger.warning("Caching is not currently supported for non-aggregated forcing files. Skipping cache.")
                    else:
                        if self.reporting_manager and output_file and output_file.exists():
                            self.reporting_manager.visualize_spatial_coverage(output_file, 'forcing_sample', 'acquisition')

                        # Store in cache
                        try:
                            cache.put(
                                cache_key=cache_key,
                                file_path=output_file,
                                metadata={
                                    'dataset': forcing_dataset,
                                    'bbox': bbox,
                                    'time_range': f"{time_start} to {time_end}",
                                    'variables': variables if isinstance(variables, list) else str(variables),
                                    'domain_name': self.domain_name
                                }
                            )
                        except (OSError, FileNotFoundError, KeyError, ValueError, TypeError, RuntimeError) as cache_error:
                            self.logger.warning(f"Failed to cache downloaded file: {cache_error}")
                            # Don't fail the acquisition if caching fails
                        except (ImportError, AttributeError, IndexError) as cache_error:
                            self.logger.warning(f"Failed to cache downloaded file: {cache_error}")

                except (OSError, FileNotFoundError, KeyError, ValueError, TypeError, RuntimeError) as e:
                    self.logger.error(f"Error during cloud data acquisition: {e}")
                    raise
                except (ImportError, AttributeError, IndexError) as e:
                    self.logger.error(f"Error during cloud data acquisition: {e}")
                    raise

        else:
            self.logger.info("Using traditional MAF data acquisition workflow")

            if forcing_dataset not in _svc().datatoolRunner.supported_datasets():
                supported = ', '.join(sorted(_svc().datatoolRunner.supported_datasets()))
                raise ValueError(
                    f"Dataset '{forcing_dataset}' is not supported with DATA_ACCESS: MAF. "
                    f"Supported datatool datasets: {supported}. "
                    f"Try DATA_ACCESS: cloud for this dataset instead."
                )

            dr = _svc().datatoolRunner(self.config, self.logger)
            raw_data_dir = _svc().resolve_data_subdir(self.project_dir, 'forcing') / 'raw_data'
            raw_data_dir.mkdir(parents=True, exist_ok=True)

            bbox = self._get_config_value(lambda: self.config.domain.bounding_box_coords).split('/')
            latlims = f"{bbox[2]},{bbox[0]}"
            lonlims = f"{bbox[1]},{bbox[3]}"

            variables = self._get_config_value(lambda: self.config.forcing.variables, dict_key='FORCING_VARIABLES')
            if variables == 'default':
                variables = self.variable_handler.get_dataset_variables(
                    dataset=self._get_config_value(lambda: self.config.forcing.dataset)
                )

            try:
                datatool_command = dr.create_datatool_command(
                    dataset=self._get_config_value(lambda: self.config.forcing.dataset),
                    output_dir=raw_data_dir,
                    lat_lims=latlims,
                    lon_lims=lonlims,
                    variables=variables,
                    start_date=self._get_config_value(lambda: self.config.domain.time_start),
                    end_date=self._get_config_value(lambda: self.config.domain.time_end)
                )
                dr.execute_datatool_command(datatool_command)
                self.logger.info("Primary forcing data acquisition completed successfully")

                if self.reporting_manager:
                    # Find a sample forcing file
                    sample_files = list(raw_data_dir.glob("*.nc"))
                    if sample_files:
                        self.reporting_manager.visualize_spatial_coverage(sample_files[0], 'forcing_sample', 'acquisition')

            except (OSError, FileNotFoundError, KeyError, ValueError, TypeError, RuntimeError) as e:
                self.logger.error(f"Error during forcing data acquisition: {e}")
                raise
            except (ImportError, AttributeError, IndexError) as e:
                self.logger.error(f"Error during forcing data acquisition: {e}")
                raise

        if self._get_config_value(lambda: self.config.forcing.supplement, dict_key='SUPPLEMENT_FORCING'):
            self.logger.info("SUPPLEMENT_FORCING enabled - acquiring EM-Earth data")
            self.acquire_em_earth_forcings()
