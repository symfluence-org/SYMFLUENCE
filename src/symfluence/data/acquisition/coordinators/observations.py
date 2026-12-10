# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""Observation data acquisition coordinator mixin."""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from ._facade import _svc


class ObservationAcquisitionMixin:
    """Coordinates streamflow, gridded, and community-backend observation acquisition."""

    def _observation_window(self):
        """The (start, end) ISO window for observation requests, or None."""
        time_start = self._get_config_value(lambda: self.config.domain.time_start)
        time_end = self._get_config_value(lambda: self.config.domain.time_end)
        return (str(time_start), str(time_end)) if time_start and time_end else None

    def _community_observation_backend(self, provider: str, kind: str):
        """Return the community ObservationBackend serving (provider, kind), else None.

        The single seam through which BOTH streamflow (CSFS) and non-streamflow
        kinds (COS: TWS/SWE/ET/...) are routed to the community tier instead of
        the native ``evaluation.<kind>.download`` handlers. Only under
        ``DATA_ACCESS: community`` with a backend registered that actually admits
        the provider for this kind (license/parity gate passes, no native pin);
        returns None for every other mode, leaving the legacy native path intact.
        """
        if not provider:
            return None
        data_access = str(self._get_config_value(lambda: self.config.domain.data_access, dict_key='DATA_ACCESS')).lower()
        if data_access != 'community':
            return None
        from symfluence.core.registries import R
        if not R.observation_backends.keys():
            return None
        from symfluence.data.backends.errors import AcquisitionError
        from symfluence.data.backends.selection import select_observation_backend
        try:
            return select_observation_backend(
                provider, self.config, kind=kind,
                window=self._observation_window(), logger=self.logger,
            )
        except AcquisitionError:
            return None

    def _community_serves_streamflow(self, provider: str) -> bool:
        """True if a community ObservationBackend serves *provider*'s streamflow.

        Mirrors ``DataManager._observation_backend_serves``. When True, the native
        ``<PROVIDER>_STREAMFLOW`` download is skipped here — ObservedDataProcessor's
        backend tier fetches it instead — so the provider is not double-fetched
        (native raw + community re-fetch).
        """
        return self._community_observation_backend(provider, 'streamflow') is not None

    #: Non-streamflow additional-obs keys that, under DATA_ACCESS: community, are
    #: served by an ObservationBackend (e.g. COS) instead of the native
    #: ``evaluation.<kind>.download`` handler. Maps the native key -> a full adapter
    #: spec ``(cos_provider, kind, output_path_helper, out_column, value_scale)``:
    #:
    #:  * ``output_path_helper`` — the name of a ``data.observation.paths`` helper
    #:    returning the FIRST file the matching evaluator searches, so the canonical
    #:    write is picked up transparently;
    #:  * ``out_column`` — the column name that evaluator reads the observed value
    #:    from;
    #:  * ``value_scale`` — factor applied to the COS canonical value to match the
    #:    evaluator's expected magnitude/unit. Identity for kinds whose canonical
    #:    unit already matches; ``1/25.4`` for SWE because the snow evaluator
    #:    force-converts inches->mm by magnitude (threshold 250), so COS mm is
    #:    written as inches to reconstruct the correct mm downstream.
    #:
    #: The community backend acquires AND reduces in one call;
    #: :meth:`_route_community_nonstreamflow_obs` then writes the canonical file and
    #: the native handler is skipped. Gridded COS connectors (grace, mod16_et,
    #: modis_sca) reduce a SUPPLIED granule (live-fetch is not wired in COS v0.1.0):
    #: only GRACE has a pre-staged-mascon convention here, so the other gridded
    #: providers decline and fall back to native; the point/tower connectors
    #: (snotel, usgs_gw, fluxnet_et) fetch live.
    _COMMUNITY_NONSTREAMFLOW_OBS = {
        'GRACE':      ('grace',      'tws',         'tws_default_observation_path',         'grace_jpl_anomaly', 1.0),
        'SNOTEL':     ('snotel',     'swe',         'swe_default_observation_path',         'swe',               1.0 / 25.4),
        'MODIS_SNOW': ('modis_sca',  'snow_cover',  'snow_cover_default_observation_path',  'sca',               1.0),
        'MODIS_ET':   ('mod16_et',   'et',          'modis_et_default_observation_path',    'et_mm_day',         1.0),
        'FLUXNET_ET': ('fluxnet_et', 'et',          'fluxnet_et_default_observation_path',  'et_mm_day',         1.0),
        'USGS_GW':    ('usgs_gw',    'groundwater', 'groundwater_default_observation_path', 'depth',             1.0),
        'SMAP':       ('smap_sm',    'soil_moisture', 'smap_default_observation_path',        'soil_moisture',     1.0),
        'CHIRPS':     ('chirps_precip', 'precipitation', 'chirps_default_observation_path',    'precipitation_mm',   1.0),
    }

    def _route_community_nonstreamflow_obs(self, additional_obs) -> set:
        """Acquire community-served non-streamflow observations via the backend tier.

        For each additional-obs key whose (provider, kind) a community backend
        serves, acquire through the backend and write the canonical processed
        file the evaluators read; return the set of keys handled so the caller
        drops them from the native task list. Best-effort: a community failure
        logs a warning and leaves the native key in place (graceful fallback).
        No-op unless ``DATA_ACCESS: community`` with a backend registered.
        """
        handled: set = set()
        for obs_type in list(additional_obs):
            spec = self._COMMUNITY_NONSTREAMFLOW_OBS.get(str(obs_type).upper())
            if not spec:
                continue
            provider, kind = spec[0], spec[1]
            backend = self._community_observation_backend(provider, kind)
            if backend is None:
                continue
            try:
                if self._acquire_observation_via_backend(backend, spec):
                    handled.add(obs_type)
                    self.logger.info(
                        f"Observation '{obs_type}' ({kind}) served by the "
                        f"'{backend.name}' community backend; skipping native download."
                    )
            except Exception as exc:  # noqa: BLE001 — best-effort; fall back to native
                self.logger.warning(
                    f"Community acquisition of {obs_type} via '{backend.name}' failed "
                    f"({exc}); falling back to the native handler."
                )
        return handled

    def _acquire_observation_via_backend(self, backend, spec: tuple) -> bool:
        """Acquire one (provider, kind) via *backend*, write its canonical file.

        *spec* is a :data:`_COMMUNITY_NONSTREAMFLOW_OBS` entry
        ``(provider, kind, path_helper, out_column, value_scale)``.
        """
        from symfluence.data.backends.contract import ObservationRequest

        provider, kind, path_helper, out_column, value_scale = spec
        domain_name = self._get_config_value(
            lambda: self.config.domain.name, default='domain', dict_key='DOMAIN_NAME')
        raw_dir = _svc().resolve_data_subdir(self.project_dir, 'observations') / kind / 'community_raw'
        raw_dir.mkdir(parents=True, exist_ok=True)
        # Spatial-reduction context for gridded products (basin-mean needs a bbox).
        # The backend reads these from request.options; translate the SYMFLUENCE bbox
        # "lat_max/lon_min/lat_min/lon_max" to the (lat_min, lon_min, lat_max,
        # lon_max) order COS expects.
        options: Dict[str, Any] = {'domain_name': domain_name}
        bbox = self._get_config_value(
            lambda: self.config.domain.bounding_box_coords, dict_key='BOUNDING_BOX_COORDS')
        if bbox:
            try:
                lat_max, lon_min, lat_min, lon_max = (float(x) for x in str(bbox).split('/'))
                options['bbox'] = (lat_min, lon_min, lat_max, lon_max)
            except (ValueError, TypeError):
                self.logger.debug(f"Could not parse BOUNDING_BOX_COORDS {bbox!r} for community obs reduction")
        connector_config = self._community_connector_config(provider)
        if connector_config:
            options['connector_config'] = connector_config
        request = ObservationRequest(
            provider_id=provider, station_ids=self._community_station_ids(provider), kind=kind,
            window=self._observation_window(), target_dir=raw_dir, options=options,
        )
        result = backend.acquire(request)
        return self._write_community_obs_output(
            result, domain_name, path_helper=path_helper,
            out_column=out_column, value_scale=value_scale,
        )

    def _community_connector_config(self, provider: str) -> Dict[str, Any]:
        """COS connector config for a community provider (a supplied granule, if any).

        Gridded COS connectors reduce a supplied NetCDF (Earthdata live-fetch is not
        wired in COS v0.1.0). Only GRACE has a pre-staged-mascon convention here, so
        the other gridded providers (mod16_et, modis_sca) return ``{}`` and decline
        -> fall back to native. The point/tower connectors fetch live (no file).
        """
        if provider == 'grace':
            return self._community_grace_connector_config()
        if provider == 'smap_sm':
            return self._community_staged_connector_config('soil_moisture', ('smap', 'raw_data'))
        if provider == 'chirps_precip':
            return self._community_staged_connector_config('precipitation', ('chirps', 'raw_data'))
        return {}

    def _community_staged_connector_config(self, family: str, subdirs: tuple) -> Dict[str, Any]:
        """Return a staged NetCDF for a COS gridded connector, if one exists."""
        root = _svc().resolve_data_subdir(self.project_dir, 'observations') / family
        candidates = [root]
        candidates.extend(root / part for part in subdirs)
        for directory in candidates:
            if directory.exists():
                files = sorted(directory.glob('*.nc'))
                if files:
                    return {'nc_path': str(files[0])}
        return {}

    def _community_station_ids(self, provider: str) -> tuple:
        """Explicit station ids for a point/tower community provider.

        Point networks (SNOTEL, USGS groundwater) and flux towers (FLUXNET) select
        by station, read from the SAME config the native handler uses — so a domain
        that already names its station is served by COS without extra config.
        Gridded providers (grace/tws, mod16_et, modis_sca) select by bbox and get
        no station ids. A comma-separated config value yields multiple stations.
        """
        raw: Any = None
        if provider == 'snotel':
            raw = (self._get_config_value(lambda: self.config.evaluation.snotel.station, dict_key='SNOTEL_STATION')
                   or self._get_config_value(lambda: self.config.evaluation.streamflow.station_id, dict_key='STATION_ID'))
        elif provider == 'fluxnet_et':
            raw = self._get_config_value(lambda: self.config.evaluation.fluxnet.station, dict_key='FLUXNET_STATION')
        elif provider == 'usgs_gw':
            raw = (self._get_config_value(lambda: self.config.data.usgs_site_code, dict_key='USGS_SITE_CODE')
                   or self._get_config_value(lambda: self.config.evaluation.streamflow.station_id, dict_key='STATION_ID'))
        if not raw:
            return ()
        if isinstance(raw, (list, tuple)):
            return tuple(str(s).strip() for s in raw if str(s).strip())
        return tuple(s.strip() for s in str(raw).split(',') if s.strip())

    def _community_grace_connector_config(self) -> Dict[str, Any]:
        """COS connector config for GRACE: a downloaded mascon NetCDF to reduce.

        COS's GRACE connector reduces a supplied NetCDF (its Earthdata live fetch
        is not yet implemented in v0.1.0), so we point it at an already-downloaded
        mascon under ``observations/grace/`` — preferring the JPL RL06 product the
        config selects. Returns ``{}`` when none is present, in which case COS
        declines and the routing falls back to the native GRACE handler.
        """
        grace_dir = _svc().resolve_data_subdir(self.project_dir, 'observations') / 'grace'
        if not grace_dir.exists():
            return {}
        ncs = sorted(grace_dir.glob('*.nc'))
        if not ncs:
            return {}
        preferred = [p for p in ncs if 'JPL' in p.name.upper()] or ncs
        return {'nc_path': str(preferred[0])}

    def _write_community_obs_output(
        self, result, domain_name: str, *, path_helper: str, out_column: str, value_scale: float = 1.0,
    ) -> bool:
        """Adapt a community observation delivery (OBS_CSV_V1) to its canonical file.

        COS delivers a per-site OBS_CSV_V1 table (``datetime, value, quality_flag``);
        each evaluator reads a specific file + column. We take the value column,
        scale it to the evaluator's expected unit (``value_scale``), rename it to
        ``out_column``, aggregate to one series per ``datetime`` (basin-representative
        mean across delivered sites), and write the first path the evaluator searches
        (``path_helper`` in :mod:`symfluence.data.observation.paths`). Returns False
        when nothing usable was delivered, so the routing falls back to native.

        Unit notes: TWS is correlation-scored (scale-invariant — COS mm vs native cm
        does not affect it); SWE is written in inches (COS mm * 1/25.4) because the
        snow evaluator force-converts inches->mm by magnitude; the rest already match
        the evaluator's expected unit.
        """
        import pandas as pd

        from symfluence.data.observation import paths as _obs_paths

        if not result.paths:
            return False
        # OBS_CSV_V1 always delivers a 'value' column; the kind-specific names cover
        # backends that label it (e.g. the GRACE 'tws_anomaly_mm' delivery).
        value_candidates = (
            'value', 'tws_anomaly_mm', 'tws_anomaly', 'swe_mm', 'et_mm_day',
            'sca_fraction', 'sca', 'groundwater_level',
        )
        frames = []
        for path in result.paths:
            df = pd.read_csv(path)
            if 'datetime' not in df.columns:
                continue
            value_col = next((c for c in value_candidates if c in df.columns), None)
            if value_col is None:
                continue
            frames.append(df[['datetime', value_col]].rename(columns={value_col: out_column}))
        if not frames:
            return False
        out = pd.concat(frames).groupby('datetime', as_index=False)[out_column].mean()
        if value_scale != 1.0:
            out[out_column] = out[out_column] * value_scale
        out_path = getattr(_obs_paths, path_helper)(self.project_dir, domain_name)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(out_path, index=False)
        self.logger.info(
            f"Wrote canonical community observations to {out_path} ({len(out)} rows, col '{out_column}')"
        )
        return True

    def acquire_observations(self):
        """
        Acquire additional observations based on configuration.
        This handles registry-based observations (GRACE, MODIS, etc.)
        that require an 'acquire' step before processing.
        """
        from symfluence.core.registries import R

        additional_obs = self._get_config_value(lambda: self.config.data.additional_observations) or []
        if isinstance(additional_obs, str):
            additional_obs = [o.strip() for o in additional_obs.split(',')]
        elif additional_obs is None:
            additional_obs = []

        # Track which observations are PRIMARY (configured via
        # streamflow_data_provider — failure here breaks downstream
        # calibration / benchmarking and must NOT be silently swallowed
        # as a warning). All other observations remain best-effort.
        # Co-author NB/NV reported a calibration crash where the workflow
        # said the obs step was complete (exit 0) but no streamflow file
        # had been written — root cause: WSC handler failed silently
        # because HYDAT was not installed.
        primary_obs: set = set()

        # Auto-detect observation types based on config flags (matching process_observed_data logic)
        streamflow_provider = (self._get_config_value(lambda: self.config.data.streamflow_data_provider) or '').upper()
        # Under DATA_ACCESS: community, when a community backend (e.g. CSFS) serves
        # this provider, ObservedDataProcessor's backend tier fetches it. Do NOT
        # also queue the native <PROVIDER>_STREAMFLOW download here — that produced
        # a redundant double-fetch (native raw downloaded, then re-fetched via the
        # backend, which is what is actually used). Mirrors the same skip in
        # DataManager.process_observed_data's additional_obs assembly.
        if self._community_serves_streamflow(streamflow_provider):
            self.logger.info(
                f"Streamflow provider '{streamflow_provider}' is community-served; "
                "skipping the native observation download (handled by the backend tier)."
            )
        elif streamflow_provider == 'USGS' and 'USGS_STREAMFLOW' not in additional_obs:
            additional_obs.append('USGS_STREAMFLOW')
            primary_obs.add('USGS_STREAMFLOW')
        elif streamflow_provider == 'WSC' and 'WSC_STREAMFLOW' not in additional_obs:
            additional_obs.append('WSC_STREAMFLOW')
            primary_obs.add('WSC_STREAMFLOW')
        elif streamflow_provider == 'SMHI' and 'SMHI_STREAMFLOW' not in additional_obs:
            additional_obs.append('SMHI_STREAMFLOW')
            primary_obs.add('SMHI_STREAMFLOW')
        elif streamflow_provider == 'LAMAH_ICE' and 'LAMAH_ICE_STREAMFLOW' not in additional_obs:
            additional_obs.append('LAMAH_ICE_STREAMFLOW')
            primary_obs.add('LAMAH_ICE_STREAMFLOW')
        elif streamflow_provider:
            # Provider was configured but doesn't match a known shortcut —
            # mark whatever already in additional_obs that matches as primary.
            for obs in additional_obs:
                if 'STREAMFLOW' in str(obs).upper():
                    primary_obs.add(str(obs).upper())

        # Check for USGS Groundwater download
        download_usgs_gw = self._get_config_value(
            lambda: self.config.evaluation.usgs_gw.download,
            dict_key='DOWNLOAD_USGS_GW',
        )
        if isinstance(download_usgs_gw, str):
            download_usgs_gw = download_usgs_gw.lower() == 'true'
        if download_usgs_gw and 'USGS_GW' not in additional_obs:
            additional_obs.append('USGS_GW')

        # Check for MODIS Snow
        if self._get_config_value(lambda: self.config.evaluation.modis_snow.download, dict_key='DOWNLOAD_MODIS_SNOW') and 'MODIS_SNOW' not in additional_obs:
            additional_obs.append('MODIS_SNOW')

        # Check for SNOTEL
        download_snotel = self._get_config_value(
            lambda: self.config.evaluation.snotel.download,
            dict_key='DOWNLOAD_SNOTEL',
        )
        if isinstance(download_snotel, str):
            download_snotel = download_snotel.lower() == 'true'
        if download_snotel and 'SNOTEL' not in additional_obs:
            additional_obs.append('SNOTEL')

        # Check for GRACE
        if self._get_config_value(lambda: self.config.evaluation.grace.download, dict_key='DOWNLOAD_GRACE') and 'GRACE' not in additional_obs:
            additional_obs.append('GRACE')

        # Check for MOD16 ET (based on ET_OBS_SOURCE or OPTIMIZATION_TARGET)
        et_obs_source = str(self._get_config_value(
            lambda: self.config.evaluation.et.obs_source,
            dict_key='ET_OBS_SOURCE',
        )).lower()
        optimization_target = str(self._get_config_value(
            lambda: self.config.optimization.target,
            dict_key='OPTIMIZATION_TARGET',
        )).lower()
        if et_obs_source in ('mod16', 'modis', 'modis_et', 'mod16a2'):
            if 'MODIS_ET' not in additional_obs and 'MOD16' not in additional_obs:
                additional_obs.append('MODIS_ET')
        elif optimization_target == 'et' and not et_obs_source:
            # Default to MOD16 if ET calibration without explicit source
            if 'MODIS_ET' not in additional_obs:
                additional_obs.append('MODIS_ET')

        # Check for FLUXNET data (based on config flags or ET_OBS_SOURCE)
        if self._get_config_value(lambda: self.config.evaluation.fluxnet.download, dict_key='DOWNLOAD_FLUXNET') or et_obs_source == 'fluxnet':
            if 'FLUXNET' not in additional_obs and 'FLUXNET_ET' not in additional_obs:
                additional_obs.append('FLUXNET_ET')

        # Check for multi-source ET (both FLUXNET and MOD16)
        if self._get_config_value(lambda: None, default=False, dict_key='MULTI_SOURCE_ET'):
            if 'FLUXNET_ET' not in additional_obs and 'FLUXNET' not in additional_obs:
                additional_obs.append('FLUXNET_ET')
            if 'MODIS_ET' not in additional_obs and 'MOD16' not in additional_obs:
                additional_obs.append('MODIS_ET')

        if not additional_obs:
            return

        # Under DATA_ACCESS: community, route non-streamflow kinds (GRACE TWS, …)
        # through the ObservationBackend tier (COS) instead of the native
        # evaluation.<kind>.download handler, mirroring the streamflow routing.
        # Handled keys are dropped from the native task list below; anything the
        # community tier declines or fails on falls back to its native handler.
        community_handled = self._route_community_nonstreamflow_obs(additional_obs)
        if community_handled:
            additional_obs = [o for o in additional_obs if o not in community_handled]
        if not additional_obs:
            return

        self.logger.info(f"Acquiring additional observations: {additional_obs}")

        # Build task list for parallel execution
        tasks: List[Tuple[str, Callable]] = []
        for obs_type in additional_obs:
            if obs_type in R.observation_handlers:
                handler_cls = R.observation_handlers.get(obs_type)
                if handler_cls:
                    handler = handler_cls(self.config, self.logger)
                    tasks.append((obs_type, handler.acquire))
            else:
                self.logger.debug(f"Skipping acquisition for {obs_type}: no registry handler")

        if tasks:
            results = self._run_parallel_tasks(tasks, desc="Acquiring observations")
            primary_failures: List[Tuple[str, Exception]] = []
            for name, result in results.items():
                if isinstance(result, Exception):
                    if name.upper() in primary_obs:
                        # Primary streamflow provider failure — never silent.
                        primary_failures.append((name, result))
                        self.logger.error(
                            f"Failed to acquire primary streamflow observation "
                            f"{name}: {result}"
                        )
                    else:
                        # Optional observation (GRACE, SNOTEL, etc.) — best-effort.
                        self.logger.warning(
                            f"Failed to acquire optional observation {name}: {result}"
                        )

            if primary_failures:
                # Surface a single actionable error covering all failed primaries.
                # Downstream calibration / benchmarking depend on this file; if
                # it's missing they'll crash later with confusing 'No such file'
                # errors. Fail here instead so the user knows where to look.
                names = ', '.join(name for name, _ in primary_failures)
                first_msg = str(primary_failures[0][1])
                hint = ""
                if 'HYDAT' in first_msg or 'WSC' in names.upper():
                    hint = (
                        " Hint: WSC streamflow requires the HYDAT SQLite "
                        "database (Hydat.sqlite3) to be installed and "
                        "DATATOOL_DATASET_ROOT pointed at its parent. "
                        "See https://collaboration.cmc.ec.gc.ca/cmc/hydrometrics/www/"
                    )
                raise ValueError(
                    f"Primary streamflow observation acquisition failed for: "
                    f"{names}. Downstream calibration / benchmarking / decision "
                    f"analyses will fail without this data, so the workflow stops "
                    f"here rather than producing silent zeros.{hint} "
                    f"Original error: {first_msg}"
                )
