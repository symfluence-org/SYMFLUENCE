# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""Acquisition Service

Unified facade for all data acquisition workflows in SYMFLUENCE. Coordinates
downloading and processing of geospatial attributes, forcing data, and
observations from diverse sources (cloud, HPC, local). Acts as high-level
orchestrator delegating to specialized acquisition handlers and cloud
downloaders.

Architecture:
    AcquisitionService provides two parallel acquisition paths:

    1. CLOUD Mode (CloudForcingDownloader):
       - Cloud-based data providers with direct HTTP/S3 access
       - DEM sources: Copernicus GLO-30/90, FABDEM, NASADEM, SRTM, ETOPO, Mapzen, ALOS
       - Soil class: SoilGrids via WCS subsetting
       - Land cover: MODIS Landcover (multi-year mode), USGS NLCD
       - Forcing: ERA5 (CDS), CARRA/CERRA (CDS), AORC (AWS/GCS), NEX-GDDP (Zenodo)
       - Observations: USGS, WSC, SMHI, SNOTEL, GRACE, MODIS snow/ET

    2. MAF Mode (gistoolRunner, datatoolRunner):
       - HPC-based data access via external MAF tools on supercomputers
       - gistool: MERIT-Hydro elevation, MODIS landcover, SoilGrids soil class
       - datatool: ERA5, RDRS, CASR forcing data with Slurm job monitoring
       - Configuration: Generates MAF JSON configs and executes MAF scheduler
       - Output: Same directory structure as CLOUD mode

Data Acquisition Workflows:
    1. Attribute Acquisition (acquire_attributes)
       - DEM/elevation: Multiple sources with fallback logic
       - Soil classification: SoilGrids primary, gistool fallback
       - Land cover: MODIS or USGS depending on availability
       - Output: GeoTIFF rasters at project_dir/attributes/{type}/

    2. Forcing Data Download (acquire_forcings)
       - Datasets: ERA5, CARRA, CERRA, AORC, NEX-GDDP
       - Mode selection: CLOUD vs MAF based on config.domain.data_access
       - Caching: RawForcingCache with automatic TTL/checksum validation
       - Unit conversion: Via VariableHandler for dataset-specific mappings
       - Output: NetCDF at project_dir/forcing/{dataset}_raw/

    3. Observation Data Retrieval (acquire_observations)
       - Streamflow: USGS (NWIS), WSC (Canada), SMHI (Nordic)
       - Gridded: GRACE, MODIS Snow, MODIS ET, FLUXNET
       - Point sensors: SNOTEL (NOAA snow/precip/temp)
       - Output: CSV at project_dir/observations/{type}/processed/

    4. EM-Earth Supplementary Data (acquire_em_earth_forcings)
       - Gridded ERA5 re-analysis supplementing point/coarse data
       - Subsetting: Via bounding box
       - Averaging: Spatial mean over domain
       - Output: NetCDF at project_dir/forcing/em_earth_supplementary/

Configuration Parameters:
    Data Source Selection:
        domain.data_access: 'CLOUD' or 'MAF' (default: 'MAF')
        domain.dem_source: 'merit_hydro', 'copernicus', 'copdem90', 'fabdem', 'nasadem', 'srtm', 'etopo', 'mapzen', 'alos'
        domain.land_class_source: 'modis', 'usgs_nlcd' (cloud only)
        domain.bounding_box_coords: 'lat_min/lon_min/lat_max/lon_max'

    Download Flags:
        domain.download_dem: Enable DEM acquisition (default: True)
        domain.download_soil: Enable soil class acquisition (default: True)
        domain.download_landcover: Enable land cover acquisition (default: True)

    Observation Sources:
        optimization.observation_variables: List of variables to download
        evaluation.targets: Evaluation targets (e.g., 'streamflow')

    MAF Configuration:
        domain.hpc_account: HPC account for job submission
        domain.hpc_cache_dir: HPC cache directory
        domain.hpc_job_timeout: Max seconds to wait for jobs

Caching and Error Handling:
    Raw Forcing Cache:
    - RawForcingCache manages downloaded forcing files
    - TTL: Files cached for configurable duration (default: 30 days)
    - Validation: Checksum-based integrity checking
    - Fallback: Automatic re-download if cache corrupted

    Error Recovery:
    - Network failures: Retry with exponential backoff
    - Partial downloads: Cleanup and retry
    - Missing data: Warn and continue with available sources
    - Configuration errors: Validate early and report clearly

Examples:
    >>> # Create service and run all acquisitions
    >>> from symfluence.data.acquisition.acquisition_service import AcquisitionService
    >>> acq = AcquisitionService(config, logger, reporting_manager=reporter)
    >>> acq.acquire_attributes()
    >>> acq.acquire_forcings()
    >>> acq.acquire_observations()
    >>> acq.acquire_em_earth_forcings()

    >>> # Cloud-only mode (faster for small domains)
    >>> # Set config.domain.data_access = 'CLOUD'
    >>> acq.acquire_attributes()

    >>> # MAF mode (for large domains on HPC)
    >>> # Set config.domain.data_access = 'MAF'
    >>> acq.acquire_attributes()

References:
    - MERIT-Hydro: Yamazaki et al. (2019) Global Hydrology, Earth System Science
    - Copernicus DEM: https://copernicus-dem-30m.s3.amazonaws.com/
    - FABDEM: Hawker et al. (2022) Scientific Data
    - SoilGrids: Poggio et al. (2021) Scientific Data
    - MODIS: Justice et al. (2002) Remote Sensing Reviews
"""
from __future__ import annotations

import concurrent.futures
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Tuple, Union

from symfluence.core.mixins import ConfigurableMixin
from symfluence.core.mixins.project import resolve_data_subdir as resolve_data_subdir
from symfluence.core.modeling.variable_utils import VariableHandler
from symfluence.data.acquisition.cloud_downloader import (
    CloudForcingDownloader as CloudForcingDownloader,
)
from symfluence.data.acquisition.cloud_downloader import (
    check_cloud_access_availability as check_cloud_access_availability,
)
from symfluence.data.acquisition.coordinators import (
    AttributeAcquisitionMixin,
    EMEarthAcquisitionMixin,
    ForcingAcquisitionMixin,
    ObservationAcquisitionMixin,
)
from symfluence.data.acquisition.maf_pipeline import (
    datatoolRunner as datatoolRunner,
)
from symfluence.data.acquisition.maf_pipeline import (
    gistoolRunner as gistoolRunner,
)
from symfluence.data.acquisition.registry import (
    AcquisitionRegistry as AcquisitionRegistry,
)
from symfluence.data.acquisition.request_planning import (
    expected_forcing_times as expected_forcing_times,
)
from symfluence.data.acquisition.request_planning import (
    forcing_request_facts as forcing_request_facts,
)
from symfluence.data.cache import RawForcingCache as RawForcingCache
from symfluence.geospatial.raster_utils import (
    calculate_landcover_mode as calculate_landcover_mode,
)

if TYPE_CHECKING:
    from symfluence.core.config.models import SymfluenceConfig


class AcquisitionService(
    AttributeAcquisitionMixin,
    ForcingAcquisitionMixin,
    ObservationAcquisitionMixin,
    EMEarthAcquisitionMixin,
    ConfigurableMixin,
):
    """Unified data acquisition service for all SYMFLUENCE data needs.

    High-level facade orchestrating geospatial attributes, forcing data, and
    observation data acquisition from multiple sources (cloud, HPC, local).
    Provides flexible acquisition modes (CLOUD vs MAF) and handles caching,
    error recovery, and visualization.

    Acquisition Modes:
        CLOUD Mode:
        - Direct HTTP/S3 access to cloud providers
        - Faster for small domains, requires internet access
        - DEM sources: Copernicus GLO-30/90, FABDEM, NASADEM, SRTM, ETOPO, Mapzen, ALOS
        - Forcing: ERA5 (CDS), CARRA/CERRA, AORC, NEX-GDDP
        - Suitable for research, testing, small basins

        MAF Mode:
        - HPC-based via external MAF tools (gistool, datatool)
        - Better for large domains, requires HPC access
        - Same output format as CLOUD mode
        - Handles job queuing and monitoring via Slurm
        - Suitable for operational, large-scale applications

    Data Acquisition Methods:
        acquire_attributes(): Geospatial attributes (DEM, soil, landcover)
        acquire_forcings(): Meteorological forcing data (ERA5, CARRA, etc.)
        acquire_observations(): Validation data (streamflow, GRACE, SNOTEL, etc.)
        acquire_em_earth_forcings(): Supplementary forcing from EM-Earth

    Key Features:
        - Multi-source geospatial data with automatic fallbacks
        - Caching with TTL and checksum-based validation
        - Parallel downloading where supported
        - Progress visualization via reporting_manager
        - Comprehensive error handling and logging
        - Configuration-driven mode selection

    Attributes:
        config: Typed SymfluenceConfig instance
        logger: Logger for acquisition progress tracking
        data_dir: Root data directory (from config.system.data_dir)
        domain_name: Domain identifier (from config.domain.name)
        project_dir: Project-specific directory (data_dir/domain_{domain_name})
        reporting_manager: Optional visualization manager
        variable_handler: VariableHandler for dataset-specific unit conversion

    Configuration:
        domain.data_access: 'CLOUD' or 'MAF' (default: 'MAF')
        domain.dem_source: DEM provider ('merit_hydro', 'copernicus', 'copdem90', 'fabdem', 'nasadem', 'srtm', 'etopo', 'mapzen', 'alos')
        domain.land_class_source: Land cover provider ('modis', 'usgs_nlcd')
        domain.download_dem: Enable DEM acquisition (default: True)
        domain.download_soil: Enable soil class (default: True)
        domain.download_landcover: Enable land cover (default: True)

    Examples:
        >>> # Create service with config and logger
        >>> acq = AcquisitionService(config, logger, reporting_manager=reporter)

        >>> # Run complete acquisition workflow
        >>> acq.acquire_attributes()   # DEM, soil, landcover
        >>> acq.acquire_forcings()     # ERA5, CARRA, etc.
        >>> acq.acquire_observations() # Streamflow, GRACE, etc.
        >>> acq.acquire_em_earth_forcings()  # Supplementary data

        >>> # Cloud-only mode (small domain)
        >>> config.domain.data_access = 'CLOUD'
        >>> acq.acquire_attributes()

        >>> # MAF mode (large domain on HPC)
        >>> config.domain.data_access = 'MAF'
        >>> acq.acquire_forcings()

    See Also:
        CloudForcingDownloader: Cloud-based data source handlers
        gistoolRunner: HPC geospatial data extraction
        datatoolRunner: HPC forcing data extraction
        RawForcingCache: Forcing data caching system
    """

    def __init__(
        self,
        config: Union['SymfluenceConfig', Dict[str, Any]],
        logger: logging.Logger,
        reporting_manager: Any = None
    ):
        # Set up typed config via ConfigurableMixin
        from symfluence.core.config.coercion import coerce_config
        self._config = coerce_config(config, warn=False)
        # Backward compatibility alias
        self.config = self._config

        self.logger = logger
        self.reporting_manager = reporting_manager
        self.data_dir = Path(self._get_config_value(lambda: self.config.system.data_dir))
        self.domain_name = self._get_config_value(lambda: self.config.domain.name)
        self.project_dir = self.data_dir / f"domain_{self.domain_name}"
        self.variable_handler = VariableHandler(self.config, self.logger, 'ERA5', 'SUMMA')
        self._auto_bbox_logged = False

    def _resolve_bounding_box(self, purpose: str) -> str:
        """Resolve BOUNDING_BOX_COORDS with auto-derivation for point domains.

        If the user set ``BOUNDING_BOX_COORDS`` explicitly, that value wins.
        Otherwise, for point domains (``DOMAIN_DEFINITION_METHOD: point``) with
        ``POUR_POINT_COORDS`` set, a small square bbox is derived from the
        point using ``POINT_BUFFER_DISTANCE`` (defaults to 0.01°, ~1 km).

        Args:
            purpose: Short label ("attributes" or "forcing") used in error
                and log messages so users know which call site failed.

        Returns:
            The resolved bbox string in "north/west/south/east" order.

        Raises:
            ValueError: If no bbox is provided and auto-derivation does not
                apply (non-point domain, or point domain without coords).
        """
        bbox_str = self._get_config_value(
            lambda: self.config.domain.bounding_box_coords, default=None
        )
        if bbox_str:
            return bbox_str

        # Point domains may be configured with only POUR_POINT_COORDS; the shared
        # helper on ConfigMixin derives the square extent (single source of truth,
        # also used by the point delineator and acquisition handlers).
        derived = self._resolve_point_bbox()
        if derived:
            if not self._auto_bbox_logged:
                self.logger.info(
                    f"BOUNDING_BOX_COORDS not set; auto-derived {derived} from "
                    f"POUR_POINT_COORDS (point domain). Override by setting "
                    f"BOUNDING_BOX_COORDS explicitly or POINT_BUFFER_DISTANCE."
                )
                self._auto_bbox_logged = True
            return derived

        raise ValueError(
            f"BOUNDING_BOX_COORDS is required for cloud-based {purpose} "
            f"acquisition (DATA_ACCESS: CLOUD) but was not set. Add "
            f"BOUNDING_BOX_COORDS: 'north/west/south/east' to your "
            f"configuration file (e.g. '44.5/-87.9/44.2/-87.5'). "
            f"For point domains, setting POUR_POINT_COORDS alone is enough — "
            f"the bbox is auto-derived using POINT_BUFFER_DISTANCE (default 0.01°)."
        )

    def _run_parallel_tasks(
        self,
        tasks: List[Tuple[str, Callable]],
        desc: str = "Acquiring",
    ) -> Dict[str, Any]:
        """Run acquisition tasks concurrently using ThreadPoolExecutor.

        Args:
            tasks: List of (name, callable) tuples.
            desc: Description for logging.

        Returns:
            Dict mapping task name to result (or exception).
        """
        max_workers = self._get_config_value(
            lambda: self.config.data.max_acquisition_workers,
            dict_key='MAX_ACQUISITION_WORKERS',
        )

        # On macOS, HDF5/netCDF4 have thread-safety issues that cause
        # segfaults when multiple threads perform xarray operations
        # concurrently.  Fall back to serial execution.
        if sys.platform == 'darwin':
            max_workers = 1

        max_workers = min(max_workers, len(tasks))

        results: Dict[str, Any] = {}

        if max_workers <= 1:
            self.logger.info(f"{desc}: {len(tasks)} tasks (serial)")
            for name, func in tasks:
                try:
                    self.logger.debug(f"Starting: {name}")
                    results[name] = func()
                    self.logger.debug(f"Completed: {name}")
                except (OSError, FileNotFoundError, KeyError, ValueError,
                        TypeError, RuntimeError, ImportError,
                        AttributeError, IndexError) as exc:
                    results[name] = exc
                    self.logger.warning(f"Failed: {name}: {exc}")
            self._log_task_summary(desc, results)
            return results

        self.logger.info(
            f"{desc}: {len(tasks)} tasks with {max_workers} workers"
        )

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_name: Dict[concurrent.futures.Future, str] = {}
            for name, func in tasks:
                self.logger.debug(f"Submitting: {name}")
                future_to_name[executor.submit(func)] = name

            for future in concurrent.futures.as_completed(future_to_name):
                name = future_to_name[future]
                try:
                    results[name] = future.result()
                    self.logger.debug(f"Completed: {name}")
                except (OSError, FileNotFoundError, KeyError, ValueError,
                        TypeError, RuntimeError, ImportError,
                        AttributeError, IndexError) as exc:
                    results[name] = exc
                    self.logger.warning(f"Failed: {name}: {exc}")

        self._log_task_summary(desc, results)
        return results

    def _log_task_summary(self, desc: str, results: Dict[str, Any]) -> None:
        """Log a one-line INFO summary of a task batch (failures already warned)."""
        n_failed = sum(1 for value in results.values() if isinstance(value, Exception))
        n_ok = len(results) - n_failed
        if n_failed:
            self.logger.info(f"{desc}: {n_ok}/{len(results)} tasks succeeded, {n_failed} failed")
        else:
            self.logger.info(f"{desc}: all {len(results)} tasks completed")

