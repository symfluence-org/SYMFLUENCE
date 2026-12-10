# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""Geospatial attribute acquisition coordinator mixin."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from ._facade import _svc


class AttributeAcquisitionMixin:
    """Coordinates DEM, soil, landcover, and profile-dataset acquisition."""

    def acquire_attributes(self):
        """Acquire geospatial attributes including DEM, soil, and land cover data."""
        self.logger.info("Starting attribute acquisition")

        data_access = self._get_config_value(lambda: self.config.domain.data_access, dict_key='DATA_ACCESS').upper()
        dem_source = self._get_config_value(lambda: self.config.domain.dem_source, dict_key='DEM_SOURCE').lower()

        dem_dir = _svc().resolve_data_subdir(self.project_dir, 'attributes') / 'elevation' / 'dem'
        soilclass_dir = _svc().resolve_data_subdir(self.project_dir, 'attributes') / 'soilclass'
        landclass_dir = _svc().resolve_data_subdir(self.project_dir, 'attributes') / 'landclass'

        for dir_path in [dem_dir, soilclass_dir, landclass_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)

        # COMMUNITY follows the CLOUD pathway for attribute acquisition (see
        # acquire_forcings): rasters still come from the registry handlers;
        # the community attribute layer (CAS) plugs in downstream as an
        # attribute processor, not here.
        if data_access in ('CLOUD', 'COMMUNITY'):
            self.logger.info(f"{data_access.capitalize()} data access enabled for attributes (DEM_SOURCE: {dem_source})")

            bbox_str = self._resolve_bounding_box("attributes")

            try:
                downloader = _svc().CloudForcingDownloader(self.config, self.logger)
                attr_tasks: List[Tuple[str, Callable]] = []

                # --- DEM task ---
                if self._get_config_value(lambda: self.config.domain.download_dem, dict_key='DOWNLOAD_DEM'):
                    def _acquire_dem():
                        if dem_source == 'copernicus':
                            return downloader.download_copernicus_dem()
                        elif dem_source == 'fabdem':
                            return downloader.download_fabdem()
                        elif dem_source == 'nasadem':
                            if self._get_config_value(lambda: self.config.data.geospatial.nasadem.local_dir, dict_key='NASADEM_LOCAL_DIR'):
                                return downloader.download_nasadem_local()
                            raise ValueError("DEM_SOURCE set to 'nasadem' but NASADEM_LOCAL_DIR not configured.")
                        elif dem_source in ('copdem90', 'copernicus_90'):
                            return downloader.download_copernicus_dem_90()
                        elif dem_source == 'srtm':
                            return downloader.download_srtm_dem()
                        elif dem_source == 'etopo':
                            return downloader.download_etopo_dem()
                        elif dem_source == 'mapzen':
                            return downloader.download_mapzen_dem()
                        elif dem_source == 'alos':
                            return downloader.download_alos_dem()
                        elif dem_source == 'merit_hydro':
                            gr = _svc().gistoolRunner(self.config, self.logger)
                            bbox = bbox_str.split('/')
                            latlims = f"{bbox[0]},{bbox[2]}"
                            lonlims = f"{bbox[1]},{bbox[3]}"
                            self._acquire_elevation_data(gr, dem_dir, latlims, lonlims)
                            return dem_dir / f"domain_{self.domain_name}_elv.tif"
                        else:
                            # Surface common misconfigurations with an actionable
                            # hint instead of just "unsupported". MERIT-Hydro in
                            # particular looks superficially right — it's in many
                            # of our HPC paper configs — but it's only reachable
                            # via the MAF gistool path, not cloud. If the user
                            # set it with DATA_ACCESS=cloud they need a
                            # cloud-reachable source.
                            lower = str(dem_source).lower()
                            accepted_cloud = [
                                'copernicus', 'copdem90', 'copernicus_90',
                                'fabdem', 'nasadem', 'srtm', 'etopo',
                                'mapzen', 'alos',
                            ]
                            hint = ""
                            if 'merit' in lower:
                                hint = (
                                    " MERIT-Hydro is only available via the MAF "
                                    "gistool path (DATA_ACCESS: hpc). For "
                                    "DATA_ACCESS: cloud, use 'copernicus' "
                                    "(the default) or one of: "
                                    f"{', '.join(accepted_cloud)}."
                                )
                            else:
                                hint = (
                                    f" Accepted cloud DEM sources: "
                                    f"{', '.join(accepted_cloud)}."
                                )
                            raise ValueError(
                                f"Unsupported DEM_SOURCE: '{dem_source}' for "
                                f"DATA_ACCESS: cloud.{hint}"
                            )
                    attr_tasks.append(('DEM', _acquire_dem))
                else:
                    self.logger.info("Skipping DEM acquisition (DOWNLOAD_DEM is False)")

                # --- Soil task ---
                if self._get_config_value(lambda: self.config.domain.download_soil, dict_key='DOWNLOAD_SOIL'):
                    attr_tasks.append(('soil', downloader.download_global_soilclasses))
                else:
                    self.logger.info("Skipping soil class acquisition (DOWNLOAD_SOIL is False)")

                # --- Landcover task ---
                if self._get_config_value(
                    lambda: self.config.domain.download_landcover,
                    dict_key='DOWNLOAD_LAND_COVER',
                ):
                    land_source = self._get_config_value(
                        lambda: self.config.domain.land_class_source,
                        dict_key='LAND_CLASS_SOURCE',
                    ).lower()
                    def _acquire_landcover():
                        if land_source == 'modis':
                            return downloader.download_modis_landcover()
                        elif land_source == 'usgs_nlcd':
                            return downloader.download_usgs_landcover()
                        raise ValueError(f"Unsupported LAND_CLASS_SOURCE: '{land_source}'. Supported: 'modis', 'usgs_nlcd'.")
                    attr_tasks.append(('landcover', _acquire_landcover))
                else:
                    self.logger.info("Skipping land cover acquisition (DOWNLOAD_LAND_COVER is False)")

                # --- Glacier task (optional, failure is non-fatal) ---
                if self._get_config_value(
                    lambda: self.config.evaluation.glacier.download,
                    dict_key='DOWNLOAD_GLACIER_DATA',
                ):
                    attr_tasks.append(('glacier', downloader.download_glacier_data))

                # Run attribute downloads concurrently
                if attr_tasks:
                    results = self._run_parallel_tasks(attr_tasks, desc="Acquiring attributes")

                    # Re-raise failures for required attributes; glacier is optional
                    for name, result in results.items():
                        if isinstance(result, Exception):
                            if name == 'glacier':
                                self.logger.warning(f"Glacier data acquisition failed: {result}")
                            else:
                                self.logger.error(f"Error during cloud attribute acquisition ({name}): {result}")
                                raise result

                    # Visualization after all downloads complete
                    if self.reporting_manager:
                        elev_file = results.get('DEM')
                        if elev_file and not isinstance(elev_file, Exception) and Path(elev_file).exists():
                            self.reporting_manager.visualize_spatial_coverage(elev_file, 'elevation', 'acquisition')

                        soil_file = results.get('soil')
                        if soil_file and not isinstance(soil_file, Exception) and Path(soil_file).exists():
                            self.reporting_manager.visualize_spatial_coverage(soil_file, 'soil_class', 'acquisition')

                        lc_file = results.get('landcover')
                        if lc_file and not isinstance(lc_file, Exception) and Path(lc_file).exists():
                            self.reporting_manager.visualize_spatial_coverage(lc_file, 'land_class', 'acquisition')

            except (OSError, FileNotFoundError, KeyError, ValueError, TypeError, RuntimeError) as e:
                self.logger.error(f"Error during cloud attribute acquisition: {e}")
                raise
            except (ImportError, AttributeError, IndexError) as e:
                self.logger.error(f"Error during cloud attribute acquisition: {e}")
                raise

            self._acquire_profile_datasets()

        else:
            self.logger.info("Using traditional MAF attribute acquisition workflow")
            gr = _svc().gistoolRunner(self.config, self.logger)
            bbox = self._get_config_value(lambda: self.config.domain.bounding_box_coords).split('/')
            latlims = f"{bbox[0]},{bbox[2]}"
            lonlims = f"{bbox[1]},{bbox[3]}"

            try:
                self._acquire_elevation_data(gr, dem_dir, latlims, lonlims)
                self._acquire_landcover_data(gr, landclass_dir, latlims, lonlims)
                self._acquire_soilclass_data(gr, soilclass_dir, latlims, lonlims)
                self.logger.info("Attribute acquisition completed successfully")

                if self.reporting_manager:
                    # Attempt to visualize acquired files
                    try:
                        dem_file = dem_dir / f"domain_{self.domain_name}_elv.tif"
                        if dem_file.exists():
                            self.reporting_manager.visualize_spatial_coverage(dem_file, 'elevation', 'acquisition')

                        land_file = landclass_dir / f"domain_{self.domain_name}_land_classes.tif"
                        if land_file.exists():
                            self.reporting_manager.visualize_spatial_coverage(land_file, 'land_class', 'acquisition')

                        soil_file = soilclass_dir / f"domain_{self.domain_name}_soil_classes.tif"
                        if soil_file.exists():
                            self.reporting_manager.visualize_spatial_coverage(soil_file, 'soil_class', 'acquisition')
                    except (OSError, FileNotFoundError, KeyError, ValueError, TypeError, RuntimeError) as e_viz:
                        self.logger.warning(f"Failed to visualize MAF attributes: {e_viz}")
                    except (ImportError, AttributeError, IndexError) as e_viz:
                        self.logger.warning(f"Failed to visualize MAF attributes: {e_viz}")

            except (OSError, FileNotFoundError, KeyError, ValueError, TypeError, RuntimeError) as e:
                self.logger.error(f"Error during attribute acquisition: {e}")
                raise
            except (ImportError, AttributeError, IndexError) as e:
                self.logger.error(f"Error during attribute acquisition: {e}")
                raise

            self._acquire_profile_datasets()

    def _acquire_profile_datasets(self):
        """Acquire extended datasets based on ATTRIBUTE_PROFILE config.

        Reads the profile name from config and downloads all datasets
        listed in the profile that haven't been individually disabled
        via DOWNLOAD_* override flags.  Failures are non-fatal by
        default (warns and continues).
        """
        from symfluence.data.acquisition.attribute_profiles import PROFILES

        profile_name = self._get_config_value(
            lambda: self.config.domain.attribute_profile,
            dict_key='ATTRIBUTE_PROFILE',
        )
        if isinstance(profile_name, str):
            profile_name = profile_name.lower().strip()

        profile_datasets = PROFILES.get(profile_name, [])
        if not profile_datasets:
            return

        self.logger.info(
            f"Attribute profile '{profile_name}': "
            f"{len(profile_datasets)} extended datasets to acquire"
        )

        tasks: List[Tuple[str, Callable]] = []
        for ds in profile_datasets:
            if ds.config_override_key:
                override = self._get_config_value(
                    lambda: None,
                    default=True,
                    dict_key=ds.config_override_key,
                )
                if isinstance(override, str):
                    override = override.lower() not in ('false', '0', 'no')
                if not override:
                    self.logger.info(
                        f"Skipping {ds.description} "
                        f"({ds.config_override_key} is False)"
                    )
                    continue

            def _make_task(dataset=ds):
                handler = _svc().AcquisitionRegistry.get_handler(
                    dataset.handler_name, self.config, self.logger,
                )
                out_dir = (
                    _svc().resolve_data_subdir(self.project_dir, 'attributes')
                    / dataset.output_subdir
                )
                out_dir.mkdir(parents=True, exist_ok=True)
                return handler.download(out_dir)

            tasks.append((ds.description, _make_task))

        if not tasks:
            return

        results = self._run_parallel_tasks(
            tasks, desc=f"Acquiring '{profile_name}' profile datasets",
        )

        for name, result in results.items():
            if isinstance(result, Exception):
                ds_info = next(
                    (d for d in profile_datasets if d.description == name),
                    None,
                )
                if ds_info and ds_info.fatal:
                    self.logger.error(
                        f"Required profile dataset failed: {name}: {result}"
                    )
                    raise result
                self.logger.warning(
                    f"Optional profile dataset failed (non-fatal): "
                    f"{name}: {result}"
                )
            else:
                self.logger.info(f"Profile dataset acquired: {name}")

    def _acquire_elevation_data(self, gistool_runner, output_dir: Path, lat_lims: str, lon_lims: str):
        self.logger.info("Acquiring elevation data")
        gistool_command = gistool_runner.create_gistool_command(
            dataset='MERIT-Hydro',
            output_dir=output_dir,
            lat_lims=lat_lims,
            lon_lims=lon_lims,
            variables='elv'
        )
        gistool_runner.execute_gistool_command(gistool_command)

    def _acquire_landcover_data(self, gistool_runner, output_dir: Path, lat_lims: str, lon_lims: str):
        self.logger.info("Acquiring land cover data")
        start_year = 2001
        end_year = 2020
        modis_var = "MCD12Q1.006"

        gistool_command = gistool_runner.create_gistool_command(
            dataset='MODIS',
            output_dir=output_dir,
            lat_lims=lat_lims,
            lon_lims=lon_lims,
            variables=modis_var,
            start_date=f"{start_year}-01-01",
            end_date=f"{end_year}-01-01"
        )
        gistool_runner.execute_gistool_command(gistool_command)

        land_name = self._get_config_value(lambda: self.config.domain.land_class_name, dict_key='LAND_CLASS_NAME')
        if land_name == 'default':
            land_name = f"domain_{self.domain_name}_land_classes.tif"

        if start_year != end_year:
            input_dir = output_dir / modis_var
            output_file = output_dir / land_name
            self.logger.info("Calculating land cover mode across years")
            _svc().calculate_landcover_mode(input_dir, output_file, start_year, end_year, self.domain_name)

    def _acquire_soilclass_data(self, gistool_runner, output_dir: Path, lat_lims: str, lon_lims: str):
        self.logger.info("Acquiring soil class data")
        gistool_command = gistool_runner.create_gistool_command(
            dataset='soil_class',
            output_dir=output_dir,
            lat_lims=lat_lims,
            lon_lims=lon_lims,
            variables='soil_classes'
        )
        gistool_runner.execute_gistool_command(gistool_command)
