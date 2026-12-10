# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""
WRF-Hydro build instructions for SYMFLUENCE.

This module defines how to build WRF-Hydro from source, including:
- Repository and branch information
- Build commands (compile_offline_NoahMP.sh with NetCDF-Fortran and MPI)
- Installation verification criteria

WRF-Hydro uses compile_offline_NoahMP.sh for building. The build requires
NetCDF-Fortran and MPI libraries. The default build produces the
wrf_hydro.exe executable with NoahMP LSM for distributed hydrological
simulations.
"""
from __future__ import annotations

from symfluence.core.build import (
    load_build_recipe,
    get_common_build_environment,
    get_netcdf_detection,
)
from symfluence.core.registries import R


@R.build_instructions.add('wrfhydro')
def get_wrfhydro_build_instructions():
    """
    Get WRF-Hydro build instructions.

    WRF-Hydro requires NetCDF-Fortran and MPI. The build uses CMake
    and produces the wrf_hydro.exe executable for distributed
    hydrological simulations with NoahMP LSM.

    Returns:
        Dictionary with complete build configuration for WRF-Hydro.
    """
    common_env = get_common_build_environment()
    netcdf_detect = get_netcdf_detection()

    return {
        'description': 'NCAR WRF-Hydro Coupled Atmosphere-Hydrology Model',
        'config_path_key': 'WRFHYDRO_INSTALL_PATH',
        'config_exe_key': 'WRFHYDRO_EXE',
        'default_path_suffix': 'installs/wrfhydro/bin',
        'default_exe': 'wrf_hydro.exe',
        'repository': 'https://github.com/NCAR/wrf_hydro_nwm_public.git',
        'branch': 'main',
        # The repo's tests/ tree ships restart fixtures named with ':' timestamps
        # (e.g. HYDRO_RST.2011-08-26_00:00_DOMAIN1.cdl) — illegal on NTFS, so a
        # normal checkout aborts on Windows ("invalid path / unable to checkout
        # working tree"). tests/ isn't needed to build, so exclude it from the
        # checkout (handled by the installer's sparse-checkout path).
        'sparse_exclude': [
            'tests/',
        ],
        'install_dir': 'wrfhydro',
        'build_commands': [
            common_env,
            netcdf_detect,
            load_build_recipe(__package__, strip=True)
        ],
        'dependencies': ['cmake', 'gfortran', 'nc-config'],
        'test_command': None,
        'verify_install': {
            'file_paths': ['bin/wrf_hydro.exe'],
            'check_type': 'exists'
        },
        'order': 21,
        'optional': True,
    }
