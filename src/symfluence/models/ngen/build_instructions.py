# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""
NGEN build instructions for SYMFLUENCE.

This module defines how to build NGEN from source, including:
- Repository and branch information
- Build commands (shell scripts)
- Installation verification criteria

NGEN is the NextGen National Water Model Framework developed by NOAA/NWS.
It supports multiple BMI-compliant model modules including CFE, PET,
NOAH-OWP-Modular, and SLOTH.
"""
from __future__ import annotations

from symfluence.core.build import (
    get_common_build_environment,
    get_netcdf_detection,
    get_udunits2_detection_and_build,
    load_build_recipe,
)
from symfluence.core.registries import R


@R.build_instructions.add('ngen')
def get_ngen_build_instructions():
    """
    Get NGEN build instructions.

    NGEN uses CMake and requires Boost, NetCDF, and optionally Python
    and Fortran support for various BMI modules.

    Returns:
        Dictionary with complete build configuration for NGEN.
    """
    common_env = get_common_build_environment()
    netcdf_detect = get_netcdf_detection()
    udunits2_detect = get_udunits2_detection_and_build()

    return {
        'description': 'NextGen National Water Model Framework',
        'config_path_key': 'NGEN_INSTALL_PATH',
        'config_exe_key': 'NGEN_EXE',
        'default_path_suffix': 'installs/ngen/cmake_build',
        'default_exe': 'ngen',
        'repository': 'https://github.com/CIROH-UA/ngen',
        'branch': 'ngiab',
        'install_dir': 'ngen',
        'build_commands': [
            common_env,
            netcdf_detect,
            udunits2_detect,
            load_build_recipe(__package__, strip=True)
        ],
        'dependencies': [],
        'test_command': '--help',
        'verify_install': {
            'file_paths': ['cmake_build/ngen', 'cmake_build/ngen.exe'],
            'check_type': 'exists_any'
        },
        'order': 9
    }
