# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""
VIC build instructions for SYMFLUENCE.

This module defines how to build VIC from source, including:
- Repository and branch information
- Build commands (Makefile-based with MPI)
- Installation verification criteria

VIC 5.x uses Makefiles for building. The image driver is built by default,
which supports NetCDF input/output for distributed simulations.
"""
from __future__ import annotations

from symfluence.core.build import (
    load_build_recipe,
    get_common_build_environment,
    get_netcdf_detection,
)
from symfluence.core.registries import R


@R.build_instructions.add('vic')
def get_vic_build_instructions():
    """
    Get VIC build instructions.

    VIC requires NetCDF-C library and MPI. The build uses Makefiles and produces
    the vic_image.exe executable for grid-based simulations.

    Returns:
        Dictionary with complete build configuration for VIC.
    """
    common_env = get_common_build_environment()
    netcdf_detect = get_netcdf_detection()

    return {
        'description': 'Variable Infiltration Capacity Model',
        'config_path_key': 'VIC_INSTALL_PATH',
        'config_exe_key': 'VIC_EXE',
        'default_path_suffix': 'installs/vic/bin',
        'default_exe': 'vic_image.exe',
        'repository': 'https://github.com/UW-Hydro/VIC.git',
        'branch': 'develop',  # Use develop branch for VIC 5.x
        'install_dir': 'vic',
        'build_commands': [
            common_env,
            netcdf_detect,
            load_build_recipe(__package__, strip=True)
        ],
        'dependencies': ['nc-config', 'mpicc'],
        'test_command': None,
        'verify_install': {
            'file_paths': ['bin/vic_image.exe'],
            'check_type': 'exists'
        },
        'order': 15,  # After core models
        'optional': True,  # Not installed by default with --install
    }
