# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""
CLM (CTSM 5.x) build instructions for SYMFLUENCE.

This module defines how to build CLM5 from source via CIME, including:
- Repository and branch information (CTSM 5.3)
- Build commands (CIME case create/setup/build)
- Installation verification criteria

CTSM uses CIME for building. A single-point case is created with
I2000Clm50SpRs compset and f09_g17 resolution (build grid only).
ESMF must be installed (mpiuni serial mode) for the NUOPC driver.
"""
from __future__ import annotations

from symfluence.core.build import (
    load_build_recipe,
    get_common_build_environment,
    get_netcdf_detection,
)
from symfluence.core.registries import R


@R.build_instructions.add('clm')
def get_clm_build_instructions():
    """
    Get CLM (CTSM 5.x) build instructions.

    CLM requires NetCDF-Fortran, ESMF, CMake, Python3, and Perl.
    The build uses CIME to create a single-point case and compile
    the cesm.exe executable for standalone CLM runs.

    Returns:
        Dictionary with complete build configuration for CLM.
    """
    common_env = get_common_build_environment()
    netcdf_detect = get_netcdf_detection()

    return {
        'description': 'Community Land Model (CTSM 5.x)',
        'config_path_key': 'CLM_INSTALL_PATH',
        'config_exe_key': 'CLM_EXE',
        'default_path_suffix': 'installs/clm/bin',
        'default_exe': 'cesm.exe',
        'repository': 'https://github.com/ESCOMP/CTSM.git',
        'branch': 'ctsm5.3.012',
        'install_dir': 'clm',
        'build_commands': [
            common_env,
            netcdf_detect,
            load_build_recipe(__package__, strip=True)
        ],
        'dependencies': ['nc-config', 'gfortran', 'cmake', 'perl'],
        'test_command': None,
        'verify_install': {
            'file_paths': ['bin/cesm.exe'],
            'check_type': 'exists'
        },
        'order': 20,  # After VIC
        'optional': True,  # Not installed by default with --install
    }
