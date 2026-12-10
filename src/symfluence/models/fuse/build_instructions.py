# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""
FUSE build instructions for SYMFLUENCE.

This module defines how to build FUSE from source, including:
- Repository and branch information
- Build commands (shell scripts)
- Installation verification criteria

FUSE (Framework for Understanding Structural Errors) is a modular
rainfall-runoff modeling framework.
"""
from __future__ import annotations

from symfluence.core.build import (
    load_build_recipe,
    get_common_build_environment,
    get_hdf5_detection,
    get_netcdf_detection,
    get_netcdf_lib_detection,
    get_safe_build_path,
)
from symfluence.core.registries import R


@R.build_instructions.add('fuse')
def get_fuse_build_instructions():
    """
    Get FUSE build instructions.

    FUSE requires NetCDF and HDF5 libraries. The build uses make
    and requires special handling for legacy Fortran code.

    Returns:
        Dictionary with complete build configuration for FUSE.
    """
    common_env = get_common_build_environment()
    netcdf_detect = get_netcdf_detection()
    hdf5_detect = get_hdf5_detection()
    netcdf_lib_detect = get_netcdf_lib_detection()
    safe_build_path = get_safe_build_path()

    return {
        'description': 'Framework for Understanding Structural Errors',
        'config_path_key': 'FUSE_INSTALL_PATH',
        'config_exe_key': 'FUSE_EXE',
        'default_path_suffix': 'installs/fuse/bin',
        'default_exe': 'fuse.exe',
        # Use Martyn's fork with bugfix/runpre for proper run_pre mode support
        # This allows reading parameters directly from para_def.nc without
        # regenerating from constraints file - required for regionalization
        'repository': 'https://github.com/martynpclark/fuse.git',
        'branch': 'bugfix/runpre',
        'install_dir': 'fuse',
        'build_commands': [
            common_env,
            netcdf_detect,
            hdf5_detect,
            netcdf_lib_detect,
            # Relocate onto a Make/shell-safe path (spaces / '@' in the install
            # path, e.g. Google Drive) before deriving F_MASTER / the wrapper
            # dir from $(pwd).
            safe_build_path,
            load_build_recipe(__package__, strip=True)
        ],
        'dependencies': [],
        'test_command': None,  # FUSE exits with error when run without args
        'verify_install': {
            'file_paths': ['bin/fuse.exe'],
            'check_type': 'exists'
        },
        'order': 5
    }
