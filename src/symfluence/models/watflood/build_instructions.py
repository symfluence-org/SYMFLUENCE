# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""
WATFLOOD/CHARM build instructions for SYMFLUENCE.

WATFLOOD (CHARM — Canadian Hydrological And Routing Model) is a distributed
flood forecasting model developed at the University of Waterloo.

Tier 1: Build native binary from source (kasra-keshavarz/watflood fork with
        complete source including area_watflood module).
Tier 2: Fall back to pre-compiled Windows binary via Wine.
Tier 3: Manual installation guidance.
"""
from __future__ import annotations

from symfluence.core.build import get_common_build_environment, load_build_recipe
from symfluence.core.registries import R


@R.build_instructions.add('watflood')
def get_watflood_build_instructions():
    """Get WATFLOOD/CHARM build instructions (native CMake build)."""
    common_env = get_common_build_environment()

    return {
        'description': 'WATFLOOD/CHARM distributed flood forecasting model',
        'config_path_key': 'WATFLOOD_INSTALL_PATH',
        'config_exe_key': 'WATFLOOD_EXE',
        'default_path_suffix': 'installs/watflood/bin',
        'default_exe': 'watflood',
        'repository': 'https://github.com/kasra-keshavarz/watflood.git',
        'branch': 'main',
        'install_dir': 'watflood',
        'build_commands': [
            common_env,
            load_build_recipe(__package__, strip=True)
        ],
        'dependencies': ['gfortran', 'cmake'],
        'test_command': None,
        'verify_install': {
            'file_paths': ['bin/watflood'],
            'check_type': 'exists'
        },
        'order': 24,
        'optional': True,
    }
