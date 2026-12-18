# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""
PRMS build instructions for SYMFLUENCE.

This module defines how to build PRMS from source, including:
- Repository and branch information
- Build commands (make + gfortran with NetCDF-Fortran)
- Installation verification criteria

PRMS is built from Fortran source code using make + gfortran. The build
produces the prms executable for watershed-scale hydrological simulations.
"""
from __future__ import annotations

from symfluence.core.build import get_common_build_environment
from symfluence.core.registries import R


@R.build_instructions.add('prms')
def get_prms_build_instructions():
    """
    Get PRMS build instructions.

    PRMS is compiled from Fortran source using make + gfortran.
    The build produces the prms executable for HRU-based
    watershed simulations.

    Returns:
        Dictionary with complete build configuration for PRMS.
    """
    common_env = get_common_build_environment()

    return {
        'description': 'USGS Precipitation-Runoff Modeling System',
        'config_path_key': 'PRMS_INSTALL_PATH',
        'config_exe_key': 'PRMS_EXE',
        'default_path_suffix': 'installs/prms/bin',
        'default_exe': 'prms',
        'repository': 'https://github.com/nhm-usgs/prms.git',
        'branch': 'master',
        'install_dir': 'prms',
        'build_commands': [
            common_env,
            r'''
# PRMS Build Script for SYMFLUENCE
# Builds PRMS using make + gfortran

set -e

echo "=== PRMS Build Starting ==="
echo "Building PRMS with make + gfortran"

if ! command -v gfortran >/dev/null 2>&1; then
    echo "ERROR: gfortran not found. Please install gfortran."
    echo "  macOS: brew install gcc"
    echo "  Ubuntu: sudo apt-get install gfortran"
    exit 1
fi

echo "gfortran version: $(gfortran --version | head -1)"

# Detect NetCDF-Fortran paths (needed for nhru_ncf.f90 and nsegment_ncf.f90)
NF_INC=""
NF_FLIBS=""
NC_LIBS=""
if command -v nf-config >/dev/null 2>&1; then
    NF_INC=$(nf-config --includedir 2>/dev/null || true)
    NF_FLIBS=$(nf-config --flibs 2>/dev/null || true)
    echo "NetCDF-Fortran include: $NF_INC"
    echo "NetCDF-Fortran libs: $NF_FLIBS"
else
    # Fallback: search common paths
    for nf_path in /opt/homebrew/Cellar/netcdf-fortran/*/include /opt/homebrew/include /usr/local/include /usr/include; do
        if [ -f "$nf_path/netcdf.mod" ] || [ -f "$nf_path/NETCDF.mod" ]; then
            NF_INC="$nf_path"
            break
        fi
    done
    echo "NetCDF-Fortran include (fallback): ${NF_INC:-not found}"
fi

# Also detect NetCDF-C library path (nf-config --flibs may reference -lnetcdf
# without providing the -L path to the C library, which lives separately)
if command -v nc-config >/dev/null 2>&1; then
    NC_LIBS=$(nc-config --libs 2>/dev/null || true)
    echo "NetCDF-C libs: $NC_LIBS"
    # Merge NetCDF-C -L path into NF_FLIBS if not already present
    NC_LIBDIR=$(echo "$NC_LIBS" | grep -o '\-L[^ ]*' || true)
    if [ -n "$NC_LIBDIR" ] && ! echo "$NF_FLIBS" | grep -q -- "$NC_LIBDIR"; then
        NF_FLIBS="$NC_LIBDIR $NF_FLIBS"
        echo "Merged NetCDF-C lib path into linker flags: $NF_FLIBS"
    fi
fi

# Windows (Git Bash): nf-config, if present, resolves to the Git-for-Windows
# mingw (C:/Program Files/Git/mingw64), whose include dir has no netcdf.mod
# ("Cannot open module file 'netcdf.mod'"). The real NetCDF-Fortran is in MSYS2's
# mingw64. Point at it by absolute path — Git Bash's /mingw64 is Git's, not
# MSYS2's — overriding whatever the detection above picked.
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*)
        for _m in "C:/msys64/ucrt64" "/ucrt64" "C:/msys64/mingw64" "/mingw64"; do
            if [ -f "$_m/include/netcdf.mod" ] || [ -f "$_m/include/NETCDF.mod" ]; then
                NF_INC="$_m/include"
                NF_FLIBS="-L$_m/lib -lnetcdff -lnetcdf"
                echo "Windows: using NetCDF-Fortran from $_m"
                break
            fi
        done
        ;;
esac

# PRMS repo clones directly into install dir; top-level has Makefile, mmf/, prms/
echo "Building PRMS with make..."

# Fix Fortran-C ABI mismatch: modern gfortran (>=8) passes hidden string
# lengths as size_t/long (8 bytes on 64-bit), but PRMS defines ftnlen as int
# (4 bytes). This causes declvar() to misread variable names, crashing with
# "ERROR - declvar - key '' already exists".
if [ -f "mmf/defs.h" ]; then
    echo "Patching mmf/defs.h: ftnlen int -> long for modern gfortran ABI..."
    sed -i.bak 's/#define ftnlen int/#define ftnlen long/' mmf/defs.h
    # Also fix hardcoded int types in prototypes that should use ftnlen
    if [ -f "mmf/protos.h" ]; then
        echo "Patching mmf/protos.h: hardcoded int -> long in Fortran interface prototypes..."
        python3 -c "
import re
with open('mmf/protos.h') as f: txt = f.read()
# Replace trailing ', int);' with ', long);' in extern function prototypes
# These are Fortran hidden string length args that must match ftnlen
txt = re.sub(r'(extern long \w+_\s*\([^)]*),\s*int\)', r'\1, long)', txt)
with open('mmf/protos.h', 'w') as f: f.write(txt)
print('protos.h patched')
"
    fi
fi

# Legacy PRMS Fortran code has type mismatches in getparam() calls;
# modern gfortran (>=10) treats these as errors by default.
# Patch makelist to add -fallow-argument-mismatch and configure NetCDF paths.
if [ -f "makelist" ]; then
    echo "Patching makelist for modern gfortran compatibility..."
    export NF_INC_EXPORT="$NF_INC"
    export NF_FLIBS_EXPORT="$NF_FLIBS"
    python3 -c "
import os
p = 'makelist'
with open(p) as f: txt = f.read()

import re
nf_inc = os.environ.get('NF_INC_EXPORT', '')
nf_flibs = os.environ.get('NF_FLIBS_EXPORT', '')

# On Windows the NetCDF prefix can contain a space (e.g. the Git-for-Windows
# 'C:/Program Files/Git/mingw64' that gets picked up ahead of MSYS2's clean
# 'C:/msys64/mingw64'). An unquoted -I/-L carrying that space makes gfortran
# split the flag and treat the tail ('Files/Git/...') as a stray linker input
# ('linker input file not found'). Quote any path containing a space; space-free
# paths (Linux/macOS, MSYS2) are left untouched.
def _q(path):
    return chr(34) + path + chr(34) if ' ' in path else path
nf_inc = _q(nf_inc)
if nf_flibs:
    _tmp = nf_flibs + ' -ZZZEND'
    _tmp = re.sub(r'-L(.+?)(?= -)', lambda m: '-L' + _q(m.group(1)), _tmp)
    nf_flibs = _tmp.replace(' -ZZZEND', '')

# Add -fallow-argument-mismatch to FFLAGS (if not already present)
if '-fallow-argument-mismatch' not in txt:
    txt = txt.replace('-fbounds-check -Wall', '-fbounds-check -Wall -fallow-argument-mismatch')

# Replace NETCDF_DIR include reference with actual path
if nf_inc:
    txt = txt.replace(r'-I\$(NETCDF_DIR)/include', '-I' + nf_inc)
    # If there's no NETCDF include in FFLAGS, add it to the active FFLAGS line
    if '-I' + nf_inc not in txt and nf_inc:
        txt = txt.replace('-fno-second-underscore', '-fno-second-underscore -I' + nf_inc)
else:
    txt = txt.replace(r'-I\$(NETCDF_DIR)/include', '')

# Fix GCLIB: replace Cray-specific paths with proper NetCDF libs
import re
# Match the active (uncommented) GCLIB line
gclib_pattern = r'^GCLIB\s*=.*$'
if nf_flibs:
    replacement = 'GCLIB\t\t= -lgfortran ' + nf_flibs
else:
    replacement = 'GCLIB\t\t= -lgfortran'
txt = re.sub(gclib_pattern, replacement, txt, flags=re.MULTILINE)

# Pin the C standard to gnu17. PRMS's read_params.c declares
# 'static char *open_parameter_file();' (empty parens) and calls it with an
# argument. In C17 () is an unprototyped declaration (arg ignored), so it
# builds on Linux/macOS, whose gcc defaults to gnu17. GCC 14+ — as shipped by
# MSYS2/MinGW on the Windows runner — defaults toward the C23 rule where ()
# means (void), turning that call into a hard error ('too many arguments to
# function open_parameter_file; expected 0, have 1'). Forcing gnu17 makes the
# C sources compile identically everywhere (verified locally on gcc 15.2).
if '-std=' not in txt:
    txt = re.sub(r'^(CFLAGS\s*=.*)$', r'\1 -std=gnu17', txt, flags=re.MULTILINE)

with open(p, 'w') as f: f.write(txt)
print('makelist patched successfully')
"
fi

if [ -f "Makefile" ] || [ -f "makefile" ]; then
    # PRMS Fortran Makefiles have incomplete .mod dependency declarations,
    # so parallel make races on module files. Use -j1 for correctness.
    make -j1 FC=gfortran CC=gcc 2>&1
else
    echo "ERROR: No Makefile found"
    ls -la
    exit 1
fi

# Find the executable (PRMS builds to prms/ subdirectory as prms_hpc or prms)
PRMS_EXE=""
for exe_path in "prms/prms_hpc" "prms/prms" "build/prms" "bin/prms"; do
    if [ -f "$exe_path" ]; then
        PRMS_EXE="$exe_path"
        break
    fi
done

# Also search with find as fallback
if [ -z "$PRMS_EXE" ]; then
    PRMS_EXE=$(find . -name "prms*" -type f -perm +111 2>/dev/null | grep -v '\.o$' | head -1)
fi

if [ -z "$PRMS_EXE" ]; then
    echo "ERROR: PRMS executable not found after build"
    find . -name "prms*" -type f 2>/dev/null || true
    exit 1
fi

echo "Build successful! Found: $PRMS_EXE"

# Create bin directory and install
mkdir -p bin
cp "$PRMS_EXE" bin/prms
chmod +x bin/prms

echo "=== PRMS Build Complete ==="
echo "Installed to: bin/prms"

# Verify installation
if [ -f "bin/prms" ]; then
    echo "Verification: prms exists"
else
    echo "ERROR: Installation verification failed"
    exit 1
fi
            '''.strip()
        ],
        'dependencies': ['cmake', 'gfortran'],
        'test_command': None,
        'verify_install': {
            'file_paths': ['bin/prms'],
            'check_type': 'exists'
        },
        'order': 22,
        'optional': True,
    }
