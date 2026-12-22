#!/bin/bash
#
# License and compliance helpers for SYMFLUENCE binary release staging.
#
# Sourced by scripts/stage_release_artifacts.sh (and directly testable in unit
# tests). Ensures every staged third-party tool and bundled runtime library
# carries its license/copyright/notice/disclaimer text inside LICENSES/.
#

# Track already-copied system-library packages so repeated DLL/dylib/so lookups
# do not spam the log or re-copy the same package license.
_STAGED_SYSLIB_PKGS=" "

# Copy all license, copyright, notice, and disclaimer files from a tool's
# install/source directory into <licenses_root>/<tool_name>/.
#
# Returns 0 if at least one non-empty license/notice file was staged, 1 otherwise.
stage_tool_licenses() {
    local src_dir="$1"
    local tool_name="$2"
    local licenses_root="${3:-LICENSES}"
    local dest_dir="$licenses_root/$tool_name"
    local found=0

    mkdir -p "$dest_dir"

    if [ -d "$src_dir" ]; then
        # Case-insensitive search up to depth 2 (skips .git metadata) so we
        # capture LICENSE*, COPYING*, NOTICE*, DISCLAIMER*, COPYRIGHT*,
        # UNLICENSE*, *license*.txt/.md, and *gpl*/*.txt (e.g. TauDEM's
        # lowercase license.txt + GPLv3license.txt, CRHM's COPYING.txt,
        # MODFLOW's LICENSE.md + DISCLAIMER.md, Apache NOTICE files).
        while IFS= read -r lfile; do
            [ -f "$lfile" ] || continue
            [ -s "$lfile" ] || continue
            local base parent dest
            base="$(basename "$lfile")"
            dest="$dest_dir/$base"
            if [ -f "$dest" ]; then
                parent="$(basename "$(dirname "$lfile")")"
                dest="$dest_dir/${parent}_${base}"
            fi
            cp "$lfile" "$dest"
            found=$((found + 1))
        done < <(
            find "$src_dir" -maxdepth 2 -path '*/.git' -prune -o -type f \( \
                -iname 'license*' -o \
                -iname 'copying*' -o \
                -iname 'notice*' -o \
                -iname 'disclaimer*' -o \
                -iname 'copyright*' -o \
                -iname 'unlicense*' -o \
                -iname '*license*.txt' -o \
                -iname '*license*.md' -o \
                -iname '*gpl*.txt' -o \
                -iname '*lgpl*.txt' \
            \) -print 2>/dev/null | sort
        )
    fi

    # Write explicit public-domain / upstream license notices for repositories
    # whose upstream git trees omit a standalone root LICENSE file.
    case "$tool_name" in
        PRMS)
            cat > "$dest_dir/PUBLIC_DOMAIN_NOTICE.txt" <<'EOF'
PRMS (Precipitation-Runoff Modeling System)
Upstream repository: https://github.com/nhm-usgs/prms
Origin: U.S. Geological Survey (USGS), U.S. Department of the Interior

License / Status:
  U.S. Government work in the public domain under 17 U.S.C. §105 and
  Creative Commons CC0 1.0 Universal Public Domain Dedication (USGS software
  release policy).

Disclaimer:
  This software is provided "as is" without warranty of any kind, expressed or
  implied, including but not limited to implied warranties of merchantability
  and fitness for a particular purpose. Neither the U.S. Government nor the
  USGS assumes any liability for damages resulting from use of this software.
EOF
            found=$((found + 1))
            ;;
        GSFLOW)
            cat > "$dest_dir/PUBLIC_DOMAIN_NOTICE.txt" <<'EOF'
GSFLOW (Coupled Ground-Water and Surface-Water Flow Model)
Upstream repository: https://github.com/rniswon/gsflow_v2
Origin: U.S. Geological Survey (USGS), U.S. Department of the Interior

License / Status:
  U.S. Government work in the public domain under 17 U.S.C. §105 and
  Creative Commons CC0 1.0 Universal Public Domain Dedication (USGS software
  release policy).

Disclaimer:
  This software is provided "as is" without warranty of any kind, expressed or
  implied, including but not limited to implied warranties of merchantability
  and fitness for a particular purpose. Neither the U.S. Government nor the
  USGS assumes any liability for damages resulting from use of this software.
EOF
            found=$((found + 1))
            ;;
        SWAT)
            cat > "$dest_dir/PUBLIC_DOMAIN_NOTICE.txt" <<'EOF'
SWAT (Soil and Water Assessment Tool)
Upstream repository: https://github.com/WatershedModels/SWAT
Origin: USDA Agricultural Research Service (USDA-ARS) & Texas A&M AgriLife Research

License / Status:
  Public domain / open-source software jointly developed by USDA-ARS and
  Texas A&M AgriLife Research (https://swat.tamu.edu/).

Disclaimer:
  This software is provided "as is" without warranty of any kind.
EOF
            found=$((found + 1))
            ;;
        HYPE)
            if [ "$found" -eq 0 ]; then
                cat > "$dest_dir/UPSTREAM_LICENSE_NOTICE.txt" <<'EOF'
HYPE (Hydrological Predictions for the Environment)
Upstream repository: https://git.code.sf.net/p/hype/code
Origin: Swedish Meteorological and Hydrological Institute (SMHI)

License:
  GNU Lesser General Public License v3.0 or later (LGPL-3.0-or-later)
  https://www.gnu.org/licenses/lgpl-3.0.html

Note:
  The upstream SourceForge git tree embeds LGPL-3.0-or-later notices in source
  files rather than a top-level LICENSE file. Corresponding Source is offered
  per SOURCE_OFFER.md at the root of this archive.
EOF
                found=$((found + 1))
            fi
            ;;
    esac

    if [ "$found" -gt 0 ]; then
        return 0
    fi
    return 1
}

# Resolve and copy the upstream license/copyright notice for a single bundled
# runtime shared library (.so, .dylib, or .dll) into <licenses_root>/system-libs/.
stage_system_lib_license() {
    local lib_path="$1"
    local licenses_root="${2:-LICENSES}"
    local sys_dir="$licenses_root/system-libs"
    local os_name
    os_name="$(uname -s)"

    [ -n "$lib_path" ] || return 0
    mkdir -p "$sys_dir"

    if [ "$os_name" = "Linux" ]; then
        if command -v dpkg >/dev/null 2>&1; then
            local pkg=""
            local real_lib="$lib_path"
            if command -v readlink >/dev/null 2>&1; then
                real_lib="$(readlink -f "$lib_path" 2>/dev/null || echo "$lib_path")"
            fi
            pkg="$(dpkg -S "$lib_path" 2>/dev/null | head -1 | cut -d: -f1 || true)"
            if [ -z "$pkg" ] && [ "$real_lib" != "$lib_path" ]; then
                pkg="$(dpkg -S "$real_lib" 2>/dev/null | head -1 | cut -d: -f1 || true)"
            fi
            # Debian usr-merge fallback (/lib/... vs /usr/lib/...)
            if [ -z "$pkg" ]; then
                case "$real_lib" in
                    /usr/lib/*) pkg="$(dpkg -S "${real_lib#/usr}" 2>/dev/null | head -1 | cut -d: -f1 || true)" ;;
                    /lib/*)     pkg="$(dpkg -S "/usr${real_lib}" 2>/dev/null | head -1 | cut -d: -f1 || true)" ;;
                esac
            fi
            [ -n "$pkg" ] || return 0
            case "$_STAGED_SYSLIB_PKGS" in *" linux:$pkg "*) return 0 ;; esac
            _STAGED_SYSLIB_PKGS="${_STAGED_SYSLIB_PKGS}linux:$pkg "
            if [ -f "/usr/share/doc/$pkg/copyright" ]; then
                cp "/usr/share/doc/$pkg/copyright" "$sys_dir/${pkg}.copyright"
            fi
        fi

    elif [ "$os_name" = "Darwin" ]; then
        local real_lib="$lib_path"
        if command -v python3 >/dev/null 2>&1; then
            real_lib="$(python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "$lib_path" 2>/dev/null || echo "$lib_path")"
        fi
        # Match /opt/homebrew/Cellar/<formula>/<version>/... or /usr/local/Cellar/<formula>/<version>/...
        case "$real_lib" in
            */Cellar/*/*/*)
                local prefix="${real_lib%%/Cellar/*}/Cellar"
                local rest="${real_lib#*/Cellar/}"
                local formula="${rest%%/*}"
                local after_formula="${rest#*/}"
                local version="${after_formula%%/*}"
                local keg="$prefix/$formula/$version"
                [ -d "$keg" ] || return 0
                case "$_STAGED_SYSLIB_PKGS" in *" brew:$formula "*) return 0 ;; esac
                _STAGED_SYSLIB_PKGS="${_STAGED_SYSLIB_PKGS}brew:$formula "
                mkdir -p "$sys_dir/$formula"
                while IFS= read -r lfile; do
                    [ -f "$lfile" ] && [ -s "$lfile" ] && cp "$lfile" "$sys_dir/$formula/$(basename "$lfile")"
                done < <(
                    find "$keg" -maxdepth 2 -type f \( \
                        -iname 'license*' -o \
                        -iname 'copying*' -o \
                        -iname 'notice*' -o \
                        -iname 'copyright*' \
                    \) -print 2>/dev/null | sort
                )
                ;;
        esac

    elif printf '%s' "$os_name" | grep -qiE 'mingw|msys|cygwin'; then
        local pacman_bin=""
        if command -v pacman >/dev/null 2>&1; then
            pacman_bin="$(command -v pacman)"
        elif [ -x "/c/msys64/usr/bin/pacman.exe" ]; then
            pacman_bin="/c/msys64/usr/bin/pacman.exe"
        fi
        [ -n "$pacman_bin" ] || return 0

        # Convert /c/msys64/ucrt64/... -> /ucrt64/... for MSYS2 pacman -Qo
        local query_path="$lib_path"
        case "$query_path" in
            /c/msys64/*) query_path="/${query_path#/c/msys64/}" ;;
        esac
        local pkg=""
        pkg="$("$pacman_bin" -Qoq "$query_path" 2>/dev/null | head -1 | tr -d '\r' || true)"
        [ -n "$pkg" ] || return 0
        case "$_STAGED_SYSLIB_PKGS" in *" msys:$pkg "*) return 0 ;; esac
        _STAGED_SYSLIB_PKGS="${_STAGED_SYSLIB_PKGS}msys:$pkg "

        # MSYS2 installs package licenses under <prefix>/share/licenses/<short-name>/
        local short_pkg="$pkg"
        short_pkg="${short_pkg#mingw-w64-ucrt-x86_64-}"
        short_pkg="${short_pkg#mingw-w64-x86_64-}"
        local lic_src=""
        for cand in \
            "/c/msys64/ucrt64/share/licenses/$short_pkg" \
            "/c/msys64/ucrt64/share/licenses/$pkg" \
            "/c/msys64/mingw64/share/licenses/$short_pkg" \
            "/c/msys64/mingw64/share/licenses/$pkg"; do
            if [ -d "$cand" ]; then
                lic_src="$cand"
                break
            fi
        done
        if [ -n "$lic_src" ]; then
            mkdir -p "$sys_dir/$short_pkg"
            cp -R "$lic_src"/. "$sys_dir/$short_pkg/" 2>/dev/null || true
        fi
    fi
    return 0
}

# Document SYMFLUENCE's Windows no-S3 rebuild of libnetcdf.dll (required as a
# modification notice when distributing a rebuilt third-party library).
write_windows_netcdf_modification_notice() {
    local stage_dir="$1"
    local licenses_root="${2:-LICENSES}"

    if [ -f "$stage_dir/bin/libnetcdf.dll" ]; then
        mkdir -p "$licenses_root/system-libs"
        cat > "$licenses_root/system-libs/netcdf-modifications.txt" <<EOF
Unidata netCDF-C (libnetcdf.dll) — SYMFLUENCE Windows Modification Notice
Upstream project: https://github.com/Unidata/netcdf-c
Upstream license: Unidata NetCDF License (BSD-like permissive)
Version rebuilt:  ${NETCDF_VERSION:-see toolchain.json}

Modification summary:
  MSYS2's stock mingw-w64-ucrt-x86_64-netcdf enables the aws-sdk-cpp S3 driver,
  whose DLL_PROCESS_DETACH handler calls Aws::ShutdownAPI and deadlocks model
  processes during teardown on Windows. SYMFLUENCE rebuilds netcdf-c at the
  exact installed MSYS2 version with:
    -DNETCDF_ENABLE_S3=OFF -DNETCDF_ENABLE_S3_AWS=OFF
  while preserving byte-range (curl), DAP, HDF5, and NCZarr support.

Corresponding Source & Build Scripts:
  Exact build script and patches are published in the SYMFLUENCE repository at
  the matching release tag:
    - scripts/build_netcdf_no_s3_mingw.sh
    - scripts/patches/netcdf-mingw-no-debug-libraries.patch
    - scripts/patches/netcdf-mingw-export-nc4-symbols.patch
  See SOURCE_OFFER.md at the root of this archive.
EOF
    fi
}

# Hard compliance gate: fail staging if THIRD_PARTY_LICENSES.md, SOURCE_OFFER.md,
# or any staged tool's license directory is missing or empty.
verify_license_compliance() {
    local licenses_root="$1"
    local stage_dir="$2"
    shift 2
    local missing=0

    for doc in THIRD_PARTY_LICENSES.md SOURCE_OFFER.md; do
        if [ ! -s "$stage_dir/$doc" ]; then
            echo "ERROR: Required compliance document missing or empty: $stage_dir/$doc" >&2
            missing=$((missing + 1))
        fi
    done

    local tool
    for tool in "$@"; do
        [ -n "$tool" ] || continue
        local count=0
        if [ -d "$licenses_root/$tool" ]; then
            count="$(find "$licenses_root/$tool" -type f -size +0c 2>/dev/null | wc -l | tr -d ' ')"
        fi
        if [ "${count:-0}" -eq 0 ]; then
            echo "ERROR: Staged tool '$tool' has no license/notice file under $licenses_root/$tool" >&2
            missing=$((missing + 1))
        fi
    done

    if [ "$missing" -gt 0 ]; then
        echo "ERROR: License compliance gate failed ($missing missing item(s))" >&2
        return 1
    fi
    return 0
}
