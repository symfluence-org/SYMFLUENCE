# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""Compliance guards for pre-compiled binary release redistribution.

Enforces the open-source licensing boundaries for `symfluence-tools-*.tar.gz`
and the `symfluence` npm package:

1. Unlicensed (`rhessys`, `wmfire`) and non-commercial (`wrfhydro`) models must
   remain source-build-only and never be bundled into precompiled releases.
2. `THIRD_PARTY_LICENSES.md` and `SOURCE_OFFER.md` exist at the repo root and
   in `npm/`, stay identical, and are included in `npm/package.json` `files`.
3. `scripts/stage_licenses.sh` captures case-insensitive LICENSE/COPYING/NOTICE/
   DISCLAIMER files, generates federal public-domain notices, documents the
   Windows no-S3 `libnetcdf.dll` rebuild, and fails hard when any staged tool
   lacks a license.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = REPO_ROOT / "scripts"
NPM_DIR = REPO_ROOT / "npm"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "release-binaries.yml"
STAGE_SCRIPT = SCRIPTS / "stage_release_artifacts.sh"
LICENSE_HELPERS = SCRIPTS / "stage_licenses.sh"

EXCLUDED_FROM_PREBUILT = {"rhessys", "wmfire", "wrfhydro"}


def test_compliance_docs_exist_and_match_npm() -> None:
    for name in ("THIRD_PARTY_LICENSES.md", "SOURCE_OFFER.md"):
        root_doc = REPO_ROOT / name
        npm_doc = NPM_DIR / name
        assert root_doc.is_file() and root_doc.stat().st_size > 0, f"missing {root_doc}"
        assert npm_doc.is_file() and npm_doc.stat().st_size > 0, f"missing {npm_doc}"
        assert root_doc.read_text(encoding="utf-8") == npm_doc.read_text(encoding="utf-8"), (
            f"{npm_doc} drifted from {root_doc}"
        )

    pkg = json.loads((NPM_DIR / "package.json").read_text(encoding="utf-8"))
    for name in ("THIRD_PARTY_LICENSES.md", "SOURCE_OFFER.md"):
        assert name in pkg["files"], f"{name} missing from npm/package.json files"


def test_excluded_models_absent_from_release_and_npm() -> None:
    workflow_text = WORKFLOW.read_text(encoding="utf-8")
    extras = re.search(r'RELEASE_EXTRAS="([^"]*)"', workflow_text)
    assert extras, "RELEASE_EXTRAS not found in release-binaries.yml"
    assert not (EXCLUDED_FROM_PREBUILT & set(extras.group(1).split()))

    optional = re.search(r'OPTIONAL_BINS="([^"]*)"', workflow_text)
    assert optional, "OPTIONAL_BINS not found in release-binaries.yml"
    assert not (EXCLUDED_FROM_PREBUILT & set(optional.group(1).split()))

    pkg = json.loads((NPM_DIR / "package.json").read_text(encoding="utf-8"))
    assert not (EXCLUDED_FROM_PREBUILT & set(pkg["bin"].keys()))
    for tool in EXCLUDED_FROM_PREBUILT:
        assert not (NPM_DIR / "bin" / tool).exists(), f"excluded shim npm/bin/{tool} still exists"

    stage_code = "\n".join(
        line for line in STAGE_SCRIPT.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("#")
    )
    for forbidden in ('"RHESSys"', '"WMFire"', '"WRF-Hydro"'):
        assert forbidden not in stage_code, (
            f"stage_release_artifacts.sh must not stage {forbidden}"
        )


def test_stage_script_wires_license_compliance_gates() -> None:
    text = STAGE_SCRIPT.read_text(encoding="utf-8")
    assert 'source "$SCRIPT_DIR/stage_licenses.sh"' in text
    assert 'stage_license "$INSTALLS_DIR/sundials" "SUNDIALS"' in text
    assert "stage_system_lib_license" in text
    assert "write_windows_netcdf_modification_notice" in text
    assert "verify_license_compliance" in text
    assert "THIRD_PARTY_LICENSES.md" in text
    assert "SOURCE_OFFER.md" in text


def _find_posix_bash() -> str | None:
    """Find a real bash executable (avoid Windows' System32/bash.exe WSL stub)."""
    if sys.platform == "win32":
        for cand in (
            r"C:\Program Files\Git\bin\bash.exe",
            r"C:\Program Files\Git\usr\bin\bash.exe",
            r"C:\msys64\usr\bin\bash.exe",
        ):
            if os.path.isfile(cand):
                return cand
        found = shutil.which("bash")
        if found and "system32" not in found.lower():
            return found
        return None
    return shutil.which("bash")


_BASH = _find_posix_bash()


@pytest.mark.skipif(_BASH is None, reason="POSIX bash not available")
def test_stage_licenses_captures_case_insensitive_notices_and_gates(tmp_path: Path) -> None:
    assert _BASH is not None
    installs = tmp_path / "installs"
    stage_dir = tmp_path / "stage"
    licenses = stage_dir / "LICENSES"
    stage_dir.mkdir(parents=True)

    # TauDEM-style lowercase license.txt + GPLv3license.txt
    taudem = installs / "TauDEM"
    taudem.mkdir(parents=True)
    (taudem / "license.txt").write_text("GPL-3.0\n", encoding="utf-8")
    (taudem / "GPLv3license.txt").write_text("GNU GPL v3\n", encoding="utf-8")

    # CRHM-style COPYING.txt
    crhm = installs / "crhm"
    crhm.mkdir(parents=True)
    (crhm / "COPYING.txt").write_text("GPL-3.0\n", encoding="utf-8")

    # MODFLOW-style LICENSE.md + DISCLAIMER.md + Apache-style NOTICE
    modflow = installs / "modflow"
    modflow.mkdir(parents=True)
    (modflow / "LICENSE.md").write_text("CC0-1.0\n", encoding="utf-8")
    (modflow / "DISCLAIMER.md").write_text("USGS disclaimer\n", encoding="utf-8")
    (modflow / "NOTICE").write_text("Attribution notice\n", encoding="utf-8")

    # Federal public-domain repo with no LICENSE file (PRMS)
    prms = installs / "prms"
    prms.mkdir(parents=True)
    (prms / "README.md").write_text("PRMS\n", encoding="utf-8")

    # Tool with no license at all (must fail the hard gate)
    unlicensed = installs / "unlicensed_tool"
    unlicensed.mkdir(parents=True)
    (unlicensed / "README.md").write_text("no license\n", encoding="utf-8")

    # Mock Windows libnetcdf.dll
    (stage_dir / "bin").mkdir()
    (stage_dir / "bin" / "libnetcdf.dll").write_bytes(b"MZ")
    (stage_dir / "THIRD_PARTY_LICENSES.md").write_text("licenses\n", encoding="utf-8")
    (stage_dir / "SOURCE_OFFER.md").write_text("source offer\n", encoding="utf-8")

    cmd = f"""
set -euo pipefail
source "{LICENSE_HELPERS.as_posix()}"
stage_tool_licenses "{taudem.as_posix()}" "TauDEM" "{licenses.as_posix()}"
stage_tool_licenses "{crhm.as_posix()}" "CRHM" "{licenses.as_posix()}"
stage_tool_licenses "{modflow.as_posix()}" "MODFLOW" "{licenses.as_posix()}"
stage_tool_licenses "{prms.as_posix()}" "PRMS" "{licenses.as_posix()}"
stage_tool_licenses "{(installs / 'hype_empty').as_posix()}" "HYPE" "{licenses.as_posix()}"
NETCDF_VERSION=4.10.1 write_windows_netcdf_modification_notice "{stage_dir.as_posix()}" "{licenses.as_posix()}"
verify_license_compliance "{licenses.as_posix()}" "{stage_dir.as_posix()}" TauDEM CRHM MODFLOW PRMS HYPE
"""
    res = subprocess.run([_BASH, "-c", cmd], capture_output=True, text=True)
    assert res.returncode == 0, f"staging helper failed:\n{res.stdout}\n{res.stderr}"

    assert (licenses / "TauDEM" / "license.txt").is_file()
    assert (licenses / "TauDEM" / "GPLv3license.txt").is_file()
    assert (licenses / "CRHM" / "COPYING.txt").is_file()
    assert (licenses / "MODFLOW" / "LICENSE.md").is_file()
    assert (licenses / "MODFLOW" / "DISCLAIMER.md").is_file()
    assert (licenses / "MODFLOW" / "NOTICE").is_file()
    assert (licenses / "PRMS" / "PUBLIC_DOMAIN_NOTICE.txt").is_file()
    assert (licenses / "HYPE" / "UPSTREAM_LICENSE_NOTICE.txt").is_file()
    mod_notice = licenses / "system-libs" / "netcdf-modifications.txt"
    assert mod_notice.is_file()
    assert "4.10.1" in mod_notice.read_text(encoding="utf-8")
    assert "-DNETCDF_ENABLE_S3=OFF" in mod_notice.read_text(encoding="utf-8")

    # Hard gate MUST fail when a staged tool has no license
    fail_cmd = f"""
set -u
source "{LICENSE_HELPERS.as_posix()}"
stage_tool_licenses "{unlicensed.as_posix()}" "UnlicensedTool" "{licenses.as_posix()}" || true
verify_license_compliance "{licenses.as_posix()}" "{stage_dir.as_posix()}" TauDEM UnlicensedTool
"""
    fail_res = subprocess.run([_BASH, "-c", fail_cmd], capture_output=True, text=True)
    assert fail_res.returncode != 0
    assert "UnlicensedTool" in fail_res.stderr
