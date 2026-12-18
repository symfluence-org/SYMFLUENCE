# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""
Tool installation service for SYMFLUENCE.

Handles cloning repositories, running build commands, and verifying installations.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..console import Console
from .base import BaseService


def _move_to_front(path: str, entry: str, sep: str) -> str:
    """Return *path* with *entry* first and any other copies of it removed."""
    key = os.path.normcase(os.path.normpath(entry))
    rest = [p for p in path.split(sep) if p and os.path.normcase(os.path.normpath(p)) != key]
    return sep.join([entry, *rest])


class ToolInstaller(BaseService):
    """
    Service for installing external tools from source.

    Handles:
    - Repository cloning
    - Build command execution
    - Dependency resolution
    - Installation verification
    """

    def __init__(
        self,
        external_tools: Optional[Dict[str, Any]] = None,
        console: Optional[Console] = None,
    ):
        """
        Initialize the ToolInstaller.

        Args:
            external_tools: Dictionary of tool definitions. If None, loads on demand.
            console: Console instance for output.
        """
        super().__init__(console=console)
        self._external_tools = external_tools

    @property
    def external_tools(self) -> Dict[str, Any]:
        """Lazy load external tools definitions."""
        if self._external_tools is None:
            from ..external_tools_config import get_external_tools_definitions
            self._external_tools = get_external_tools_definitions()
        return self._external_tools

    @staticmethod
    def _find_bash() -> Optional[str]:
        """
        Locate a usable bash executable for building from source.

        On Unix this is simply /bin/bash.  On Windows we prefer a native
        bash that can use the conda-forge build toolchain (gfortran, cmake,
        make) installed directly in the conda environment.  Search order:

        1. Conda m2-bash  (CONDA_PREFIX/Library/usr/bin/bash.exe)
        2. MSYS2           (C:/msys64/usr/bin/bash.exe)
        3. Git Bash         (C:/Program Files/Git/usr/bin/bash.exe)
        4. WSL              (last resort — uses a separate Linux filesystem)
        5. Anything else on PATH

        Returns:
            Absolute path to bash, or None if not found.
        """
        if sys.platform != "win32":
            if os.path.exists("/bin/bash"):
                return "/bin/bash"
            return shutil.which("bash")

        # Order matters: Git\bin\bash.exe is the MINGW64-environment launcher in
        # which a native mingw-w64 gcc compiles correctly (CI smoke test rc=0).
        # Git\usr\bin\bash.exe is the bare MSYS-subsystem bash, where the native
        # compiler dies with no diagnostic — same failure as MSYS2's own bash.
        # So the \bin\ launcher MUST be tried before the \usr\bin\ one.
        git_bash_candidates = [
            r"C:\Program Files\Git\bin\bash.exe",
            r"C:\Program Files (x86)\Git\bin\bash.exe",
            r"C:\Program Files\Git\usr\bin\bash.exe",
            r"C:\Program Files (x86)\Git\usr\bin\bash.exe",
        ]

        # 0. When the MSYS2 mingw-w64 toolchain is in use, prefer MSYS2's own
        #    bash so the whole chain (bash -> make -> gcc/gfortran) runs on ONE
        #    msys runtime. Git Bash ships a *different* msys-2.0.dll; when it
        #    spawns MSYS2's usr/bin/make (a foreign-runtime msys binary), the
        #    TMPDIR/TMP/TEMP variables are silently dropped from the
        #    environment make passes to native children, so every compiler
        #    invocation dies with "Cannot create temporary file in C:\Windows\:
        #    Permission denied" (exit code 3). The historical reason to avoid
        #    MSYS2 bash — the msys subsystem mangling native compiler
        #    arguments — is neutralised by MSYSTEM=MINGW64 +
        #    MSYS2_PATH_TYPE=inherit, which _get_clean_build_env sets whenever
        #    C:\msys64\ucrt64 or C:\msys64\mingw64 exists.
        if os.path.isdir(r"C:\msys64\ucrt64") or os.path.isdir(r"C:\msys64\mingw64"):
            msys2_bash = r"C:\msys64\usr\bin\bash.exe"
            if os.path.isfile(msys2_bash):
                return msys2_bash
            for candidate in git_bash_candidates:
                if os.path.isfile(candidate):
                    return candidate

        # 1. Conda m2-bash — lives inside the active conda environment and
        #    shares PATH with conda-forge gfortran/cmake/make.
        conda_prefix = os.environ.get("CONDA_PREFIX", "")
        if conda_prefix:
            conda_bash = os.path.join(
                conda_prefix, "Library", "usr", "bin", "bash.exe"
            )
            if os.path.isfile(conda_bash):
                return conda_bash

        # 2. MSYS2 (full Unix toolchain on Windows)
        for candidate in [
            r"C:\msys64\usr\bin\bash.exe",
            r"C:\msys2\usr\bin\bash.exe",
        ]:
            if os.path.isfile(candidate):
                return candidate

        # 3. Git Bash
        for candidate in git_bash_candidates:
            if os.path.isfile(candidate):
                return candidate

        # 4. WSL — last resort.  Provides a Linux environment but requires
        #    separate toolchain installation inside the WSL distro.
        wsl = shutil.which("wsl")
        if wsl:
            try:
                probe = subprocess.run(
                    [wsl, "-e", "bash", "-c", "echo ok"],
                    capture_output=True, text=True, timeout=10,
                )
                if probe.returncode == 0 and "ok" in probe.stdout:
                    return wsl  # handled specially in _run_build_commands
            except (subprocess.TimeoutExpired, OSError):
                pass

        # 5. Anything else on PATH
        return shutil.which("bash")

    def _preflight_check(self, tool_name: str) -> bool:
        """
        Verify that essential build tools are available before attempting a build.

        Uses the canonical SystemDepsRegistry when the tool has registered
        requirements; falls back to a legacy check for unregistered tools.

        Args:
            tool_name: Name of the tool about to be built (for messaging).

        Returns:
            True if the environment looks viable, False otherwise.
        """
        # Bash availability (shared by both paths)
        bash = self._find_bash()
        if bash is None:
            self._console.error(
                "No bash shell found.  Building from source requires bash "
                "(Git for Windows, MSYS2, or WSL)."
            )
            if sys.platform == "win32":
                self._console.indent(
                    "Install Git for Windows (https://git-scm.com) which includes Git Bash,"
                )
                self._console.indent(
                    "or use WSL: wsl --install"
                )
            return False

        # Try registry-driven check
        try:
            from .system_deps import SystemDepsRegistry

            registry = SystemDepsRegistry()
            results = registry.check_deps_for_tool(tool_name)

            if not results:
                # Tool not in registry — fall back to legacy
                return self._legacy_preflight_check(tool_name)

            # Display dependency table
            rows = []
            missing_required = []
            for r in results:
                if r.found:
                    status = "[green]OK[/green]"
                    if not r.version_ok:
                        status = "[yellow]OLD[/yellow]"
                    ver = r.version or "-"
                    loc = r.path or "-"
                else:
                    status = "[red]MISSING[/red]"
                    ver = "-"
                    loc = "-"
                    if r.required:
                        missing_required.append(r)

                req_flag = "required" if r.required else "optional"
                install = r.install_command or "-"
                rows.append([r.display_name, status, ver, loc, install, req_flag])

            self._console.table(
                columns=["Dependency", "Status", "Version", "Location", "Install With", ""],
                rows=rows,
                title=f"System Dependencies for {tool_name}",
            )

            if missing_required:
                names = ", ".join(r.display_name for r in missing_required)
                self._console.error(
                    f"Missing required dependencies for {tool_name}: {names}"
                )
                self._console.newline()
                self._console.indent("Install the missing dependencies:")
                for r in missing_required:
                    if r.install_command:
                        self._console.indent(f"  {r.install_command}")
                self._console.newline()
                self._console.indent(
                    "See docs/SYSTEM_REQUIREMENTS.md for full platform recipes."
                )

                if getattr(self, "_force", False):
                    self._console.warning(
                        "--force passed: proceeding despite missing dependencies"
                    )
                    return True

                return False

            return True

        except Exception:  # noqa: BLE001 — top-level fallback
            # Registry unavailable — fall through to legacy
            return self._legacy_preflight_check(tool_name)

    def _legacy_preflight_check(self, tool_name: str) -> bool:
        """
        Legacy preflight: check cmake, gfortran, make via shutil.which.

        Used as a fallback when the tool is not in the registry.

        Args:
            tool_name: Name of the tool about to be built.

        Returns:
            True if all essential build tools are found, False otherwise.
        """
        bash = self._find_bash()
        is_wsl = (
            sys.platform == "win32"
            and bash
            and os.path.basename(bash).lower() == "wsl.exe"
        )

        # Check against the build environment PATH (which may include
        # additional directories from _get_clean_build_env), not just
        # the current process PATH.
        build_env = self._get_clean_build_env()
        build_path = build_env.get("PATH", "")

        missing = []
        for tool in ("cmake", "gfortran", "make"):
            if is_wsl:
                assert bash is not None  # guaranteed by is_wsl check
                probe = subprocess.run(
                    [bash, "-e", "bash", "-c", f"command -v {tool}"],
                    capture_output=True, text=True,
                )
                if probe.returncode != 0:
                    missing.append(tool)
            elif not shutil.which(tool, path=build_path):
                missing.append(tool)

        if missing:
            self._console.error(
                f"Missing required build tools for {tool_name}: {', '.join(missing)}"
            )
            if sys.platform == "win32":
                self._console.indent(
                    "On Windows, install via conda-forge (recommended):"
                )
                self._console.indent(
                    "  conda install -c conda-forge gfortran cmake m2-make m2-bash"
                )
                self._console.indent(
                    "Or via MSYS2 (https://www.msys2.org):"
                )
                self._console.indent(
                    "  pacman -S mingw-w64-ucrt-x86_64-cmake mingw-w64-ucrt-x86_64-gcc-fortran make"
                )
            else:
                self._console.indent(
                    "Install them with your system package manager, e.g.:"
                )
                self._console.indent(
                    "  sudo apt install cmake gfortran make   # Debian/Ubuntu"
                )
                self._console.indent(
                    "  brew install cmake gcc make             # macOS"
                )
                # HPC hint: detect module system (lmod/environment-modules).
                # 'module' is a shell function, not a binary, so check env vars.
                has_modules = any(
                    os.environ.get(v) for v in
                    ("LMOD_DIR", "MODULESHOME", "LOADEDMODULES")
                )
                if has_modules:
                    self._console.indent(
                        "  module load cmake gcc              # HPC (check 'module avail')"
                    )

            if getattr(self, "_force", False):
                self._console.warning(
                    "--force passed: proceeding despite missing build tools"
                )
                return True

            return False

        return True

    def _get_clean_build_env(self) -> Dict[str, str]:
        """
        Get a clean environment for build processes.

        Removes MAKE-related variables that can cause spurious make calls
        during git submodule operations (common issue in 2i2c/JupyterHub).

        Returns:
            Clean environment dictionary for subprocess calls.
        """
        env = os.environ.copy()
        sep = os.pathsep  # ";" on Windows, ":" on Unix

        # Remove MAKE-related variables that can trigger unwanted make calls
        make_vars = ["MAKEFLAGS", "MAKELEVEL", "MAKE", "MFLAGS", "MAKEOVERRIDES"]
        for var in make_vars:
            env.pop(var, None)

        # On Windows, ensure conda's build-tool directories AND a source
        # of standard Unix utilities (awk, mkdir, rm, uname, ...) are on PATH.
        if sys.platform == "win32":
            conda_prefix = env.get("CONDA_PREFIX", "")
            if conda_prefix:
                extra_dirs = [
                    os.path.join(conda_prefix, "Library", "bin"),
                    os.path.join(conda_prefix, "Library", "usr", "bin"),
                    # MinGW binutils (ar, as, ld, ranlib, strip, nm, etc.)
                    os.path.join(conda_prefix, "Library", "x86_64-w64-mingw32", "bin"),
                ]
                current_path = env.get("PATH", "")
                for d in reversed(extra_dirs):
                    if os.path.isdir(d) and d not in current_path:
                        env["PATH"] = d + sep + env["PATH"]

            # Prefer the MSYS2 toolchain when present. Two dirs, ordered so the
            # mingw-w64 bin ends up FIRST (its modern gcc/gfortran and matching
            # nc-config/nf-config must beat conda's older m2w64), with MSYS2's
            # /usr/bin right behind it for `make` and the unix utils. This keeps
            # bare `gcc`/`gfortran`/`make` on ONE consistent toolchain instead of
            # the runner's stray C:\mingw64 (whose make breaks MSYS-path builds).
            # Prepend in reverse priority — last prepended ends up first.
            # Prefer the populated MSYS2 toolchain (ucrt64 first, then legacy
            # mingw64). Check for bin\gcc.exe first so an empty preinstalled
            # directory on CI runners does not shadow the installed toolchain.
            msys_candidates = (r"C:\msys64\ucrt64", r"C:\msys64\mingw64")
            mingw_root = next(
                (r for r in msys_candidates
                 if os.path.isfile(os.path.join(r, "bin", "gcc.exe"))),
                None,
            ) or next(
                (r for r in msys_candidates
                 if os.path.isdir(os.path.join(r, "bin"))),
                None,
            )
            # Move, don't skip, when already present: CI puts the toolchain bin on
            # PATH behind conda's Library\mingw-w64\bin, and gcc's helpers
            # (cc1.exe) then load conda's older runtime DLLs and die silently.
            if mingw_root:
                for d in (r"C:\msys64\usr\bin", os.path.join(mingw_root, "bin")):
                    if os.path.isdir(d):
                        env["PATH"] = _move_to_front(env.get("PATH", ""), d, sep)

            # Conda's m2-bash only ships bash + make.  Standard Unix utils
            # (awk, mkdir, rm, ls, uname, tar, ...) must come from Git Bash,
            # MSYS2, or additional m2- conda packages.  Append the first
            # available source of these utilities to PATH.
            unix_util_dirs = [
                # MSYS2 standalone install
                r"C:\msys64\usr\bin",
                r"C:\msys2\usr\bin",
                # Git for Windows (most common on dev machines)
                r"C:\Program Files\Git\usr\bin",
                r"C:\Program Files (x86)\Git\usr\bin",
            ]
            current_path = env.get("PATH", "")
            for d in unix_util_dirs:
                if os.path.isdir(d) and d not in current_path:
                    # Append (not prepend) so conda tools take priority
                    env["PATH"] = env["PATH"] + sep + d
                    break

            # CMake generator choice for the native mingw-w64 toolchain.
            # The "MSYS Makefiles" generator drives make with MSYS-style paths
            # (/d/a/...) that a NATIVE mingw-w64 gcc cannot open, so its compiler
            # test fails. "MinGW Makefiles" would use native paths but aborts when
            # sh.exe is on PATH (it always is under the MSYS2 build bash). Ninja
            # sidesteps both: native paths, no sh.exe restriction. Prefer it when
            # available, falling back to MSYS make + the MSYS generator.
            if (mingw_root and os.path.isfile(os.path.join(mingw_root, "bin", "ninja.exe"))) or shutil.which("ninja"):
                env.setdefault("CMAKE_GENERATOR", "Ninja")
            else:
                env.setdefault("CMAKE_GENERATOR", "MSYS Makefiles")
                msys_make = r"C:\msys64\usr\bin\make.exe"
                make_exe = msys_make if os.path.isfile(msys_make) else shutil.which("make")
                if make_exe:
                    env["CMAKE_MAKE_PROGRAM"] = make_exe

            # Set compiler names (not MSYS2 paths) so cmake resolves them
            # on PATH with the .exe extension.
            if shutil.which("gcc"):
                env.setdefault("CC", "gcc")
                env.setdefault("CXX", "g++")
            if shutil.which("gfortran"):
                env.setdefault("FC", "gfortran")

            # Run the native mingw-w64 toolchain inside the matching MSYS2
            # subsystem. The build bash is C:\msys64\usr\bin\bash.exe, whose
            # default subsystem is MSYS (MSYSTEM=MSYS); spawning a NATIVE mingw64
            # gcc from there makes the msys runtime mangle the child's arguments,
            # so the compiler dies with no diagnostic output (gcc itself is fine
            # — it compiles cleanly from a non-MSYS shell). MSYSTEM=MINGW64 picks
            # the mingw64 subsystem; MSYS2_PATH_TYPE=inherit keeps the PATH we
            # assembled above instead of resetting it to the mingw64 defaults.
            if mingw_root:
                msystem = "UCRT64" if mingw_root.lower().endswith("ucrt64") else "MINGW64"
                env.setdefault("MSYSTEM", msystem)
                env.setdefault("MSYS2_PATH_TYPE", "inherit")

            # Ensure temp directory is set for Fortran compiler backends
            # (cc1.exe/f951.exe). Without TMP/TEMP, gfortran falls back to
            # C:\Windows which is not writable by normal users.
            tmp_dir = tempfile.gettempdir()
            for var in ("TMPDIR", "TMP", "TEMP"):
                env.setdefault(var, tmp_dir)

        # Compiler / PATH setup for Unix (conda compilers, 2i2c, etc.)
        if sys.platform != "win32":
            # Check if conda compilers are available (required for ABI compatibility
            # with conda-forge libraries like GDAL built with GCC 13+)
            conda_prefix = env.get("CONDA_PREFIX", "")
            conda_gcc = os.path.join(conda_prefix, "bin", "x86_64-conda-linux-gnu-gcc")
            conda_gxx = os.path.join(conda_prefix, "bin", "x86_64-conda-linux-gnu-g++")

            if conda_prefix and os.path.exists(conda_gcc) and os.path.exists(conda_gxx):
                # Use conda compilers for ABI compatibility with conda libraries
                env["CC"] = conda_gcc
                env["CXX"] = conda_gxx
                # Ensure conda bin is first in PATH
                conda_bin = os.path.join(conda_prefix, "bin")
                if conda_bin not in env.get("PATH", "").split(sep)[0]:
                    env["PATH"] = conda_bin + sep + env.get("PATH", "")
            elif os.path.exists("/srv/conda/envs/notebook"):
                # 2i2c environment without conda compilers - try system compilers
                # but warn that this may fail if conda GDAL needs newer ABI
                if "/usr/bin" not in env.get("PATH", "").split(sep)[0]:
                    env["PATH"] = "/usr/bin" + sep + env.get("PATH", "")
                if os.path.exists("/usr/bin/gcc"):
                    env["CC"] = "/usr/bin/gcc"
                if os.path.exists("/usr/bin/g++"):
                    env["CXX"] = "/usr/bin/g++"
                if os.path.exists("/usr/bin/ld"):
                    env["LD"] = "/usr/bin/ld"
            else:
                # Non-2i2c, non-conda environment (HPC, desktop Linux).
                # Append /usr/bin as a fallback so basic tools are reachable,
                # but do NOT prepend — that would override HPC module-loaded
                # compilers (e.g. gfortran from `module load gcc/13.3`).
                current_path = env.get("PATH", "")
                if "/usr/bin" not in current_path.split(sep):
                    env["PATH"] = current_path + sep + "/usr/bin"

            # Homebrew's `gcc` formula installs only *versioned* Fortran binaries
            # (e.g. gfortran-14), never a bare `gfortran`. Several model Makefiles
            # (HYPE, MESH) hardcode `gfortran` instead of honoring $(FC), and the
            # preflight check probes bare `gfortran` on PATH. When no bare
            # `gfortran` is reachable but a versioned one is, expose a shim so
            # both the preflight and the Makefiles resolve it.
            self._ensure_bare_compiler_shim(env, "gfortran")

        # Ensure build scripts install Python packages into the same
        # interpreter that is running symfluence.  Without this, Docker/2i2c
        # images where multiple conda envs exist can end up with troute (or
        # other pip-installed tools) landing in the wrong environment.
        env.setdefault("SYMFLUENCE_PYTHON", sys.executable)

        # Set SYMFLUENCE_PATCHED if patched mode is enabled
        if getattr(self, '_patched', False):
            env["SYMFLUENCE_PATCHED"] = "1"

        return env

    def _ensure_bare_compiler_shim(self, env: Dict[str, str], tool: str) -> None:
        """Expose a bare ``tool`` (e.g. ``gfortran``) on the build env PATH.

        Homebrew's ``gcc`` formula installs only versioned binaries
        (``gfortran-14``), so a bare ``gfortran`` is absent on stock macOS
        runners. Some model Makefiles call the bare name directly and the
        preflight probes for it, so we symlink the newest versioned binary (or
        an absolute ``FC``) into a temp shim dir and prepend it to PATH. No-op
        when a bare ``tool`` is already resolvable.

        Args:
            env: Build environment dict to mutate in place.
            tool: Bare compiler name to ensure (e.g. ``gfortran``).
        """
        sep = os.pathsep
        path = env.get("PATH", "")
        if shutil.which(tool, path=path):
            return  # bare name already reachable — nothing to do

        # Prefer an absolute compiler already chosen via FC/CC, else search the
        # PATH dirs for the highest-versioned `tool-NN` (gfortran-14 > gfortran-9).
        target: Optional[str] = None
        for var in ("FC", "CC"):
            cand = env.get(var, "")
            if tool == "gfortran" and var != "FC":
                continue
            if cand and os.path.isabs(cand) and os.access(cand, os.X_OK):
                target = cand
                break

        if target is None:
            best_ver = -1
            for d in path.split(sep):
                if not d or not os.path.isdir(d):
                    continue
                try:
                    entries = os.listdir(d)
                except OSError:
                    continue
                for name in entries:
                    if not name.startswith(f"{tool}-"):
                        continue
                    suffix = name[len(tool) + 1:]
                    # Match a numeric major version (gfortran-14), ignore e.g.
                    # gfortran-mp-14 by taking the leading integer if present.
                    major = suffix.split(".")[0].split("-")[-1]
                    if not major.isdigit():
                        continue
                    full = os.path.join(d, name)
                    if os.access(full, os.X_OK) and int(major) > best_ver:
                        best_ver = int(major)
                        target = full

        if not target:
            return  # no versioned compiler to point at — leave PATH unchanged

        shim_dir = os.path.join(tempfile.gettempdir(), "symfluence_compiler_shims")
        shim = os.path.join(shim_dir, tool)
        try:
            os.makedirs(shim_dir, exist_ok=True)
            if os.path.islink(shim) or os.path.exists(shim):
                if os.path.realpath(shim) != os.path.realpath(target):
                    os.remove(shim)
                    os.symlink(target, shim)
            else:
                os.symlink(target, shim)
        except OSError:
            return  # best-effort; never block the build on shim creation

        if shim_dir not in path.split(sep):
            env["PATH"] = shim_dir + sep + path

    def install(
        self,
        specific_tools: Optional[List[str]] = None,
        symfluence_instance=None,
        force: bool = False,
        dry_run: bool = False,
        patched: bool = False,
        branch_override: Optional[str] = None,
        git_hash: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Clone and install external tool repositories with dependency resolution.

        Args:
            specific_tools: List of specific tools to install. If None, installs all.
            symfluence_instance: Optional SYMFLUENCE instance with config.
            force: If True, reinstall even if already exists.
            dry_run: If True, only show what would be done.
            patched: If True, apply SYMFLUENCE patches (e.g., RHESSys GW recharge).
            branch_override: If set, override the default branch for the tool(s).
            git_hash: If set, checkout this specific commit hash after cloning.

        Returns:
            Dictionary with installation results.
        """
        # Store flags for use in _get_clean_build_env and _preflight_check
        self._patched = patched
        self._force = force
        action = "Planning" if dry_run else "Installing"
        self._console.panel(f"{action} External Tools", style="blue")

        if dry_run:
            self._console.info("[DRY RUN] No actual installation will occur")
            self._console.rule()

        installation_results = {
            "successful": [],
            "failed": [],
            "skipped": [],
            "errors": [],
            "dry_run": dry_run,
        }

        # Determine which tools to install. Validate the request before
        # touching the filesystem: a typo in one name must not leave the other
        # tools half-installed behind an exit code of 0.
        if specific_tools is None:
            # Install all non-optional tools by default
            tools_to_install = [
                name for name, info in self.external_tools.items()
                if not info.get('optional', False)
            ]
        else:
            unknown = [t for t in specific_tools if t not in self.external_tools]
            if unknown:
                known = ", ".join(sorted(self.external_tools))
                for tool in unknown:
                    self._console.error(f"Unknown tool: {tool}")
                    installation_results["errors"].append(f"Unknown tool: {tool}")
                self._console.indent(f"Known tools: {known}")
                self._console.indent("Nothing was installed.")
                installation_results["failed"].extend(unknown)
                return installation_results
            tools_to_install = list(specific_tools)

        config = self._load_config(symfluence_instance)
        data_dir, data_dir_reason = self._resolve_data_dir(config)
        install_base_dir = data_dir / "installs"

        self._console.info(f"Installation directory: {install_base_dir}")
        self._console.indent(f"(location: {data_dir_reason})")

        if not dry_run:
            install_base_dir.mkdir(parents=True, exist_ok=True)

        # --force / --branch / --git-hash apply to the tools the caller asked
        # for, not to dependencies pulled in automatically: a SUMMA commit
        # hash does not exist in the SUNDIALS repository, and forcing SUMMA
        # must not wipe a working SUNDIALS on the way.
        requested = set(tools_to_install)

        # Resolve dependencies and sort by install order
        tools_to_install = self._resolve_dependencies(tools_to_install)

        self._console.info(f"Installing tools in order: {', '.join(tools_to_install)}")

        # Install each tool
        for tool_name in tools_to_install:
            tool_info = self.external_tools[tool_name]
            self._console.newline()
            self._console.print(f"[bold]{action} {tool_name.upper()}:[/bold]")
            self._console.indent(tool_info.get("description", ""))

            tool_install_dir = install_base_dir / tool_info.get("install_dir", tool_name)
            repository_url = tool_info.get("repository")
            is_requested = tool_name in requested
            if not is_requested:
                self._console.indent("(dependency of a requested tool)")
            tool_force = force and is_requested
            tool_branch_override = branch_override if is_requested else None
            tool_git_hash = git_hash if is_requested else None
            branch = tool_branch_override if tool_branch_override else tool_info.get("branch")
            # Explicit CLI revisions take precedence over a tool's reproducible pin.
            revision = tool_git_hash or (
                None if tool_branch_override else tool_info.get("git_hash")
            )

            try:
                # Required tools must be usable before this one is touched: a
                # dependency that failed (or whose directory merely exists)
                # would otherwise be built against, and the existing install
                # of this tool wiped for a build that cannot succeed.
                unmet = self._unmet_requirement(
                    tool_info, install_base_dir, installation_results, dry_run
                )
                if unmet:
                    error_msg = f"{tool_name} requires {unmet}"
                    self._console.error(error_msg)
                    installation_results["errors"].append(error_msg)
                    installation_results["failed"].append(tool_name)
                    continue

                # Check if already installed. The directory alone proves
                # nothing: it is created by the clone step, before the build
                # runs, so a failed build (missing nf-config/gdal-config, ...)
                # or a partial clone leaves behind a directory with no usable
                # artifacts. Skipping on mere existence made a re-run after
                # installing the missing prerequisites a silent no-op. Only
                # skip when the tool verifies against its `verify_install`
                # metadata; anything else is reinstalled from scratch.
                reinstall_incomplete = False
                if tool_install_dir.exists() and not tool_force:
                    if self._verify_installation(tool_name, tool_info, tool_install_dir):
                        self._console.indent(
                            f"Skipping - already installed at: {tool_install_dir}"
                        )
                        self._console.indent("Use --force to reinstall")
                        installation_results["skipped"].append(tool_name)
                        continue
                    self._console.warning(
                        f"Existing installation at {tool_install_dir} is incomplete "
                        "(verification failed) - reinstalling"
                    )
                    reinstall_incomplete = True

                if dry_run:
                    self._console.indent(f"Would clone: {repository_url}")
                    if branch:
                        self._console.indent(f"Would checkout branch: {branch}")
                    if revision:
                        self._console.indent(f"Would checkout commit: {revision}")
                    self._console.indent(f"Target directory: {tool_install_dir}")
                    self._console.indent("Would run build commands:")
                    for cmd in tool_info.get("build_commands", []):
                        self._console.indent(f"  {cmd[:100]}...", level=2)
                    installation_results["successful"].append(f"{tool_name} (dry run)")
                    continue

                # Remove existing if reinstalling (forced, or incomplete): git
                # refuses to clone into a non-empty directory, so a rebuild
                # has to start from a clean target either way.
                if tool_install_dir.exists() and (tool_force or reinstall_incomplete):
                    self._console.indent(f"Removing existing installation: {tool_install_dir}")
                    # On Windows, git repos contain read-only pack files and
                    # may have broken symlinks/junctions (e.g. SUNDIALS docs).
                    # This handler retries with permissions cleared, and
                    # silently ignores paths that no longer exist.
                    import stat
                    def _force_remove_readonly(func, path, exc_info):
                        try:
                            os.chmod(path, stat.S_IRWXU | stat.S_IRWXG | stat.S_IRWXO)
                            func(path)
                        except FileNotFoundError:
                            pass  # already gone — nothing to do
                        except OSError:
                            # Broken symlink / junction — try each removal method
                            for remover in (os.unlink, os.rmdir):
                                try:
                                    remover(path)
                                    return
                                except OSError:
                                    continue
                    shutil.rmtree(tool_install_dir, onerror=_force_remove_readonly)

                # Clone repository or create directory
                if not self._clone_repository(
                    repository_url, branch, tool_install_dir, git_hash=revision,
                    sparse_exclude=tool_info.get("sparse_exclude"),
                ):
                    installation_results["failed"].append(tool_name)
                    continue

                # Check dependencies
                missing_deps = self._check_system_dependencies(
                    tool_info.get("dependencies", [])
                )
                if missing_deps:
                    self._console.warning(
                        f"Missing system dependencies: {', '.join(missing_deps)}"
                    )
                    self._console.indent(
                        "These may be available as modules - check with 'module avail'"
                    )
                    installation_results["errors"].append(
                        f"{tool_name}: missing system dependencies {missing_deps}"
                    )

                # Run build commands
                if tool_info.get("build_commands"):
                    success = self._run_build_commands(
                        tool_name, tool_info, tool_install_dir
                    )
                    if success:
                        installation_results["successful"].append(tool_name)
                    else:
                        installation_results["failed"].append(tool_name)
                        installation_results["errors"].append(f"{tool_name} build failed")
                else:
                    self._console.success("No build required")
                    installation_results["successful"].append(tool_name)

                # Verify installation
                verified = self._verify_installation(tool_name, tool_info, tool_install_dir)
                if not verified:
                    installation_results["errors"].append(
                        f"{tool_name}: installation verification failed"
                    )
                    if tool_name in installation_results["successful"]:
                        installation_results["successful"] = [
                            t for t in installation_results["successful"] if t != tool_name
                        ]
                    if tool_name not in installation_results["failed"]:
                        installation_results["failed"].append(tool_name)
                elif repository_url:
                    if tool_git_hash:
                        pinned_by: Optional[str] = "cli"
                    elif revision:
                        pinned_by = (tool_info.get("source_pin") or {}).get("pinned_by")
                    else:
                        pinned_by = None
                    self._write_source_record(
                        tool_name, tool_install_dir, repository_url, branch, revision,
                        pinned_by=pinned_by,
                    )

            except subprocess.CalledProcessError as e:
                if repository_url:
                    error_msg = f"Failed to clone {repository_url}: {e.stderr if e.stderr else str(e)}"
                else:
                    error_msg = f"Failed during installation: {e.stderr if e.stderr else str(e)}"
                self._console.error(error_msg)
                installation_results["failed"].append(tool_name)
                installation_results["errors"].append(f"{tool_name}: {error_msg}")

            except Exception as e:  # noqa: BLE001 — top-level fallback
                error_msg = f"Installation error: {str(e)}"
                self._console.error(error_msg)
                installation_results["failed"].append(tool_name)
                installation_results["errors"].append(f"{tool_name}: {error_msg}")

        # Print summary
        self._print_installation_summary(installation_results, dry_run)

        # Generate toolchain metadata after successful installs
        if not dry_run and installation_results["successful"]:
            self._generate_toolchain_metadata(install_base_dir)

        return installation_results

    def _clone_with_retry(
        self,
        clone_cmd: List[str],
        build_env: Dict[str, str],
        target_dir: Path,
        attempts: int = 3,
    ) -> None:
        """
        Run a ``git clone`` command, retrying transient network failures.

        Upstreams hosted on flaky transports (notably SourceForge, which
        intermittently rejects clones with "access denied or repository not
        exported") fail sporadically rather than deterministically. A clone
        that errors or times out is retried after a short backoff; any partial
        checkout is removed first so each attempt starts from a clean target.
        The final failure is re-raised so callers still surface a hard error.
        """
        last_exc: Optional[Exception] = None
        for attempt in range(1, attempts + 1):
            try:
                subprocess.run(
                    clone_cmd, capture_output=True, text=True, check=True,
                    timeout=600, env=build_env,
                )
                return
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
                last_exc = e
                # Remove any partial clone so the retry sees an empty target.
                if target_dir.exists():
                    shutil.rmtree(target_dir, ignore_errors=True)
                if attempt < attempts:
                    self._console.indent(
                        f"Clone attempt {attempt}/{attempts} failed; retrying "
                        f"in {attempt * 5}s..."
                    )
                    time.sleep(attempt * 5)
        assert last_exc is not None  # loop runs at least once
        raise last_exc

    @staticmethod
    def _git(
        args: List[str], cwd: Path, env: Dict[str, str], **kw: Any,
    ) -> subprocess.CompletedProcess:
        """Run ``git <args>`` in *cwd*, raising on failure."""
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, timeout=600,
            cwd=str(cwd), env=env, check=True, **kw,
        )

    def _fetch_commit(
        self,
        repository_url: str,
        git_hash: str,
        branch: Optional[str],
        target_dir: Path,
        build_env: Dict[str, str],
        attempts: int = 2,
    ) -> None:
        """Fetch *git_hash* into a new repository at *target_dir*, unchecked-out.

        Tries a shallow fetch of the single commit first (GitHub, GitLab and
        SourceForge all serve this); when the host refuses to fetch a commit
        by SHA, falls back to a full clone and selects the commit from it.
        Either way HEAD ends detached at *git_hash* with an ``origin`` remote,
        so build steps that ``git fetch origin ...`` keep working.
        """
        last_exc: Optional[Exception] = None
        # Hosts serve a commit by its full SHA only; an abbreviated
        # --git-hash goes straight to the full clone.
        if len(git_hash) != 40:
            attempts = 0
        for attempt in range(1, attempts + 1):
            try:
                target_dir.mkdir(parents=True, exist_ok=True)
                self._git(["init", "-q"], target_dir, build_env)
                self._git(["remote", "add", "origin", repository_url], target_dir, build_env)
                self._git(["fetch", "-q", "--depth", "1", "origin", git_hash],
                          target_dir, build_env)
                self._git(["update-ref", "--no-deref", "HEAD", git_hash], target_dir, build_env)
                return
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
                last_exc = e
                shutil.rmtree(target_dir, ignore_errors=True)
                if attempt < attempts:
                    time.sleep(attempt * 5)
        if last_exc is not None:
            self._console.indent(
                f"Shallow fetch of {git_hash[:12]} failed ({last_exc}); "
                "falling back to a full clone"
            )
        self._clone_with_retry(
            ["git", "clone", "--no-checkout", *(["-b", branch] if branch else []),
             repository_url, str(target_dir)],
            build_env, target_dir,
        )
        # rev-parse also expands an abbreviated --git-hash given on the CLI.
        commit = self._git(["rev-parse", "--verify", f"{git_hash}^{{commit}}"],
                           target_dir, build_env).stdout.strip()
        self._git(["update-ref", "--no-deref", "HEAD", commit], target_dir, build_env)

    def _checkout_excluding(
        self, target_dir: Path, sparse_exclude: List[str], build_env: Dict[str, str],
    ) -> None:
        """Materialise HEAD's tree into *target_dir* minus *sparse_exclude* paths.

        Builds the index directly from HEAD's tree, dropping the excluded /
        NTFS-illegal paths (t-route's ':' test fixtures) BEFORE they ever enter
        the index. We cannot use read-tree/checkout: on Windows git they
        validate path legality and abort. `git ls-tree` only reads git objects
        (no filesystem validation), so it lists the illegal paths fine; we
        filter them out, feed the survivors to `update-index --index-info`
        (same line format) and materialise with checkout-index — git never
        sees an illegal path.
        """
        lst = self._git(["ls-tree", "-r", "-z", "HEAD"], target_dir, build_env)
        exclude_dirs = ["/" + raw.strip().strip("/") + "/" for raw in sparse_exclude]
        _ntfs_illegal = set(':*?"<>|')
        entries = [e for e in lst.stdout.split("\0") if e]
        kept, dropped = [], 0
        for e in entries:
            # "<mode> <type> <sha>\t<path>"
            path = e.split("\t", 1)[1] if "\t" in e else ""
            if path and (any(d in ("/" + path + "/") for d in exclude_dirs)
                         or (_ntfs_illegal & set(path))):
                dropped += 1
                continue
            kept.append(e)
        # NUL-separated index-info MUST be bytes; text-mode stdin can
        # recode the separators / the ':' names on Windows.
        ui = subprocess.run(
            ["git", "update-index", "-z", "--index-info"],
            input=("\0".join(kept) + "\0").encode("utf-8"),
            capture_output=True, timeout=600,
            cwd=str(target_dir), env=build_env,
        )
        if ui.returncode != 0:
            raise subprocess.CalledProcessError(ui.returncode, ui.args, stderr=ui.stderr)
        self._git(["checkout-index", "-a", "-f"], target_dir, build_env)
        self._console.indent(
            f"Excluded {dropped} path(s) with host-incompatible filenames "
            "before checkout"
        )

    def _clone_repository(
        self,
        repository_url: Optional[str],
        branch: Optional[str],
        target_dir: Path,
        git_hash: Optional[str] = None,
        sparse_exclude: Optional[List[str]] = None,
    ) -> bool:
        """
        Clone a git repository, optionally checking out a specific commit.

        Args:
            repository_url: URL of the repository to clone.
            branch: Branch to checkout. If None, uses default branch.
            target_dir: Target directory for the clone.
            git_hash: If set, fetch and check out exactly this commit (a
                tool's source pin, or ``--git-hash``); the branch is then
                metadata only, used for a full-clone fallback.
            sparse_exclude: Repo-relative paths to exclude from checkout. Used to
                skip files whose names are illegal on the host filesystem (e.g.
                t-route's reservoir test fixtures use ``:`` timestamps that NTFS
                rejects, aborting the whole checkout on Windows). When set, the
                clone defers checkout, configures a non-cone sparse-checkout that
                includes everything except these paths, then checks out.

        Returns:
            True if successful, False otherwise.
        """
        if repository_url:
            self._console.indent(f"Cloning from: {repository_url}")
            build_env = self._get_clean_build_env()

            if git_hash:
                # Pinned build: fetch exactly that commit. HEAD is left
                # detached at it with nothing checked out yet.
                if branch:
                    self._console.indent(f"Branch (metadata): {branch}")
                self._console.indent(f"Checking out commit: {git_hash}")
                self._fetch_commit(repository_url, git_hash, branch, target_dir, build_env)
            else:
                # Unpinned (an explicit --branch, or a recipe with no pin):
                # shallow clone of the branch tip. Defer checkout when
                # excluding paths so sparse filtering happens first.
                clone_cmd = [
                    "git",
                    "clone",
                    "--depth", "1",
                    *(["--no-checkout"] if sparse_exclude else []),
                    *(["-b", branch] if branch else []),
                    repository_url,
                    str(target_dir),
                ]
                if branch:
                    self._console.indent(f"Checking out branch: {branch}")
                self._clone_with_retry(clone_cmd, build_env, target_dir)

            if sparse_exclude:
                self._checkout_excluding(target_dir, sparse_exclude, build_env)
            elif git_hash:
                self._git(["reset", "-q", "--hard", "HEAD"], target_dir, build_env)
            self._console.success("Clone successful")
            if git_hash:
                self._console.success(f"Checked out {git_hash}")
        else:
            self._console.indent("Creating installation directory")
            target_dir.mkdir(parents=True, exist_ok=True)
            self._console.success(f"Directory created: {target_dir}")

        return True

    def _run_build_commands(
        self,
        tool_name: str,
        tool_info: Dict[str, Any],
        install_dir: Path,
    ) -> bool:
        """
        Run build commands for a tool.

        Args:
            tool_name: Name of the tool being built.
            tool_info: Tool configuration dictionary.
            install_dir: Installation directory.

        Returns:
            True if build successful, False otherwise.
        """
        # Pre-flight: ensure bash and build tools are available
        if not self._preflight_check(tool_name):
            return False

        bash = self._find_bash()
        # _preflight_check already validated bash exists, but guard anyway
        if bash is None:
            self._console.error("Cannot locate bash — aborting build.")
            return False

        self._console.indent("Running build commands...")

        is_wsl = (
            sys.platform == "win32"
            and os.path.basename(bash).lower() == "wsl.exe"
        )
        if sys.platform == "win32":
            if is_wsl:
                self._console.indent("Using WSL build environment")
            else:
                self._console.indent(f"Using native bash: {bash}")

        original_dir = os.getcwd()
        os.chdir(install_dir)

        try:
            combined_script = "\n".join(tool_info.get("build_commands", []))

            # Write the script to a temp file rather than passing via -c.
            # This avoids Windows command-line length limits (~32K) and
            # quoting issues with long multi-line bash scripts.
            script_file = Path(install_dir) / "_build.sh"
            script_file.write_text(combined_script + "\n", encoding="utf-8", newline="\n")

            # Security note: build_commands are multi-line bash scripts from
            # internal tool definitions, not user input.
            if is_wsl:
                # Convert the Windows install_dir to a WSL path so the
                # script runs in the correct directory.
                wsl_dir = subprocess.run(
                    [bash, "-e", "wslpath", "-a", str(install_dir)],
                    capture_output=True, text=True,
                ).stdout.strip()
                wsl_script = f"{wsl_dir}/_build.sh"
                cmd = [bash, "-e", "bash", wsl_script]
            else:
                # Direct bash invocation (Unix, Git Bash, MSYS2).
                cmd = [bash, str(script_file)]

            build_result = subprocess.run(  # nosec B603
                cmd,
                check=True,
                capture_output=True,
                text=True,
                env=self._get_clean_build_env(),
            )

            # Show output for critical tools
            if tool_name in ["summa", "sundials", "mizuroute", "fuse", "ngen", "cfuse", "enzyme"]:
                if build_result.stdout:
                    self._console.indent("=== Build Output ===", level=2)
                    for line in build_result.stdout.strip().split("\n"):
                        self._console.indent(line, level=3)
            else:
                if build_result.stdout:
                    lines = build_result.stdout.strip().split("\n")
                    for line in lines[-10:]:
                        self._console.indent(line, level=3)

            self._console.success("Build successful")
            return True

        except subprocess.CalledProcessError as build_error:
            self._console.error(f"Build failed: {build_error}")
            if build_error.stdout:
                self._console.indent("=== Build Output ===", level=2)
                for line in build_error.stdout.strip().split("\n"):
                    self._console.indent(line, level=3)
            if build_error.stderr:
                self._console.indent("=== Error Output ===", level=2)
                for line in build_error.stderr.strip().split("\n"):
                    self._console.indent(line, level=3)
            return False

        finally:
            os.chdir(original_dir)

    def _verify_installation(
        self, tool_name: str, tool_info: Dict[str, Any], install_dir: Path
    ) -> bool:
        """
        Verify that a tool was installed correctly.

        Args:
            tool_name: Name of the tool.
            tool_info: Tool configuration dictionary.
            install_dir: Installation directory.

        Returns:
            True if verification passed, False otherwise.
        """
        try:
            verify = tool_info.get("verify_install")
            if verify and isinstance(verify, dict):
                check_type = verify.get("check_type", "exists_all")
                candidates = [install_dir / p for p in verify.get("file_paths", [])]

                if check_type in ("python_module", "python_import"):
                    module_name = verify.get("python_import", tool_name)
                    try:
                        # Use a subprocess for the import check — the build
                        # ran in a child process so packages it installed via
                        # pip are not visible to our in-process importlib.
                        import subprocess as _sp
                        import sys as _sys
                        _r = _sp.run(
                            [_sys.executable, "-c", f"import {module_name}"],
                            capture_output=True, timeout=15,
                        )
                        ok = _r.returncode == 0
                    except Exception:  # noqa: BLE001 — top-level fallback
                        ok = False
                    status = "[green]OK[/green]" if ok else "[red]FAIL[/red]"
                    self._console.indent(f"Install verification ({check_type}): {status}")
                    return ok
                elif check_type == "exists_any":
                    ok = any(p.exists() for p in candidates)
                elif check_type in ("exists_all", "exists"):
                    ok = all(p.exists() for p in candidates)
                else:
                    ok = False

                status = "[green]OK[/green]" if ok else "[red]FAIL[/red]"
                self._console.indent(f"Install verification ({check_type}): {status}")
                for p in candidates:
                    check = "[green]Y[/green]" if p.exists() else "[red]N[/red]"
                    self._console.indent(f"  {check} {p}", level=2)
                return ok

            exe_name = tool_info.get("default_exe")
            if not exe_name:
                return False

            possible_paths = [
                install_dir / exe_name,
                install_dir / "bin" / exe_name,
                install_dir / "build" / exe_name,
                install_dir / "route" / "bin" / exe_name,
                install_dir / exe_name.replace(".exe", ""),
                install_dir / "install" / "sundials" / exe_name,
            ]

            for exe_path in possible_paths:
                if exe_path.exists():
                    self._console.success(f"Executable/library found: {exe_path}")
                    return True

            return False

        except Exception as e:  # noqa: BLE001 — top-level fallback
            self._console.warning(f"Verification error: {str(e)}")
            return False

    def _unmet_requirement(
        self,
        tool_info: Dict[str, Any],
        install_base_dir: Path,
        results: Dict[str, Any],
        dry_run: bool,
    ) -> Optional[str]:
        """Describe the first ``requires`` entry that is not usable, or None.

        A requirement is met only when it *verifies* (``verify_install``
        metadata), not when its directory exists: the clone step creates the
        directory before the build runs, so a failed build leaves one behind.
        A requirement that failed earlier in this run is unmet by definition.
        During a dry run a requirement planned earlier in the same run counts
        as met.
        """
        for req_tool in tool_info.get("requires") or []:
            if req_tool in results["failed"]:
                return f"{req_tool}, which failed to install"
            if req_tool in results["successful"] or req_tool in results["skipped"]:
                continue  # installed or verified earlier in this run
            if dry_run and f"{req_tool} (dry run)" in results["successful"]:
                continue
            req_info = self.external_tools.get(req_tool)
            if req_info is None:
                return f"{req_tool}, which is not a known tool"
            req_dir = install_base_dir / req_info.get("install_dir", req_tool)
            if not req_dir.exists():
                return f"{req_tool} but it's not installed"
            if not self._verify_installation(req_tool, req_info, req_dir):
                return f"{req_tool}, whose installation at {req_dir} does not verify"
        return None

    def _resolve_dependencies(self, tools: List[str]) -> List[str]:
        """
        Resolve dependencies between tools and return sorted list.

        Args:
            tools: List of tool names to install.

        Returns:
            Sorted list with dependencies included.
        """
        tools_with_deps = set(tools)
        for tool in tools:
            if tool in self.external_tools and self.external_tools.get(tool, {}).get(
                "requires"
            ):
                required = self.external_tools.get(tool, {}).get("requires", [])
                tools_with_deps.update(required)

        return sorted(
            tools_with_deps,
            key=lambda t: (self.external_tools.get(t, {}).get("order", 999), t),
        )

    def _check_system_dependencies(self, dependencies: List[str]) -> List[str]:
        """
        Check which system dependencies are missing.

        Args:
            dependencies: List of required system binaries.

        Returns:
            List of missing dependencies.
        """
        from .system_deps import which_with_scripts

        # Probe against the augmented build environment PATH (which includes
        # the MSYS2/conda toolchain dirs the build itself will see), and use
        # a PATHEXT-tolerant lookup: on Windows plain shutil.which misses
        # extensionless shell-script wrappers such as MSYS2's gdal-config,
        # geos-config, and nf-config.
        build_path = self._get_clean_build_env().get("PATH", "")
        missing_deps = []
        for dep in dependencies:
            if not which_with_scripts(dep, path=build_path):
                missing_deps.append(dep)
        return missing_deps

    def _print_installation_summary(
        self, results: Dict[str, Any], dry_run: bool
    ) -> None:
        """
        Print installation summary.

        Args:
            results: Installation results dictionary.
            dry_run: Whether this was a dry run.
        """
        successful_count = len(results["successful"])
        failed_count = len(results["failed"])
        skipped_count = len(results["skipped"])

        self._console.newline()
        self._console.info("Installation Summary:")
        if dry_run:
            self._console.indent(f"Would install: {successful_count} tools")
            self._console.indent(f"Would skip: {skipped_count} tools")
        else:
            self._console.indent(f"Successful: {successful_count} tools")
            self._console.indent(f"Failed: {failed_count} tools")
            self._console.indent(f"Skipped: {skipped_count} tools")

        if results["errors"]:
            self._console.newline()
            self._console.error("Errors encountered:")
            for error in results["errors"]:
                self._console.indent(f"- {error}")

    SOURCE_RECORD = ".symfluence_source.json"

    def _write_source_record(
        self,
        tool_name: str,
        tool_dir: Path,
        repository_url: str,
        branch: Optional[str],
        pinned_commit: Optional[str],
        pinned_by: Optional[str] = None,
    ) -> None:
        """Write ``.symfluence_source.json`` describing what *tool_dir* was built from.

        Read back by the install manifest (``toolchain.json``) and by run
        provenance, which finds it by walking up from an executable's path.
        ``commit`` is the checkout HEAD *after* the build, so a ``--patched``
        build that moves to its patch base reports that base, and
        ``tracked_changes`` says whether tracked files differ from it (patches
        applied, or a build that edits sources in place).
        """
        import json
        from datetime import datetime, timezone

        record: Dict[str, Any] = {
            "tool": tool_name,
            "repository": repository_url,
            "ref": branch,
            "pinned_commit": pinned_commit,
            "pinned_by": pinned_by,
            "commit": None,
            "tracked_changes": None,
            "patched": bool(getattr(self, "_patched", False)),
            "installed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        if (tool_dir / ".git").exists():
            env = self._get_clean_build_env()
            try:
                record["commit"] = self._git(
                    ["rev-parse", "HEAD"], tool_dir, env).stdout.strip() or None
                diff = subprocess.run(
                    ["git", "diff", "--quiet", "HEAD", "--"], cwd=str(tool_dir),
                    env=env, capture_output=True, timeout=60,
                )
                record["tracked_changes"] = diff.returncode == 1
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
                pass
        if record["commit"] is None:
            record["commit"] = pinned_commit
        try:
            (tool_dir / self.SOURCE_RECORD).write_text(
                json.dumps(record, indent=2) + "\n", encoding="utf-8")
        except OSError as e:
            self._console.warning(f"Could not write source record for {tool_name}: {e}")

    def _generate_toolchain_metadata(self, install_base_dir: Path) -> None:
        """
        Generate toolchain.json with compiler, library, and tool metadata.

        Called automatically after successful installs so that
        ``symfluence doctor`` can report toolchain information.

        Args:
            install_base_dir: The ``installs/`` directory.
        """
        import json
        import platform
        from datetime import datetime, timezone

        toolchain: Dict[str, Any] = {}

        # Platform
        arch = platform.machine()
        os_name = {"Darwin": "macos", "Linux": "linux"}.get(
            platform.system(), platform.system().lower()
        )
        toolchain["platform"] = f"{os_name}-{arch}"
        toolchain["build_date"] = datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )

        # SYMFLUENCE version
        try:
            from symfluence.symfluence_version import __version__
            toolchain["symfluence_version"] = __version__
        except ImportError:
            toolchain["symfluence_version"] = "unknown"

        # Compilers
        compilers: Dict[str, str] = {}
        for name, cmds in [
            ("fortran", ["gfortran --version", "ifort --version"]),
            ("c", ["gcc --version", "clang --version"]),
            ("cxx", ["g++ --version", "clang++ --version"]),
        ]:
            for cmd in cmds:
                exe = cmd.split()[0]
                if shutil.which(exe):
                    try:
                        r = subprocess.run(
                            cmd.split(), capture_output=True, text=True, timeout=5,
                        )
                        compilers[name] = r.stdout.strip().split("\n")[0]
                    except Exception:  # noqa: BLE001 — top-level fallback
                        compilers[name] = exe
                    break
            else:
                compilers[name] = "not found"
        toolchain["compilers"] = compilers

        # Libraries
        libraries: Dict[str, str] = {}
        for lib_name, cmd in [
            ("netcdf", "nc-config --version"),
            ("netcdf_fortran", "nf-config --version"),
            ("hdf5", "h5cc -showconfig"),
        ]:
            exe = cmd.split()[0]
            if shutil.which(exe):
                try:
                    r = subprocess.run(
                        cmd.split(), capture_output=True, text=True, timeout=5,
                    )
                    out = r.stdout.strip()
                    if lib_name == "hdf5":
                        for line in out.split("\n"):
                            if "HDF5 Version" in line:
                                out = line.split(":")[-1].strip()
                                break
                    libraries[lib_name] = out.split("\n")[0]
                except Exception:  # noqa: BLE001 — top-level fallback
                    libraries[lib_name] = "unknown"
            else:
                libraries[lib_name] = "not found"
        toolchain["libraries"] = libraries

        # Installed tools — scan git repos for commit/branch info
        tools_meta: Dict[str, Any] = {}
        for name, info in self.external_tools.items():
            tool_dir = install_base_dir / info.get("install_dir", name)
            if not tool_dir.exists():
                continue
            entry: Dict[str, Any] = {"installed": True}
            pin = info.get("source_pin") or {}
            if info.get("repository"):
                entry["repository"] = info["repository"]
                entry["ref"] = pin.get("ref", info.get("branch"))
                entry["pinned_commit"] = info.get("git_hash")
            record_path = tool_dir / self.SOURCE_RECORD
            if record_path.is_file():
                try:
                    entry["source"] = json.loads(record_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    pass
            git_dir = tool_dir / ".git"
            if git_dir.exists():
                try:
                    commit = subprocess.run(
                        ["git", "rev-parse", "HEAD"],
                        capture_output=True, text=True, cwd=tool_dir, timeout=5,
                    ).stdout.strip()
                    branch = subprocess.run(
                        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                        capture_output=True, text=True, cwd=tool_dir, timeout=5,
                    ).stdout.strip()
                    entry["commit"] = commit
                    entry["branch"] = branch
                except Exception:  # noqa: BLE001 — top-level fallback
                    pass
            tools_meta[name] = entry
        toolchain["tools"] = tools_meta

        # Write
        out_path = install_base_dir / "toolchain.json"
        try:
            out_path.write_text(
                json.dumps(toolchain, indent=2) + "\n", encoding="utf-8",
            )
            self._console.success(f"Toolchain metadata written to {out_path}")
        except OSError as e:
            self._console.warning(f"Could not write toolchain metadata: {e}")
