# Third-Party Licenses & Notices

SYMFLUENCE itself (the Python framework, CLI, build orchestration, and npm wrapper scripts) is licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** — see [LICENSE](./LICENSE).

The pre-compiled binary release archive (`symfluence-tools-*.tar.gz`) distributed via GitHub Releases and installed by the `symfluence` npm package is a **"mere aggregation"** (GPLv3 §5) of independent, separately executable scientific modeling tools and runtime libraries. Each bundled tool and library remains governed solely by its own upstream license. Full verbatim license texts, copyright notices, `NOTICE` files, and disclaimers for every binary and runtime library actually included in a release archive are bundled inside the archive's `LICENSES/` directory.

---

## Pre-Compiled Models Included in Binary Releases

| Tool | Upstream Repository | License | Attribution / Special Notices |
| --- | --- | --- | --- |
| **SUMMA** | `https://github.com/CH-Earth/summa` | `GPL-3.0` | Copyright (c) NCAR / CH-Earth contributors. Corresponding Source offered per `SOURCE_OFFER.md`. |
| **SUNDIALS** *(SUMMA runtime dependency)* | `https://github.com/LLNL/sundials` | `BSD-3-Clause` | Copyright (c) Lawrence Livermore National Security, LLC & Southern Methodist University. |
| **mizuRoute** | `https://github.com/ESCOMP/mizuRoute` | `Apache-2.0` | Copyright (c) NCAR / ESCOMP. Includes upstream `LICENSE` and any `NOTICE` files. |
| **FUSE** | `https://github.com/martynpclark/fuse` | `GPL-3.0` | Copyright (c) Martyn Clark & contributors. Corresponding Source offered per `SOURCE_OFFER.md`. |
| **NGEN** | `https://github.com/CIROH-UA/ngen` | `Apache-2.0` | NOAA-OWP / CIROH-UA NextGen Water Resources Modeling Framework. |
| **NoahMP** (`noah-owp-modular`) | `https://github.com/NOAA-OWP/noah-owp-modular` | `Apache-2.0` | NOAA Office of Water Prediction / NCAR. |
| **t-route** | `https://github.com/NOAA-OWP/t-route` | `Apache-2.0` | NOAA Office of Water Prediction. |
| **HYPE** | `https://git.code.sf.net/p/hype/code` | `LGPL-3.0-or-later` | Swedish Meteorological and Hydrological Institute (SMHI). Corresponding Source offered per `SOURCE_OFFER.md`. |
| **MESH** | `https://github.com/MESH-Model/MESH-Dev` | `OGL-Canada-2.0` + ECCC ASTL v3 + `LGPL` (`WATROUTE`, `rmnlib`) | Contains information licensed under the **Open Government Licence – Canada** (Environment and Climate Change Canada). Verbatim composite license bundled in `LICENSES/MESH/`. |
| **TauDEM** | `https://github.com/dtarb/TauDEM` | `GPL-3.0` | Copyright (c) David Tarboton, Utah State University. Corresponding Source offered per `SOURCE_OFFER.md`. |
| **VIC** | `https://github.com/UW-Hydro/VIC` | `MIT` | University of Washington Hydro / VIC developers. |
| **PIHM** (`MM-PIHM`) | `https://github.com/PSUmodeling/MM-PIHM` | `MIT` | Penn State Integrated Hydrologic Modeling Group. |
| **mHM** | `https://git.ufz.de/mhm/mhm` | `GPL-3.0-or-later` | Helmholtz Centre for Environmental Research (UFZ). Corresponding Source offered per `SOURCE_OFFER.md`. |
| **CRHM** | `https://github.com/CentreForHydrology/CRHM` | `GPL-3.0` | Centre for Hydrology, University of Saskatchewan. Corresponding Source offered per `SOURCE_OFFER.md`. |
| **WATFLOOD** | `https://github.com/kasra-keshavarz/watflood` | `LGPL-3.0-or-later` | University of Waterloo / Dr. Nick Kouwen. Corresponding Source offered per `SOURCE_OFFER.md`. |
| **ParFlow** / **CLM-ParFlow** | `https://github.com/parflow/parflow` | `LGPL-2.1` | Colorado School of Mines, LLNL, University of Bonn, UC Berkeley. Corresponding Source offered per `SOURCE_OFFER.md`. |
| **MODFLOW 6** (`mf6`) | `https://github.com/MODFLOW-ORG/modflow6` | `CC0-1.0` / U.S. Public Domain | U.S. Geological Survey (USGS). Distributed with USGS `DISCLAIMER.md` (no warranty, provisional software notice). |
| **PRMS** | `https://github.com/nhm-usgs/prms` | U.S. Public Domain (`17 U.S.C. §105` / `CC0-1.0`) | U.S. Geological Survey (USGS). Provided as-is without warranty; see `LICENSES/PRMS/PUBLIC_DOMAIN_NOTICE.txt`. |
| **GSFLOW** | `https://github.com/rniswon/gsflow_v2` | U.S. Public Domain (`17 U.S.C. §105` / `CC0-1.0`) | U.S. Geological Survey (USGS). Provided as-is without warranty; see `LICENSES/GSFLOW/PUBLIC_DOMAIN_NOTICE.txt`. |
| **SWAT** | `https://github.com/WatershedModels/SWAT` | U.S. Public Domain / Open Source | USDA Agricultural Research Service (USDA-ARS) & Texas A&M AgriLife Research; see `LICENSES/SWAT/PUBLIC_DOMAIN_NOTICE.txt`. |
| **CLM** (`CTSM`) | `https://github.com/ESCOMP/CTSM` | UCAR Custom Permissive License | Copyright (c) University Corporation for Atmospheric Research (UCAR). Verbatim `LICENSE` bundled in `LICENSES/CLM/`. |
| **GIStool** | `https://github.com/kasra-keshavarz/gistool` | `GPL-3.0` | Copyright (c) Kasra Keshavarz & contributors. |
| **Datatool** | `https://github.com/kasra-keshavarz/datatool` | `GPL-3.0` | Copyright (c) Kasra Keshavarz & contributors. |

Exact upstream commit hashes built for each platform are recorded in `toolchain.json` inside every release archive and in `src/symfluence/cli/binary_pins.json` in the SYMFLUENCE repository.

---

## Source-Build-Only Models (Excluded from Pre-Compiled Releases)

The following models are supported by SYMFLUENCE's workflow and build recipes (`symfluence binary install <tool>`), but are **intentionally excluded** from pre-compiled binary tarballs for licensing compliance:

- **RHESSys** & **WMFire** (`https://github.com/RHESSys/RHESSys`): The upstream repository does not include a formal open-source license file. Users may build locally from upstream source via `symfluence binary install rhessys --patched` (or `symfluence binary install wmfire`).
- **WRF-Hydro** (`https://github.com/NCAR/wrf_hydro_nwm_public`): UCAR's license includes a non-commercial restriction (*"You shall not sell, license or transfer for a fee the Software, or any work that in any manner contains the Software"*). To keep the pre-compiled release archive free of non-commercial clauses, users may build WRF-Hydro locally via `symfluence binary install wrfhydro` after reviewing UCAR's license terms.

---

## Bundled Runtime Shared Libraries

To ensure self-contained portability across Linux, macOS, and Windows, each release archive bundles non-system runtime shared libraries (such as GCC runtime libraries `libgfortran`/`libstdc++`/`libgcc_s`/`libgomp` under the GPLv3 with GCC Runtime Library Exception, NetCDF, HDF5, GDAL, PROJ, GEOS, OpenBLAS, Boost, curl, zlib, Expat, etc.).

- Per-package license/copyright files for every bundled runtime library are collected automatically during release staging into `LICENSES/system-libs/`.
- **Windows `libnetcdf.dll` modification notice**: On Windows (`windows-x86_64`), `libnetcdf.dll` is rebuilt from upstream Unidata `netcdf-c` at the exact version installed by MSYS2 UCRT64 with `-DNETCDF_ENABLE_S3=OFF -DNETCDF_ENABLE_S3_AWS=OFF` (to prevent AWS CRT teardown deadlocks on Windows) using `scripts/build_netcdf_no_s3_mingw.sh` and the vendored patches in `scripts/patches/`. See `LICENSES/system-libs/netcdf-modifications.txt` inside the Windows archive and `SOURCE_OFFER.md` for full build provenance.

---

## Reporting Licensing Concerns

If you believe any copyright notice, license text, attribution, or source offer is missing or inaccurate, please open an issue at `https://github.com/symfluence-org/SYMFLUENCE/issues` or email `dev@symfluence.org` so we can address it promptly.
