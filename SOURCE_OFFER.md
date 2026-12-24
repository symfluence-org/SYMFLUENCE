# Written Offer for Corresponding Source Code (GPL / LGPL)

The SYMFLUENCE binary release archives (`symfluence-tools-*.tar.gz`) contain pre-compiled executables and runtime shared libraries covered by copyleft licenses, including the **GNU General Public License v3.0 (`GPL-3.0` / `GPL-3.0-or-later`)** and the **GNU Lesser General Public License (`LGPL-2.1` / `LGPL-3.0`)** — see `THIRD_PARTY_LICENSES.md` and the `LICENSES/` directory for the complete inventory.

## Immediate Network Access to Corresponding Source

In compliance with **GPLv3 §6(d)** and **LGPLv3 §4**:

1. **Exact upstream source revisions**: Every binary in a release archive is built from an exact, immutable upstream git commit recorded in:
   - `toolchain.json` (included in the root of every release tarball), and
   - `src/symfluence/cli/binary_pins.json` at the matching release tag in `https://github.com/symfluence-org/SYMFLUENCE`.
2. **Complete build scripts, compiler environment, and patches**: All build recipes, container definitions, MSYS2/Homebrew/Debian package manifests, and SYMFLUENCE-applied patches (including `scripts/build_netcdf_no_s3_mingw.sh` and `scripts/patches/*`) are published at the matching release tag of:
   - `https://github.com/symfluence-org/SYMFLUENCE`
3. **Bundled OS/distribution shared libraries**: Exact OS/package versions are recorded in `toolchain.json` and `LICENSES/system-libs/`, corresponding to:
   - **Linux (`linux-x86_64`)**: Debian 11 (`bullseye`) source packages (`http://archive.debian.org/debian/`),
   - **macOS (`macos-arm64`)**: Homebrew formulae (`https://github.com/Homebrew/homebrew-core`),
   - **Windows (`windows-x86_64`)**: MSYS2 UCRT64 `MINGW-packages` (`https://github.com/msys2/MINGW-packages`), plus our documented no-S3 `netcdf-c` rebuild script and patches in `scripts/`.

## Three-Year Written Offer (GPLv3 §6(b))

If any upstream repository or distribution mirror referenced above is unavailable, or if you prefer a complete machine-readable archive of the Corresponding Source (exact source code, build scripts, and patches) for any GPL- or LGPL-licensed binary or shared library distributed in a SYMFLUENCE release archive:

The SYMFLUENCE maintainers offer to provide a complete machine-readable copy of the Corresponding Source at no charge (beyond any actual physical distribution cost, if physical media is requested) for a period of **at least three (3) years** from the date of the release, or for as long as the binary release remains available, whichever is longer.

To request the Corresponding Source for a specific release tag (e.g., `v0.10.3`) and platform, please contact:

- **Email**: `dev@symfluence.org` (subject: `GPL/LGPL Corresponding Source Request - SYMFLUENCE <version>`)
- **GitHub Issue**: `https://github.com/symfluence-org/SYMFLUENCE/issues`
