# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""Guard the `--patched` RHESSys contract across `--paper-repro` and releases.

`--paper-repro` forces `--patched` on purpose. argument_parser.py says why:

    RHESSys is always built --patched here: the paper's runs use the
    SYMFLUENCE subsurface-GW physics, and an unpatched binary silently caps
    its calibration (KGE ~0.15 vs 0.85).

For licensing compliance (upstream RHESSys/RHESSys carries no formal
open-source license file), RHESSys is intentionally excluded from precompiled
release tarballs and built from source via `symfluence binary install rhessys
--patched` (or `--paper-repro`). If RHESSys is ever re-added to RELEASE_EXTRAS
after upstream adopts an open-source license, the workflow guard below still
ensures it is built with `--patched`.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

WORKFLOW = (Path(__file__).resolve().parents[3]
            / ".github" / "workflows" / "release-binaries.yml")

#: Tools whose released build must carry SYMFLUENCE patches. Keep in step with
#: the --paper-repro behaviour in cli/commands/binary_commands.py.
MUST_BE_PATCHED = {"rhessys"}


@pytest.fixture(scope="module")
def workflow_text() -> str:
    if not WORKFLOW.exists():
        pytest.skip(f"workflow not found: {WORKFLOW}")
    return WORKFLOW.read_text(encoding="utf-8")


def test_rhessys_is_in_the_paper_tool_set():
    """If this ever stops being true, the guard below is arguing about nothing."""
    from symfluence.cli.argument_parser import PAPER_REPRO_TOOLS

    assert "rhessys" in PAPER_REPRO_TOOLS


def test_paper_repro_still_forces_patched():
    """The contract this whole guard is derived from."""
    src = (Path(__file__).resolve().parents[3] / "src" / "symfluence" / "cli"
           / "commands" / "binary_commands.py").read_text(encoding="utf-8")
    # --paper-repro must set patched, not merely default it
    assert re.search(r"paper_repro.*\n(?:.*\n){0,12}?\s*patched = True", src), \
        "--paper-repro no longer forces patched; update MUST_BE_PATCHED"


def test_release_workflow_builds_patched_tools_with_the_flag(workflow_text):
    """The regression: RELEASE_EXTRAS built RHESSys without --patched."""
    assert "RELEASE_EXTRAS=" in workflow_text, "RELEASE_EXTRAS loop not found"

    for tool in MUST_BE_PATCHED:
        assert re.search(rf"{tool}\s*\)\s*EXTRA_INSTALL_FLAGS=\"--patched\"",
                         workflow_text), (
            f"the release workflow must build {tool} with --patched; an "
            f"unpatched binary silently caps calibration"
        )


def test_the_install_invocation_actually_passes_the_flags(workflow_text):
    """A case statement that nothing interpolates would be decoration."""
    assert re.search(r"binary install \"\$tool\" \$EXTRA_INSTALL_FLAGS",
                     workflow_text), (
        "EXTRA_INSTALL_FLAGS is set but never passed to `binary install`"
    )


def test_unlicensed_patched_tools_excluded_from_prebuilt_release(workflow_text):
    """RHESSys is source-build-only until upstream adopts an open-source license."""
    extras = re.search(r'RELEASE_EXTRAS="([^"]*)"', workflow_text)
    assert extras, "RELEASE_EXTRAS assignment not found"
    released = set(extras.group(1).split())
    assert "rhessys" not in released, (
        "rhessys must remain excluded from RELEASE_EXTRAS until upstream "
        "RHESSys/RHESSys adopts a formal open-source license"
    )
