# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""Tests for externalized model shell build recipes and recipe_loader."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from symfluence.core.build import load_build_recipe
from symfluence.core.registries import R

pytestmark = pytest.mark.unit

MODELS_DIR = Path(__file__).resolve().parents[3] / "src" / "symfluence" / "models"
RECIPE_FILES = sorted(MODELS_DIR.glob("*/build_recipe.sh"))


def test_load_build_recipe_reads_packaged_file():
    script = load_build_recipe("symfluence.models.summa")
    assert "set -e" in script
    assert len(script.splitlines()) > 100


def test_load_build_recipe_substitutions_preserve_bash_braces():
    script = load_build_recipe(
        "symfluence.models.summa",
        substitutions={"NONEXISTENT_PLACEHOLDER": "value"},
    )
    assert "${FC:-}" in script  # bash ${...} syntax untouched


def test_recipe_files_exist_for_migrated_models():
    models = {p.parent.name for p in RECIPE_FILES}
    assert {"ngen", "clm", "watflood", "summa", "fuse", "vic", "wrfhydro"} <= models


@pytest.mark.parametrize("recipe", RECIPE_FILES, ids=lambda p: p.parent.name)
def test_build_recipe_passes_bash_syntax_check(recipe: Path):
    """Every extracted build_recipe.sh must parse cleanly under `bash -n`."""
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash not available on PATH")
    res = subprocess.run([bash, "-n", str(recipe)], capture_output=True, text=True)
    assert res.returncode == 0, f"bash -n failed for {recipe}:\n{res.stderr}"


@pytest.mark.parametrize("tool", ["ngen", "clm", "watflood", "summa", "fuse", "vic", "wrfhydro"])
def test_migrated_build_instructions_resolve_through_registry(tool: str):
    provider = R.build_instructions.get(tool)
    assert provider is not None
    spec = provider() if callable(provider) else provider
    assert isinstance(spec, dict)
    assert spec.get("build_commands"), f"{tool} returned empty build_commands"
