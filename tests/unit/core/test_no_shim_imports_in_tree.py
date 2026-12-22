# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""The retired back-compat shim paths stay retired (ADR-0011).

The service-decomposition promotions left shim modules at historical import
paths until the external model plugins had moved to the canonical
``symfluence.core.*`` paths. The shims are deleted; these guards keep in-tree
code from importing the old paths and keep the modules from coming back. The
import guard matters even though such an import now fails: many in-tree imports
are deferred or wrapped in ``except ImportError``, where it would go unnoticed.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "src" / "symfluence"

# Retired shim module prefixes; docs/adr/0011-retire-unused-back-compat-shims.md
# lists the canonical home of each under symfluence.core.
RETIRED_PREFIXES = (
    "symfluence.models.base",
    "symfluence.models.mixins",
    "symfluence.models.execution",
    "symfluence.models.state",
    "symfluence.models.utilities",
    "symfluence.models.adapters",
    "symfluence.models.spatial_modes",
    "symfluence.optimization.optimizers",
    "symfluence.optimization.workers.base_worker",
    "symfluence.optimization.workers.inmemory_worker",
    "symfluence.optimization.core.base_parameter_manager",
    "symfluence.optimization.core.parameter_bounds_registry",
    "symfluence.optimization.regionalization.strategies",
    "symfluence.evaluation.metrics",
    "symfluence.data.utils.netcdf_utils",
    "symfluence.geospatial.geometry_utils",
)
# ``symfluence.optimization.parameter_managers`` is a deprecated aggregate too,
# but optimization_manager still imports it to seed parameter-manager discovery
# (``from symfluence.optimization import parameter_managers``), so it is not
# listed here until that seeding moves.


def _module_name(path: Path) -> str:
    parts = list(path.relative_to(SRC.parent).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _resolve_from(module: str, is_package: bool, node: ast.ImportFrom):
    """Absolute module named by an ``ImportFrom``, resolving relative imports.

    Relative imports matter: ``models/__init__.py`` once pulled in the
    ``models.execution`` shim as ``from .execution import ...``, which an
    absolute-only scan cannot see.
    """
    if node.level == 0:
        return node.module
    package = module.split(".") if is_package else module.split(".")[:-1]
    if node.level > 1:
        package = package[: len(package) - (node.level - 1)]
    return ".".join(package + ([node.module] if node.module else []))


@pytest.mark.unit
def test_no_in_tree_imports_of_retired_shim_paths():
    offenders = []
    for py in SRC.rglob("*.py"):
        if "__pycache__" in py.parts:
            continue
        text = py.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(text)
        module = _module_name(py)
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.ImportFrom):
                base = _resolve_from(module, py.name == "__init__.py", node)
                if base:
                    # ``from pkg import sub`` imports the submodule ``pkg.sub``.
                    names = [base] + [f"{base}.{a.name}" for a in node.names]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            for name in names:
                if any(name == p or name.startswith(p + ".") for p in RETIRED_PREFIXES):
                    offenders.append(
                        f"{py.relative_to(SRC)}:{node.lineno}: {name}"
                    )
    assert offenders == [], (
        "in-tree imports of retired shim paths (use the canonical "
        "symfluence.core.* homes):\n" + "\n".join(offenders)
    )


@pytest.mark.unit
@pytest.mark.parametrize("name", RETIRED_PREFIXES)
def test_retired_shim_module_is_gone(name):
    # Checked on disk, not with find_spec: a leftover ``__pycache__`` directory
    # still resolves as an (empty) namespace package.
    path = SRC.parent.joinpath(*name.split("."))
    assert not path.with_suffix(".py").exists()
    assert not list(path.rglob("*.py"))
