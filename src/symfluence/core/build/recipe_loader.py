# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""Loader for externalized shell build recipes shipped alongside model packages."""
from __future__ import annotations

from importlib import resources
from typing import Mapping, Optional


def load_build_recipe(
    package: str,
    filename: str = "build_recipe.sh",
    *,
    strip: bool = False,
    substitutions: Optional[Mapping[str, str]] = None,
) -> str:
    """Load a shell build recipe from *package* via ``importlib.resources``.

    Using ``{{KEY}}`` placeholders (instead of ``str.format``) avoids colliding
    with bash ``${VAR}`` / brace-expansion syntax.

    Args:
        package: Dotted Python package containing the recipe (e.g. ``__package__``).
        filename: Recipe filename inside *package* (default: ``build_recipe.sh``).
        strip: Whether to strip leading/trailing whitespace (matching ``'''...'''.strip()``).
        substitutions: Optional mapping of ``KEY -> value`` replacing ``{{KEY}}``.

    Returns:
        Shell script content ready for ``build_commands``.
    """
    text = resources.files(package).joinpath(filename).read_text(encoding="utf-8")
    if substitutions:
        for key, value in substitutions.items():
            text = text.replace(f"{{{{{key}}}}}", str(value))
    if strip:
        text = text.strip()
    return text
