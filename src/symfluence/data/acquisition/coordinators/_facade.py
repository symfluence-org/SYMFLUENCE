# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""Shared facade accessor so test patches on ``acquisition_service`` stay transparent."""
from __future__ import annotations

import sys
from types import ModuleType


def _svc() -> ModuleType:
    """Return the ``acquisition_service`` module for patch-compatible symbol lookup."""
    mod = sys.modules.get("symfluence.data.acquisition.acquisition_service")
    if mod is None:
        import symfluence.data.acquisition.acquisition_service as svc_mod
        return svc_mod
    return mod
