# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""One-way static hygiene ratchets for BLE001 suppressions and raw flat-key config reads.

Ceilings may only move downward as remaining legacy sites are narrowed/converted.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

SRC = Path(__file__).resolve().parents[3] / "src" / "symfluence"

MAX_CORE_BLE001 = 121
MAX_TOTAL_BLE001 = 1138
MAX_RAW_UPPER_CONFIG_GET = 59

_RAW_CONFIG_GET_RE = re.compile(r"\b(?:self\.)?config\.get\([\"']([A-Z0-9_]+)[\"']")


def test_core_ble001_ratchet():
    count = sum(p.read_text(encoding="utf-8", errors="ignore").count("BLE001")
                for p in (SRC / "core").rglob("*.py"))
    assert count <= MAX_CORE_BLE001, (
        f"core/ BLE001 suppressions rose to {count} (ceiling {MAX_CORE_BLE001}); "
        "catch concrete exception types instead of blanket `except Exception`."
    )


def test_total_ble001_ratchet():
    count = sum(p.read_text(encoding="utf-8", errors="ignore").count("BLE001")
                for p in SRC.rglob("*.py"))
    assert count <= MAX_TOTAL_BLE001, (
        f"Tree-wide BLE001 suppressions rose to {count} (ceiling {MAX_TOTAL_BLE001})."
    )


def test_raw_uppercase_config_get_ratchet():
    count = 0
    for p in SRC.rglob("*.py"):
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.lstrip()
            if s.startswith("#") or s.startswith(">>>") or s.startswith("..."):
                continue
            count += len(_RAW_CONFIG_GET_RE.findall(line))
    assert count <= MAX_RAW_UPPER_CONFIG_GET, (
        f"Raw config.get('UPPER_KEY') reads rose to {count} (ceiling {MAX_RAW_UPPER_CONFIG_GET}); "
        "use resolve_config_value() / _get_config_value() with a typed path."
    )
