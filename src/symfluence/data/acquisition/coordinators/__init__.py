# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""Focused coordinator mixins composed by ``AcquisitionService``."""
from __future__ import annotations

from .attributes import AttributeAcquisitionMixin
from .em_earth import EMEarthAcquisitionMixin
from .forcings import ForcingAcquisitionMixin
from .observations import ObservationAcquisitionMixin

__all__ = [
    "AttributeAcquisitionMixin",
    "EMEarthAcquisitionMixin",
    "ForcingAcquisitionMixin",
    "ObservationAcquisitionMixin",
]
