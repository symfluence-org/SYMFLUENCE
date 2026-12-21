# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""Atomic JSON writes for files another process is polling.

The MCP server and the TUI exchange small JSON files through the agent cache.
``Path.write_text`` truncates before it writes, so a poller can catch the file
empty; writing beside it and renaming cannot be observed half done.
Stdlib-only, like the rest of the package.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Windows refuses to rename over (or unlink) a file someone has open for the
# instant they have it open; POSIX has no such transient, so there a
# PermissionError is real and is raised at once.
_REPLACE_ATTEMPTS = 20 if sys.platform == 'win32' else 1
_REPLACE_RETRY_S = 0.05


def write_json_atomic(path: Path, payload: Any) -> None:
    """Write ``payload`` to ``path`` so readers see the old file or the new one.

    The temporary file is created in the same (private) directory with mode
    0600 and a ``.tmp`` suffix, so no ``*.json`` glob picks it up, and it is
    removed if anything fails.
    """
    fd, tmp_name = tempfile.mkstemp(
        prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            json.dump(payload, handle, indent=2)
        for attempt in range(1, _REPLACE_ATTEMPTS + 1):
            try:
                os.replace(tmp_name, path)
                break
            except PermissionError:
                if attempt == _REPLACE_ATTEMPTS:
                    raise
                time.sleep(_REPLACE_RETRY_S)
    finally:
        try:
            os.unlink(tmp_name)  # already gone unless something failed
        except OSError:
            pass
