# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""Interactive permission approvals for headless modelling sessions.

Headless Claude Code has no human behind a permission prompt, so the modelling
chat wires ``--permission-prompt-tool`` at the MCP server's ``approve_action``
tool: when the agent wants a tool outside its allowlist, Claude Code calls
``approve_action`` and waits for its verdict.

The MCP server runs as a subprocess of ``claude``, not of the TUI, so the two
sides meet in the filesystem (the agent cache): the server writes a
``*.request.json`` and blocks polling for the matching ``*.reply.json``; the
chat screen watches the directory, pops a modal, and writes the reply. Both
files are written atomically, so neither side can read half a message. No
reply within the timeout is a denial, and so is a reply that cannot be read or
was not written by this user — permission is never granted by silence or by
garbage. Stdlib-only, like everything else in this package.
"""
from __future__ import annotations

import json
import os
import stat
import sys
import time
import uuid
from pathlib import Path

from ._atomic_io import write_json_atomic

# How long the MCP server waits for a human verdict before denying.
DEFAULT_TIMEOUT_S = 300.0
_POLL_INTERVAL_S = 0.2
# How long a reply may stay unreadable before it is a denial. Our own writer is
# atomic, so this only has to outlast a Windows sharing violation or a chat
# still running an older, non-atomic version.
_UNREADABLE_GRACE_S = 2.0


def approvals_root() -> Path:
    """Directory where approval requests and replies are exchanged.

    ``agent_cache_root()`` guarantees (or refuses with ``PermissionError``) a
    directory owned by the current user with mode 0700, so no other local
    user can read a request or plant an ``approved: true`` reply.
    """
    from symfluence.resources import agent_cache_root
    return agent_cache_root() / 'approvals'


def _written_by_current_user(path: Path) -> bool:
    """True when ``path`` is a regular file owned by the current user.

    Defence in depth behind the private directory: a verdict is only honoured
    if this user wrote it. (Windows has no POSIX owner to compare.) Raises
    ``OSError`` when the file cannot be examined at all.
    """
    info = os.lstat(path)
    if not stat.S_ISREG(info.st_mode):
        return False
    return sys.platform == 'win32' or info.st_uid == os.getuid()


def _request_path(request_id: str) -> Path:
    return approvals_root() / f'{request_id}.request.json'


def _reply_path(request_id: str) -> Path:
    return approvals_root() / f'{request_id}.reply.json'


def _read_reply(path: Path) -> dict:
    """Parse a reply; ``OSError``/``ValueError`` when it is not a valid one."""
    reply = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(reply, dict) or not isinstance(reply.get('approved'), bool):
        raise ValueError('not an approval reply')
    return reply


def _deny(message: str) -> dict:
    return {'behavior': 'deny', 'message': message}


def _await_verdict(reply_path: Path, tool_input: dict, timeout_s: float) -> dict:
    """Poll for the reply and turn it into a verdict; anything unclear denies."""
    deadline = time.monotonic() + timeout_s
    unreadable_since: float | None = None
    while True:
        # Sampled before looking, so the last look happens at the deadline and
        # a verdict written during the final sleep still counts.
        now = time.monotonic()
        if os.path.lexists(reply_path):
            try:
                if not _written_by_current_user(reply_path):
                    # not ours: never grant on someone else's say-so
                    return _deny('Ignored an approval reply that is not a '
                                 'regular file written by the current user.')
                reply = _read_reply(reply_path)
            except (OSError, ValueError):
                if unreadable_since is None:
                    unreadable_since = now
                if now >= min(deadline, unreadable_since + _UNREADABLE_GRACE_S):
                    return _deny('An approval reply arrived but could not be '
                                 'read, so the request was denied.')
            else:
                if reply['approved']:
                    return {'behavior': 'allow', 'updatedInput': tool_input}
                return _deny(reply.get('message')
                             or 'Denied by the user in the SYMFLUENCE TUI.')
        elif now >= deadline:
            return _deny(f'No approval within {timeout_s:.0f}s '
                         f'(is the SYMFLUENCE chat still open?).')
        time.sleep(max(0.0, min(_POLL_INTERVAL_S, deadline - now)))


def _discard(path: Path) -> None:
    """Remove an exchange file; failing to must not replace the verdict."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass  # Windows: still open elsewhere. Ids are unique, so it is inert.


def request_approval(
    tool_name: str,
    tool_input: dict,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> dict:
    """Ask the human (via the watching UI) to approve one tool use. Blocks.

    Returns the Claude Code permission-prompt verdict:
    ``{'behavior': 'allow', 'updatedInput': ...}`` or
    ``{'behavior': 'deny', 'message': ...}``.
    """
    request_id = uuid.uuid4().hex[:12]
    root = approvals_root()
    root.mkdir(parents=True, exist_ok=True)
    request_path, reply_path = _request_path(request_id), _reply_path(request_id)
    write_json_atomic(request_path, {
        'id': request_id,
        'tool_name': tool_name,
        'input': tool_input,
        'created_at': time.time(),
    })
    try:
        return _await_verdict(reply_path, tool_input, timeout_s)
    finally:
        _discard(request_path)
        _discard(reply_path)


def list_pending(max_age_s: float = DEFAULT_TIMEOUT_S) -> list[dict]:
    """Unanswered approval requests, oldest first (for the watching UI)."""
    root = approvals_root()
    if not root.is_dir():
        return []
    pending = []
    now = time.time()
    for path in sorted(root.glob('*.request.json')):
        try:
            request = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            continue
        request_id = request.get('id') or path.stem.removesuffix('.request')
        if _reply_path(request_id).is_file():
            continue
        if now - float(request.get('created_at') or now) > max_age_s:
            continue  # the requesting server has already given up
        request['id'] = request_id
        pending.append(request)
    return pending


def reply(request_id: str, approved: bool, message: str = '') -> None:
    """Record the human verdict for one pending request."""
    root = approvals_root()
    root.mkdir(parents=True, exist_ok=True)
    write_json_atomic(_reply_path(request_id), {
        'approved': bool(approved),
        'message': message,
    })
