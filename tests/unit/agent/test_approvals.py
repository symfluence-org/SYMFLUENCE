# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

"""Tests for the file-based approval bridge (permission-prompt tool)."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import types
from pathlib import Path

import pytest

from symfluence.agent import _atomic_io, approvals


@pytest.fixture(autouse=True)
def _isolated_cache(monkeypatch, tmp_path):
    monkeypatch.setattr('tempfile.gettempdir', lambda: str(tmp_path / 'cache'))


def _answer_when_pending(approved: bool, message: str = ''):
    """Background thread playing the TUI: replies to the first pending request.

    Polls well past the requester's window: equal-magnitude timeouts made the
    denial reply land just after the deadline on loaded macOS CI runners.
    """
    def _run():
        deadline = time.time() + 60
        while time.time() < deadline:
            pending = approvals.list_pending()
            if pending:
                approvals.reply(pending[0]['id'], approved, message)
                return
            time.sleep(0.05)
    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    return thread


def test_approved_request_allows_with_original_input():
    _answer_when_pending(True)
    verdict = approvals.request_approval(
        'Edit', {'file_path': 'config.yaml'}, timeout_s=30)
    assert verdict == {'behavior': 'allow',
                       'updatedInput': {'file_path': 'config.yaml'}}
    assert approvals.list_pending() == []  # cleaned up


def test_denied_request_carries_message():
    _answer_when_pending(False, 'not on my watch')
    verdict = approvals.request_approval('Bash', {'command': 'rm -rf /'},
                                         timeout_s=30)
    assert verdict['behavior'] == 'deny'
    assert 'not on my watch' in verdict['message']


def test_timeout_denies():
    verdict = approvals.request_approval('Edit', {}, timeout_s=0.4)
    assert verdict['behavior'] == 'deny'
    assert 'No approval' in verdict['message']
    assert approvals.list_pending() == []


def test_list_pending_shows_request_payload():
    done = threading.Event()

    def _requester():
        approvals.request_approval('WebFetch', {'url': 'https://x'}, timeout_s=5)
        done.set()

    threading.Thread(target=_requester, daemon=True).start()
    deadline = time.time() + 5
    pending = []
    while time.time() < deadline and not pending:
        pending = approvals.list_pending()
        time.sleep(0.05)
    assert pending and pending[0]['tool_name'] == 'WebFetch'
    assert pending[0]['input'] == {'url': 'https://x'}
    approvals.reply(pending[0]['id'], False)
    assert done.wait(5)


def test_approve_action_tool_is_hidden_but_callable():
    from symfluence.agent import mcp_server

    listed = mcp_server.handle_message(
        {'jsonrpc': '2.0', 'id': 1, 'method': 'tools/list', 'params': {}})
    names = {t['name'] for t in listed['result']['tools']}
    assert 'approve_action' not in names       # hidden from the model
    assert 'get_plot_paths' in names
    assert 'compare_experiments' in names
    assert 'approve_action' in mcp_server.TOOLS  # but callable as the bridge


# --- the file handoff itself -------------------------------------------------
# These drive the poll loop from its own sleep, so nothing depends on timing.

GOOD_REPLY = '{"approved": true, "message": ""}'


@pytest.fixture
def exchange(monkeypatch):
    """A fake clock whose sleeps run one scripted step each.

    ``exchange(step, ...)`` files a request and calls ``step(reply_path)`` on
    successive polls; returns ``(verdict, fake seconds waited)``.
    """
    clock = {'now': 1000.0}

    def _run(*steps, timeout_s=30):
        pending_steps = list(steps)
        root = approvals.approvals_root()

        def _sleep(seconds):
            clock['now'] += seconds
            if pending_steps:
                request, = root.glob('*.request.json')
                request_id = json.loads(request.read_text(encoding='utf-8'))['id']
                pending_steps.pop(0)(root / f'{request_id}.reply.json')

        fake_time = types.SimpleNamespace(
            sleep=_sleep, monotonic=lambda: clock['now'], time=time.time)
        monkeypatch.setattr(approvals, 'time', fake_time)
        started = clock['now']
        verdict = approvals.request_approval('Bash', {'command': 'ls'}, timeout_s)
        assert list(root.iterdir()) == []  # requests, replies and temp files gone
        return verdict, clock['now'] - started

    return _run


def _writes(text):
    return lambda path: path.write_text(text, encoding='utf-8')


@pytest.mark.parametrize('partial', ['', GOOD_REPLY[:12]])
def test_partial_reply_is_retried_until_complete(exchange, partial):
    verdict, _ = exchange(_writes(partial), _writes(GOOD_REPLY))
    assert verdict == {'behavior': 'allow', 'updatedInput': {'command': 'ls'}}


@pytest.mark.parametrize('garbage', [
    '', '{"approved": tr', 'null', '[true]', '"approved"', '{}',
    '{"approved": "false"}', '{"approved": 1}',
])
def test_malformed_reply_denies_and_says_so(exchange, garbage):
    verdict, waited = exchange(_writes(garbage))
    assert verdict['behavior'] == 'deny'
    assert 'could not be read' in verdict['message']
    assert waited < 5  # well before the 30 s timeout


def test_undecodable_reply_denies(exchange):
    verdict, _ = exchange(lambda path: path.write_bytes(b'\xff\xfe\x00'))
    assert verdict['behavior'] == 'deny'
    assert 'could not be read' in verdict['message']


def test_transient_permission_error_is_retried(exchange, monkeypatch):
    real_read, failures = approvals._read_reply, [PermissionError('sharing violation')]

    def _read(path):
        if failures:
            raise failures.pop()
        return real_read(path)

    monkeypatch.setattr(approvals, '_read_reply', _read)
    verdict, _ = exchange(_writes(GOOD_REPLY))
    assert not failures
    assert verdict['behavior'] == 'allow'


def test_reply_during_the_final_sleep_still_counts(exchange):
    verdict, waited = exchange(_writes(GOOD_REPLY), timeout_s=0.1)
    assert waited == pytest.approx(0.1)
    assert verdict['behavior'] == 'allow'


@pytest.mark.skipif(sys.platform == 'win32', reason='POSIX ownership')
def test_foreign_owned_reply_denies(exchange, monkeypatch):
    me = os.getuid()

    def _foreign(path):
        path.write_text(GOOD_REPLY, encoding='utf-8')
        # approvals and the cache-root check share the os module: disown only
        # from here on, once the private directory has been accepted.
        monkeypatch.setattr(approvals.os, 'getuid', lambda: me + 1)

    verdict, _ = exchange(_foreign)
    assert verdict['behavior'] == 'deny'
    assert 'current user' in verdict['message']


@pytest.mark.skipif(sys.platform == 'win32', reason='symlinks need privileges')
def test_symlinked_reply_denies(exchange, tmp_path):
    target = tmp_path / 'planted.json'
    target.write_text(GOOD_REPLY, encoding='utf-8')
    verdict, _ = exchange(lambda path: path.symlink_to(target))
    assert verdict['behavior'] == 'deny'
    assert 'regular file' in verdict['message']


def test_reply_only_appears_complete(monkeypatch):
    """At the instant of the rename the temp file is already whole."""
    root = approvals.approvals_root()
    root.mkdir(parents=True)
    seen = []
    real_replace = os.replace

    def _replace(src, dst):
        seen.append((json.loads(Path(src).read_text(encoding='utf-8')),
                     Path(dst).exists(), Path(src).parent == Path(dst).parent,
                     [*root.glob('*.request.json'), *root.glob('*.reply.json')]))
        real_replace(src, dst)

    monkeypatch.setattr(_atomic_io.os, 'replace', _replace)
    approvals.reply('abc', True, 'ok')
    assert seen == [({'approved': True, 'message': 'ok'}, False, True, [])]
    assert [p.name for p in root.iterdir()] == ['abc.reply.json']


def test_failed_write_leaves_no_temp_file(monkeypatch, tmp_path):
    def _refuse(src, dst):
        raise PermissionError('held open')

    monkeypatch.setattr(_atomic_io, '_REPLACE_RETRY_S', 0)
    monkeypatch.setattr(_atomic_io.os, 'replace', _refuse)
    with pytest.raises(PermissionError):
        _atomic_io.write_json_atomic(tmp_path / 'x.json', {})
    with pytest.raises(TypeError):
        _atomic_io.write_json_atomic(tmp_path / 'x.json', {'bad': object()})
    assert [p for p in tmp_path.iterdir() if p.is_file()] == []


def test_replace_retries_a_windows_sharing_violation(monkeypatch, tmp_path):
    real_replace, failures = os.replace, [PermissionError(), PermissionError()]

    def _replace(src, dst):
        if failures:
            raise failures.pop()
        real_replace(src, dst)

    monkeypatch.setattr(_atomic_io, '_REPLACE_ATTEMPTS', 3)
    monkeypatch.setattr(_atomic_io, '_REPLACE_RETRY_S', 0)
    monkeypatch.setattr(_atomic_io.os, 'replace', _replace)
    _atomic_io.write_json_atomic(tmp_path / 'x.json', {'a': 1})
    assert json.loads((tmp_path / 'x.json').read_text(encoding='utf-8')) == {'a': 1}
