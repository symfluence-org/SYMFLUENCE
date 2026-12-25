"""Tests for the rules that decide whether dropped CI jobs are restarted."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from scripts import retry_dropped_jobs
from scripts.retry_dropped_jobs import SUMMARY_JOBS, decide

WORKFLOWS = Path(__file__).resolve().parents[3] / ".github" / "workflows"
DROPPED = ["The job was not acquired by Runner of type hosted even after multiple attempts"]
SUMMARY = "Cross-Platform Test Summary"


def _job(job_id, name, conclusion, steps=1):
    return {"id": job_id, "name": name, "conclusion": conclusion, "steps": [{}] * steps}


MAC = _job(1, "Unit Tests (macos-latest)", "cancelled", steps=0)
LINUX = _job(2, "Unit Tests (ubuntu)", "success")
RED_SUMMARY = _job(3, SUMMARY, "failure")


def _decide(jobs, messages=None, attempt=1, newest=10):
    run = {"id": 10, "run_attempt": attempt}
    return decide(run, jobs, {1: DROPPED} if messages is None else messages, newest)


@pytest.mark.parametrize("attempt", [1, 2])
def test_dropped_job_is_retried(attempt):
    retry, reason = _decide([MAC, LINUX, RED_SUMMARY], attempt=attempt)
    assert retry
    assert MAC["name"] in reason


@pytest.mark.parametrize("conclusion", ["failure", "timed_out", "cancelled"])
def test_real_failure_beside_a_dropped_job_stays_red(conclusion):
    retry, reason = _decide([MAC, _job(4, "Binary Validation", conclusion), RED_SUMMARY])
    assert not retry
    assert "Binary Validation" in reason


def test_real_failure_alone_is_not_retried():
    assert not _decide([_job(4, "Unit Tests (windows)", "failure"), RED_SUMMARY])[0]


def test_job_cancelled_while_queued_by_a_newer_push_is_not_retried():
    message = "Canceling since a higher priority waiting request exists"
    assert not _decide([MAC], messages={1: [message]})[0]


def test_stops_after_two_retries():
    assert not _decide([MAC], attempt=3)[0]


def test_old_run_is_not_restarted_over_a_newer_one():
    assert not _decide([MAC], newest=11)[0]


def test_names_match_the_workflows():
    documents = [yaml.safe_load(p.read_text(encoding="utf-8")) for p in WORKFLOWS.glob("*.yml")]
    retry = yaml.safe_load((WORKFLOWS / "retry-dropped-jobs.yml").read_text(encoding="utf-8"))
    watched = retry[True]["workflow_run"]["workflows"]  # YAML reads the key "on" as True
    assert set(watched) <= {d["name"] for d in documents}
    assert SUMMARY_JOBS <= {
        job.get("name") for d in documents if d["name"] in watched for job in d["jobs"].values()
    }


@pytest.mark.parametrize("answers, restarted", [([True, True], True), ([True, False], False), ([False], False)])
def test_checks_again_after_waiting(monkeypatch, answers, restarted):
    calls = []
    remaining = iter(answers)
    monkeypatch.setattr(retry_dropped_jobs, "_check", lambda repo, run_id: next(remaining))
    monkeypatch.setattr(retry_dropped_jobs, "_gh", lambda *args: calls.append(args))
    monkeypatch.setattr(retry_dropped_jobs.time, "sleep", lambda seconds: calls.append(seconds))
    monkeypatch.setattr("sys.argv", ["x", "--repo", "o/r", "--run-id", "10", "--wait-minutes", "60"])
    assert retry_dropped_jobs.main() == 0
    assert calls[:1] == ([3600] if answers[0] else [])
    assert any("rerun-failed-jobs" in str(call) for call in calls) is restarted


def test_pushes_do_not_ask_for_macos_runners():
    """Every matrix with macOS leaves it out on push; nightly and manual runs keep it."""
    for name in ("cross-platform.yml", "install-methods.yml"):
        jobs = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))["jobs"]
        matrices = [m for m in (j.get("strategy", {}).get("matrix") for j in jobs.values()) if m]
        assert matrices
        for matrix in matrices:
            on_push, otherwise = matrix["os"].split("||")
            assert "github.event_name == 'push'" in on_push and "macos" not in on_push
            assert "macos-latest" in otherwise
            assert "macos" not in str(matrix.get("include", ""))
