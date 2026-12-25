#!/usr/bin/env python3
"""Restart CI jobs that GitHub dropped before they got a machine.

When GitHub is short of (macOS) runners it cancels a job that has waited about
15 minutes: "The job was not acquired by Runner of type hosted even after
multiple attempts". No step ran, so the job says nothing about the code.

A run is retried only if every job that did not pass was dropped like that. If
any job really failed, timed out or was cancelled by hand, nothing is restarted
and the run stays red. Called by .github/workflows/retry-dropped-jobs.yml.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from typing import Any

DROPPED_MESSAGE = "was not acquired by Runner"
MAX_ATTEMPTS = 3  # the first attempt and two retries
PASSING = {"success", "skipped", "neutral"}
# Jobs that only report the result of the others, so they fail with a dropped job.
SUMMARY_JOBS = {"Cross-Platform Test Summary"}


def was_dropped(job: dict[str, Any], messages: list[str]) -> bool:
    """Return whether *job* was cancelled because no runner picked it up."""
    # A job cancelled by a newer push while queued also has no steps; only the
    # annotation tells the two apart.
    return (
        job.get("conclusion") == "cancelled"
        and not job.get("steps")
        and any(DROPPED_MESSAGE in message for message in messages)
    )


def decide(
    run: dict[str, Any],
    jobs: list[dict[str, Any]],
    messages: dict[int, list[str]],
    newest_run_id: int,
) -> tuple[bool, str]:
    """Return whether to restart the dropped jobs of *run*, and why."""
    bad = [
        job
        for job in jobs
        if job.get("conclusion") not in PASSING and job["name"] not in SUMMARY_JOBS
    ]
    dropped = [job["name"] for job in bad if was_dropped(job, messages.get(job["id"], []))]
    if not dropped:
        return False, "no job was dropped by GitHub"
    if len(dropped) < len(bad):
        real = sorted(job["name"] for job in bad if job["name"] not in dropped)
        return False, f"other jobs did not pass: {', '.join(real)}"
    if run["run_attempt"] >= MAX_ATTEMPTS:
        return False, f"already tried {run['run_attempt']} times: {', '.join(dropped)}"
    # The workflows cancel the run in progress for the same branch and event, so
    # restarting an old run would cancel the newer one.
    if run["id"] != newest_run_id:
        return False, "a newer run of this workflow exists for the same branch and event"
    return True, f"dropped by GitHub: {', '.join(dropped)}"


def _gh(*args: str) -> Any:
    out = subprocess.run(["gh", "api", *args], check=True, capture_output=True, text=True).stdout
    return json.loads(out) if out.strip() else None


def _check(repo: str, run_id: int) -> bool:
    """Look up a run, print the decision and return whether to restart its dropped jobs."""
    actions = f"repos/{repo}/actions"
    run = _gh(f"{actions}/runs/{run_id}")
    pages = _gh("--paginate", "--slurp", f"{actions}/runs/{run_id}/jobs?per_page=100")
    jobs = [job for page in pages for job in page["jobs"]]
    messages = {
        job["id"]: [
            note.get("message") or ""
            for note in _gh(f"repos/{repo}/check-runs/{job['id']}/annotations")
        ]
        for job in jobs
        if job.get("conclusion") == "cancelled" and not job.get("steps")
    }
    newest = _gh(
        "--method", "GET", f"{actions}/workflows/{run['workflow_id']}/runs",
        "-f", f"branch={run['head_branch']}", "-f", f"event={run['event']}", "-F", "per_page=1",
    )["workflow_runs"]
    retry, reason = decide(run, jobs, messages, newest[0]["id"] if newest else run["id"])
    if retry and run["status"] != "completed":
        retry, reason = False, "the run was already restarted"
    print(
        f"{run['name']} attempt {run['run_attempt']}: {'retry' if retry else 'no retry'} ({reason})",
        flush=True,
    )
    return retry


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", required=True, help="owner/name")
    parser.add_argument("--run-id", required=True, type=int)
    parser.add_argument("--wait-minutes", type=float, default=0, help="wait before restarting")
    parser.add_argument("--dry-run", action="store_true", help="print the decision only")
    args = parser.parse_args()

    if not _check(args.repo, args.run_id) or args.dry_run:
        return 0
    if args.wait_minutes:
        time.sleep(args.wait_minutes * 60)
        # A newer run or a restart by hand may have come in between.
        if not _check(args.repo, args.run_id):
            return 0
    _gh("--method", "POST", f"repos/{args.repo}/actions/runs/{args.run_id}/rerun-failed-jobs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
