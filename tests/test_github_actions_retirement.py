"""Regression coverage for the repository's public GitHub Actions policy."""

from __future__ import annotations

import re
from pathlib import Path

CI_WORKFLOW = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "ci.yml"
AUTOMATIC_TRIGGER = re.compile(r"^  (?:schedule|pull_request):", re.MULTILINE)


def test_given_ci_workflow_when_checked_then_it_runs_for_pull_requests_and_on_a_schedule() -> None:
    workflow = CI_WORKFLOW.read_text()

    assert len(AUTOMATIC_TRIGGER.findall(workflow)) == 2


def test_given_ci_workflow_when_checked_then_test_job_has_a_ten_minute_timeout() -> None:
    workflow = CI_WORKFLOW.read_text()
    test_job = re.search(
        r"^jobs:\n(?: [^\n]*\n|\n)*?^  test:\n((?:    [^\n]*\n|\n)*)", workflow, re.MULTILINE
    )

    assert test_job is not None
    assert re.findall(r"^    timeout-minutes: (.+)$", test_job[1], re.MULTILINE) == ["10"]
