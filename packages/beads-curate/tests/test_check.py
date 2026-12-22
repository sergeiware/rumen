from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from beads_curate.check import (
    APPEND_TO_EXISTING,
    CREATE,
    REVIEW,
    UNAVAILABLE,
    Config,
    ProposedItem,
    check,
)
from beads_curate.findings import validate_public_strings
from beads_curate.inventory import Inventory, Issue

NOW = datetime(2026, 12, 14, 12, 0, tzinfo=UTC)


def issue(key: str, title: str, description: str = "", **fields) -> Issue:
    return Issue(
        key=key, title=title, status=fields.pop("status", "open"), description=description, **fields
    )


def inventory(*issues: Issue, **fields) -> Inventory:
    values = {"store": "PRB", "issues": issues, "checked_at": NOW, "complete": True}
    values.update(fields)
    return Inventory(**values)


def run(item: ProposedItem, inv: Inventory, **kwargs):
    return check(item, inv, now=NOW, **kwargs)


def kinds(result) -> list[str]:
    return [finding.kind for finding in result.findings]


@pytest.mark.parametrize("status", ["open", "closed"])
def test_given_an_issue_with_the_same_canonical_source_url_when_checked_then_append(status):
    existing = issue(
        "PRB-1",
        "Read the scheduler paper",
        status=status,
        metadata={"source_url": "https://www.example.com/papers/scheduler/?utm_source=feed"},
    )
    item = ProposedItem(title="Scheduler paper", urls=("http://example.com/papers/scheduler",))

    result = run(item, inventory(existing, issue("PRB-2", "Unrelated gardening note")))

    assert result.verdict == APPEND_TO_EXISTING
    assert result.duplicate_of is not None and result.duplicate_of.key == "PRB-1"
    url_findings = [f for f in result.findings if f.kind == "exact_url_duplicate"]
    assert [f.target.key for f in url_findings] == ["PRB-1"]


def test_given_the_source_url_in_the_external_ref_when_checked_then_append():
    existing = issue("PRB-1", "Saved post", external_ref="https://example.com/post/9")
    item = ProposedItem(title="A post", urls=("https://example.com/post/9/",))

    result = run(item, inventory(existing))

    assert result.verdict == APPEND_TO_EXISTING
    assert result.duplicate_of.key == "PRB-1"


def test_given_a_url_differing_in_path_when_checked_then_create():
    existing = issue("PRB-1", "Saved post", metadata={"source_url": "https://example.com/post/9"})
    item = ProposedItem(title="Another thing entirely", urls=("https://example.com/post/10",))

    result = run(item, inventory(existing))

    assert result.verdict == CREATE
    assert "exact_url_duplicate" not in kinds(result)


class RaisingIdentity:
    name = "broken-adapter"

    def key(self, url: str) -> str | None:
        raise RuntimeError("adapter down")


def test_given_an_identity_adapter_that_raises_when_checked_then_unavailable_naming_it():
    item = ProposedItem(title="Brand new idea", urls=("https://example.com/new",))

    result = run(item, inventory(issue("PRB-1", "Old idea")), identity=RaisingIdentity())

    assert result.verdict == UNAVAILABLE
    assert "broken-adapter" in result.reason
    assert result.findings == ()


def test_given_the_same_title_and_body_when_checked_then_append_with_content_duplicate():
    existing = issue("PRB-4", "Fix the login redirect loop", "The page  redirects\nforever.")
    item = ProposedItem(title="fix the LOGIN redirect loop ", body="The page redirects forever.")

    result = run(item, inventory(existing))

    assert result.verdict == APPEND_TO_EXISTING
    assert result.reason == "exact_content_duplicate"
    assert result.duplicate_of.key == "PRB-4"
    assert "exact_content_duplicate" in kinds(result)


def test_given_the_same_title_but_a_different_body_when_checked_then_no_content_duplicate():
    existing = issue("PRB-4", "Fix the login redirect loop", "Mobile only")
    item = ProposedItem(title="Fix the login redirect loop", body="Desktop browsers since Monday")

    result = run(item, inventory(existing))

    assert "exact_content_duplicate" not in kinds(result)
    assert result.verdict != APPEND_TO_EXISTING


def test_given_similar_issues_over_the_threshold_when_checked_then_review_capped_and_ordered():
    item = ProposedItem(
        title="login redirect loop mobile safari",
        body="session cookie expires during redirect",
    )
    issues = (
        issue("PRB-1", "login redirect loop mobile safari", "session cookie expires"),
        issue("PRB-2", "login redirect loop mobile", "session cookie"),
        issue("PRB-3", "login redirect loop", "session cookie"),
        issue("PRB-4", "garden watering schedule", "tomatoes need water"),
    )
    config = Config(near_duplicate_threshold=0.4, relates_to_threshold=0.9, max_candidates=2)

    result = run(item, inventory(*issues), config=config)

    near = [f for f in result.findings if f.kind == "near_duplicate"]
    assert result.verdict == REVIEW
    assert [f.target.key for f in near] == ["PRB-1", "PRB-2"]
    assert near[0].score >= near[1].score >= 0.4
    assert all(isinstance(f.score, float) for f in near)


def test_given_similarity_below_the_threshold_when_checked_then_create():
    item = ProposedItem(title="login redirect loop mobile safari", body="session cookie expires")
    existing = issue("PRB-1", "login page styling", "button colours")

    result = run(item, inventory(existing), config=Config(near_duplicate_threshold=0.5))

    assert result.verdict == CREATE
    assert "near_duplicate" not in kinds(result)


def test_given_an_exact_finding_and_a_near_duplicate_when_checked_then_append_not_review():
    item = ProposedItem(title="login redirect loop", body="session cookie")
    issues = (
        issue("PRB-1", "login redirect loop", "session cookie"),
        issue("PRB-2", "login redirect loop", "session cookie expires"),
    )

    result = run(item, inventory(*issues), config=Config(near_duplicate_threshold=0.3))

    assert result.verdict == APPEND_TO_EXISTING


def epic_tree(*epics: tuple[str, str, tuple[str, ...]]) -> tuple[Issue, ...]:
    issues = []
    for key, title, child_titles in epics:
        issues.append(issue(key, title, issue_type="epic"))
        for index, child in enumerate(child_titles):
            issues.append(issue(f"{key}.{index + 1}", child, parent=key))
    return tuple(issues)


def test_given_one_epic_sharing_anchor_terms_when_checked_then_suggest_it_and_create():
    issues = epic_tree(
        ("PRB-10", "Billing invoices", ("invoice export format",)),
        ("PRB-20", "Gardening", ("tomato watering",)),
    )
    item = ProposedItem(title="Invoice export retries", body="billing export fails at night")

    result = run(item, inventory(*issues), config=Config(parent_anchor_terms=2))

    parents = [f for f in result.findings if f.kind == "suggested_parent"]
    assert [f.target.key for f in parents] == ["PRB-10"]
    assert result.verdict == CREATE


def test_given_two_epics_tied_on_anchor_terms_when_checked_then_suggest_both_and_review():
    issues = epic_tree(
        ("PRB-10", "Billing invoices", ("export pipeline",)),
        ("PRB-20", "Invoice exports", ("billing dashboards",)),
        ("PRB-30", "Gardening", ("tomato watering",)),
    )
    item = ProposedItem(title="Invoice export retries", body="billing export fails at night")

    result = run(item, inventory(*issues), config=Config(parent_anchor_terms=2))

    parents = [f for f in result.findings if f.kind == "suggested_parent"]
    assert sorted(f.target.key for f in parents) == ["PRB-10", "PRB-20"]
    assert result.verdict == REVIEW


def test_given_an_epic_below_the_anchor_count_or_closed_when_checked_then_no_parent():
    issues = (
        issue("PRB-10", "Billing", issue_type="epic"),
        issue("PRB-20", "Invoice export billing", issue_type="epic", status="closed"),
    )
    item = ProposedItem(title="Invoice export retries", body="billing export fails at night")

    result = run(item, inventory(*issues), config=Config(parent_anchor_terms=2))

    assert "suggested_parent" not in kinds(result)


@pytest.mark.parametrize(
    ("issue_type", "body", "missing"),
    [
        ("task", "Just a note", "Acceptance Criteria"),
        ("feature", "Just a note", "Acceptance Criteria"),
        ("bug", "## Acceptance Criteria\n- works", "Steps to Reproduce"),
    ],
)
def test_given_an_item_lacking_lint_sections_when_checked_then_missing_sections_only(
    issue_type, body, missing
):
    item = ProposedItem(title="Something new", body=body, issue_type=issue_type)

    result = run(item, inventory(issue("PRB-1", "Unrelated gardening")))

    sections = [f for f in result.findings if f.kind == "missing_sections"]
    assert len(sections) == 1 and missing in sections[0].detail
    assert result.verdict == CREATE


@pytest.mark.parametrize(
    ("issue_type", "body", "criteria"),
    [
        ("task", "## Acceptance Criteria\n- works", ""),
        ("task", "plain", "- works"),
        ("bug", "## Steps to Reproduce\n1. run\n## Acceptance Criteria\n- ok", ""),
        ("epic", "no sections at all", ""),
        ("chore", "no sections at all", ""),
    ],
)
def test_given_an_item_with_its_sections_when_checked_then_no_missing_sections(
    issue_type, body, criteria
):
    item = ProposedItem(
        title="Something new", body=body, issue_type=issue_type, acceptance_criteria=criteria
    )

    result = run(item, inventory(issue("PRB-1", "Unrelated gardening")))

    assert "missing_sections" not in kinds(result)


def test_given_missing_sections_and_a_near_duplicate_when_checked_then_verdict_is_review():
    item = ProposedItem(title="login redirect loop", body="session cookie expires")
    existing = issue("PRB-1", "login redirect loop", "session cookie expires daily")

    result = run(item, inventory(existing), config=Config(near_duplicate_threshold=0.5))

    assert result.verdict == REVIEW
    assert "missing_sections" in kinds(result)


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        ({"unavailable_reason": "bd list exited 1", "complete": False}, "unavailable"),
        ({"complete": False}, "incomplete"),
        ({"checked_at": NOW - timedelta(hours=2)}, "stale"),
        ({"checked_at": None}, "checked_at"),
    ],
)
def test_given_an_unusable_inventory_when_checked_then_unavailable_and_never_create(fields, reason):
    item = ProposedItem(title="Completely new and unique work item")

    result = run(item, inventory(**fields))

    assert result.verdict == UNAVAILABLE
    assert reason in result.reason
    assert result.verdict != CREATE


def test_given_issues_with_private_text_when_checked_then_findings_carry_none_of_it():
    issues = (
        issue(
            "PRB-1",
            "login redirect loop on build-01.internal",
            "see /srv/notes/login.md from agent-7@runner",
            metadata={"source_url": "https://example.com/a"},
        ),
        issue("PRB-2", "login redirect loop on build-01.internal", "see /srv/notes/login.md"),
        issue("PRB-3", "Login fixes", issue_type="epic"),
    )
    item = ProposedItem(
        title="login redirect loop on build-01.internal",
        body="see /srv/notes/login.md",
        urls=("https://example.com/a",),
    )

    result = run(item, inventory(*issues), config=Config(parent_anchor_terms=1))

    assert {"exact_url_duplicate", "exact_content_duplicate"} <= set(kinds(result))
    validate_public_strings(
        [f.detail for f in result.findings] + [f.target.key for f in result.findings if f.target]
    )


def test_given_a_check_result_when_serialized_then_it_has_the_contract_fields():
    result = run(ProposedItem(title="New"), inventory())

    payload = result.to_json()

    assert payload["schema"] == "curation-check/1"
    assert payload["inventory"] == {
        "store": "PRB",
        "checked_at": "2026-12-14T12:00:00Z",
        "complete": True,
    }
