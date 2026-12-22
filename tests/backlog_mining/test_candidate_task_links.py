"""Fingerprint task-link and failed-refresh audit coverage."""

from __future__ import annotations

import pytest

from rumen.backlog_mining.repository import (
    CandidateRepository,
    CandidateTaskLinkRepository,
    LifecycleConflictError,
)
from rumen.backlog_mining.task_store import TaskInventory, TaskInventoryItem
from rumen.models import BacklogCandidatePromotion


class _Reader:
    def __init__(self, inventory: TaskInventory) -> None:
        self.inventory = inventory

    def list_inventory(self) -> TaskInventory:
        return self.inventory


def _candidate(session):
    return CandidateRepository(session).create_candidate(
        fingerprint="family",
        source_snapshot={"source": "one"},
        content_snapshot={"title": "draft"},
        assessment={"valid": True},
        configuration_snapshot={"target": "rumen"},
    )


def test_links_when_candidate_version_is_shown_then_query_all_fingerprint_links_with_refreshed_state(
    session,
) -> None:
    candidate = _candidate(session)
    links = CandidateTaskLinkRepository(session)
    links.upsert_link(candidate_id=candidate.id, task_store="rumen", external_task_key="TASK-1")
    links.upsert_link(candidate_id=candidate.id, task_store="rumen", external_task_key="TASK-2")
    refreshed = links.refresh_links(
        candidate.id,
        _Reader(
            TaskInventory(
                items=(
                    TaskInventoryItem("rumen", "TASK-1", "One", "open"),
                    TaskInventoryItem(
                        "rumen", "TASK-2", "Two", "closed", closure_reason_text="rejected"
                    ),
                ),
                complete=True,
                fresh=True,
            )
        ),
    )
    assert [(link.external_task_key, link.last_observed_state) for link in refreshed] == [
        ("TASK-1", "open"),
        ("TASK-2", "closed"),
    ]
    assert refreshed[-1].last_observed_closure_reason == "rejected"


def test_refresh_when_inventory_unavailable_then_records_failed_attempt_and_never_mutates_task_store(
    session,
) -> None:
    candidate = _candidate(session)
    links = CandidateTaskLinkRepository(session)
    links.upsert_link(candidate_id=candidate.id, task_store="rumen", external_task_key="TASK-1")
    with pytest.raises(LifecycleConflictError):
        links.refresh_links(candidate.id, _Reader(TaskInventory.unavailable("offline")))
    attempt = session.query(BacklogCandidatePromotion).one()
    assert attempt.state == "failed"
    assert attempt.error_payload == {"inventory_unavailable": "offline"}


def test_refresh_when_reader_returns_different_identity_then_records_auditable_failure(
    session,
) -> None:
    candidate = _candidate(session)
    links = CandidateTaskLinkRepository(session)
    links.upsert_link(candidate_id=candidate.id, task_store="rumen", external_task_key="TASK-1")
    with pytest.raises(LifecycleConflictError):
        links.refresh_links(
            candidate.id,
            _Reader(
                TaskInventory(
                    items=(TaskInventoryItem("rumen", "TASK-2", "Other", "open"),),
                    complete=True,
                    fresh=True,
                )
            ),
        )
    attempt = session.query(BacklogCandidatePromotion).one()
    assert attempt.state == "failed"
    assert attempt.error_payload == {"identity_mismatch": "rumen:TASK-1"}


def test_closed_link_when_no_structured_or_reviewer_class_then_remains_unknown(session) -> None:
    candidate = _candidate(session)
    link = CandidateTaskLinkRepository(session).upsert_link(
        candidate_id=candidate.id,
        task_store="rumen",
        external_task_key="TASK-1",
        observed=TaskInventoryItem("rumen", "TASK-1", "Closed", "closed"),
    )
    assert link.closure_class == "unknown"


def test_promotion_when_recorded_then_retains_human_actor_and_before_after_receipt(session) -> None:
    candidate = _candidate(session)
    journal = CandidateTaskLinkRepository(session).record_promotion(
        operation_id="promotion-1",
        candidate_id=candidate.id,
        primitives=["update", "status"],
        actor="reviewer@example.test",
        requested_payload={"task": "TASK-1"},
        selected_task_links=[{"task_store": "rumen", "external_task_key": "TASK-1"}],
        step_receipts=[{"step": "update", "result": "ok"}],
        before_observation={"state": "closed"},
        after_observation={"state": "open"},
    )
    assert journal.actor == "reviewer@example.test"
    assert journal.before_observation == {"state": "closed"}
    assert journal.after_observation == {"state": "open"}
    assert journal.step_receipts == [{"step": "update", "result": "ok"}]
