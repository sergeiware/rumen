"""Phase 1 storage contracts run against migrated SQLite and supported Postgres."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError

from rumen.backlog_mining.models import BacklogCandidate
from rumen.backlog_mining.repository import (
    CandidateRepository,
    CandidateTaskLinkRepository,
)
from rumen.models import TopicEntity


def _candidate(repo: CandidateRepository, fingerprint: str = "target:entity:outcome"):
    return repo.create_candidate(
        fingerprint=fingerprint,
        source_snapshot={"entity": "entity-1", "claim": "source"},
        content_snapshot={"title": "Draft"},
        assessment={"outcome": "actionable"},
        configuration_snapshot={"target": "rumen"},
        evidence=[{"kind": "source", "excerpt": "quoted evidence"}],
    )


def test_migration_when_upgraded_then_creates_phase_one_queue_tables_and_indexes(
    migrated_engine,
) -> None:
    inspector = inspect(migrated_engine)
    tables = set(inspector.get_table_names())
    assert {
        "backlog_mining_runs",
        "backlog_candidates",
        "backlog_candidate_evidence",
        "backlog_task_matches",
        "backlog_candidate_recommendations",
        "backlog_candidate_dispositions",
        "backlog_candidate_task_links",
        "backlog_candidate_promotions",
    } <= tables
    indexes = {index["name"] for index in inspector.get_indexes("backlog_candidates")}
    assert "uq_backlog_candidates_active_fingerprint" in indexes


def test_candidate_when_stored_then_retains_immutable_snapshots_and_evidence(session) -> None:
    candidate = _candidate(CandidateRepository(session))
    session.commit()
    stored = session.get(BacklogCandidate, candidate.id)
    assert stored is not None
    assert stored.state == "draft"
    assert stored.source_snapshot == {"entity": "entity-1", "claim": "source"}
    assert stored.assessment == {"outcome": "actionable"}
    assert stored.configuration_snapshot == {"target": "rumen"}
    assert stored.content_snapshot == {"title": "Draft"}


def test_candidate_when_active_fingerprint_exists_then_returns_existing_holder(session) -> None:
    repo = CandidateRepository(session)
    first = _candidate(repo)
    second = _candidate(repo)
    assert second.id == first.id
    assert session.query(BacklogCandidate).count() == 1


def test_cross_candidate_evidence_when_entity_shared_then_groups_all_candidate_states(
    session,
) -> None:
    now = datetime.now(UTC)
    entity = TopicEntity(
        canonical_title="Shared entity",
        canonical_url="https://example.test/shared",
        earliest_seen=now,
    )
    other_entity = TopicEntity(
        canonical_title="Other entity",
        canonical_url="https://example.test/other",
        earliest_seen=now,
    )
    session.add_all((entity, other_entity))
    session.flush()
    repository = CandidateRepository(session)
    adopted = repository.create_candidate(
        fingerprint="shared:adopt",
        topic_entity_id=entity.id,
        target_identity="owner/repo::v1",
        source_snapshot={},
        content_snapshot={"title": "Adopt the tool"},
        assessment={},
        configuration_snapshot={},
        evidence=[{"kind": "source_claim", "excerpt": "Adopt it"}],
    )
    avoid = repository.create_candidate(
        fingerprint="shared:avoid",
        topic_entity_id=entity.id,
        target_identity="owner/repo::v1",
        source_snapshot={},
        content_snapshot={"title": "Avoid the tool"},
        assessment={},
        configuration_snapshot={},
        evidence=[{"kind": "source_claim", "excerpt": "Avoid it"}],
        active=False,
    )
    unrelated = repository.create_candidate(
        fingerprint="other:adopt",
        topic_entity_id=other_entity.id,
        target_identity="owner/repo::v1",
        source_snapshot={},
        content_snapshot={"title": "Other candidate"},
        assessment={},
        configuration_snapshot={},
        evidence=[{"kind": "source_claim", "excerpt": "Unrelated"}],
    )
    session.commit()

    groups = repository.cross_candidate_evidence_for_entity(entity.id)

    assert [
        (group.candidate.id, group.candidate.fingerprint, group.candidate.state) for group in groups
    ] == [
        (adopted.id, "shared:adopt", "draft"),
        (avoid.id, "shared:avoid", "superseded"),
    ]
    assert [[evidence.candidate_id for evidence in group.evidence] for group in groups] == [
        [adopted.id],
        [avoid.id],
    ]
    assert unrelated.id not in {group.candidate.id for group in groups}


def test_partial_unique_index_when_second_active_holder_inserted_then_rejects_it(session) -> None:
    _candidate(CandidateRepository(session))
    session.add(
        BacklogCandidate(
            fingerprint="target:entity:outcome",
            source_snapshot={},
            content_snapshot={},
            assessment={},
            configuration_snapshot={},
            state="accepted",
        )
    )
    try:
        session.flush()
    except IntegrityError:
        session.rollback()
    else:  # pragma: no cover - regression guard for both database dialects
        raise AssertionError("partial active-fingerprint uniqueness constraint did not fire")


def test_task_link_when_upserted_then_uses_fingerprint_scope_and_unknown_closure(session) -> None:
    candidate = _candidate(CandidateRepository(session))
    links = CandidateTaskLinkRepository(session)
    first = links.upsert_link(
        candidate_id=candidate.id,
        task_store="rumen",
        external_task_key="TASK-1",
        operation_id="operation-1",
    )
    second = links.upsert_link(
        candidate_id=candidate.id,
        task_store="rumen",
        external_task_key="TASK-1",
        operation_id="operation-2",
        closure_class="not-a-class",
    )
    assert second.id == first.id
    assert second.origin_candidate_id == candidate.id
    assert second.last_reconciled_candidate_id == candidate.id
    assert second.last_operation_id == "operation-2"
    assert second.closure_class == "unknown"
