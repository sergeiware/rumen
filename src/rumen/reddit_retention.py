"""Retention and termination for OAuth Reddit content."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime, timedelta

from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

from rumen.adapters.reddit_subreddits import RedditGateway, RedditSubredditSettings
from rumen.grouping.merge import recompute_entity
from rumen.grouping.references import topic_entity_reference_columns
from rumen.models import (
    BacklogCandidate,
    BacklogCandidateDisposition,
    BacklogCandidateEvidence,
    Base,
    ClassificationCorrection,
    Digest,
    DigestEntity,
    DroppedItem,
    FeedItem,
    ItemConcept,
    SourceMaintenanceRun,
    TopicEntity,
)
from rumen.source_maintenance import MaintenanceOperations
from rumen.storage import SqlAlchemyCurationStore

PURGE_REFERENCE_POLICIES = {
    ("feed_items", "topic_entity_id"): "recompute",
    ("merge_log", "feed_item_id"): "delete",
    ("merge_log", "topic_entity_id"): "delete",
    ("feed_feedback", "topic_entity_id"): "delete_orphan",
    ("digest_entities", "topic_entity_id"): "digests",
    ("digest_entities", "digest_id"): "delete",
    ("merge_candidates", "entity_a_id"): "delete",
    ("merge_candidates", "entity_b_id"): "delete",
    ("backlog_mapping_reviews", "topic_entity_id"): "delete",
    ("backlog_candidates", "topic_entity_id"): "candidates",
    ("backlog_candidates", "digest_id"): "candidates",
    ("backlog_candidate_evidence", "feed_item_id"): "candidates",
    ("backlog_candidate_evidence", "candidate_id"): "delete",
    ("backlog_task_matches", "candidate_id"): "delete",
    ("backlog_candidate_recommendations", "candidate_id"): "delete",
    ("backlog_candidate_dispositions", "target_candidate_id"): "delete",
    ("backlog_candidate_task_links", "origin_candidate_id"): "delete",
    ("backlog_candidate_task_links", "last_reconciled_candidate_id"): "delete",
    ("backlog_candidate_promotions", "candidate_id"): "delete",
    ("backlog_candidates", "superseded_by_candidate_id"): "null",
    ("backlog_candidates", "merge_target_candidate_id"): "null",
    ("youtube_video_states", "feed_item_id"): "delete",
    ("youtube_video_states", "transcript_feed_item_id"): "null",
    ("graph_observations", "pointer_id"): "delete",
    ("classification_corrections", "supersedes"): "null",
}


def _purge_reference_columns():
    columns = topic_entity_reference_columns()
    columns.update(
        {
            (table.name, fk.parent.name): fk.parent
            for table in Base.metadata.tables.values()
            for fk in table.foreign_keys
            if fk.column.table
            in {
                FeedItem.__table__,
                BacklogCandidate.__table__,
                Digest.__table__,
                ClassificationCorrection.__table__,
            }
        }
    )
    if columns.keys() != PURGE_REFERENCE_POLICIES.keys():
        raise ValueError("Foreign key references need a Reddit purge policy")
    return columns


def _purge_references(session, columns, target, ids, *, orphan_ids=()):
    models = {mapper.local_table: mapper.class_ for mapper in Base.registry.mappers}
    for key, column in columns.items():
        if not any(fk.column.table is target for fk in column.foreign_keys):
            continue
        policy = PURGE_REFERENCE_POLICIES[key]
        model = models[column.table]
        if policy == "delete":
            session.execute(delete(model).where(column.in_(ids)))
        elif policy == "null":
            session.execute(update(model).where(column.in_(ids)).values({column.name: None}))
        elif policy == "delete_orphan":
            session.execute(delete(model).where(column.in_(orphan_ids)))


def _purge_candidates(session, columns, item_ids, entity_ids, digest_ids):
    fingerprints = set(
        session.scalars(
            select(BacklogCandidate.fingerprint).where(
                BacklogCandidate.topic_entity_id.in_(entity_ids)
                | BacklogCandidate.digest_id.in_(digest_ids)
                | BacklogCandidate.id.in_(
                    select(BacklogCandidateEvidence.candidate_id).where(
                        BacklogCandidateEvidence.feed_item_id.in_(item_ids)
                    )
                )
            )
        )
    )
    if not fingerprints:
        return
    candidate_ids = set(
        session.scalars(
            select(BacklogCandidate.id).where(BacklogCandidate.fingerprint.in_(fingerprints))
        )
    )
    snapshot_keys = {str(candidate_id) for candidate_id in candidate_ids}
    history_fingerprints = set(fingerprints)
    for frame in session.scalars(select(BacklogCandidateDisposition)):
        if (
            frame.target_candidate_id in candidate_ids
            or candidate_ids.intersection(frame.affected_candidate_ids)
            or snapshot_keys.intersection(frame.preimage)
            or snapshot_keys.intersection(frame.postimage)
        ):
            history_fingerprints.add(frame.fingerprint)
    session.execute(
        delete(BacklogCandidateDisposition).where(
            BacklogCandidateDisposition.fingerprint.in_(history_fingerprints)
        )
    )
    _purge_references(session, columns, BacklogCandidate.__table__, candidate_ids)
    session.execute(delete(BacklogCandidate).where(BacklogCandidate.id.in_(candidate_ids)))


def _purge_classifications(session, columns, item_table, ids, *, concepts=True):
    correction_ids = list(
        session.scalars(
            select(ClassificationCorrection.id).where(
                ClassificationCorrection.item_table == item_table,
                ClassificationCorrection.item_id.in_(ids),
            )
        )
    )
    _purge_references(session, columns, ClassificationCorrection.__table__, correction_ids)
    session.execute(
        delete(ClassificationCorrection).where(ClassificationCorrection.id.in_(correction_ids))
    )
    if concepts:
        session.execute(
            delete(ItemConcept).where(
                ItemConcept.item_table == item_table, ItemConcept.item_id.in_(ids)
            )
        )


def _now() -> datetime:
    return datetime.now(UTC)


def _removed(obj: object) -> bool:
    if getattr(obj, "author", object()) is None:
        body = getattr(obj, "body", getattr(obj, "selftext", None))
        return body in {"[deleted]", "[removed]", None}
    return getattr(obj, "body", getattr(obj, "selftext", "")) in {"[deleted]", "[removed]"}


class RedditRetentionMaintainer:
    def __init__(self, settings: RedditSubredditSettings, gateway: RedditGateway) -> None:
        self.settings = settings
        self.gateway = gateway

    def source_name(self) -> str:
        return f"reddit:{self.settings.profile}"

    def maintain(self, session: Session) -> SourceMaintenanceRun:
        store = SqlAlchemyCurationStore(session)
        self.maintain_source(store)
        return store.legacy_maintenance_run()

    def maintain_source(self, store: MaintenanceOperations) -> str:
        source = self.source_name()
        run_id = store.start_source_maintenance(source, _now())
        reasons: Counter[str] = Counter()
        expired = 0
        try:
            expired = store.purge_expired_reddit(
                source, _now() - timedelta(hours=self.settings.retention_hours)
            )
            reasons["expired"] += expired
            retained = store.reddit_revalidation_ids(source)
            response = [
                obj
                for start in range(0, len(retained), 100)
                for obj in self.gateway.revalidate(
                    [source_id for _, source_id in retained[start : start + 100]]
                )
            ]
            returned = {getattr(obj, "name", None): obj for obj in response}
            removed = [
                (item_id, source_id)
                for item_id, source_id in retained
                if source_id not in returned or _removed(returned[source_id])
            ]
            reasons["missing"] += sum(source_id not in returned for _, source_id in removed)
            reasons["removed"] += sum(source_id in returned for _, source_id in removed)
            store.finish_reddit_maintenance(
                run_id,
                [item_id for item_id, _ in removed],
                len(retained),
                expired,
                dict(reasons),
                _now(),
            )
        except Exception:
            if not store.fail_reddit_maintenance(run_id, expired, dict(reasons), _now()):
                raise
            return "failed"
        return "completed"

    def terminate(self, session: Session) -> int:
        return SqlAlchemyCurationStore(session).terminate_reddit_source(self.source_name())


def _purge_items(session: Session, items: list[FeedItem]) -> None:
    if not items:
        return
    columns = _purge_reference_columns()
    item_ids = [item.id for item in items]
    entity_ids = {item.topic_entity_id for item in items if item.topic_entity_id is not None}
    surviving_entities = set(
        session.scalars(
            select(FeedItem.topic_entity_id).where(
                FeedItem.topic_entity_id.in_(entity_ids), FeedItem.id.not_in(item_ids)
            )
        )
    )
    orphan_ids = entity_ids - surviving_entities
    digest_ids = (
        session.scalars(
            select(DigestEntity.digest_id).where(DigestEntity.topic_entity_id.in_(entity_ids))
        ).all()
        if entity_ids
        else []
    )
    _purge_candidates(session, columns, item_ids, entity_ids, digest_ids)
    _purge_classifications(session, columns, "feed_items", item_ids)
    _purge_classifications(session, columns, "topic_entities", entity_ids, concepts=False)
    session.execute(
        delete(ItemConcept).where(
            ItemConcept.item_table == "topic_entities", ItemConcept.item_id.in_(orphan_ids)
        )
    )
    _purge_references(session, columns, FeedItem.__table__, item_ids)
    _purge_references(session, columns, TopicEntity.__table__, entity_ids, orphan_ids=orphan_ids)
    if digest_ids:
        _purge_references(session, columns, Digest.__table__, digest_ids)
        session.execute(delete(Digest).where(Digest.id.in_(digest_ids)))
    session.execute(
        delete(DroppedItem).where(
            DroppedItem.source == items[0].source,
            DroppedItem.source_id.in_([item.source_id for item in items]),
        )
    )
    session.execute(delete(FeedItem).where(FeedItem.id.in_(item_ids)))
    session.flush()
    for entity_id in entity_ids:
        entity = session.get(TopicEntity, entity_id)
        survivors = list(
            session.scalars(select(FeedItem).where(FeedItem.topic_entity_id == entity_id))
        )
        if survivors:
            entity.display_title = None
            recompute_entity(session, entity, items=survivors)
            entity.rank_position = None
            continue
        session.delete(entity)
