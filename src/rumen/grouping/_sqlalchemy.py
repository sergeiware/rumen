"""SQLAlchemy persistence for grouping batches."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import ExitStack
from copy import deepcopy
from datetime import UTC, datetime, timedelta

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from rumen import grouping
from rumen.adapters import is_x_derived
from rumen.adapters.bookmarks import BOOKMARKS_SOURCE
from rumen.adapters.x_sources import LIKES_PREFIX
from rumen.db.engine import batched_write_mode
from rumen.grouping.merge import (
    _entity_items,
    _project_facet_survivorship,
    attach_item,
    recompute_entity,
)
from rumen.grouping.operations import (
    PendingGroupItem,
    PreparedGroupItem,
    ResidueDecision,
    ResidueEntity,
)
from rumen.grouping.references import repoint_entity_references
from rumen.grouping.release_streams import (
    RELEASE_KIND,
    RELEASE_SOURCES,
    STALE_PAIR_DAYS,
    is_release_source,
    release_stable_id,
)
from rumen.grouping.stable_id import AliasMap, load_alias_map
from rumen.models import (
    FeedItem,
    ItemConcept,
    MergeCandidate,
    MergeLog,
    TopicEntity,
    topic_entity_not_fully_source_deleted,
)


class SqlAlchemyGroupingOperations:
    def __init__(self, session: Session, scope: ExitStack) -> None:
        self.session = session
        self.scope = scope
        self.items: dict[int, FeedItem] = {}
        self.identity: _IdentityBatches | None = None
        self.merged_away: set[int] = set()

    def pending_group_items(self) -> list[PendingGroupItem]:
        self.items = {
            row.id: row
            for row in self.session.scalars(
                select(FeedItem)
                .where(FeedItem.status == "active", FeedItem.topic_entity_id.is_(None))
                .order_by(FeedItem.published_at.asc(), FeedItem.id.asc())
            )
        }
        if self.items:
            self.scope.enter_context(batched_write_mode(self.session))
        return [
            PendingGroupItem(
                row.id,
                row.url,
                row.title,
                row.content,
                deepcopy(row.link_metadata),
                row.source,
                row.source_id,
            )
            for row in self.items.values()
        ]

    def grouping_aliases(self) -> AliasMap:
        return load_alias_map(self.session)

    def prepare_group_items(self, prepared: Sequence[PreparedGroupItem]) -> None:
        for values in prepared:
            item = self.items[values.id]
            item.canonical_url = values.canonical_url
            item.stable_id_kind = values.stable_id_kind
            item.stable_id_value = values.stable_id_value
            if values.embedding is not None:
                item.embedding = values.embedding
        self.session.commit()

    def attach_identity_batch(self, item_ids: Sequence[int]) -> tuple[int, int]:
        if self.identity is None:
            self.identity = _IdentityBatches(self.session)
        return self.identity.attach([self.items[item_id] for item_id in item_ids])

    def separate_release_streams(self, now: datetime) -> tuple[int, int]:
        session = self.session
        resolved = self._reject_review_pairs(now)
        release_items = list(
            session.scalars(
                select(FeedItem)
                .where(
                    FeedItem.topic_entity_id.is_not(None),
                    or_(FeedItem.stable_id_kind.is_(None), FeedItem.stable_id_kind != RELEASE_KIND),
                    or_(*(FeedItem.source.like(f"{prefix}%") for prefix in RELEASE_SOURCES)),
                )
                .order_by(FeedItem.id)
            )
        )
        by_entity: dict[int, list[FeedItem]] = {}
        for item in release_items:
            by_entity.setdefault(item.topic_entity_id, []).append(item)
        split = 0
        for entity_id, releases in by_entity.items():
            entity = session.get(TopicEntity, entity_id)
            members = _entity_items(session, entity_id)
            has_other = any(not is_release_source(m.source) for m in members)
            to_split = releases if has_other else releases[1:]
            for item in releases:
                item.stable_id_kind, item.stable_id_value = release_stable_id(
                    item.source, item.source_id
                )
            for item in to_split:
                fresh = TopicEntity(
                    canonical_title=item.title,
                    canonical_url=item.canonical_url or item.url,
                    earliest_seen=item.published_at,
                    source_count=0,
                )
                session.add(fresh)
                session.flush()
                session.add(
                    MergeLog(
                        topic_entity_id=entity_id,
                        feed_item_id=item.id,
                        match_method="release_stream",
                        actor="system:release-split",
                        action="unmerge",
                        evidence={"reason": "release-stream items are one entity per release"},
                    )
                )
                item.topic_entity_id = fresh.id
                item.match_method = "release_stream"
                session.flush()
                recompute_entity(session, fresh, items=[item])
                split += 1
            if to_split:
                recompute_entity(session, entity)
            elif entity.stable_id_kind != RELEASE_KIND:
                recompute_entity(session, entity, items=members)
        session.commit()
        return split, resolved

    def _reject_review_pairs(self, now: datetime) -> int:
        session = self.session
        pending = list(
            session.scalars(select(MergeCandidate).where(MergeCandidate.status == "pending"))
        )
        if not pending:
            return 0
        entity_ids = {c.entity_a_id for c in pending} | {c.entity_b_id for c in pending}
        release_entity_ids = set(
            session.scalars(
                select(FeedItem.topic_entity_id)
                .where(
                    FeedItem.topic_entity_id.in_(entity_ids),
                    or_(*(FeedItem.source.like(f"{prefix}%") for prefix in RELEASE_SOURCES)),
                )
                .distinct()
            )
        )
        stale_before = now - timedelta(days=STALE_PAIR_DAYS)
        resolved = 0
        for candidate in pending:
            if {candidate.entity_a_id, candidate.entity_b_id} & release_entity_ids:
                why = "auto:release-version"
            elif _as_utc(candidate.created_at) <= stale_before:
                why = f"auto:stale-{STALE_PAIR_DAYS}d"
            else:
                continue
            candidate.status = "rejected"
            candidate.resolved_by = why
            candidate.resolved_at = now
            candidate.reason = (
                f"{candidate.reason or 'review'}; {why} at similarity "
                f"{candidate.similarity if candidate.similarity is not None else 'n/a'}: "
                "kept distinct (reversible; a later merge can still join them)"
            )
            resolved += 1
        return resolved

    def residue_group_entities(self, cutoff: datetime) -> list[ResidueEntity]:
        return [
            ResidueEntity(entity.id, entity.stable_id_value, entity.embedding)
            for entity in self.session.scalars(
                select(TopicEntity).where(
                    TopicEntity.stable_id_value.is_(None),
                    TopicEntity.earliest_seen >= cutoff,
                    topic_entity_not_fully_source_deleted(),
                )
            )
        ]

    def apply_residue_batch(
        self, decisions: Sequence[ResidueDecision], offset: int, batch_size: int
    ) -> tuple[int | None, int, int]:
        session = self.session
        absorbed = queued = 0
        while offset < len(decisions):
            sim, a_id, b_id, absorb = decisions[offset]
            offset += 1
            if a_id in self.merged_away or b_id in self.merged_away:
                continue
            if _is_non_duplicate(session, a_id, b_id):
                continue
            if absorb:
                keep = session.get(TopicEntity, a_id)
                drop = session.get(TopicEntity, b_id)
                for item in list(
                    session.scalars(select(FeedItem).where(FeedItem.topic_entity_id == b_id))
                ):
                    attach_item(
                        session,
                        keep,
                        item,
                        method="embedding",
                        confidence=sim,
                        evidence={"cosine": sim},
                    )
                repoint_entity_references(session, keep, drop)
                self.merged_away.add(b_id)
                session.delete(drop)
                session.flush()
                absorbed += 1
            elif absorb is False:
                lo, hi = sorted((a_id, b_id))
                candidate_exists = session.scalars(
                    select(MergeCandidate).where(
                        MergeCandidate.entity_a_id == lo, MergeCandidate.entity_b_id == hi
                    )
                ).first()
                if candidate_exists is None:
                    session.add(
                        MergeCandidate(
                            entity_a_id=lo,
                            entity_b_id=hi,
                            similarity=sim,
                            reason="embedding_band",
                            status="pending",
                        )
                    )
                    queued += 1

            if absorbed + queued >= batch_size:
                session.commit()
                return offset, absorbed, queued
        session.commit()
        return None, absorbed, queued


class _IdentityBatches:
    def __init__(self, session: Session) -> None:
        self.session = session
        self.index: dict[tuple[str, object], TopicEntity] = {}
        entities_by_id = {}
        for entity in session.scalars(
            select(TopicEntity).where(topic_entity_not_fully_source_deleted())
        ):
            entities_by_id[entity.id] = entity
            key = _entity_identity_key(entity)
            if key is not None:
                self.index[key] = entity
        for source, source_id, entity_id in session.execute(
            select(FeedItem.source, FeedItem.source_id, FeedItem.topic_entity_id)
            .where(
                FeedItem.status == "active",
                FeedItem.topic_entity_id.is_not(None),
                (FeedItem.source == BOOKMARKS_SOURCE)
                | FeedItem.source.startswith(LIKES_PREFIX)
                | FeedItem.source.startswith(f"{BOOKMARKS_SOURCE}:"),
            )
            .order_by(FeedItem.id)
        ):
            key = _tweet_key(source, source_id)
            if key is not None and entity_id in entities_by_id:
                self.index.setdefault(key, entities_by_id[entity_id])
        self.human_topic_entity_ids = set(
            session.scalars(
                select(ItemConcept.item_id).where(
                    ItemConcept.item_table == "topic_entities",
                    ItemConcept.facet == "topic",
                    ItemConcept.method.startswith("human:"),
                )
            )
        )
        self.constituents_of: dict[TopicEntity, list[FeedItem]] = {}

    def attach(self, items: Sequence[FeedItem]) -> tuple[int, int]:
        session = self.session
        pending_links: list[tuple[TopicEntity, FeedItem, str, float]] = []
        counts = {"entities_created": 0, "identity_merges": 0}
        for item in items:
            tweet_key = _tweet_key(item.source, item.source_id)
            match = self.index.get(tweet_key) if tweet_key else None
            if match is not None:
                method, confidence = "tweet_id", 1.0
            else:
                match, method, confidence = grouping._select_identity_match(
                    self.index, item.stable_id_kind, item.stable_id_value, item.canonical_url
                )
            if match is not None:
                entity = match
                constituents = self.constituents_of.get(entity)
                if constituents is None:
                    constituents = _entity_items(session, entity.id)
                    self.constituents_of[entity] = constituents
                before = _entity_identity_key(entity)
                constituents.append(item)
                counts["identity_merges"] += 1
            else:
                entity = TopicEntity(
                    canonical_title=item.title,
                    canonical_url=item.canonical_url or item.url,
                    earliest_seen=item.published_at,
                    source_count=0,
                )
                session.add(entity)
                constituents = [item]
                self.constituents_of[entity] = constituents
                before = None
                counts["entities_created"] += 1

            pending_links.append((entity, item, method, confidence))
            grouping.recompute_entity(
                session,
                entity,
                items=constituents,
                project_facets=False,
                human_topic_authoritative=entity.id in self.human_topic_entity_ids,
            )

            after = _entity_identity_key(entity)
            if tweet_key is not None:
                self.index[tweet_key] = entity
            if after != before:
                if before is not None and self.index.get(before) is entity:
                    del self.index[before]
                if after is not None:
                    self.index[after] = entity

        session.flush()
        for entity in {ent for ent, _itm, _meth, _conf in pending_links}:
            _project_facet_survivorship(session, entity, self.constituents_of[entity])
        for ent, itm, meth, conf in pending_links:
            itm.topic_entity_id = ent.id
            itm.match_method = meth
            itm.match_confidence = conf
            evidence = (
                {"stable_id_kind": itm.stable_id_kind, "stable_id_value": itm.stable_id_value}
                if meth == "stable_id"
                else {"canonical_url": itm.canonical_url}
                if meth == "canonical_url"
                else {"tweet_id": itm.source_id}
                if meth == "tweet_id"
                else None
            )
            session.add(
                MergeLog(
                    topic_entity_id=ent.id,
                    feed_item_id=itm.id,
                    match_method=meth,
                    match_confidence=conf,
                    actor="auto",
                    action="merge",
                    evidence=evidence,
                )
            )
        session.commit()

        return counts["entities_created"], counts["identity_merges"]


def _as_utc(moment: datetime) -> datetime:
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def _tweet_key(source: str, source_id: str) -> grouping._IdentityKey | None:
    if is_x_derived(source) and source_id.isascii() and source_id.isdecimal():
        return "tweet", source_id
    return None


def _entity_identity_key(entity: TopicEntity) -> grouping._IdentityKey | None:
    return grouping._identity_key(
        entity.stable_id_kind, entity.stable_id_value, entity.canonical_url
    )


def _is_non_duplicate(session: Session, a_id: int, b_id: int) -> bool:
    lo, hi = sorted((a_id, b_id))
    status = session.scalars(
        select(MergeCandidate.status).where(
            MergeCandidate.entity_a_id == lo, MergeCandidate.entity_b_id == hi
        )
    ).first()
    return status == "rejected"
