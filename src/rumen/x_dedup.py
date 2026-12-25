"""Reversible, logged deduplication of X-derived (x:saved) feed items."""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Sequence

from sqlalchemy import and_, or_, select
from sqlalchemy.orm import Session

from rumen.adapters.bookmarks import BOOKMARKS_SOURCE
from rumen.adapters.x_sources import LIKES_PREFIX, is_likes_source
from rumen.models import FeedItem, MergeLog

logger = logging.getLogger(__name__)

DEDUP_ACTION = "x_saved_dedup"
DUPLICATE_STATUS = "duplicate"


def x_derived_source_clause():
    """Return a SQLAlchemy predicate matching all X-derived feed item sources."""
    return or_(
        FeedItem.source.like(f"{LIKES_PREFIX}%"),
        FeedItem.source == BOOKMARKS_SOURCE,
        FeedItem.source.like(f"{BOOKMARKS_SOURCE}:%"),
    )


def _source_rank(source: str) -> int:
    if source == f"{BOOKMARKS_SOURCE}:personal":
        return 0
    if source.startswith(f"{BOOKMARKS_SOURCE}:"):
        return 1
    if source == BOOKMARKS_SOURCE:
        return 2
    if is_likes_source(source):
        return 3
    return 4


def _anchor_sort_key(item: FeedItem) -> tuple[int, int, int]:
    has_rich_metadata = 0 if (item.categories or item.domains or item.link_metadata) else 1
    return (has_rich_metadata, _source_rank(item.source), item.id)


def deduplicate_x_saved(
    session: Session,
    *,
    dry_run: bool = False,
    actor: str = "system:x_saved_dedup",
) -> dict:
    """Mark duplicate active X-derived rows as ``duplicate`` while preserving all row data.

    Anchor selection keeps the richest X-derived row (preferring ``bookmarks:personal`` over
    ``bookmarks`` over any ``likes:<name>``, then lowest ``id``). Every demoted row is logged in
    ``merge_log`` when linked to a ``topic_entity_id`` and returned in ``entries`` so the
    operation is auditable and reversible via :func:`restore_x_saved_duplicates`.
    """
    rows = session.scalars(
        select(FeedItem)
        .where(
            FeedItem.status == "active",
            FeedItem.source_deleted_at.is_(None),
            x_derived_source_clause(),
        )
        .order_by(FeedItem.id.asc())
    ).all()

    by_tweet_id: dict[str, list[FeedItem]] = defaultdict(list)
    for row in rows:
        key = row.source_id.strip() if row.source_id else row.url
        by_tweet_id[key].append(row)

    entries: list[dict] = []
    duplicate_groups = 0
    for key, group in sorted(by_tweet_id.items()):
        if len(group) < 2:
            continue
        duplicate_groups += 1
        ordered = sorted(group, key=_anchor_sort_key)
        anchor = ordered[0]
        for dup in ordered[1:]:
            entry = {
                "duplicate_id": dup.id,
                "anchor_id": anchor.id,
                "source": dup.source,
                "anchor_source": anchor.source,
                "source_id": key,
                "topic_entity_id": dup.topic_entity_id,
                "previous_status": dup.status,
            }
            entries.append(entry)
            if not dry_run:
                dup.status = DUPLICATE_STATUS
                if dup.topic_entity_id is not None:
                    session.add(
                        MergeLog(
                            topic_entity_id=dup.topic_entity_id,
                            feed_item_id=dup.id,
                            match_method=DEDUP_ACTION,
                            match_confidence=1.0,
                            actor=actor,
                            action=DEDUP_ACTION,
                            evidence={
                                "anchor_id": anchor.id,
                                "anchor_source": anchor.source,
                                "source": dup.source,
                                "source_id": key,
                                "previous_status": entry["previous_status"],
                            },
                        )
                    )

    if not dry_run and entries:
        session.commit()

    logger.info(
        "x_saved_dedup dry_run=%s duplicate_groups=%d duplicates_marked=%d",
        dry_run,
        duplicate_groups,
        len(entries),
    )
    return {
        "dry_run": dry_run,
        "duplicate_groups": duplicate_groups,
        "duplicates_marked": len(entries),
        "entries": entries,
    }


def restore_x_saved_duplicates(
    session: Session,
    *,
    duplicate_ids: Sequence[int] | None = None,
) -> int:
    """Restore rows previously marked ``duplicate`` by :func:`deduplicate_x_saved` to ``active``."""
    conditions = [
        FeedItem.status == DUPLICATE_STATUS,
        x_derived_source_clause(),
    ]
    if duplicate_ids is not None:
        ids = list(duplicate_ids)
        if not ids:
            return 0
        conditions.append(FeedItem.id.in_(ids))
    rows = session.scalars(select(FeedItem).where(and_(*conditions))).all()
    for row in rows:
        row.status = "active"
    if rows:
        session.commit()
    logger.info("x_saved_dedup_restore restored=%d", len(rows))
    return len(rows)
