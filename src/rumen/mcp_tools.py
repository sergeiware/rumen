"""MCP tool implementations (design Stage 7 / T-09).

Pure functions the MCP *host* (outside this package) wraps as tools; kept host-agnostic so the CLI
and any surface share them. Return JSON-serializable data.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy.orm import Session

from rumen.sources_api.client import search_items as search_items
from rumen.storage import (
    CurationStore,
    FeedItemRow,
    FeedStatus,
    RatingReceipt,
    SqlAlchemyCurationStore,
)


def _feed_store(store: CurationStore | Session) -> CurationStore:
    return SqlAlchemyCurationStore(store) if isinstance(store, Session) else store


def _item_dict(item: FeedItemRow) -> dict:
    return {
        "id": item.id,
        "source": item.source,
        "title": item.title,
        "url": item.url,
        "category": item.category,
        "published_at": item.published_at.isoformat() if item.published_at else None,
        "matched_keywords": item.matched_keywords,
    }


def get_feed_digest(session: CurationStore | Session) -> dict | None:
    """Return the latest digest's structured content, or ``None`` if none exists."""
    digest = _feed_store(session).latest_digest()
    if digest is None:
        return None
    return {
        "id": digest.id,
        "period_start": digest.period_start.isoformat(),
        "period_end": digest.period_end.isoformat(),
        "content": digest.content_json,
        "markdown": digest.content_markdown,
    }


def get_feed_items(
    session: CurationStore | Session,
    *,
    view: str | None = None,
    category: str | None = None,
    source: str | None = None,
    since: datetime | None = None,
    limit: int | None = None,
) -> list[dict]:
    """Return items for a named view or ad-hoc filter (presentation-layer)."""
    page = _feed_store(session).feed_items(
        view_name=view, category=category, source=source, since=since, limit=limit
    )
    return [_item_dict(item) for item in page.items]


def get_feed_status(session: CurationStore | Session) -> FeedStatus:
    """Return recent ingestion and maintenance runs, plus stale saved-view filters."""
    return _feed_store(session).feed_status()


def rate_feed_entity(
    session: CurationStore | Session, entity_id: int, rating: int
) -> RatingReceipt:
    """Record a ``-1/0/1`` rating on a topic entity (feeds the D-2 profile update)."""
    return _feed_store(session).rate_feed_entity(entity_id, rating)


def correct_item_classification(
    session: CurationStore | Session,
    *,
    item_table: str,
    item_id: int,
    facet: str,
    corrected_concept_ids: list[int],
    actor: str,
    rationale: str,
    classifier_context: dict | None = None,
    out_of_scope: frozenset[str] = frozenset(),
    route: str | None = None,
) -> dict:
    """Accept one complete human item/facet review from the MCP surface."""
    return dict(
        _feed_store(session).record_classification_review(
            item_table=item_table,
            item_id=item_id,
            facet=facet,
            corrected_concept_ids=corrected_concept_ids,
            actor=actor,
            rationale=rationale,
            source="mcp",
            classifier_context=classifier_context,
            out_of_scope=out_of_scope,
            route=route,
        )
    )
