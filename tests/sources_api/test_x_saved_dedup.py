"""Tests for x:saved deduplication across ingest, cleanup, and search."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from rumen.adapters.base import RawItem
from rumen.ingest import run_ingestion
from rumen.models import Base, FeedItem, MergeLog, TopicEntity
from rumen.sources_api.matcher import Matcher
from rumen.sources_api.reads import SourcesReader
from rumen.sources_api.settings import Settings
from rumen.x_dedup import (
    DEDUP_ACTION,
    DUPLICATE_STATUS,
    deduplicate_x_saved,
    restore_x_saved_duplicates,
)


class _FakeAdapter:
    def __init__(self, source: str, items: list[RawItem]) -> None:
        self._source = source
        self._items = items

    def source_name(self) -> str:
        return self._source

    def fetch_new(self, since: datetime | None) -> list[RawItem]:
        return list(self._items)


def _reader(engine) -> SourcesReader:
    return SourcesReader(
        engine,
        Settings(
            serving_hosts=(),
            identity_header="",
            allowed_logins_file=Path(),
            short_link_hosts=(),
            neutral_x_label="x:saved",
            page_limit_max=50,
            excerpt_chars=400,
            egress_body_max_bytes=65536,
        ),
    )


def _make_engine():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    return engine


def test_given_x_derived_sources_when_same_tweet_ingested_then_no_duplicate_rows_created() -> None:
    engine = _make_engine()
    published = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
    tweet_id = "1000000000000000001"

    def raw(src: str) -> RawItem:
        return RawItem(
            source=src,
            source_id=tweet_id,
            url=f"https://x.com/synthetic_author/status/{tweet_id}",
            title="Synthetic benchmark insight on local inference",
            published_at=published,
            content="Synthetic benchmark insight on local inference",
            author="synthetic_author",
        )

    with Session(engine) as session:
        run1 = run_ingestion(
            session, _FakeAdapter("bookmarks:personal", [raw("bookmarks:personal")])
        )
        run2 = run_ingestion(session, _FakeAdapter("bookmarks", [raw("bookmarks")]))
        run3 = run_ingestion(session, _FakeAdapter("likes:personal", [raw("likes:personal")]))
        run4 = run_ingestion(
            session, _FakeAdapter("bookmarks:personal", [raw("bookmarks:personal")])
        )

        assert run1.items_passed_filter == 1
        assert run2.items_passed_filter == 0
        assert run3.items_passed_filter == 0
        assert run4.items_passed_filter == 0

        rows = session.scalars(select(FeedItem).where(FeedItem.source_id == tweet_id)).all()
        assert len(rows) == 1
        assert rows[0].source == "bookmarks:personal"

    engine.dispose()


def test_given_existing_duplicate_x_rows_when_deduplicated_then_cleanup_is_logged_and_reversible() -> (
    None
):
    engine = _make_engine()
    published = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
    tweet_id = "1000000000000000002"

    with Session(engine) as session:
        entity = TopicEntity(
            canonical_title="Synthetic topic entity",
            canonical_url=f"https://x.com/synthetic_author/status/{tweet_id}",
            earliest_seen=published,
            source_count=3,
        )
        session.add(entity)
        session.flush()

        session.add_all(
            [
                FeedItem(
                    source="likes:personal",
                    source_id=tweet_id,
                    url=f"https://x.com/synthetic_author/status/{tweet_id}",
                    title="Synthetic tweet body for dedup test",
                    content="Synthetic tweet body for dedup test",
                    author="synthetic_author",
                    published_at=published,
                    topic_entity_id=entity.id,
                ),
                FeedItem(
                    source="bookmarks",
                    source_id=tweet_id,
                    url=f"https://x.com/synthetic_author/status/{tweet_id}",
                    title="Synthetic tweet body for dedup test",
                    content="Synthetic tweet body for dedup test",
                    author="synthetic_author",
                    published_at=published,
                    categories=["engineering"],
                    topic_entity_id=entity.id,
                ),
                FeedItem(
                    source="bookmarks:personal",
                    source_id=tweet_id,
                    url=f"https://x.com/synthetic_author/status/{tweet_id}",
                    title="Synthetic tweet body for dedup test",
                    content="Synthetic tweet body for dedup test",
                    author="synthetic_author",
                    published_at=published,
                    categories=["engineering"],
                    topic_entity_id=entity.id,
                ),
            ]
        )
        session.commit()

        preview = deduplicate_x_saved(session, dry_run=True)
        assert preview["duplicate_groups"] == 1
        assert preview["duplicates_marked"] == 2
        active_before = session.scalars(select(FeedItem).where(FeedItem.status == "active")).all()
        assert len(active_before) == 3

        applied = deduplicate_x_saved(session, dry_run=False)
        assert applied["duplicate_groups"] == 1
        assert applied["duplicates_marked"] == 2

        active_after = session.scalars(select(FeedItem).where(FeedItem.status == "active")).all()
        assert len(active_after) == 1
        assert active_after[0].source == "bookmarks:personal"

        dups = session.scalars(select(FeedItem).where(FeedItem.status == DUPLICATE_STATUS)).all()
        assert len(dups) == 2

        logs = session.scalars(select(MergeLog).where(MergeLog.action == DEDUP_ACTION)).all()
        assert len(logs) == 2
        assert all(log.evidence["anchor_id"] == active_after[0].id for log in logs)

        restored = restore_x_saved_duplicates(session)
        assert restored == 2
        assert len(session.scalars(select(FeedItem).where(FeedItem.status == "active")).all()) == 3

    engine.dispose()


def test_given_uncleaned_duplicate_x_rows_when_searched_then_search_returns_tweet_once() -> None:
    engine = _make_engine()
    published = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
    tweet_id = "1000000000000000001"

    with Session(engine) as session:
        session.add_all(
            [
                FeedItem(
                    source="bookmarks:personal",
                    source_id=tweet_id,
                    url=f"https://x.com/synthetic_author/status/{tweet_id}",
                    title="Synthetic duplicated tweet on retrieval",
                    content="Synthetic duplicated tweet on retrieval",
                    author="synthetic_author",
                    published_at=published,
                ),
                FeedItem(
                    source="bookmarks",
                    source_id=tweet_id,
                    url=f"https://x.com/synthetic_author/status/{tweet_id}",
                    title="Synthetic duplicated tweet on retrieval",
                    content="Synthetic duplicated tweet on retrieval",
                    author="synthetic_author",
                    published_at=published,
                ),
                FeedItem(
                    source="likes:personal",
                    source_id=tweet_id,
                    url=f"https://x.com/synthetic_author/status/{tweet_id}",
                    title="Synthetic duplicated tweet on retrieval",
                    content="Synthetic duplicated tweet on retrieval",
                    author="synthetic_author",
                    published_at=published,
                ),
                FeedItem(
                    source="bookmarks:personal",
                    source_id="2130778783867347999",
                    url="https://x.com/synthetic_author/status/2130778783867347999",
                    title="Second unique synthetic tweet on retrieval",
                    content="Second unique synthetic tweet on retrieval",
                    author="synthetic_author",
                    published_at=datetime(2026, 12, 9, 12, 0, tzinfo=UTC),
                ),
            ]
        )
        session.commit()

    reader = _reader(engine)
    matcher = Matcher()
    page = reader.search_items(matcher, q="retrieval", source="x:saved", limit=2)
    assert len(page["items"]) == 2
    assert len({item["url"] for item in page["items"]}) == 2

    sources = reader.list_sources(matcher)["sources"]
    x_source = next(row for row in sources if row["source"] == "x:saved")
    assert x_source["item_count"] == 2

    engine.dispose()
