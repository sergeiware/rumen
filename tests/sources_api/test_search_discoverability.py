"""Tests for source discoverability, prefix/alias filters, hints, and BM25 relevance."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from rumen.models import Base, FeedItem
from rumen.sources_api.contract import ApiError
from rumen.sources_api.matcher import Matcher
from rumen.sources_api.reads import SourcesReader
from rumen.sources_api.settings import Settings


def _setup():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    reader = SourcesReader(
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
    return engine, reader


def test_given_multiple_sources_when_filtered_by_prefix_or_alias_then_matches_and_unknown_hints() -> (
    None
):
    engine, reader = _setup()
    with Session(engine) as session:
        session.add_all(
            [
                FeedItem(
                    source="github_releases:org/alpha",
                    source_id="rel-1",
                    url="https://github.com/org/alpha/releases/tag/v1",
                    title="Alpha v1",
                    content="Alpha release notes",
                    published_at=datetime(2026, 12, 12, 10, 0, tzinfo=UTC),
                ),
                FeedItem(
                    source="github_releases:org/beta",
                    source_id="rel-2",
                    url="https://github.com/org/beta/releases/tag/v2",
                    title="Beta v2",
                    content="Beta release notes",
                    published_at=datetime(2026, 12, 12, 9, 0, tzinfo=UTC),
                ),
                FeedItem(
                    source="bookmarks:personal",
                    source_id="5551",
                    url="https://x.com/synthetic/status/5551",
                    title="Saved X note about compaction",
                    content="Saved X note about compaction",
                    published_at=datetime(2026, 12, 12, 8, 0, tzinfo=UTC),
                ),
                FeedItem(
                    source="hacker_news",
                    source_id="hn-1",
                    url="https://news.ycombinator.com/item?id=1",
                    title="HN thread",
                    content="Discussion",
                    published_at=datetime(2026, 12, 12, 7, 0, tzinfo=UTC),
                ),
            ]
        )
        session.commit()

    matcher = Matcher()
    gh_page = reader.search_items(matcher, source="github_releases:*")
    assert {item["source"] for item in gh_page["items"]} == {
        "github_releases:org/alpha",
        "github_releases:org/beta",
    }
    assert "hint" not in gh_page

    tw_page = reader.search_items(matcher, source="twitter")
    assert len(tw_page["items"]) == 1
    assert tw_page["items"][0]["source"] == "x:saved"

    x_prefix = reader.search_items(matcher, source="x:*")
    assert len(x_prefix["items"]) == 1
    assert x_prefix["items"][0]["source"] == "x:saved"

    raw_x = reader.search_items(matcher, source="bookmarks:*")
    assert raw_x["items"] == []
    assert "list_sources" in raw_x["hint"]
    assert "bookmarks" not in raw_x["hint"].replace("bookmarks:*", "")

    unknown = reader.search_items(matcher, source="nonexistent_source")
    assert unknown["items"] == []
    assert "list_sources" in unknown["hint"]
    assert "github_releases:*" in unknown["hint"]

    engine.dispose()


def test_given_boilerplate_and_substantive_items_when_sort_relevance_then_bm25_ranks_substantive_first() -> (
    None
):
    engine, reader = _setup()
    boilerplate = (
        "Pull request checklist: verify unit tests, lint, docs, changelog, migration, "
        "security review, rollout plan, monitoring, rollback procedure, and vector search "
        "smoke check before merging this routine dependency bump for packaging tooling."
    )
    with Session(engine) as session:
        session.add_all(
            [
                FeedItem(
                    source="github_releases:org/noisy",
                    source_id="pr-1",
                    url="https://github.com/org/noisy/releases/tag/v1",
                    title="Routine dependency bump",
                    content=boilerplate,
                    published_at=datetime(2026, 12, 13, 12, 0, tzinfo=UTC),
                ),
                FeedItem(
                    source="rss:engineering",
                    source_id="post-1",
                    url="https://example.org/vector-search-hnsw",
                    title="Vector search quantization and HNSW recall benchmarks",
                    content=(
                        "Deep dive on vector search indexing, scalar quantization, and hybrid "
                        "vector search latency across 10M embeddings."
                    ),
                    published_at=datetime(2026, 12, 10, 12, 0, tzinfo=UTC),
                ),
            ]
        )
        session.commit()

    matcher = Matcher()
    newest = reader.search_items(matcher, q="vector search", sort="newest")
    assert newest["items"][0]["source"] == "github_releases:org/noisy"

    relevant = reader.search_items(matcher, q="vector search", sort="relevance")
    assert relevant["items"][0]["source"] == "rss:engineering"
    assert relevant["items"][1]["source"] == "github_releases:org/noisy"

    page1 = reader.search_items(matcher, q="vector search", sort="relevance", limit=1)
    assert len(page1["items"]) == 1
    assert page1["items"][0]["source"] == "rss:engineering"
    assert page1["next_cursor"] is not None

    page2 = reader.search_items(
        matcher, q="vector search", sort="relevance", limit=1, cursor=page1["next_cursor"]
    )
    assert len(page2["items"]) == 1
    assert page2["items"][0]["source"] == "github_releases:org/noisy"
    assert page2["next_cursor"] is None

    with pytest.raises(ApiError) as exc_info:
        reader.search_items(matcher, q="vector", sort="invalid")
    assert exc_info.value.code == "bad_request"

    engine.dispose()
