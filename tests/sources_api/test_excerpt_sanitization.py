"""Tests for HTML sanitization, word-boundary truncation, and payload trimming."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path

import anyio
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from rumen.models import Base, FeedItem
from rumen.sources_api.matcher import Matcher
from rumen.sources_api.reads import SourcesReader
from rumen.sources_api.settings import Settings
from rumen.sources_api.stdio_search import build_search_server


def _setup(excerpt_chars: int = 80):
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
            excerpt_chars=excerpt_chars,
            egress_body_max_bytes=65536,
        ),
    )
    return engine, reader


def test_given_github_release_html_when_searched_then_excerpt_has_no_tags_and_word_boundary() -> (
    None
):
    engine, reader = _setup(excerpt_chars=65)
    raw_html = (
        '<div class="markdown-body">'
        '<svg class="octicon octicon-link" viewBox="0 0 16 16"><path d="M1 2"></path></svg>'
        "<h2>Release v2.4.0</h2>"
        '<p>Improved <a data-hovercard-type="pull_request" href="https://example.org/pr/1">'
        "streaming parser</a> reliability and reduced memory footprint across workers.</p>"
        '<span class="truncated-unclosed'
    )
    with Session(engine) as session:
        session.add(
            FeedItem(
                source="github_releases:example/repo",
                source_id="rel-2.4.0",
                url="https://github.com/example/repo/releases/tag/v2.4.0",
                title="v2.4.0 Release",
                content=raw_html,
                published_at=datetime(2026, 12, 12, 10, 0, tzinfo=UTC),
            )
        )
        session.commit()

    async def dispatch(**filters):
        return reader.search_items(Matcher(), **filters)

    server = build_search_server(dispatch)
    result = anyio.run(lambda: server.call_tool("search", {"q": "parser"}))
    assert not result.is_error
    payload = json.loads(result.content[0].text)
    assert len(payload["items"]) == 1
    item = payload["items"][0]
    excerpt = item["excerpt"]
    assert excerpt is not None
    assert "<" not in excerpt and ">" not in excerpt
    assert "octicon" not in excerpt and "hovercard" not in excerpt
    assert "Release v2.4.0" in excerpt
    assert "streaming parser" in excerpt
    assert len(excerpt) <= 65
    expected_full = (
        "Release v2.4.0 Improved streaming parser reliability and reduced memory footprint "
        "across workers."
    )
    assert expected_full.startswith(excerpt)
    assert len(excerpt) == len(expected_full) or expected_full[len(excerpt)] == " "
    assert "tags" not in item
    assert "matched_keywords" not in item
    engine.dispose()


def test_given_x_saved_tweets_when_searched_then_title_is_first_line_and_not_duplicated() -> None:
    engine, reader = _setup(excerpt_chars=400)
    long_tweet = (
        "First line announcing a new open-source query planner with dramatic speedups on columnar "
        "scans and zero-copy pipelines across nodes\n"
        "Second line with benchmark numbers and architecture details for distributed workers."
    )
    short_tweet = "Short single-line synthetic tweet about indexing."
    with Session(engine) as session:
        session.add_all(
            [
                FeedItem(
                    source="bookmarks:personal",
                    source_id="9001",
                    url="https://x.com/synthetic/status/9001",
                    title=long_tweet,
                    content=long_tweet,
                    author="synthetic",
                    published_at=datetime(2026, 12, 12, 12, 0, tzinfo=UTC),
                ),
                FeedItem(
                    source="bookmarks:personal",
                    source_id="9002",
                    url="https://x.com/synthetic/status/9002",
                    title=short_tweet,
                    content=short_tweet,
                    author="synthetic",
                    published_at=datetime(2026, 12, 12, 11, 0, tzinfo=UTC),
                    tags=["databases"],
                    matched_keywords=["indexing"],
                ),
            ]
        )
        session.commit()

    page = reader.search_items(Matcher(), source="x:saved")
    by_url = {item["url"]: item for item in page["items"]}

    long_item = by_url["https://x.com/synthetic/status/9001"]
    assert len(long_item["title"]) <= 110
    assert "Second line" not in long_item["title"]
    assert "Second line with benchmark numbers" in (long_item["excerpt"] or "")
    assert long_item["title"] != long_item["excerpt"]
    assert re.search(r"<[^>]+>", long_item["excerpt"] or "") is None
    assert "tags" not in long_item
    assert "matched_keywords" not in long_item

    short_item = by_url["https://x.com/synthetic/status/9002"]
    assert short_item["title"] == short_tweet
    assert short_item["excerpt"] is None
    assert short_item["tags"] == ["databases"]
    assert short_item["matched_keywords"] == ["indexing"]

    engine.dispose()
