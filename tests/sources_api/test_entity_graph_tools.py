"""Tests for get_entity and bounded neighbour traversal on Sources API and Search MCP."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import anyio
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from rumen.models import Base, FeedItem, GraphObservation, TopicEntity
from rumen.sources_api.contract import ApiError
from rumen.sources_api.matcher import Matcher
from rumen.sources_api.reads import SourcesReader
from rumen.sources_api.settings import Settings
from rumen.sources_api.stdio_search import build_search_server


def _setup():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    reader = SourcesReader(
        engine,
        Settings(
            serving_hosts=(),
            identity_header="",
            allowed_logins_file=Path(),
            short_link_hosts=("t.co",),
            neutral_x_label="x:saved",
            page_limit_max=50,
            excerpt_chars=400,
            egress_body_max_bytes=65536,
        ),
    )
    return engine, reader


def _seed_graph(engine):
    now = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)
    with Session(engine) as session:
        e1 = TopicEntity(
            id=1,
            canonical_title="<b>Vector index engine</b>",
            display_title="Vector index engine",
            canonical_url="https://example.org/vector-index",
            category="engineering",
            earliest_seen=now,
            source_count=3,
            relevance_score=0.91,
        )
        e2 = TopicEntity(
            id=2,
            canonical_title="HNSW quantization notes",
            canonical_url="https://example.org/hnsw-quantization",
            category="engineering",
            earliest_seen=now,
            source_count=1,
        )
        e3 = TopicEntity(
            id=3,
            canonical_title="Distributed compaction guide",
            canonical_url="https://example.org/compaction",
            category="engineering",
            earliest_seen=now,
            source_count=1,
        )
        e4 = TopicEntity(
            id=4,
            canonical_title="SecretOwner private note",
            canonical_url="https://example.org/private-note",
            category="engineering",
            earliest_seen=now,
            source_count=1,
        )
        session.add_all([e1, e2, e3, e4])
        session.flush()

        i1 = FeedItem(
            source="bookmarks:personal",
            source_id="7701",
            url="https://x.com/synthetic/status/7701",
            title="Saved tweet about vector index engine",
            content="Saved tweet about vector index engine",
            published_at=now,
            topic_entity_id=1,
        )
        i1_dup = FeedItem(
            source="likes:personal",
            source_id="7701",
            url="https://x.com/synthetic/status/7701",
            title="Saved tweet about vector index engine",
            content="Saved tweet about vector index engine",
            published_at=now,
            topic_entity_id=1,
        )
        i2 = FeedItem(
            source="rss:engineering",
            source_id="rss-1",
            url="https://example.org/vector-index",
            title="Vector index engine",
            content="<p>Deep dive into HNSW graphs</p>",
            published_at=now,
            topic_entity_id=1,
        )
        i3 = FeedItem(
            source="rss:engineering",
            source_id="rss-2",
            url="https://example.org/hnsw-quantization",
            title="HNSW quantization notes",
            content="Quantization tradeoffs",
            published_at=now,
            topic_entity_id=2,
        )
        i4 = FeedItem(
            source="hacker_news",
            source_id="hn-3",
            url="https://example.org/compaction",
            title="Distributed compaction guide",
            content="Compaction strategies",
            published_at=now,
            topic_entity_id=3,
        )
        i5 = FeedItem(
            source="rss:engineering",
            source_id="rss-4",
            url="https://example.org/private-note",
            title="SecretOwner private note",
            content="Contains SecretOwner identity",
            published_at=now,
            topic_entity_id=4,
        )
        session.add_all([i1, i1_dup, i2, i3, i4, i5])
        session.flush()

        session.add_all(
            [
                GraphObservation(
                    pointer_id=i2.id,
                    revision="v1",
                    kind="repo",
                    value="example/vector-db",
                    method="url",
                    observed_at=now,
                ),
                GraphObservation(
                    pointer_id=i2.id,
                    revision="v1",
                    kind="domain",
                    value="example.org",
                    method="url",
                    observed_at=now,
                ),
                GraphObservation(
                    pointer_id=i2.id,
                    revision="v1",
                    kind="handle",
                    value="SecretOwner",
                    method="author",
                    observed_at=now,
                ),
                GraphObservation(
                    pointer_id=i2.id,
                    revision="v1",
                    kind="url",
                    value="https://t.co/abc123",
                    method="link",
                    observed_at=now,
                ),
                GraphObservation(
                    pointer_id=i3.id,
                    revision="v1",
                    kind="repo",
                    value="example/vector-db",
                    method="url",
                    observed_at=now,
                ),
                GraphObservation(
                    pointer_id=i3.id,
                    revision="v1",
                    kind="domain",
                    value="example.org",
                    method="url",
                    observed_at=now,
                ),
                GraphObservation(
                    pointer_id=i4.id,
                    revision="v1",
                    kind="domain",
                    value="example.org",
                    method="url",
                    observed_at=now,
                ),
                GraphObservation(
                    pointer_id=i5.id,
                    revision="v1",
                    kind="handle",
                    value="SecretOwner",
                    method="author",
                    observed_at=now,
                ),
                GraphObservation(
                    pointer_id=i5.id,
                    revision="v1",
                    kind="repo",
                    value="example/vector-db",
                    method="url",
                    observed_at=now,
                ),
            ]
        )
        session.commit()


def test_given_entity_graph_when_get_entity_and_neighbours_called_then_scrubbed_and_ranked() -> (
    None
):
    engine, reader = _setup()
    _seed_graph(engine)
    matcher = Matcher(handles=("SecretOwner",))

    entity = reader.get_entity(matcher, 1)
    assert entity["id"] == 1
    assert entity["canonical_title"] == "Vector index engine"
    assert entity["source_count"] == 2
    assert len(entity["items"]) == 2
    assert {item["source"] for item in entity["items"]} == {"x:saved", "rss:engineering"}
    obs_pairs = {(obs["kind"], obs["value"]) for obs in entity["observations"]}
    assert {("repo", "example/vector-db"), ("domain", "example.org")}.issubset(obs_pairs)
    assert ("handle", "SecretOwner") not in obs_pairs
    assert ("url", "https://t.co/abc123") not in obs_pairs

    neighbours = reader.get_entity_neighbours(matcher, 1, limit=10)
    assert neighbours["entity_id"] == 1
    assert [n["entity_id"] for n in neighbours["neighbours"]] == [2, 3]
    assert neighbours["neighbours"][0]["shared_count"] == 2
    assert neighbours["neighbours"][1]["shared_count"] == 1

    limited = reader.get_entity_neighbours(matcher, 1, limit=1)
    assert [n["entity_id"] for n in limited["neighbours"]] == [2]

    with pytest.raises(ApiError) as exc_missing:
        reader.get_entity(matcher, 999)
    assert exc_missing.value.code == "not_found"

    with pytest.raises(ApiError) as exc_withheld:
        reader.get_entity(matcher, 4)
    assert exc_withheld.value.code == "not_found"

    async def dispatch_search(**filters):
        return reader.search_items(matcher, **filters)

    async def dispatch_entity(topic_entity_id: int):
        return reader.get_entity(matcher, topic_entity_id)

    async def dispatch_neighbours(topic_entity_id: int, limit: int | None = None):
        return reader.get_entity_neighbours(matcher, topic_entity_id, limit=limit)

    server = build_search_server(
        dispatch_search,
        get_entity_dispatch=dispatch_entity,
        get_entity_neighbours_dispatch=dispatch_neighbours,
    )
    res_entity = anyio.run(lambda: server.call_tool("get_entity", {"topic_entity_id": 1}))
    assert not res_entity.is_error
    assert json.loads(res_entity.content[0].text)["id"] == 1

    res_neighbours = anyio.run(
        lambda: server.call_tool("get_entity_neighbours", {"topic_entity_id": 1, "limit": 2})
    )
    assert not res_neighbours.is_error
    assert [n["entity_id"] for n in json.loads(res_neighbours.content[0].text)["neighbours"]] == [
        2,
        3,
    ]

    res_missing = anyio.run(lambda: server.call_tool("get_entity", {"topic_entity_id": 4}))
    assert res_missing.is_error
    assert json.loads(res_missing.content[0].text) == {"error": "not_found"}

    engine.dispose()
