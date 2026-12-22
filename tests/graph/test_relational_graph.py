from datetime import UTC, datetime

import pytest
from alembic import command
from sqlalchemy import select

from rumen.adapters.base import RawItem, SourceChange
from rumen.db.migrate import _config, upgrade_to_head
from rumen.models import (
    FeedItem,
    GraphObservation,
    ItemConcept,
    SkosConcept,
    SkosRelation,
    TopicEntity,
)
from rumen.storage import SqlAlchemyCurationStore

NOW = datetime(2026, 12, 13, tzinfo=UTC)
PAPER = "https://arxiv.org/abs/2612.12345v1"
REPO = "https://github.com/example/project"


def pointer(item_id, *, source="rss_atom:example", url=None, **fields):
    return FeedItem(
        id=item_id,
        source=source,
        source_id=str(item_id),
        title=f"Item {item_id}",
        url=url or f"https://example.test/{item_id}",
        published_at=NOW,
        **fields,
    )


def group(group_id):
    return TopicEntity(
        id=group_id,
        canonical_title="Unattributed group title",
        canonical_url="https://unattributed.test",
        earliest_seen=NOW,
    )


def topic(concept_id, *, status="active"):
    return SkosConcept(
        id=concept_id, pref_label=f"Topic {concept_id}", scheme="test", facet="topic", status=status
    )


def assignment(item_id, concept_id, *, item_table="feed_items"):
    return ItemConcept(
        item_table=item_table,
        item_id=item_id,
        concept_id=concept_id,
        facet="topic",
        method="review",
        confidence=0.83,
    )


def test_given_live_membership_topics_and_observations_when_read_then_explains_typed_paths(session):
    session.add_all([group(10), topic(100), topic(101)])
    session.flush()
    session.add_all(
        [
            pointer(
                1,
                source="paperpile:example",
                url=PAPER,
                author="Ada Example; Pat Example",
                topic_entity_id=10,
                match_method="canonical_url",
                match_confidence=0.97,
                source_revision_digest="rev-1",
                link_metadata={"links": [REPO], "citation_key": "Example2026"},
            ),
            pointer(2, source="github_stars", url=REPO),
            pointer(3, source="youtube_playlist:example"),
            pointer(4, url=PAPER, topic_entity_id=10),
        ]
    )
    session.flush()
    session.add_all(
        [
            assignment(1, 100),
            assignment(3, 101),
            SkosRelation(source_concept_id=100, target_concept_id=101, relation_type="broader"),
        ]
    )
    session.commit()
    store = SqlAlchemyCurationStore(session)
    result = store.related_items(1, hops=3)
    edges = result["relationships"]
    link = next(edge for edge in edges if edge["type"] == "links_to")
    assert (link["from"], link["to"]) == ("feed_item:1", "feed_item:2")
    assert link["evidence"] == [{"pointer_id": 1, "revision": "rev-1", "method": "links"}]
    assert {
        (edge["evidence"][0]["mention"], edge["evidence"][0]["role"])
        for edge in edges
        if edge["type"] == "has_byline"
    } == {("Ada Example", "author"), ("Pat Example", "author")}
    membership = next(edge for edge in edges if edge["type"] == "provenance")
    assert membership["evidence"] == [
        {"pointer_id": 1, "method": "canonical_url", "confidence": 0.97}
    ]
    assert (
        next(edge for edge in edges if edge["type"] == "about")["evidence"][0]["confidence"] == 0.83
    )
    paths = {row["id"]: [edge["type"] for edge in row["path"]] for row in result["results"]}
    assert paths == {2: ["links_to"], 3: ["about", "broader", "about"]}
    assert {row["id"] for row in store.related_items(2)["results"]} == {1, 4}
    assert "Unattributed group title" not in repr(result)


def test_given_conflicts_and_excluded_rows_when_read_then_matches_eligible_only(session):
    session.add_all([group(10), topic(100), topic(101)])
    session.flush()
    session.add_all(
        [
            pointer(
                1, topic_entity_id=10, link_metadata={"links": [REPO, "https://example.test/x"]}
            ),
            pointer(2, url=REPO),
            pointer(3, url=REPO),
            pointer(4, topic_entity_id=10),
            pointer(5),
        ]
    )
    session.flush()
    session.add_all(
        [assignment(1, 100), assignment(5, 100), assignment(10, 101, item_table="topic_entities")]
    )
    session.commit()
    store = SqlAlchemyCurationStore(session)
    control = store.related_items(1, hops=3)
    assert [row["id"] for row in control["results"]] == [5]
    assert store.related_items(99) is None
    session.add(
        pointer(
            99,
            source="bookmarks:private",
            url="https://example.test/x",
            author="Excluded byline",
            topic_entity_id=10,
            link_metadata={"links": ["https://example.test/4"]},
        )
    )
    session.flush()
    session.add_all([assignment(99, 100), assignment(99, 101)])
    session.commit()
    assert store.related_items(1, hops=3) == control
    assert store.related_items(99) is None
    assert store.related_items(3)["results"] == []
    assert (
        session.scalar(select(GraphObservation.id).where(GraphObservation.pointer_id == 99)) is None
    )


def test_given_source_changes_when_replayed_then_only_current_independent_evidence_remains(session):
    store = SqlAlchemyCurationStore(session)
    session.add(pointer(2, url=REPO))
    session.commit()

    def apply(revision, *, content=None, links=(), operation="upsert"):
        raw = RawItem(
            source="paperpile:example",
            source_id="paper",
            title="A paper",
            url=PAPER,
            published_at=NOW,
            content=content,
            metadata={"links": list(links)},
        )
        store.apply_source_changes(
            raw.source,
            [
                SourceChange(
                    operation, raw.source_id, NOW, revision, raw if operation == "upsert" else None
                )
            ],
            offset=0,
            applied=0,
            batch_size=1,
        )
        session.commit()

    def evidence():
        results = store.related_items(2)["results"]
        return results[0]["path"][0]["evidence"] if results else []

    apply("first", content=f"Repository {REPO}", links=[REPO])
    assert {row["method"] for row in evidence()} == {"links", "text"}
    apply("second", links=[REPO])
    expected = evidence()
    assert len(expected) == 1
    assert expected[0]["revision"] == "second"
    apply("second", links=[REPO])
    assert evidence() == expected
    item = session.scalar(select(FeedItem).where(FeedItem.source_id == "paper"))
    with pytest.raises(RuntimeError, match="interrupted"):
        with session.begin_nested():
            item.link_metadata = {}
            session.flush()
            raise RuntimeError("interrupted")
    assert evidence() == expected
    apply("tombstone", operation="tombstone")
    assert evidence() == []
    assert store.related_items(item.id) is None
    apply("second", links=[REPO])
    assert evidence() == expected


def test_given_reparenting_and_taxonomy_edits_when_read_then_joins_current_evidence(session):
    session.add_all([group(10), group(20), topic(100)])
    session.flush()
    session.add_all([pointer(1, url=PAPER, topic_entity_id=10), pointer(2)])
    session.flush()
    session.add_all([assignment(1, 100), assignment(2, 100)])
    session.commit()
    store = SqlAlchemyCurationStore(session)
    before = store.related_items(1)
    assert [row["id"] for row in before["results"]] == [2]
    session.get(FeedItem, 1).topic_entity_id = 20
    session.get(SkosConcept, 100).status = "deprecated"
    session.commit()
    after = store.related_items(1)
    assert after["results"] == []
    assert [edge["type"] for edge in after["relationships"]] == ["provenance"]
    assert after["relationships"][0]["to"] != before["relationships"][-1]["to"]


def test_given_pre_graph_records_when_migrated_then_backfills_only_eligible_evidence(sqlite_engine):
    with sqlite_engine.connect() as connection:
        command.upgrade(_config(connection), "0020")
    with sqlite_engine.begin() as connection:
        connection.execute(
            FeedItem.__table__.insert(),
            [
                dict(
                    id=1,
                    source="hn:example",
                    source_id="1",
                    url=REPO,
                    title="Repository discussion",
                    published_at=NOW,
                    author="Casey Example",
                ),
                dict(
                    id=2,
                    source="github_stars",
                    source_id="2",
                    url=REPO,
                    title="Repository",
                    published_at=NOW,
                    author=None,
                ),
                dict(
                    id=3,
                    source="bookmarks:private",
                    source_id="3",
                    url=REPO,
                    title="Excluded",
                    published_at=NOW,
                    author="Excluded Handle",
                ),
            ],
        )
    upgrade_to_head(sqlite_engine)
    store = SqlAlchemyCurationStore(sqlite_engine)
    result = store.related_items(1)
    assert [row["id"] for row in result["results"]] == [2]
    assert result["results"][0]["path"][0]["evidence"][0]["method"] == "url"
    assert (
        next(edge for edge in result["relationships"] if edge["type"] == "has_byline")["evidence"][
            0
        ]["role"]
        == "submitter"
    )
    assert store.related_items(3) is None
    with sqlite_engine.connect() as connection:
        assert (
            connection.scalar(select(GraphObservation.id).where(GraphObservation.pointer_id == 3))
            is None
        )
