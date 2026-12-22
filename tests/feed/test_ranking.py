"""T-11: relevance ranking — cosine + MMR + time-decay + exploration (design D-2)."""

from __future__ import annotations

import importlib
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from sqlalchemy import create_engine

from rumen.embeddings import EMBEDDING_DIM, encode_embedding
from rumen.models import FeedItem, TopicEntity
from rumen.ranking.interest_profile import InterestProfile
from rumen.ranking.rank import (
    FAST_HALF_LIFE,
    MEDIUM_HALF_LIFE,
    SLOW_HALF_LIFE,
    RankInput,
    rank,
    rank_topic_entities,
)
from rumen.storage import SqlAlchemyCurationStore

_NOW = datetime(2026, 7, 16, tzinfo=UTC)

rank_module = importlib.import_module("rumen.ranking.rank")


def _unit(i: int) -> np.ndarray:
    v = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    v[i] = 1.0
    return v


def _rank_by_id(results):
    return {r.entity_id: r for r in results}


def test_near_centroid_ranks_above_far() -> None:
    profile = InterestProfile(_unit(0))
    inputs = [
        RankInput(1, _unit(0), _NOW, MEDIUM_HALF_LIFE),
        RankInput(2, _unit(5), _NOW, MEDIUM_HALF_LIFE),
    ]
    results = rank(inputs, profile, now=_NOW, exploration_fraction=0.0)
    ranks = _rank_by_id(results)
    assert ranks[1].rank < ranks[2].rank


def test_mmr_demotes_near_duplicate_below_a_diverse_item() -> None:
    profile = InterestProfile.seed_from([_unit(0), _unit(1)])
    inputs = [
        RankInput(1, _unit(0), _NOW, MEDIUM_HALF_LIFE),
        RankInput(2, _unit(0), _NOW, MEDIUM_HALF_LIFE),
        RankInput(3, _unit(1), _NOW, MEDIUM_HALF_LIFE),
    ]
    results = rank(inputs, profile, now=_NOW, lambda_mmr=0.5, exploration_fraction=0.0)
    ranks = _rank_by_id(results)
    assert ranks[3].rank < ranks[2].rank


def test_time_decay_favours_the_more_recent_of_equal_relevance() -> None:
    profile = InterestProfile(_unit(0))
    inputs = [
        RankInput(1, _unit(0), _NOW, MEDIUM_HALF_LIFE),
        RankInput(2, _unit(0), _NOW - timedelta(days=30), MEDIUM_HALF_LIFE),
    ]
    results = rank(inputs, profile, now=_NOW, exploration_fraction=0.0)
    ranks = _rank_by_id(results)
    assert ranks[1].rank < ranks[2].rank
    assert ranks[1].score > ranks[2].score


def test_time_decay_is_per_source_class() -> None:
    profile = InterestProfile(_unit(0))
    age = _NOW - timedelta(days=14)
    inputs = [
        RankInput(1, _unit(0), age, FAST_HALF_LIFE),
        RankInput(2, _unit(0), age, SLOW_HALF_LIFE),
    ]
    results = rank(inputs, profile, now=_NOW, exploration_fraction=0.0)
    ranks = _rank_by_id(results)
    assert ranks[2].score > ranks[1].score
    assert ranks[2].rank < ranks[1].rank


def test_exploration_quota_reserves_at_least_one_slot() -> None:
    profile = InterestProfile(_unit(0))
    inputs = [RankInput(i, _unit(0), _NOW, MEDIUM_HALF_LIFE) for i in range(1, 6)]
    results = rank(inputs, profile, now=_NOW, exploration_fraction=0.2, page_size=5)
    assert any(r.is_exploration for r in results)


def test_mmr_selection_returns_full_permutation_at_scale() -> None:
    profile = InterestProfile(_unit(0))
    n = 250
    inputs = [
        RankInput(i, _unit(i % EMBEDDING_DIM), _NOW, MEDIUM_HALF_LIFE) for i in range(1, n + 1)
    ]
    results = rank(inputs, profile, now=_NOW, exploration_fraction=0.0)
    ids = [r.entity_id for r in results]
    assert sorted(ids) == list(range(1, n + 1))
    assert [r.rank for r in results] == list(range(n))


def test_no_embedding_entity_sinks_to_tail_not_dropped() -> None:
    profile = InterestProfile(_unit(0))
    inputs = [
        RankInput(1, _unit(0), _NOW, MEDIUM_HALF_LIFE),
        RankInput(2, None, _NOW, MEDIUM_HALF_LIFE),
    ]
    results = rank(inputs, profile, now=_NOW, exploration_fraction=0.0)
    ids = [r.entity_id for r in results]
    assert 2 in ids
    assert ids[-1] == 2


def test_rank_topic_entities_persists_ranked_entity_values(session) -> None:
    entities = [
        TopicEntity(
            canonical_title=f"Entity {i}",
            canonical_url=f"https://example.com/{i}",
            earliest_seen=_NOW,
            source_count=1,
            embedding=encode_embedding(vector),
        )
        for i, vector in enumerate([_unit(0), _unit(0), _unit(1)], start=1)
    ]
    session.add_all(entities)
    session.commit()

    ranked = rank_topic_entities(
        session,
        InterestProfile.seed_from([_unit(0), _unit(1)]),
        now=_NOW,
        exploration_fraction=0.34,
    )
    session.expire_all()

    for result in ranked:
        stored = session.get(TopicEntity, result.entity_id)
        assert stored is not None
        assert stored.rank_position == result.rank
        assert stored.is_exploration == int(result.is_exploration)
        assert stored.relevance_score == pytest.approx(result.score)


def test_rank_topic_entities_holds_no_open_transaction_during_the_compute(
    session, monkeypatch
) -> None:
    """The MMR compute can run for minutes, and the Postgres role closes any connection that sits
    idle inside a transaction for 5 minutes. The read transaction must end before it starts."""
    session.add_all(
        TopicEntity(
            canonical_title=f"Entity {i}",
            canonical_url=f"https://example.com/{i}",
            earliest_seen=_NOW,
            source_count=1,
            embedding=encode_embedding(_unit(i % 2)),
        )
        for i in range(1, 4)
    )
    session.commit()
    open_during_compute: list[bool] = []
    real_rank = rank_module.rank

    def spying_rank(*args, **kwargs):
        open_during_compute.append(session.in_transaction())
        return real_rank(*args, **kwargs)

    monkeypatch.setattr(rank_module, "rank", spying_rank)

    ranked = rank_topic_entities(session, InterestProfile.seed_from([_unit(0), _unit(1)]), now=_NOW)

    assert open_during_compute == [False]
    session.expire_all()
    stored = session.get(TopicEntity, ranked[0].entity_id)
    assert stored is not None
    assert stored.rank_position == ranked[0].rank


@pytest.mark.parametrize("mode", ["vector", "literal"])
def test_given_eligible_corpus_when_recalled_then_typed_exact_hits_match(session, mode) -> None:
    session.add_all(
        [
            TopicEntity(
                id=entity_id,
                canonical_title="Topic",
                canonical_url="https://example.test",
                earliest_seen=_NOW,
                embedding=encode_embedding(vector) if vector is not None else None,
            )
            for entity_id, vector in [
                (1, _unit(0)),
                (2, _unit(0)),
                (3, _unit(0)),
                (4, _unit(0) + _unit(1)),
                (5, _unit(1)),
                (6, None),
                (7, _unit(0)),
            ]
        ]
    )
    session.flush()
    session.add_all(
        FeedItem(
            id=item_id,
            source=source,
            source_id=str(item_id),
            title=title,
            content=content,
            url="https://example.test/100%_match",
            published_at=_NOW,
            topic_entity_id=3 if item_id == 3 else None,
            source_deleted_at=_NOW if item_id == 3 else None,
        )
        for item_id, source, title, content in [
            (1, "wanted", "100%_Match", None),
            (2, "wanted", "Other", "About 100%_match"),
            (3, "other", "100%_match", None),
            (4, "wanted", "100XXmatch", None),
            (5, "wanted", "Other", None),
            (8, "other", "100%_match", None),
        ]
    )
    session.commit()
    store = SqlAlchemyCurationStore(session)

    if mode == "vector":
        hits = store.recall_vector(_unit(0), eligible_ids=[1, 2, 3, 4, 5, 6], limit=10)
        assert [hit.entity_id for hit in hits] == [1, 2, 4]
        assert [hit.score for hit in hits] == pytest.approx([1.0, 1.0, 2**-0.5])
    else:
        assert store.recall_text("100%_match", source="wanted", limit=10) == [2, 1]


def test_given_wrong_dimension_when_recalled_then_request_is_rejected() -> None:
    engine = create_engine("sqlite://")
    with pytest.raises(ValueError, match="384"):
        SqlAlchemyCurationStore(engine).recall_vector([1.0], limit=10)
