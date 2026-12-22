from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from rumen.cli import main
from rumen.db.migrate import upgrade_to_head
from rumen.models import FeedItem, TopicEntity

_NOW = datetime(2026, 7, 1, tzinfo=UTC)


@pytest.fixture
def titles_cli(sqlite_engine, tmp_path):
    upgrade_to_head(sqlite_engine)
    config_path = tmp_path / "rumen.json"

    def invoke(command="titles-generate", **config):
        desired = json.dumps({"classifier_escalation_alarm_threshold": 0.25, **config})
        if not config_path.exists() or config_path.read_text() != desired:
            config_path.write_text(desired)
        return main([command, "--config", str(config_path)])

    return invoke


def _seed(engine, rows):
    with Session(engine) as session:
        for rank, relevance, title_text, cached in rows:
            entity = TopicEntity(
                id=rank,
                canonical_title=title_text,
                canonical_url=f"https://example.com/entities/{rank}",
                earliest_seen=_NOW,
                rank_position=rank,
                relevance_score=relevance,
                display_title=cached,
            )
            session.add(entity)
            session.flush()
            session.add(
                FeedItem(
                    source="twitter_bookmarks",
                    source_id=str(rank),
                    url=f"https://example.com/posts/{rank}",
                    title=title_text,
                    published_at=_NOW,
                    topic_entity_id=rank,
                )
            )
        session.commit()


def _titles(engine):
    with Session(engine) as session:
        return {entity.id: entity.display_title for entity in session.query(TopicEntity)}


def test_given_ranked_rows_when_titles_generate_then_threshold_cap_and_rank_order_apply(
    titles_cli, sqlite_engine, capsys
):
    _seed(
        sqlite_engine,
        [
            (5, 0.99, "Highest raw relevance", None),
            (1, 0.29, "Below the configured threshold", None),
            (2, 0.30, "@user First eligible headline", None),
            (3, None, "Missing relevance score", None),
            (4, 0.80, "Already titled", "Keep this cached headline"),
        ],
    )

    assert (
        titles_cli(title_pregeneration_relevance_threshold=0.30, title_pregeneration_max_entities=1)
        == 0
    )
    assert json.loads(capsys.readouterr().out) == {
        "eligible": 2,
        "processed": 1,
        "heuristic_success": 1,
        "ladder_success": 0,
        "deferred": 1,
        "budget_exhausted": 0,
    }
    assert _titles(sqlite_engine) == {
        1: None,
        2: "First eligible headline",
        3: None,
        4: "Keep this cached headline",
        5: None,
    }


def test_given_cached_title_when_cleared_then_next_invocation_regenerates_it(
    titles_cli, sqlite_engine, capsys
):
    _seed(sqlite_engine, [(1, 0.25, "Current source headline", "Previous title")])

    assert titles_cli() == 0
    assert json.loads(capsys.readouterr().out)["eligible"] == 0
    with Session(sqlite_engine) as session:
        session.get(TopicEntity, 1).display_title = None
        session.commit()

    assert titles_cli() == 0
    assert json.loads(capsys.readouterr().out)["heuristic_success"] == 1
    assert _titles(sqlite_engine) == {1: "Current source headline"}


def test_given_backend_failures_and_exhausted_budget_when_generating_then_batch_continues(
    titles_cli, sqlite_engine, capsys
):
    _seed(
        sqlite_engine,
        [
            (1, 0.80, "@fail", None),
            (2, 0.70, "@recover", None),
            (3, 0.60, "@overbudget", None),
            (4, 0.50, "Deterministic title still works", None),
        ],
    )
    commands = [
        [sys.executable, "-c", "raise SystemExit(1)"],
        [
            sys.executable,
            "-c",
            "import sys\nif '@fail' in sys.stdin.read(): raise SystemExit(2)\n"
            "print('Recovered by the fallback backend')",
        ],
    ]

    assert titles_cli(llm_commands=commands, title_pregeneration_max_llm_calls=2) == 0
    assert json.loads(capsys.readouterr().out) == {
        "eligible": 4,
        "processed": 4,
        "heuristic_success": 1,
        "ladder_success": 1,
        "deferred": 2,
        "budget_exhausted": 1,
    }
    assert _titles(sqlite_engine) == {
        1: None,
        2: "Recovered by the fallback backend",
        3: None,
        4: "Deterministic title still works",
    }


def test_given_fatal_database_error_when_generating_then_earlier_title_remains_committed(
    titles_cli,
    sqlite_engine,
):
    _seed(sqlite_engine, [(1, 0.5, "First title to commit", None), (2, 0.5, "Second title", None)])
    with sqlite_engine.begin() as connection:
        connection.execute(
            text("""
            CREATE TRIGGER fail_second_title BEFORE UPDATE OF display_title ON topic_entities
            WHEN NEW.id = 2 BEGIN SELECT RAISE(ABORT, 'title write failed'); END
        """)
        )

    with pytest.raises(IntegrityError, match="title write failed"):
        titles_cli()
    assert _titles(sqlite_engine) == {1: "First title to commit", 2: None}


def test_given_negative_entity_cap_when_generating_then_config_fails(titles_cli):
    with pytest.raises(ValueError, match="title_pregeneration_max_entities"):
        titles_cli(title_pregeneration_max_entities=-1)


def test_given_ranked_entity_when_refresh_runs_then_title_generation_stays_separate(
    titles_cli, sqlite_engine, capsys
):
    _seed(sqlite_engine, [(1, 0.5, "A title for the separate job", None)])
    config = {"title_pregeneration_relevance_threshold": -1}

    assert titles_cli("run", **config) == 0
    assert json.loads(capsys.readouterr().out)["ranked"] == 1
    assert _titles(sqlite_engine) == {1: None}

    assert titles_cli(**config) == 0
    assert json.loads(capsys.readouterr().out)["processed"] == 1
    assert _titles(sqlite_engine) == {1: "A title for the separate job"}
