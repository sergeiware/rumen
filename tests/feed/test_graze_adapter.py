"""Tests for the rumen GrazeAdapter ingesting from a graze SQLite database."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from rumen.adapters.graze import GRAZE_SOURCE, GrazeAdapter
from rumen.ingest import run_ingestion
from rumen.models import Base, FeedItem


def _create_graze_db(path: Path) -> None:
    conn = sqlite3.connect(path)
    conn.execute(
        """
        CREATE TABLE items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source TEXT NOT NULL,
            source_id TEXT NOT NULL,
            url TEXT NOT NULL,
            title TEXT NOT NULL,
            body TEXT,
            author TEXT,
            published_at TEXT,
            discovered_at TEXT NOT NULL,
            topics_json TEXT,
            lead_urls_json TEXT,
            score REAL DEFAULT 0.0,
            metadata_json TEXT,
            UNIQUE(source, source_id)
        )
        """
    )
    conn.execute(
        """
        INSERT INTO items (
            source, source_id, url, title, body, author,
            published_at, discovered_at, topics_json, lead_urls_json, score, metadata_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "twitter",
            "99887766",
            "https://x.com/synthetic/status/99887766",
            "Synthetic discovery on agentic retrieval",
            "Detailed thread on hybrid vector and BM25 retrieval pipelines.",
            "synthetic",
            datetime(2026, 12, 15, 10, 0, tzinfo=UTC).isoformat(),
            datetime(2026, 12, 16, 1, 0, tzinfo=UTC).isoformat(),
            json.dumps(["ai-agents", "retrieval"]),
            json.dumps(["https://github.com/example/retrieval"]),
            0.91,
            json.dumps({"pattern": "depth"}),
        ),
    )
    conn.commit()
    conn.close()


def test_given_graze_sqlite_db_when_ingested_into_rumen_then_items_persist_and_dedupe(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "graze.db"
    _create_graze_db(db_path)

    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)

    adapter = GrazeAdapter(str(db_path))
    with Session(engine) as session:
        first = run_ingestion(session, adapter)
        second = run_ingestion(session, adapter)
        assert first.status == "completed"
        assert first.items_passed_filter == 1
        assert second.status == "completed"
        assert second.items_passed_filter == 0

        rows = session.scalars(select(FeedItem).where(FeedItem.source == GRAZE_SOURCE)).all()
        assert len(rows) == 1
        assert rows[0].source_id == "twitter:99887766"
        assert rows[0].categories == ["ai-agents", "retrieval"]
        assert rows[0].link_metadata["graze_origin_source"] == "twitter"

    engine.dispose()
