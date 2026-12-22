"""Graze connector — reads a graze SQLite discovery store into rumen RawItems."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from rumen.adapters.base import FetchResult, RawItem

GRAZE_SOURCE = "graze"
_CURSOR_STATE = {"cursor": "discovered_at"}
_REQUIRED_COLUMNS = (
    "source",
    "source_id",
    "url",
    "title",
    "body",
    "author",
    "published_at",
    "discovered_at",
    "topics_json",
    "lead_urls_json",
    "score",
    "metadata_json",
)


class GrazeSchemaError(RuntimeError):
    """Configured graze database lacks the required items table or columns."""


def _parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except (ValueError, TypeError):
        return None
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed


def _parse_json(value: str | None, expected: type):
    if not value:
        return None
    try:
        parsed = json.loads(value)
    except (ValueError, TypeError):
        return None
    return parsed if isinstance(parsed, expected) else None


class GrazeAdapter:
    """Reads a graze SQLite DB in read-only mode and yields RawItems for rumen ingestion."""

    def __init__(self, db_path: str, *, name: str = GRAZE_SOURCE) -> None:
        self.db_path = db_path
        self._name = name

    def source_name(self) -> str:
        return self._name

    def _connect(self) -> sqlite3.Connection:
        uri = Path(self.db_path).expanduser().absolute().as_uri()
        conn = sqlite3.connect(f"{uri}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    def _validate_schema(self, conn: sqlite3.Connection) -> None:
        rows = conn.execute("PRAGMA table_info(items)").fetchall()
        if not rows:
            raise GrazeSchemaError("graze items table does not exist")
        present = {row["name"] for row in rows}
        missing = sorted(set(_REQUIRED_COLUMNS) - present)
        if missing:
            raise GrazeSchemaError(f"graze items table missing columns: {', '.join(missing)}")

    def fetch_new(self, since: datetime | None) -> list[RawItem]:
        items, _ = self._fetch(discovered_from=since)
        return items

    def fetch_new_with_state(self, since: datetime | None, state: dict | None) -> FetchResult:
        discovered_from = since if state == _CURSOR_STATE else None
        items, max_discovered = self._fetch(discovered_from=discovered_from)
        if max_discovered and discovered_from:
            cursor = max(max_discovered, discovered_from)
        else:
            cursor = max_discovered or discovered_from
        return FetchResult(items, dict(_CURSOR_STATE), {}, high_water_mark=cursor)

    def _fetch(
        self, *, discovered_from: datetime | None = None
    ) -> tuple[list[RawItem], datetime | None]:
        conn = self._connect()
        try:
            self._validate_schema(conn)
            cols = ", ".join(_REQUIRED_COLUMNS)
            rows = conn.execute(f"SELECT {cols} FROM items ORDER BY discovered_at ASC").fetchall()
        finally:
            conn.close()

        items: list[RawItem] = []
        max_discovered: datetime | None = None
        for row in rows:
            discovered = _parse_dt(row["discovered_at"])
            if discovered and (max_discovered is None or discovered > max_discovered):
                max_discovered = discovered
            if discovered_from is not None and discovered is not None:
                if discovered <= discovered_from:
                    continue
            published = _parse_dt(row["published_at"]) or discovered or datetime.now(UTC)
            topics = _parse_json(row["topics_json"], list) or []
            links = _parse_json(row["lead_urls_json"], list) or []
            extra = _parse_json(row["metadata_json"], dict) or {}
            metadata = {
                **extra,
                "graze_origin_source": row["source"],
                "graze_score": row["score"],
                "links": links,
            }
            source_id = f"{row['source']}:{row['source_id']}"
            items.append(
                RawItem(
                    source=self._name,
                    source_id=source_id,
                    url=row["url"],
                    title=row["title"] or row["url"],
                    published_at=published,
                    content=row["body"],
                    author=row["author"],
                    categories=topics or None,
                    metadata=metadata,
                )
            )
        return items, max_discovered
