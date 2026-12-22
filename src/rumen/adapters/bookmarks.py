"""Bookmarks connector — reads a synced-bookmarks SQLite DB into ``RawItem``s (T-04, D-6).

Open-core boundary: the **DB path and schema are operator config**, never a baked-in
personal path. The connector reads a documented column subset of the ``bookmarks`` table that
the upstream bookmarks tool maintains, ingests the **full corpus** (no category drop at ingest — filtering
is presentation-layer, D-6), and carries the pre-computed ``primary_category``/``categories``/
``domains`` tags through onto the item.

Sync-staleness (Risk #8): an empty incremental fetch is ambiguous — "caught up" vs
"upstream sync broke". When the DB's max ``synced_at`` exceeds a configured threshold the
adapter records a warning (``last_staleness_warning``) that ``run_ingestion`` persists onto the
``feed_runs`` row for ``feed status`` to surface.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

from rumen.adapters.base import FetchResult, RawItem

logger = logging.getLogger(__name__)

BOOKMARKS_SOURCE = "bookmarks"
_SYNC_CURSOR_STATE = {"cursor": "synced_at"}


def is_bookmarks_source(source: str) -> bool:
    kind, separator, suffix = source.partition(":")
    return kind == BOOKMARKS_SOURCE and (not separator or bool(suffix.strip()))


class BookmarksSchemaError(RuntimeError):
    """Configured bookmarks database lacks the required schema."""


_COLUMNS = (
    "tweet_id",
    "text",
    "author_handle",
    "posted_at",
    "synced_at",
    "primary_category",
    "categories",
    "domains",
    "github_urls",
    "links_json",
    "article_title",
    "article_text",
    "article_site",
    "quoted_tweet_json",
)


_TWITTER_FMT = "%a %b %d %H:%M:%S %z %Y"


def _parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    for parse in (
        datetime.fromisoformat,
        lambda v: datetime.strptime(v, _TWITTER_FMT),  # noqa: DTZ007
    ):
        try:
            dt = parse(value)
        except (ValueError, TypeError):
            continue
        return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt
    return None


def _parse_json_list(value: str | None) -> list | None:
    if not value:
        return None
    try:
        parsed = json.loads(value)
    except (ValueError, TypeError):
        return None
    return parsed if isinstance(parsed, list) else None


def _parse_json_object(value: str | None) -> dict | None:
    if not value:
        return None
    try:
        parsed = json.loads(value)
    except (ValueError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


class BookmarksAdapter:
    """Reads a synced-bookmarks SQLite DB (path + staleness threshold are config)."""

    def __init__(
        self,
        db_path: str,
        *,
        name: str = BOOKMARKS_SOURCE,
        table: str = "bookmarks",
        staleness_threshold: timedelta = timedelta(hours=48),
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        if not isinstance(name, str) or not is_bookmarks_source(name):
            raise ValueError("bookmark source name must be 'bookmarks' or 'bookmarks:<name>'")
        self.db_path = db_path
        self._name = name
        self.table = table
        self.staleness_threshold = staleness_threshold
        self._now_fn = now_fn or (lambda: datetime.now(UTC))
        self.last_staleness_warning: str | None = None

    def source_name(self) -> str:
        return self._name

    def _connect(self) -> sqlite3.Connection:
        uri = Path(self.db_path).absolute().as_uri()
        conn = sqlite3.connect(f"{uri}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    def fetch_new(self, since: datetime | None) -> list[RawItem]:
        items, _ = self._fetch(published_after=since)
        return items

    def fetch_new_with_state(self, since: datetime | None, state: dict | None) -> FetchResult:
        synced_from = since if state == _SYNC_CURSOR_STATE else None
        items, max_synced = self._fetch(synced_from=synced_from)
        cursor = max(max_synced, synced_from) if max_synced and synced_from else max_synced
        return FetchResult(items, dict(_SYNC_CURSOR_STATE), {}, high_water_mark=cursor)

    def _fetch(
        self,
        *,
        published_after: datetime | None = None,
        synced_from: datetime | None = None,
    ) -> tuple[list[RawItem], datetime | None]:
        columns = ", ".join(self._COLUMNS_SAFE)
        conn = self._connect()
        try:
            self._validate_schema(conn)
            rows = conn.execute(f"SELECT {columns} FROM {self._table_safe}").fetchall()
        finally:
            conn.close()

        items: list[RawItem] = []
        max_synced: datetime | None = None
        for row in rows:
            synced = _parse_dt(row["synced_at"])
            if synced and (max_synced is None or synced > max_synced):
                max_synced = synced
            if synced_from is not None and synced is not None and synced < synced_from:
                continue

            published = _parse_dt(row["posted_at"])
            if published is None:
                logger.warning(
                    "%s: skipping tweet_id=%s with missing/unparseable posted_at",
                    self.source_name(),
                    row["tweet_id"],
                )
                continue
            if published_after is not None and published <= published_after:
                continue

            metadata = {
                "github_urls": _parse_json_list(row["github_urls"]) or [],
                "links": _parse_json_list(row["links_json"]) or [],
            }
            for column in ("article_title", "article_text", "article_site"):
                if value := row[column]:
                    metadata[column] = value
            if quoted_tweet := _parse_json_object(row["quoted_tweet_json"]):
                metadata["quoted_tweet_json"] = quoted_tweet

            items.append(
                RawItem(
                    source=self.source_name(),
                    source_id=str(row["tweet_id"]),
                    url=f"https://x.com/{row['author_handle']}/status/{row['tweet_id']}",
                    title=row["text"] or "",
                    published_at=published,
                    content=row["text"],
                    author=row["author_handle"],
                    category=row["primary_category"],
                    categories=_parse_json_list(row["categories"]),
                    domains=_parse_json_list(row["domains"]),
                    metadata=metadata,
                )
            )

        self.last_staleness_warning = self._staleness_warning(max_synced)
        return items, max_synced

    def _validate_schema(self, conn: sqlite3.Connection) -> None:
        rows = conn.execute(f"PRAGMA table_info({self._table_safe})").fetchall()
        if not rows:
            raise BookmarksSchemaError(f"bookmarks table {self.table!r} does not exist")
        missing = sorted(set(_COLUMNS) - {row["name"] for row in rows})
        if missing:
            raise BookmarksSchemaError(
                f"bookmarks table {self.table!r} is missing required columns: {', '.join(missing)}"
            )

    def _staleness_warning(self, max_synced: datetime | None) -> str | None:
        now = self._now_fn()
        if max_synced is None:
            return "SYNC_STALE: bookmarks DB has no synced_at values — upstream sync may be broken."
        age = now - max_synced
        if age > self.staleness_threshold:
            return (
                f"SYNC_STALE: bookmarks DB last synced {max_synced.isoformat()} "
                f"({age} ago, > {self.staleness_threshold}) — upstream X sync may be broken "
                "(GraphQL doc_id rotation / auth_token expiry)."
            )
        return None

    @property
    def _table_safe(self) -> str:
        if not self.table.isidentifier():
            raise ValueError(f"bookmarks table must be an identifier; got {self.table!r}")
        return self.table

    @property
    def _COLUMNS_SAFE(self) -> tuple[str, ...]:
        return _COLUMNS
