"""SQLite storage backend and local replay queue for graze."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from graze.models import (
    ActionRecord,
    ChromeBookmarkJob,
    CircuitState,
    DiscoveredItem,
    ExplorationRun,
    TriageEvent,
    utc_now,
)
from graze.redaction import Redactor
from graze.storage.base import StorageStatus, dt_to_iso, iso_to_dt

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    source_id TEXT NOT NULL,
    url TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    body TEXT NOT NULL DEFAULT '',
    author TEXT NOT NULL DEFAULT '',
    author_handle TEXT NOT NULL DEFAULT '',
    published_at TEXT,
    discovered_at TEXT NOT NULL,
    score REAL NOT NULL DEFAULT 0.0,
    topics_json TEXT NOT NULL DEFAULT '[]',
    lead_urls_json TEXT NOT NULL DEFAULT '[]',
    parent_id TEXT,
    pattern_name TEXT NOT NULL DEFAULT '',
    profile_id TEXT NOT NULL DEFAULT '',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    UNIQUE(source, source_id)
);

CREATE INDEX IF NOT EXISTS idx_items_source_discovered
    ON items (source, discovered_at DESC);

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL,
    dry_run INTEGER NOT NULL,
    items_discovered INTEGER NOT NULL DEFAULT 0,
    items_new INTEGER NOT NULL DEFAULT 0,
    actions_executed INTEGER NOT NULL DEFAULT 0,
    stop_reason TEXT NOT NULL DEFAULT '',
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS actions (
    action_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL DEFAULT '',
    profile_id TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL,
    action_type TEXT NOT NULL,
    target_id TEXT NOT NULL,
    target_url TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    dry_run INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    error TEXT NOT NULL DEFAULT '',
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_actions_lookup
    ON actions (profile_id, source, action_type, target_id, status);

CREATE TABLE IF NOT EXISTS chrome_bookmark_queue (
    job_id TEXT PRIMARY KEY,
    url TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    folder TEXT NOT NULL DEFAULT 'Graze',
    source TEXT NOT NULL DEFAULT '',
    source_id TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'pending',
    created_at TEXT NOT NULL,
    pulled_at TEXT,
    acked_at TEXT,
    error TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_chrome_bookmark_status
    ON chrome_bookmark_queue (status, created_at ASC);

CREATE TABLE IF NOT EXISTS budgets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    profile_id TEXT NOT NULL,
    bucket TEXT NOT NULL,
    amount INTEGER NOT NULL DEFAULT 1,
    recorded_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_budgets_window
    ON budgets (profile_id, bucket, recorded_at);

CREATE TABLE IF NOT EXISTS circuit_state (
    profile_id TEXT PRIMARY KEY,
    state TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    opened_at TEXT,
    resume_after TEXT,
    consecutive_failures INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS triage_events (
    event_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT '',
    intent TEXT NOT NULL DEFAULT '',
    severity TEXT NOT NULL DEFAULT 'warning',
    kind TEXT NOT NULL DEFAULT 'drift',
    summary TEXT NOT NULL DEFAULT '',
    diagnostic_dir TEXT NOT NULL DEFAULT '',
    screenshot_path TEXT NOT NULL DEFAULT '',
    axtree_path TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS pending_replay (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entity_kind TEXT NOT NULL,
    dedup_key TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    replayed_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_pending_replay_open
    ON pending_replay (replayed_at, id ASC);
"""


class SqliteStorageBackend:
    """Self-contained SQLite store and fallback replay queue."""

    def __init__(self, db_path: str | Path, *, redactor: Redactor | None = None) -> None:
        self._db_path = Path(db_path).expanduser()
        if str(db_path) != ":memory:":
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._redactor = redactor
        self._conn = sqlite3.connect(str(self._db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()

    @property
    def backend_name(self) -> str:
        return "sqlite"

    @property
    def db_path(self) -> Path:
        return self._db_path

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> SqliteStorageBackend:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def health_check(self) -> bool:
        try:
            self._conn.execute("SELECT 1").fetchone()
            return True
        except sqlite3.Error:
            return False

    def storage_status(self) -> StorageStatus:
        return StorageStatus(
            configured_backend="sqlite",
            active_backend="sqlite",
            fallback_enabled=False,
            fallback_active=False,
            pending_replay=self.pending_replay_count(),
            projection_enabled=False,
        )

    def _scrub_text(self, value: str) -> str:
        if self._redactor is None:
            return value
        return self._redactor.redact_text(value)

    def _scrub_json(self, value: Any) -> str:
        payload = self._redactor.redact_value(value) if self._redactor is not None else value
        return json.dumps(payload, ensure_ascii=False, sort_keys=True)

    def table_names(self) -> set[str]:
        rows = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        return {str(row["name"]) for row in rows}

    def enqueue_replay(self, entity_kind: str, dedup_key: str, payload: dict[str, Any]) -> None:
        self._conn.execute(
            """
            INSERT INTO pending_replay (entity_kind, dedup_key, payload_json, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                entity_kind,
                dedup_key,
                json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str),
                dt_to_iso(utc_now()),
            ),
        )
        self._conn.commit()

    def list_pending_replay(self, *, limit: int = 1000) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            SELECT id, entity_kind, dedup_key, payload_json, created_at
            FROM pending_replay
            WHERE replayed_at IS NULL
            ORDER BY id ASC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [
            {
                "id": int(row["id"]),
                "entity_kind": str(row["entity_kind"]),
                "dedup_key": str(row["dedup_key"]),
                "payload": json.loads(row["payload_json"]),
                "created_at": str(row["created_at"]),
            }
            for row in rows
        ]

    def mark_replayed(self, replay_id: int) -> None:
        self._conn.execute(
            "UPDATE pending_replay SET replayed_at = ? WHERE id = ?",
            (dt_to_iso(utc_now()), replay_id),
        )
        self._conn.commit()

    def pending_replay_count(self) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) AS total FROM pending_replay WHERE replayed_at IS NULL"
        ).fetchone()
        return int(row["total"]) if row is not None else 0

    def upsert_item(self, item: DiscoveredItem) -> tuple[DiscoveredItem, bool]:
        sanitized = item.model_copy(
            update={
                "url": self._scrub_text(item.url),
                "title": self._scrub_text(item.title),
                "body": self._scrub_text(item.body),
                "author": self._scrub_text(item.author),
                "author_handle": self._scrub_text(item.author_handle),
                "topics": [self._scrub_text(topic) for topic in item.topics],
                "lead_urls": [self._scrub_text(link) for link in item.lead_urls],
                "metadata": (
                    self._redactor.redact_value(item.metadata)
                    if self._redactor is not None
                    else item.metadata
                ),
            }
        )
        existing = self.get_item(sanitized.source, sanitized.source_id)
        if existing is None:
            self._conn.execute(
                """
                INSERT INTO items (
                    source, source_id, url, title, body, author, author_handle,
                    published_at, discovered_at, score, topics_json, lead_urls_json,
                    parent_id, pattern_name, profile_id, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sanitized.source,
                    sanitized.source_id,
                    sanitized.url,
                    sanitized.title,
                    sanitized.body,
                    sanitized.author,
                    sanitized.author_handle,
                    dt_to_iso(sanitized.published_at),
                    dt_to_iso(sanitized.discovered_at),
                    sanitized.score,
                    self._scrub_json(sanitized.topics),
                    self._scrub_json(sanitized.lead_urls),
                    sanitized.parent_id,
                    sanitized.pattern_name,
                    sanitized.profile_id,
                    self._scrub_json(sanitized.metadata),
                ),
            )
            self._conn.commit()
            return sanitized, True

        merged_topics = sorted(set(existing.topics) | set(sanitized.topics))
        merged_leads = sorted(set(existing.lead_urls) | set(sanitized.lead_urls))
        merged_score = max(existing.score, sanitized.score)
        merged_metadata = {**existing.metadata, **sanitized.metadata}
        updated = existing.model_copy(
            update={
                "title": sanitized.title or existing.title,
                "body": sanitized.body or existing.body,
                "author": sanitized.author or existing.author,
                "author_handle": sanitized.author_handle or existing.author_handle,
                "score": merged_score,
                "topics": merged_topics,
                "lead_urls": merged_leads,
                "metadata": merged_metadata,
            }
        )
        self._conn.execute(
            """
            UPDATE items
            SET title = ?, body = ?, author = ?, author_handle = ?,
                score = ?, topics_json = ?, lead_urls_json = ?, metadata_json = ?
            WHERE source = ? AND source_id = ?
            """,
            (
                updated.title,
                updated.body,
                updated.author,
                updated.author_handle,
                updated.score,
                self._scrub_json(updated.topics),
                self._scrub_json(updated.lead_urls),
                self._scrub_json(updated.metadata),
                updated.source,
                updated.source_id,
            ),
        )
        self._conn.commit()
        return updated, False

    def has_item(self, source: str, source_id: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM items WHERE source = ? AND source_id = ?",
            (source, source_id),
        ).fetchone()
        return row is not None

    def get_item(self, source: str, source_id: str) -> DiscoveredItem | None:
        row = self._conn.execute(
            "SELECT * FROM items WHERE source = ? AND source_id = ?",
            (source, source_id),
        ).fetchone()
        if row is None:
            return None
        return _row_to_item(row)

    def list_items(
        self,
        *,
        source: str | None = None,
        limit: int = 100,
        min_score: float | None = None,
    ) -> list[DiscoveredItem]:
        clauses: list[str] = []
        params: list[Any] = []
        if source is not None:
            clauses.append("source = ?")
            params.append(source)
        if min_score is not None:
            clauses.append("score >= ?")
            params.append(min_score)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        rows = self._conn.execute(
            f"SELECT * FROM items {where_sql} ORDER BY discovered_at DESC LIMIT ?",
            params,
        ).fetchall()
        return [_row_to_item(row) for row in rows]

    def save_run(self, run: ExplorationRun) -> None:
        self._conn.execute(
            """
            INSERT INTO runs (
                run_id, started_at, finished_at, status, dry_run,
                items_discovered, items_new, actions_executed, stop_reason, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                finished_at = excluded.finished_at,
                status = excluded.status,
                items_discovered = excluded.items_discovered,
                items_new = excluded.items_new,
                actions_executed = excluded.actions_executed,
                stop_reason = excluded.stop_reason,
                metadata_json = excluded.metadata_json
            """,
            (
                run.run_id,
                dt_to_iso(run.started_at),
                dt_to_iso(run.finished_at),
                run.status,
                1 if run.dry_run else 0,
                run.items_discovered,
                run.items_new,
                run.actions_executed,
                self._scrub_text(run.stop_reason),
                self._scrub_json(run.metadata),
            ),
        )
        self._conn.commit()

    def get_run(self, run_id: str) -> ExplorationRun | None:
        row = self._conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return _row_to_run(row) if row is not None else None

    def latest_run(self) -> ExplorationRun | None:
        row = self._conn.execute("SELECT * FROM runs ORDER BY started_at DESC LIMIT 1").fetchone()
        return _row_to_run(row) if row is not None else None

    def list_runs(self, *, limit: int = 100) -> list[ExplorationRun]:
        rows = self._conn.execute(
            "SELECT * FROM runs ORDER BY started_at ASC LIMIT ?",
            (limit,),
        ).fetchall()
        return [_row_to_run(row) for row in rows]

    def record_action(self, action: ActionRecord) -> None:
        self._conn.execute(
            """
            INSERT INTO actions (
                action_id, run_id, profile_id, source, action_type, target_id,
                target_url, status, dry_run, created_at, error, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(action_id) DO UPDATE SET
                status = excluded.status,
                error = excluded.error,
                metadata_json = excluded.metadata_json
            """,
            (
                action.action_id,
                action.run_id,
                action.profile_id,
                action.source,
                action.action_type,
                self._scrub_text(action.target_id),
                self._scrub_text(action.target_url),
                action.status,
                1 if action.dry_run else 0,
                dt_to_iso(action.created_at),
                self._scrub_text(action.error),
                self._scrub_json(action.metadata),
            ),
        )
        self._conn.commit()

    def has_executed_action(
        self,
        profile_id: str,
        source: str,
        action_type: str,
        target_id: str,
    ) -> bool:
        row = self._conn.execute(
            """
            SELECT 1 FROM actions
            WHERE profile_id = ? AND source = ? AND action_type = ?
              AND target_id = ? AND status = 'executed' AND dry_run = 0
            LIMIT 1
            """,
            (profile_id, source, action_type, target_id),
        ).fetchone()
        return row is not None

    def list_actions(self, *, run_id: str | None = None, limit: int = 100) -> list[ActionRecord]:
        if run_id is not None:
            rows = self._conn.execute(
                "SELECT * FROM actions WHERE run_id = ? ORDER BY created_at DESC LIMIT ?",
                (run_id, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM actions ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [_row_to_action(row) for row in rows]

    def record_budget_usage(
        self,
        profile_id: str,
        bucket: str,
        amount: int = 1,
        *,
        recorded_at: datetime | None = None,
    ) -> None:
        timestamp = recorded_at or utc_now()
        self._conn.execute(
            """
            INSERT INTO budgets (profile_id, bucket, amount, recorded_at)
            VALUES (?, ?, ?, ?)
            """,
            (profile_id, bucket, amount, dt_to_iso(timestamp)),
        )
        self._conn.commit()

    def get_budget_usage_24h(
        self,
        profile_id: str,
        bucket: str,
        *,
        now: datetime | None = None,
    ) -> int:
        current = now or utc_now()
        cutoff = dt_to_iso(current - timedelta(hours=24))
        row = self._conn.execute(
            """
            SELECT COALESCE(SUM(amount), 0) AS total
            FROM budgets
            WHERE profile_id = ? AND bucket = ? AND recorded_at >= ?
            """,
            (profile_id, bucket, cutoff),
        ).fetchone()
        return int(row["total"]) if row is not None else 0

    def list_budgets(self, *, limit: int = 1000) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT profile_id, bucket, amount, recorded_at FROM budgets ORDER BY id ASC LIMIT ?",
            (limit,),
        ).fetchall()
        return [
            {
                "profile_id": str(row["profile_id"]),
                "bucket": str(row["bucket"]),
                "amount": int(row["amount"]),
                "recorded_at": iso_to_dt(row["recorded_at"]) or utc_now(),
            }
            for row in rows
        ]

    def save_circuit_state(self, state: CircuitState) -> None:
        self._conn.execute(
            """
            INSERT INTO circuit_state (
                profile_id, state, reason, opened_at, resume_after,
                consecutive_failures, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(profile_id) DO UPDATE SET
                state = excluded.state,
                reason = excluded.reason,
                opened_at = excluded.opened_at,
                resume_after = excluded.resume_after,
                consecutive_failures = excluded.consecutive_failures,
                updated_at = excluded.updated_at
            """,
            (
                state.profile_id,
                state.state,
                self._scrub_text(state.reason),
                dt_to_iso(state.opened_at),
                dt_to_iso(state.resume_after),
                state.consecutive_failures,
                dt_to_iso(state.updated_at),
            ),
        )
        self._conn.commit()

    def get_circuit_state(self, profile_id: str) -> CircuitState | None:
        row = self._conn.execute(
            "SELECT * FROM circuit_state WHERE profile_id = ?",
            (profile_id,),
        ).fetchone()
        return _row_to_circuit_state(row) if row is not None else None

    def list_circuit_states(self) -> list[CircuitState]:
        rows = self._conn.execute("SELECT * FROM circuit_state ORDER BY profile_id ASC").fetchall()
        return [_row_to_circuit_state(row) for row in rows]

    def record_triage_event(self, event: TriageEvent) -> None:
        self._conn.execute(
            """
            INSERT INTO triage_events (
                event_id, run_id, source, intent, severity, kind, summary,
                diagnostic_dir, screenshot_path, axtree_path, created_at, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(event_id) DO NOTHING
            """,
            (
                event.event_id,
                event.run_id,
                event.source,
                event.intent,
                event.severity,
                event.kind,
                self._scrub_text(event.summary),
                event.diagnostic_dir,
                event.screenshot_path,
                event.axtree_path,
                dt_to_iso(event.created_at),
                self._scrub_json(event.metadata),
            ),
        )
        self._conn.commit()

    def list_triage_events(self, *, limit: int = 50) -> list[TriageEvent]:
        rows = self._conn.execute(
            "SELECT * FROM triage_events ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [_row_to_triage_event(row) for row in rows]

    def enqueue_chrome_bookmark(self, job: ChromeBookmarkJob) -> tuple[ChromeBookmarkJob, bool]:
        clean_url = self._scrub_text(job.url)
        existing_row = self._conn.execute(
            "SELECT * FROM chrome_bookmark_queue WHERE url = ?",
            (clean_url,),
        ).fetchone()
        if existing_row is not None:
            return _row_to_chrome_job(existing_row), False

        clean_job = job.model_copy(
            update={
                "url": clean_url,
                "title": self._scrub_text(job.title),
                "folder": self._scrub_text(job.folder),
            }
        )
        self._conn.execute(
            """
            INSERT INTO chrome_bookmark_queue (
                job_id, url, title, folder, source, source_id,
                status, created_at, pulled_at, acked_at, error
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                clean_job.job_id,
                clean_job.url,
                clean_job.title,
                clean_job.folder,
                clean_job.source,
                clean_job.source_id,
                clean_job.status,
                dt_to_iso(clean_job.created_at),
                dt_to_iso(clean_job.pulled_at),
                dt_to_iso(clean_job.acked_at),
                clean_job.error,
            ),
        )
        self._conn.commit()
        return clean_job, True

    def pull_bookmark_queue(self, *, limit: int = 50) -> list[ChromeBookmarkJob]:
        now_iso = dt_to_iso(utc_now())
        with self._conn:
            rows = self._conn.execute(
                """
                SELECT * FROM chrome_bookmark_queue
                WHERE status = 'pending'
                ORDER BY created_at ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            if not rows:
                return []
            ids = [str(row["job_id"]) for row in rows]
            placeholders = ",".join("?" for _ in ids)
            self._conn.execute(
                f"""
                UPDATE chrome_bookmark_queue
                SET status = 'pulled', pulled_at = ?
                WHERE job_id IN ({placeholders})
                """,
                [now_iso, *ids],
            )
            updated_rows = self._conn.execute(
                f"""
                SELECT * FROM chrome_bookmark_queue
                WHERE job_id IN ({placeholders})
                ORDER BY created_at ASC
                """,
                ids,
            ).fetchall()
        return [_row_to_chrome_job(row) for row in updated_rows]

    def ack_chrome_bookmark(
        self,
        job_id: str,
        *,
        ok: bool = True,
        error: str = "",
    ) -> bool:
        row = self._conn.execute(
            "SELECT status FROM chrome_bookmark_queue WHERE job_id = ?",
            (job_id,),
        ).fetchone()
        if row is None:
            return False
        if row["status"] == "acked" and ok:
            return True
        now_iso = dt_to_iso(utc_now())
        if ok:
            self._conn.execute(
                """
                UPDATE chrome_bookmark_queue
                SET status = 'acked', acked_at = ?, error = ''
                WHERE job_id = ?
                """,
                (now_iso, job_id),
            )
        else:
            self._conn.execute(
                """
                UPDATE chrome_bookmark_queue
                SET status = 'failed', error = ?
                WHERE job_id = ?
                """,
                (self._scrub_text(error), job_id),
            )
        self._conn.commit()
        return True

    def list_bookmark_queue(
        self,
        *,
        status: str | None = None,
        limit: int = 100,
    ) -> list[ChromeBookmarkJob]:
        if status is not None:
            rows = self._conn.execute(
                """
                SELECT * FROM chrome_bookmark_queue
                WHERE status = ?
                ORDER BY created_at ASC
                LIMIT ?
                """,
                (status, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM chrome_bookmark_queue ORDER BY created_at ASC LIMIT ?",
                (limit,),
            ).fetchall()
        return [_row_to_chrome_job(row) for row in rows]


def _row_to_item(row: sqlite3.Row) -> DiscoveredItem:
    return DiscoveredItem(
        source=row["source"],
        source_id=row["source_id"],
        url=row["url"],
        title=row["title"],
        body=row["body"],
        author=row["author"],
        author_handle=row["author_handle"],
        published_at=iso_to_dt(row["published_at"]),
        discovered_at=iso_to_dt(row["discovered_at"]) or utc_now(),
        score=float(row["score"]),
        topics=json.loads(row["topics_json"]),
        lead_urls=json.loads(row["lead_urls_json"]),
        parent_id=row["parent_id"],
        pattern_name=row["pattern_name"],
        profile_id=row["profile_id"],
        metadata=json.loads(row["metadata_json"]),
    )


def _row_to_run(row: sqlite3.Row) -> ExplorationRun:
    return ExplorationRun(
        run_id=row["run_id"],
        started_at=iso_to_dt(row["started_at"]) or utc_now(),
        finished_at=iso_to_dt(row["finished_at"]),
        status=row["status"],
        dry_run=bool(row["dry_run"]),
        items_discovered=int(row["items_discovered"]),
        items_new=int(row["items_new"]),
        actions_executed=int(row["actions_executed"]),
        stop_reason=row["stop_reason"],
        metadata=json.loads(row["metadata_json"]),
    )


def _row_to_action(row: sqlite3.Row) -> ActionRecord:
    return ActionRecord(
        action_id=row["action_id"],
        run_id=row["run_id"],
        profile_id=row["profile_id"],
        source=row["source"],
        action_type=row["action_type"],
        target_id=row["target_id"],
        target_url=row["target_url"],
        status=row["status"],
        dry_run=bool(row["dry_run"]),
        created_at=iso_to_dt(row["created_at"]) or utc_now(),
        error=row["error"],
        metadata=json.loads(row["metadata_json"]),
    )


def _row_to_circuit_state(row: sqlite3.Row) -> CircuitState:
    return CircuitState(
        profile_id=row["profile_id"],
        state=row["state"],
        reason=row["reason"],
        opened_at=iso_to_dt(row["opened_at"]),
        resume_after=iso_to_dt(row["resume_after"]),
        consecutive_failures=int(row["consecutive_failures"]),
        updated_at=iso_to_dt(row["updated_at"]) or utc_now(),
    )


def _row_to_triage_event(row: sqlite3.Row) -> TriageEvent:
    return TriageEvent(
        event_id=row["event_id"],
        run_id=row["run_id"],
        source=row["source"],
        intent=row["intent"],
        severity=row["severity"],
        kind=row["kind"],
        summary=row["summary"],
        diagnostic_dir=row["diagnostic_dir"],
        screenshot_path=row["screenshot_path"],
        axtree_path=row["axtree_path"],
        created_at=iso_to_dt(row["created_at"]) or utc_now(),
        metadata=json.loads(row["metadata_json"]),
    )


def _row_to_chrome_job(row: sqlite3.Row) -> ChromeBookmarkJob:
    return ChromeBookmarkJob(
        job_id=row["job_id"],
        url=row["url"],
        title=row["title"],
        folder=row["folder"],
        source=row["source"],
        source_id=row["source_id"],
        status=row["status"],
        created_at=iso_to_dt(row["created_at"]) or utc_now(),
        pulled_at=iso_to_dt(row["pulled_at"]),
        acked_at=iso_to_dt(row["acked_at"]),
        error=row["error"],
    )
