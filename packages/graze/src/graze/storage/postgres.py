"""PostgreSQL storage backend with config-driven external table projection for graze."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta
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
from graze.storage.base import (
    StorageError,
    StorageStatus,
    StorageUnavailableError,
    iso_to_dt,
    resolve_projection_value,
    validate_sql_identifier,
)


@dataclass(frozen=True)
class ProjectionSpec:
    """Declarative mapping for projecting graze items into an external Postgres table."""

    enabled: bool = False
    schema: str = ""
    table: str = ""
    conflict_columns: tuple[str, ...] = ("source", "source_id")
    source_prefix: str = "graze:"
    column_map: dict[str, str] = field(default_factory=dict)
    immutable_on_conflict: tuple[str, ...] = ("ingested_at",)


def _ddl_statements(schema: str) -> tuple[str, ...]:
    q = f'"{schema}"'
    return (
        f"CREATE SCHEMA IF NOT EXISTS {q}",
        f"""
        CREATE TABLE IF NOT EXISTS {q}.items (
            id BIGSERIAL PRIMARY KEY,
            source TEXT NOT NULL,
            source_id TEXT NOT NULL,
            url TEXT NOT NULL,
            title TEXT NOT NULL DEFAULT '',
            body TEXT NOT NULL DEFAULT '',
            author TEXT NOT NULL DEFAULT '',
            author_handle TEXT NOT NULL DEFAULT '',
            published_at TIMESTAMPTZ,
            discovered_at TIMESTAMPTZ NOT NULL,
            score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            topics_json TEXT NOT NULL DEFAULT '[]',
            lead_urls_json TEXT NOT NULL DEFAULT '[]',
            parent_id TEXT,
            pattern_name TEXT NOT NULL DEFAULT '',
            profile_id TEXT NOT NULL DEFAULT '',
            metadata_json TEXT NOT NULL DEFAULT '{{}}',
            UNIQUE(source, source_id)
        )
        """,
        f"""
        CREATE INDEX IF NOT EXISTS idx_graze_items_source_discovered
            ON {q}.items (source, discovered_at DESC)
        """,
        f"""
        CREATE TABLE IF NOT EXISTS {q}.runs (
            run_id TEXT PRIMARY KEY,
            started_at TIMESTAMPTZ NOT NULL,
            finished_at TIMESTAMPTZ,
            status TEXT NOT NULL,
            dry_run BOOLEAN NOT NULL,
            items_discovered INTEGER NOT NULL DEFAULT 0,
            items_new INTEGER NOT NULL DEFAULT 0,
            actions_executed INTEGER NOT NULL DEFAULT 0,
            stop_reason TEXT NOT NULL DEFAULT '',
            metadata_json TEXT NOT NULL DEFAULT '{{}}'
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS {q}.actions (
            action_id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL DEFAULT '',
            profile_id TEXT NOT NULL DEFAULT '',
            source TEXT NOT NULL,
            action_type TEXT NOT NULL,
            target_id TEXT NOT NULL,
            target_url TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL,
            dry_run BOOLEAN NOT NULL,
            created_at TIMESTAMPTZ NOT NULL,
            error TEXT NOT NULL DEFAULT '',
            metadata_json TEXT NOT NULL DEFAULT '{{}}'
        )
        """,
        f"""
        CREATE INDEX IF NOT EXISTS idx_graze_actions_lookup
            ON {q}.actions (profile_id, source, action_type, target_id, status)
        """,
        f"""
        CREATE TABLE IF NOT EXISTS {q}.chrome_bookmark_queue (
            job_id TEXT PRIMARY KEY,
            url TEXT NOT NULL UNIQUE,
            title TEXT NOT NULL,
            folder TEXT NOT NULL DEFAULT 'Graze',
            source TEXT NOT NULL DEFAULT '',
            source_id TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'pending',
            created_at TIMESTAMPTZ NOT NULL,
            pulled_at TIMESTAMPTZ,
            acked_at TIMESTAMPTZ,
            error TEXT NOT NULL DEFAULT ''
        )
        """,
        f"""
        CREATE INDEX IF NOT EXISTS idx_graze_chrome_bookmark_status
            ON {q}.chrome_bookmark_queue (status, created_at ASC)
        """,
        f"""
        CREATE TABLE IF NOT EXISTS {q}.budgets (
            id BIGSERIAL PRIMARY KEY,
            profile_id TEXT NOT NULL,
            bucket TEXT NOT NULL,
            amount INTEGER NOT NULL DEFAULT 1,
            recorded_at TIMESTAMPTZ NOT NULL
        )
        """,
        f"""
        CREATE INDEX IF NOT EXISTS idx_graze_budgets_window
            ON {q}.budgets (profile_id, bucket, recorded_at)
        """,
        f"""
        CREATE TABLE IF NOT EXISTS {q}.circuit_state (
            profile_id TEXT PRIMARY KEY,
            state TEXT NOT NULL,
            reason TEXT NOT NULL DEFAULT '',
            opened_at TIMESTAMPTZ,
            resume_after TIMESTAMPTZ,
            consecutive_failures INTEGER NOT NULL DEFAULT 0,
            updated_at TIMESTAMPTZ NOT NULL
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS {q}.triage_events (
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
            created_at TIMESTAMPTZ NOT NULL,
            metadata_json TEXT NOT NULL DEFAULT '{{}}'
        )
        """,
    )


def _import_psycopg():
    try:
        import psycopg
        from psycopg.rows import dict_row
        from psycopg.types.json import Jsonb
    except ImportError as exc:
        raise StorageUnavailableError(
            "psycopg is not installed; install graze[postgres] to use the postgres backend"
        ) from exc
    return psycopg, dict_row, Jsonb


def _normalize_dsn(dsn: str) -> str:
    cleaned = dsn.strip()
    if cleaned.startswith("postgresql+psycopg://"):
        return "postgresql://" + cleaned[len("postgresql+psycopg://") :]
    if cleaned.startswith("postgresql+psycopg2://"):
        return "postgresql://" + cleaned[len("postgresql+psycopg2://") :]
    return cleaned


class PostgresStorageBackend:
    """PostgreSQL persistence backend with optional config-driven external table projection."""

    def __init__(
        self,
        dsn: str,
        *,
        schema: str = "graze",
        connect_timeout_seconds: int = 5,
        projection: ProjectionSpec | None = None,
        redactor: Redactor | None = None,
    ) -> None:
        self._schema = validate_sql_identifier(schema, label="schema")
        self._projection = projection or ProjectionSpec()
        self._validate_projection(self._projection)
        self._redactor = redactor
        psycopg, dict_row, jsonb_cls = _import_psycopg()
        self._psycopg = psycopg
        self._jsonb = jsonb_cls
        normalized_dsn = _normalize_dsn(dsn)
        if not normalized_dsn:
            raise StorageUnavailableError("postgres DSN is empty")
        try:
            self._conn = psycopg.connect(
                normalized_dsn,
                connect_timeout=connect_timeout_seconds,
                row_factory=dict_row,
            )
            self._init_schema()
        except psycopg.Error as exc:
            raise StorageUnavailableError(
                f"postgres connection or initialization failed ({type(exc).__name__})"
            ) from None
        except OSError as exc:
            raise StorageUnavailableError(
                f"postgres connection failed ({type(exc).__name__})"
            ) from None

    @staticmethod
    def _validate_projection(spec: ProjectionSpec) -> None:
        if not spec.enabled:
            return
        if not spec.table or not spec.column_map:
            raise StorageError("enabled projection requires table and non-empty column_map")
        if spec.schema:
            validate_sql_identifier(spec.schema, label="projection schema")
        validate_sql_identifier(spec.table, label="projection table")
        for col in spec.column_map:
            validate_sql_identifier(col, label="projection column")
        if not spec.conflict_columns:
            raise StorageError("enabled projection requires conflict_columns")
        for col in spec.conflict_columns:
            validate_sql_identifier(col, label="projection conflict column")
            if col not in spec.column_map:
                raise StorageError(f"projection conflict column {col!r} missing from column_map")

    def _init_schema(self) -> None:
        stmts = _ddl_statements(self._schema)
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT 1 FROM information_schema.schemata WHERE schema_name = %s",
                (self._schema,),
            )
            schema_exists = cur.fetchone() is not None
            for stmt in stmts[1:] if schema_exists else stmts:
                cur.execute(stmt)
        self._conn.commit()

    def _tbl(self, name: str) -> str:
        return f'"{self._schema}"."{name}"'

    @property
    def backend_name(self) -> str:
        return "postgres"

    @property
    def schema(self) -> str:
        return self._schema

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass

    def __enter__(self) -> PostgresStorageBackend:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def health_check(self) -> bool:
        try:
            with self._conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
            return True
        except Exception:
            return False

    def storage_status(self) -> StorageStatus:
        return StorageStatus(
            configured_backend="postgres",
            active_backend="postgres",
            fallback_enabled=False,
            fallback_active=False,
            pending_replay=0,
            projection_enabled=self._projection.enabled,
        )

    def _scrub_text(self, value: str) -> str:
        if self._redactor is None:
            return value
        return self._redactor.redact_text(value)

    def _scrub_json(self, value: Any) -> str:
        payload = self._redactor.redact_value(value) if self._redactor is not None else value
        return json.dumps(payload, ensure_ascii=False, sort_keys=True)

    def _execute_wrap(self, fn):
        try:
            return fn()
        except self._psycopg.OperationalError as exc:
            try:
                self._conn.rollback()
            except Exception:
                pass
            raise StorageUnavailableError(
                f"postgres backend unavailable ({type(exc).__name__})"
            ) from None
        except self._psycopg.InterfaceError as exc:
            raise StorageUnavailableError(
                f"postgres connection closed ({type(exc).__name__})"
            ) from None

    def table_names(self) -> set[str]:
        def _op() -> set[str]:
            with self._conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT table_name
                    FROM information_schema.tables
                    WHERE table_schema = %s AND table_type = 'BASE TABLE'
                    """,
                    (self._schema,),
                )
                return {str(row["table_name"]) for row in cur.fetchall()}

        return self._execute_wrap(_op)

    def _project_item(self, cur, item: DiscoveredItem) -> None:
        if not self._projection.enabled:
            return
        table_ref = (
            f'"{self._projection.schema}"."{self._projection.table}"'
            if self._projection.schema
            else f'"{self._projection.table}"'
        )
        columns = list(self._projection.column_map.keys())
        values: list[Any] = []
        for col in columns:
            val = resolve_projection_value(
                item,
                self._projection.column_map[col],
                source_prefix=self._projection.source_prefix,
            )
            if isinstance(val, (dict, list)):
                values.append(self._jsonb(val))
            else:
                values.append(val)
        col_sql = ", ".join(f'"{c}"' for c in columns)
        ph_sql = ", ".join("%s" for _ in columns)
        conflict_sql = ", ".join(f'"{c}"' for c in self._projection.conflict_columns)
        excluded_set = set(self._projection.conflict_columns) | set(
            self._projection.immutable_on_conflict
        )
        update_cols = [c for c in columns if c not in excluded_set]
        if update_cols:
            set_sql = ", ".join(f'"{c}" = EXCLUDED."{c}"' for c in update_cols)
            sql = (
                f"INSERT INTO {table_ref} ({col_sql}) VALUES ({ph_sql}) "
                f"ON CONFLICT ({conflict_sql}) DO UPDATE SET {set_sql}"
            )
        else:
            sql = (
                f"INSERT INTO {table_ref} ({col_sql}) VALUES ({ph_sql}) "
                f"ON CONFLICT ({conflict_sql}) DO NOTHING"
            )
        cur.execute(sql, values)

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

        def _op() -> tuple[DiscoveredItem, bool]:
            existing = self.get_item(sanitized.source, sanitized.source_id)
            with self._conn.cursor() as cur:
                if existing is None:
                    cur.execute(
                        f"""
                        INSERT INTO {self._tbl("items")} (
                            source, source_id, url, title, body, author, author_handle,
                            published_at, discovered_at, score, topics_json, lead_urls_json,
                            parent_id, pattern_name, profile_id, metadata_json
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            sanitized.source,
                            sanitized.source_id,
                            sanitized.url,
                            sanitized.title,
                            sanitized.body,
                            sanitized.author,
                            sanitized.author_handle,
                            sanitized.published_at,
                            sanitized.discovered_at,
                            sanitized.score,
                            self._scrub_json(sanitized.topics),
                            self._scrub_json(sanitized.lead_urls),
                            sanitized.parent_id,
                            sanitized.pattern_name,
                            sanitized.profile_id,
                            self._scrub_json(sanitized.metadata),
                        ),
                    )
                    self._project_item(cur, sanitized)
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
                cur.execute(
                    f"""
                    UPDATE {self._tbl("items")}
                    SET title = %s, body = %s, author = %s, author_handle = %s,
                        score = %s, topics_json = %s, lead_urls_json = %s, metadata_json = %s
                    WHERE source = %s AND source_id = %s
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
                self._project_item(cur, updated)
                self._conn.commit()
                return updated, False

        return self._execute_wrap(_op)

    def has_item(self, source: str, source_id: str) -> bool:
        def _op() -> bool:
            with self._conn.cursor() as cur:
                cur.execute(
                    f"SELECT 1 FROM {self._tbl('items')} WHERE source = %s AND source_id = %s",
                    (source, source_id),
                )
                return cur.fetchone() is not None

        return self._execute_wrap(_op)

    def get_item(self, source: str, source_id: str) -> DiscoveredItem | None:
        def _op() -> DiscoveredItem | None:
            with self._conn.cursor() as cur:
                cur.execute(
                    f"SELECT * FROM {self._tbl('items')} WHERE source = %s AND source_id = %s",
                    (source, source_id),
                )
                row = cur.fetchone()
                return _row_to_item(row) if row is not None else None

        return self._execute_wrap(_op)

    def list_items(
        self,
        *,
        source: str | None = None,
        limit: int = 100,
        min_score: float | None = None,
    ) -> list[DiscoveredItem]:
        def _op() -> list[DiscoveredItem]:
            clauses: list[str] = []
            params: list[Any] = []
            if source is not None:
                clauses.append("source = %s")
                params.append(source)
            if min_score is not None:
                clauses.append("score >= %s")
                params.append(min_score)
            where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            params.append(limit)
            with self._conn.cursor() as cur:
                cur.execute(
                    f"SELECT * FROM {self._tbl('items')} {where_sql} "
                    "ORDER BY discovered_at DESC LIMIT %s",
                    params,
                )
                return [_row_to_item(row) for row in cur.fetchall()]

        return self._execute_wrap(_op)

    def save_run(self, run: ExplorationRun) -> None:
        def _op() -> None:
            with self._conn.cursor() as cur:
                cur.execute(
                    f"""
                    INSERT INTO {self._tbl("runs")} (
                        run_id, started_at, finished_at, status, dry_run,
                        items_discovered, items_new, actions_executed, stop_reason, metadata_json
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT(run_id) DO UPDATE SET
                        finished_at = EXCLUDED.finished_at,
                        status = EXCLUDED.status,
                        items_discovered = EXCLUDED.items_discovered,
                        items_new = EXCLUDED.items_new,
                        actions_executed = EXCLUDED.actions_executed,
                        stop_reason = EXCLUDED.stop_reason,
                        metadata_json = EXCLUDED.metadata_json
                    """,
                    (
                        run.run_id,
                        run.started_at,
                        run.finished_at,
                        run.status,
                        bool(run.dry_run),
                        run.items_discovered,
                        run.items_new,
                        run.actions_executed,
                        self._scrub_text(run.stop_reason),
                        self._scrub_json(run.metadata),
                    ),
                )
            self._conn.commit()

        self._execute_wrap(_op)

    def get_run(self, run_id: str) -> ExplorationRun | None:
        def _op() -> ExplorationRun | None:
            with self._conn.cursor() as cur:
                cur.execute(
                    f"SELECT * FROM {self._tbl('runs')} WHERE run_id = %s",
                    (run_id,),
                )
                row = cur.fetchone()
                return _row_to_run(row) if row is not None else None

        return self._execute_wrap(_op)

    def latest_run(self) -> ExplorationRun | None:
        def _op() -> ExplorationRun | None:
            with self._conn.cursor() as cur:
                cur.execute(f"SELECT * FROM {self._tbl('runs')} ORDER BY started_at DESC LIMIT 1")
                row = cur.fetchone()
                return _row_to_run(row) if row is not None else None

        return self._execute_wrap(_op)

    def list_runs(self, *, limit: int = 100) -> list[ExplorationRun]:
        def _op() -> list[ExplorationRun]:
            with self._conn.cursor() as cur:
                cur.execute(
                    f"SELECT * FROM {self._tbl('runs')} ORDER BY started_at ASC LIMIT %s",
                    (limit,),
                )
                return [_row_to_run(row) for row in cur.fetchall()]

        return self._execute_wrap(_op)

    def record_action(self, action: ActionRecord) -> None:
        def _op() -> None:
            with self._conn.cursor() as cur:
                cur.execute(
                    f"""
                    INSERT INTO {self._tbl("actions")} (
                        action_id, run_id, profile_id, source, action_type, target_id,
                        target_url, status, dry_run, created_at, error, metadata_json
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT(action_id) DO UPDATE SET
                        status = EXCLUDED.status,
                        error = EXCLUDED.error,
                        metadata_json = EXCLUDED.metadata_json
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
                        bool(action.dry_run),
                        action.created_at,
                        self._scrub_text(action.error),
                        self._scrub_json(action.metadata),
                    ),
                )
            self._conn.commit()

        self._execute_wrap(_op)

    def has_executed_action(
        self,
        profile_id: str,
        source: str,
        action_type: str,
        target_id: str,
    ) -> bool:
        def _op() -> bool:
            with self._conn.cursor() as cur:
                cur.execute(
                    f"""
                    SELECT 1 FROM {self._tbl("actions")}
                    WHERE profile_id = %s AND source = %s AND action_type = %s
                      AND target_id = %s AND status = 'executed' AND dry_run = FALSE
                    LIMIT 1
                    """,
                    (profile_id, source, action_type, target_id),
                )
                return cur.fetchone() is not None

        return self._execute_wrap(_op)

    def list_actions(self, *, run_id: str | None = None, limit: int = 100) -> list[ActionRecord]:
        def _op() -> list[ActionRecord]:
            with self._conn.cursor() as cur:
                if run_id is not None:
                    cur.execute(
                        f"SELECT * FROM {self._tbl('actions')} "
                        "WHERE run_id = %s ORDER BY created_at DESC LIMIT %s",
                        (run_id, limit),
                    )
                else:
                    cur.execute(
                        f"SELECT * FROM {self._tbl('actions')} ORDER BY created_at DESC LIMIT %s",
                        (limit,),
                    )
                return [_row_to_action(row) for row in cur.fetchall()]

        return self._execute_wrap(_op)

    def record_budget_usage(
        self,
        profile_id: str,
        bucket: str,
        amount: int = 1,
        *,
        recorded_at: datetime | None = None,
    ) -> None:
        timestamp = recorded_at or utc_now()

        def _op() -> None:
            with self._conn.cursor() as cur:
                cur.execute(
                    f"""
                    INSERT INTO {self._tbl("budgets")} (profile_id, bucket, amount, recorded_at)
                    VALUES (%s, %s, %s, %s)
                    """,
                    (profile_id, bucket, amount, timestamp),
                )
            self._conn.commit()

        self._execute_wrap(_op)

    def get_budget_usage_24h(
        self,
        profile_id: str,
        bucket: str,
        *,
        now: datetime | None = None,
    ) -> int:
        current = now or utc_now()
        cutoff = current - timedelta(hours=24)

        def _op() -> int:
            with self._conn.cursor() as cur:
                cur.execute(
                    f"""
                    SELECT COALESCE(SUM(amount), 0) AS total
                    FROM {self._tbl("budgets")}
                    WHERE profile_id = %s AND bucket = %s AND recorded_at >= %s
                    """,
                    (profile_id, bucket, cutoff),
                )
                row = cur.fetchone()
                return int(row["total"]) if row is not None else 0

        return self._execute_wrap(_op)

    def list_budgets(self, *, limit: int = 1000) -> list[dict[str, Any]]:
        def _op() -> list[dict[str, Any]]:
            with self._conn.cursor() as cur:
                cur.execute(
                    f"SELECT profile_id, bucket, amount, recorded_at "
                    f"FROM {self._tbl('budgets')} ORDER BY id ASC LIMIT %s",
                    (limit,),
                )
                return [
                    {
                        "profile_id": str(row["profile_id"]),
                        "bucket": str(row["bucket"]),
                        "amount": int(row["amount"]),
                        "recorded_at": iso_to_dt(row["recorded_at"]) or utc_now(),
                    }
                    for row in cur.fetchall()
                ]

        return self._execute_wrap(_op)

    def save_circuit_state(self, state: CircuitState) -> None:
        def _op() -> None:
            with self._conn.cursor() as cur:
                cur.execute(
                    f"""
                    INSERT INTO {self._tbl("circuit_state")} (
                        profile_id, state, reason, opened_at, resume_after,
                        consecutive_failures, updated_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT(profile_id) DO UPDATE SET
                        state = EXCLUDED.state,
                        reason = EXCLUDED.reason,
                        opened_at = EXCLUDED.opened_at,
                        resume_after = EXCLUDED.resume_after,
                        consecutive_failures = EXCLUDED.consecutive_failures,
                        updated_at = EXCLUDED.updated_at
                    """,
                    (
                        state.profile_id,
                        state.state,
                        self._scrub_text(state.reason),
                        state.opened_at,
                        state.resume_after,
                        state.consecutive_failures,
                        state.updated_at,
                    ),
                )
            self._conn.commit()

        self._execute_wrap(_op)

    def get_circuit_state(self, profile_id: str) -> CircuitState | None:
        def _op() -> CircuitState | None:
            with self._conn.cursor() as cur:
                cur.execute(
                    f"SELECT * FROM {self._tbl('circuit_state')} WHERE profile_id = %s",
                    (profile_id,),
                )
                row = cur.fetchone()
                return _row_to_circuit_state(row) if row is not None else None

        return self._execute_wrap(_op)

    def list_circuit_states(self) -> list[CircuitState]:
        def _op() -> list[CircuitState]:
            with self._conn.cursor() as cur:
                cur.execute(f"SELECT * FROM {self._tbl('circuit_state')} ORDER BY profile_id ASC")
                return [_row_to_circuit_state(row) for row in cur.fetchall()]

        return self._execute_wrap(_op)

    def record_triage_event(self, event: TriageEvent) -> None:
        def _op() -> None:
            with self._conn.cursor() as cur:
                cur.execute(
                    f"""
                    INSERT INTO {self._tbl("triage_events")} (
                        event_id, run_id, source, intent, severity, kind, summary,
                        diagnostic_dir, screenshot_path, axtree_path, created_at, metadata_json
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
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
                        event.created_at,
                        self._scrub_json(event.metadata),
                    ),
                )
            self._conn.commit()

        self._execute_wrap(_op)

    def list_triage_events(self, *, limit: int = 50) -> list[TriageEvent]:
        def _op() -> list[TriageEvent]:
            with self._conn.cursor() as cur:
                cur.execute(
                    f"SELECT * FROM {self._tbl('triage_events')} ORDER BY created_at DESC LIMIT %s",
                    (limit,),
                )
                return [_row_to_triage_event(row) for row in cur.fetchall()]

        return self._execute_wrap(_op)

    def enqueue_chrome_bookmark(self, job: ChromeBookmarkJob) -> tuple[ChromeBookmarkJob, bool]:
        clean_url = self._scrub_text(job.url)

        def _op() -> tuple[ChromeBookmarkJob, bool]:
            with self._conn.cursor() as cur:
                cur.execute(
                    f"SELECT * FROM {self._tbl('chrome_bookmark_queue')} WHERE url = %s",
                    (clean_url,),
                )
                existing = cur.fetchone()
                if existing is not None:
                    return _row_to_chrome_job(existing), False
                clean_job = job.model_copy(
                    update={
                        "url": clean_url,
                        "title": self._scrub_text(job.title),
                        "folder": self._scrub_text(job.folder),
                    }
                )
                cur.execute(
                    f"""
                    INSERT INTO {self._tbl("chrome_bookmark_queue")} (
                        job_id, url, title, folder, source, source_id,
                        status, created_at, pulled_at, acked_at, error
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        clean_job.job_id,
                        clean_job.url,
                        clean_job.title,
                        clean_job.folder,
                        clean_job.source,
                        clean_job.source_id,
                        clean_job.status,
                        clean_job.created_at,
                        clean_job.pulled_at,
                        clean_job.acked_at,
                        clean_job.error,
                    ),
                )
            self._conn.commit()
            return clean_job, True

        return self._execute_wrap(_op)

    def pull_bookmark_queue(self, *, limit: int = 50) -> list[ChromeBookmarkJob]:
        now_dt = utc_now()

        def _op() -> list[ChromeBookmarkJob]:
            with self._conn.cursor() as cur:
                cur.execute(
                    f"""
                    WITH picked AS (
                        SELECT job_id FROM {self._tbl("chrome_bookmark_queue")}
                        WHERE status = 'pending'
                        ORDER BY created_at ASC
                        LIMIT %s
                        FOR UPDATE SKIP LOCKED
                    )
                    UPDATE {self._tbl("chrome_bookmark_queue")} q
                    SET status = 'pulled', pulled_at = %s
                    FROM picked
                    WHERE q.job_id = picked.job_id
                    RETURNING q.*
                    """,
                    (limit, now_dt),
                )
                rows = cur.fetchall()
            self._conn.commit()
            rows.sort(key=lambda r: r["created_at"])
            return [_row_to_chrome_job(row) for row in rows]

        return self._execute_wrap(_op)

    def ack_chrome_bookmark(
        self,
        job_id: str,
        *,
        ok: bool = True,
        error: str = "",
    ) -> bool:
        def _op() -> bool:
            with self._conn.cursor() as cur:
                cur.execute(
                    f"SELECT status FROM {self._tbl('chrome_bookmark_queue')} WHERE job_id = %s",
                    (job_id,),
                )
                row = cur.fetchone()
                if row is None:
                    return False
                if row["status"] == "acked" and ok:
                    return True
                now_dt = utc_now()
                if ok:
                    cur.execute(
                        f"""
                        UPDATE {self._tbl("chrome_bookmark_queue")}
                        SET status = 'acked', acked_at = %s, error = ''
                        WHERE job_id = %s
                        """,
                        (now_dt, job_id),
                    )
                else:
                    cur.execute(
                        f"""
                        UPDATE {self._tbl("chrome_bookmark_queue")}
                        SET status = 'failed', error = %s
                        WHERE job_id = %s
                        """,
                        (self._scrub_text(error), job_id),
                    )
            self._conn.commit()
            return True

        return self._execute_wrap(_op)

    def list_bookmark_queue(
        self,
        *,
        status: str | None = None,
        limit: int = 100,
    ) -> list[ChromeBookmarkJob]:
        def _op() -> list[ChromeBookmarkJob]:
            with self._conn.cursor() as cur:
                if status is not None:
                    cur.execute(
                        f"""
                        SELECT * FROM {self._tbl("chrome_bookmark_queue")}
                        WHERE status = %s
                        ORDER BY created_at ASC
                        LIMIT %s
                        """,
                        (status, limit),
                    )
                else:
                    cur.execute(
                        f"""
                        SELECT * FROM {self._tbl("chrome_bookmark_queue")}
                        ORDER BY created_at ASC
                        LIMIT %s
                        """,
                        (limit,),
                    )
                return [_row_to_chrome_job(row) for row in cur.fetchall()]

        return self._execute_wrap(_op)


def _row_to_item(row: dict[str, Any]) -> DiscoveredItem:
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


def _row_to_run(row: dict[str, Any]) -> ExplorationRun:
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


def _row_to_action(row: dict[str, Any]) -> ActionRecord:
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


def _row_to_circuit_state(row: dict[str, Any]) -> CircuitState:
    return CircuitState(
        profile_id=row["profile_id"],
        state=row["state"],
        reason=row["reason"],
        opened_at=iso_to_dt(row["opened_at"]),
        resume_after=iso_to_dt(row["resume_after"]),
        consecutive_failures=int(row["consecutive_failures"]),
        updated_at=iso_to_dt(row["updated_at"]) or utc_now(),
    )


def _row_to_triage_event(row: dict[str, Any]) -> TriageEvent:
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


def _row_to_chrome_job(row: dict[str, Any]) -> ChromeBookmarkJob:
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
