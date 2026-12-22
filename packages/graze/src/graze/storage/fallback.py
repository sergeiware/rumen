"""Fallback-capable storage orchestrator, factory, replay, and SQLite migration."""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any

from graze.config import GrazeConfig
from graze.models import (
    ActionRecord,
    ChromeBookmarkJob,
    CircuitState,
    DiscoveredItem,
    ExplorationRun,
    TriageEvent,
)
from graze.redaction import Redactor
from graze.storage.base import (
    MigrationSummary,
    ReplaySummary,
    StorageBackend,
    StorageStatus,
    StorageUnavailableError,
    iso_to_dt,
)
from graze.storage.postgres import PostgresStorageBackend, ProjectionSpec
from graze.storage.sqlite import SqliteStorageBackend


class FallbackStorageBackend:
    """Routes operations to a primary backend with automatic SQLite fallback and replay."""

    def __init__(
        self,
        *,
        configured_backend: str,
        primary: StorageBackend | None,
        fallback: SqliteStorageBackend,
        fallback_enabled: bool = True,
        projection_enabled: bool = False,
        last_primary_error: str = "",
    ) -> None:
        self._configured_backend = configured_backend
        self._primary = primary
        self._fallback = fallback
        self._fallback_enabled = fallback_enabled
        self._projection_enabled = projection_enabled
        self._last_primary_error = last_primary_error

    @property
    def backend_name(self) -> str:
        if self._primary is not None:
            return self._primary.backend_name
        return "sqlite"

    @property
    def primary(self) -> StorageBackend | None:
        return self._primary

    @property
    def fallback(self) -> SqliteStorageBackend:
        return self._fallback

    @property
    def fallback_active(self) -> bool:
        return self._configured_backend != "sqlite" and self._primary is None

    def close(self) -> None:
        if self._primary is not None:
            self._primary.close()
        self._fallback.close()

    def __enter__(self) -> FallbackStorageBackend:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def health_check(self) -> bool:
        if self._primary is not None and self._primary.health_check():
            return True
        if self._fallback_enabled:
            return self._fallback.health_check()
        return False

    def storage_status(self) -> StorageStatus:
        active = self._primary.backend_name if self._primary is not None else "sqlite"
        if self.fallback_active:
            active = "sqlite (fallback)"
        return StorageStatus(
            configured_backend=self._configured_backend,
            active_backend=active,
            fallback_enabled=self._fallback_enabled,
            fallback_active=self.fallback_active,
            pending_replay=self._fallback.pending_replay_count(),
            projection_enabled=self._projection_enabled,
            last_primary_error=self._last_primary_error,
        )

    def _demote_primary(self, exc: Exception) -> None:
        self._last_primary_error = str(exc) or type(exc).__name__
        if self._primary is not None:
            self._primary.close()
            self._primary = None

    def _read(self, primary_fn, fallback_fn):
        if self._primary is not None:
            try:
                return primary_fn(self._primary)
            except StorageUnavailableError as exc:
                if not self._fallback_enabled:
                    raise
                self._demote_primary(exc)
        return fallback_fn(self._fallback)

    def _write(
        self,
        primary_fn,
        fallback_fn,
        *,
        replay_kind: str,
        replay_id: str,
        replay_payload: dict[str, Any],
    ):
        if self._primary is not None:
            try:
                return primary_fn(self._primary)
            except StorageUnavailableError as exc:
                if not self._fallback_enabled:
                    raise
                self._demote_primary(exc)
        result = fallback_fn(self._fallback)
        if self._configured_backend != "sqlite":
            self._fallback.enqueue_replay(replay_kind, replay_id, replay_payload)
        return result

    def replay_pending(self, *, limit: int = 1000) -> ReplaySummary:
        """Replay queued SQLite fallback writes into the primary backend idempotently."""
        if self._primary is None:
            return ReplaySummary(
                replayed=0,
                failed=0,
                remaining=self._fallback.pending_replay_count(),
            )
        entries = self._fallback.list_pending_replay(limit=limit)
        replayed = 0
        failed = 0
        for entry in entries:
            kind = entry["entity_kind"]
            payload = entry["payload"]
            try:
                if kind == "item":
                    self._primary.upsert_item(DiscoveredItem.model_validate(payload))
                elif kind == "run":
                    self._primary.save_run(ExplorationRun.model_validate(payload))
                elif kind == "action":
                    self._primary.record_action(ActionRecord.model_validate(payload))
                elif kind == "budget":
                    self._primary.record_budget_usage(
                        str(payload["profile_id"]),
                        str(payload["bucket"]),
                        int(payload.get("amount", 1)),
                        recorded_at=iso_to_dt(payload.get("recorded_at")),
                    )
                elif kind == "circuit_state":
                    self._primary.save_circuit_state(CircuitState.model_validate(payload))
                elif kind == "triage_event":
                    self._primary.record_triage_event(TriageEvent.model_validate(payload))
                elif kind == "chrome_bookmark":
                    self._primary.enqueue_chrome_bookmark(ChromeBookmarkJob.model_validate(payload))
                self._fallback.mark_replayed(entry["id"])
                replayed += 1
            except StorageUnavailableError as exc:
                self._demote_primary(exc)
                failed += 1
                break
            except Exception:
                failed += 1
        return ReplaySummary(
            replayed=replayed,
            failed=failed,
            remaining=self._fallback.pending_replay_count(),
        )

    def table_names(self) -> set[str]:
        return self._read(lambda b: b.table_names(), lambda b: b.table_names())

    def upsert_item(self, item: DiscoveredItem) -> tuple[DiscoveredItem, bool]:
        return self._write(
            lambda b: b.upsert_item(item),
            lambda b: b.upsert_item(item),
            replay_kind="item",
            replay_id=f"{item.source}:{item.source_id}",
            replay_payload=item.model_dump(mode="json"),
        )

    def has_item(self, source: str, source_id: str) -> bool:
        return self._read(
            lambda b: b.has_item(source, source_id),
            lambda b: b.has_item(source, source_id),
        )

    def get_item(self, source: str, source_id: str) -> DiscoveredItem | None:
        return self._read(
            lambda b: b.get_item(source, source_id),
            lambda b: b.get_item(source, source_id),
        )

    def list_items(
        self,
        *,
        source: str | None = None,
        limit: int = 100,
        min_score: float | None = None,
    ) -> list[DiscoveredItem]:
        return self._read(
            lambda b: b.list_items(source=source, limit=limit, min_score=min_score),
            lambda b: b.list_items(source=source, limit=limit, min_score=min_score),
        )

    def save_run(self, run: ExplorationRun) -> None:
        self._write(
            lambda b: b.save_run(run),
            lambda b: b.save_run(run),
            replay_kind="run",
            replay_id=run.run_id,
            replay_payload=run.model_dump(mode="json"),
        )

    def get_run(self, run_id: str) -> ExplorationRun | None:
        return self._read(lambda b: b.get_run(run_id), lambda b: b.get_run(run_id))

    def latest_run(self) -> ExplorationRun | None:
        return self._read(lambda b: b.latest_run(), lambda b: b.latest_run())

    def list_runs(self, *, limit: int = 100) -> list[ExplorationRun]:
        return self._read(
            lambda b: b.list_runs(limit=limit),
            lambda b: b.list_runs(limit=limit),
        )

    def record_action(self, action: ActionRecord) -> None:
        self._write(
            lambda b: b.record_action(action),
            lambda b: b.record_action(action),
            replay_kind="action",
            replay_id=action.action_id,
            replay_payload=action.model_dump(mode="json"),
        )

    def has_executed_action(
        self,
        profile_id: str,
        source: str,
        action_type: str,
        target_id: str,
    ) -> bool:
        return self._read(
            lambda b: b.has_executed_action(profile_id, source, action_type, target_id),
            lambda b: b.has_executed_action(profile_id, source, action_type, target_id),
        )

    def list_actions(self, *, run_id: str | None = None, limit: int = 100) -> list[ActionRecord]:
        return self._read(
            lambda b: b.list_actions(run_id=run_id, limit=limit),
            lambda b: b.list_actions(run_id=run_id, limit=limit),
        )

    def record_budget_usage(
        self,
        profile_id: str,
        bucket: str,
        amount: int = 1,
        *,
        recorded_at: datetime | None = None,
    ) -> None:
        self._write(
            lambda b: b.record_budget_usage(profile_id, bucket, amount, recorded_at=recorded_at),
            lambda b: b.record_budget_usage(profile_id, bucket, amount, recorded_at=recorded_at),
            replay_kind="budget",
            replay_id=f"{profile_id}:{bucket}",
            replay_payload={
                "profile_id": profile_id,
                "bucket": bucket,
                "amount": amount,
                "recorded_at": recorded_at.isoformat() if recorded_at else None,
            },
        )

    def get_budget_usage_24h(
        self,
        profile_id: str,
        bucket: str,
        *,
        now: datetime | None = None,
    ) -> int:
        return self._read(
            lambda b: b.get_budget_usage_24h(profile_id, bucket, now=now),
            lambda b: b.get_budget_usage_24h(profile_id, bucket, now=now),
        )

    def list_budgets(self, *, limit: int = 1000) -> list[dict[str, Any]]:
        return self._read(
            lambda b: b.list_budgets(limit=limit),
            lambda b: b.list_budgets(limit=limit),
        )

    def save_circuit_state(self, state: CircuitState) -> None:
        self._write(
            lambda b: b.save_circuit_state(state),
            lambda b: b.save_circuit_state(state),
            replay_kind="circuit_state",
            replay_id=state.profile_id,
            replay_payload=state.model_dump(mode="json"),
        )

    def get_circuit_state(self, profile_id: str) -> CircuitState | None:
        return self._read(
            lambda b: b.get_circuit_state(profile_id),
            lambda b: b.get_circuit_state(profile_id),
        )

    def list_circuit_states(self) -> list[CircuitState]:
        return self._read(
            lambda b: b.list_circuit_states(),
            lambda b: b.list_circuit_states(),
        )

    def record_triage_event(self, event: TriageEvent) -> None:
        self._write(
            lambda b: b.record_triage_event(event),
            lambda b: b.record_triage_event(event),
            replay_kind="triage_event",
            replay_id=event.event_id,
            replay_payload=event.model_dump(mode="json"),
        )

    def list_triage_events(self, *, limit: int = 50) -> list[TriageEvent]:
        return self._read(
            lambda b: b.list_triage_events(limit=limit),
            lambda b: b.list_triage_events(limit=limit),
        )

    def enqueue_chrome_bookmark(self, job: ChromeBookmarkJob) -> tuple[ChromeBookmarkJob, bool]:
        return self._write(
            lambda b: b.enqueue_chrome_bookmark(job),
            lambda b: b.enqueue_chrome_bookmark(job),
            replay_kind="chrome_bookmark",
            replay_id=job.url,
            replay_payload=job.model_dump(mode="json"),
        )

    def pull_bookmark_queue(self, *, limit: int = 50) -> list[ChromeBookmarkJob]:
        return self._read(
            lambda b: b.pull_bookmark_queue(limit=limit),
            lambda b: b.pull_bookmark_queue(limit=limit),
        )

    def ack_chrome_bookmark(
        self,
        job_id: str,
        *,
        ok: bool = True,
        error: str = "",
    ) -> bool:
        return self._read(
            lambda b: b.ack_chrome_bookmark(job_id, ok=ok, error=error),
            lambda b: b.ack_chrome_bookmark(job_id, ok=ok, error=error),
        )

    def list_bookmark_queue(
        self,
        *,
        status: str | None = None,
        limit: int = 100,
    ) -> list[ChromeBookmarkJob]:
        return self._read(
            lambda b: b.list_bookmark_queue(status=status, limit=limit),
            lambda b: b.list_bookmark_queue(status=status, limit=limit),
        )


def open_storage_backend(
    config: GrazeConfig,
    *,
    redactor: Redactor | None = None,
) -> FallbackStorageBackend:
    """Instantiate the configured storage backend with call-time DSN resolution and fallback."""
    storage_cfg = config.storage
    sqlite_raw = storage_cfg.sqlite.path or config.run.db_path
    sqlite_path = sqlite_raw if sqlite_raw == ":memory:" else GrazeConfig.resolve_path(sqlite_raw)
    fallback_store = SqliteStorageBackend(sqlite_path, redactor=redactor)
    fallback_enabled = storage_cfg.fallback == "sqlite"

    if storage_cfg.backend == "sqlite":
        return FallbackStorageBackend(
            configured_backend="sqlite",
            primary=None,
            fallback=fallback_store,
            fallback_enabled=False,
            projection_enabled=False,
        )

    pg_cfg = storage_cfg.postgres
    proj_cfg = pg_cfg.projection
    projection = ProjectionSpec(
        enabled=proj_cfg.enabled,
        schema=proj_cfg.schema_name,
        table=proj_cfg.table,
        conflict_columns=tuple(proj_cfg.conflict_columns),
        source_prefix=proj_cfg.source_prefix,
        column_map=dict(proj_cfg.column_map),
        immutable_on_conflict=tuple(proj_cfg.immutable_on_conflict),
    )

    dsn = os.environ.get(pg_cfg.dsn_env, "").strip()
    primary: StorageBackend | None = None
    last_error = ""
    if not dsn:
        last_error = f"environment variable {pg_cfg.dsn_env} is unset"
        if not fallback_enabled:
            fallback_store.close()
            raise StorageUnavailableError(last_error)
    else:
        try:
            primary = PostgresStorageBackend(
                dsn,
                schema=pg_cfg.schema_name,
                connect_timeout_seconds=pg_cfg.connect_timeout_seconds,
                projection=projection,
                redactor=redactor,
            )
        except StorageUnavailableError as exc:
            last_error = str(exc)
            if not fallback_enabled:
                fallback_store.close()
                raise

    backend = FallbackStorageBackend(
        configured_backend=storage_cfg.backend,
        primary=primary,
        fallback=fallback_store,
        fallback_enabled=fallback_enabled,
        projection_enabled=projection.enabled,
        last_primary_error=last_error,
    )
    if primary is not None and storage_cfg.replay_on_connect:
        backend.replay_pending()
    return backend


def migrate_storage(source: StorageBackend, target: StorageBackend) -> MigrationSummary:
    """Idempotently copy all records from one storage backend into another."""
    items = source.list_items(limit=100_000)
    for item in items:
        target.upsert_item(item)

    runs = source.list_runs(limit=100_000)
    for run in runs:
        target.save_run(run)

    actions = source.list_actions(limit=100_000)
    for action in actions:
        target.record_action(action)

    budgets = source.list_budgets(limit=100_000)
    for budget in budgets:
        target.record_budget_usage(
            budget["profile_id"],
            budget["bucket"],
            budget["amount"],
            recorded_at=budget["recorded_at"],
        )

    states = source.list_circuit_states()
    for state in states:
        target.save_circuit_state(state)

    events = source.list_triage_events(limit=100_000)
    for event in events:
        target.record_triage_event(event)

    bookmarks = source.list_bookmark_queue(limit=100_000)
    for job in bookmarks:
        target.enqueue_chrome_bookmark(job)

    return MigrationSummary(
        items=len(items),
        runs=len(runs),
        actions=len(actions),
        budgets=len(budgets),
        circuit_states=len(states),
        triage_events=len(events),
        chrome_bookmarks=len(bookmarks),
    )
