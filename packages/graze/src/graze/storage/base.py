"""Pluggable storage port, projection mapping, and status models for graze."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Protocol, runtime_checkable

from graze.models import (
    ActionRecord,
    ChromeBookmarkJob,
    CircuitState,
    DiscoveredItem,
    ExplorationRun,
    TriageEvent,
    utc_now,
)

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ALLOWED_PROJECTION_SOURCES = frozenset(
    {
        "source",
        "prefixed_source",
        "source_id",
        "qualified_source_id",
        "url",
        "title",
        "body",
        "author",
        "author_handle",
        "published_at",
        "discovered_at",
        "score",
        "topics",
        "lead_urls",
        "metadata",
        "link_metadata",
        "parent_id",
        "pattern_name",
        "profile_id",
    }
)


class StorageError(RuntimeError):
    """Base error for graze storage operations."""


class StorageUnavailableError(StorageError):
    """Raised when a configured storage backend cannot be reached."""


@dataclass(frozen=True)
class StorageStatus:
    """Observable runtime state of the configured and active storage backends."""

    configured_backend: str
    active_backend: str
    fallback_enabled: bool
    fallback_active: bool
    pending_replay: int
    projection_enabled: bool
    last_primary_error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "configured_backend": self.configured_backend,
            "active_backend": self.active_backend,
            "fallback_enabled": self.fallback_enabled,
            "fallback_active": self.fallback_active,
            "pending_replay": self.pending_replay,
            "projection_enabled": self.projection_enabled,
            "last_primary_error": self.last_primary_error,
        }


@dataclass(frozen=True)
class ReplaySummary:
    """Counts produced when replaying queued fallback writes into the primary backend."""

    replayed: int
    failed: int
    remaining: int

    def to_dict(self) -> dict[str, int]:
        return {
            "replayed": self.replayed,
            "failed": self.failed,
            "remaining": self.remaining,
        }


@dataclass(frozen=True)
class MigrationSummary:
    """Counts produced when migrating rows from SQLite into another storage backend."""

    items: int
    runs: int
    actions: int
    budgets: int
    circuit_states: int
    triage_events: int
    chrome_bookmarks: int

    def to_dict(self) -> dict[str, int]:
        return {
            "items": self.items,
            "runs": self.runs,
            "actions": self.actions,
            "budgets": self.budgets,
            "circuit_states": self.circuit_states,
            "triage_events": self.triage_events,
            "chrome_bookmarks": self.chrome_bookmarks,
        }


def validate_sql_identifier(name: str, *, label: str = "identifier") -> str:
    """Validate an unquoted SQL schema, table, or column identifier."""
    cleaned = name.strip()
    if not cleaned or not _IDENT_RE.match(cleaned):
        raise StorageError(f"invalid SQL {label}: {name!r}")
    return cleaned


def dt_to_iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


def iso_to_dt(value: str | datetime | None) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed


def resolve_projection_value(
    item: DiscoveredItem,
    expr: str,
    *,
    source_prefix: str = "graze:",
) -> Any:
    """Evaluate a declarative projection column expression against a DiscoveredItem."""
    if expr.startswith("literal:"):
        return expr[len("literal:") :]
    if expr.startswith("json:"):
        inner = expr[len("json:") :]
        value = resolve_projection_value(item, inner, source_prefix=source_prefix)
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    if expr not in _ALLOWED_PROJECTION_SOURCES:
        raise StorageError(f"unsupported projection expression: {expr!r}")

    published = item.published_at or item.discovered_at or utc_now()
    if expr == "source":
        return item.source
    if expr == "prefixed_source":
        return f"{source_prefix}{item.source}" if source_prefix else item.source
    if expr == "source_id":
        return item.source_id
    if expr == "qualified_source_id":
        return f"{item.source}:{item.source_id}"
    if expr == "url":
        return item.url
    if expr == "title":
        return item.title or item.url
    if expr == "body":
        return item.body
    if expr == "author":
        return item.author or item.author_handle or None
    if expr == "author_handle":
        return item.author_handle or None
    if expr == "published_at":
        return published
    if expr == "discovered_at":
        return item.discovered_at
    if expr == "score":
        return item.score
    if expr == "topics":
        return list(item.topics)
    if expr == "lead_urls":
        return list(item.lead_urls)
    if expr == "metadata":
        return dict(item.metadata)
    if expr == "link_metadata":
        return {
            **item.metadata,
            "graze_origin_source": item.source,
            "graze_score": item.score,
            "links": list(item.lead_urls),
            "topics": list(item.topics),
            "pattern_name": item.pattern_name,
            "profile_id": item.profile_id,
        }
    if expr == "parent_id":
        return item.parent_id
    if expr == "pattern_name":
        return item.pattern_name
    return item.profile_id


@runtime_checkable
class StorageBackend(Protocol):
    """Protocol implemented by every graze persistence backend."""

    @property
    def backend_name(self) -> str: ...

    def close(self) -> None: ...

    def __enter__(self) -> StorageBackend: ...

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None: ...

    def health_check(self) -> bool: ...

    def storage_status(self) -> StorageStatus: ...

    def table_names(self) -> set[str]: ...

    def upsert_item(self, item: DiscoveredItem) -> tuple[DiscoveredItem, bool]: ...

    def has_item(self, source: str, source_id: str) -> bool: ...

    def get_item(self, source: str, source_id: str) -> DiscoveredItem | None: ...

    def list_items(
        self,
        *,
        source: str | None = None,
        limit: int = 100,
        min_score: float | None = None,
    ) -> list[DiscoveredItem]: ...

    def save_run(self, run: ExplorationRun) -> None: ...

    def get_run(self, run_id: str) -> ExplorationRun | None: ...

    def latest_run(self) -> ExplorationRun | None: ...

    def list_runs(self, *, limit: int = 100) -> list[ExplorationRun]: ...

    def record_action(self, action: ActionRecord) -> None: ...

    def has_executed_action(
        self,
        profile_id: str,
        source: str,
        action_type: str,
        target_id: str,
    ) -> bool: ...

    def list_actions(
        self, *, run_id: str | None = None, limit: int = 100
    ) -> list[ActionRecord]: ...

    def record_budget_usage(
        self,
        profile_id: str,
        bucket: str,
        amount: int = 1,
        *,
        recorded_at: datetime | None = None,
    ) -> None: ...

    def get_budget_usage_24h(
        self,
        profile_id: str,
        bucket: str,
        *,
        now: datetime | None = None,
    ) -> int: ...

    def list_budgets(self, *, limit: int = 1000) -> list[dict[str, Any]]: ...

    def save_circuit_state(self, state: CircuitState) -> None: ...

    def get_circuit_state(self, profile_id: str) -> CircuitState | None: ...

    def list_circuit_states(self) -> list[CircuitState]: ...

    def record_triage_event(self, event: TriageEvent) -> None: ...

    def list_triage_events(self, *, limit: int = 50) -> list[TriageEvent]: ...

    def enqueue_chrome_bookmark(self, job: ChromeBookmarkJob) -> tuple[ChromeBookmarkJob, bool]: ...

    def pull_bookmark_queue(self, *, limit: int = 50) -> list[ChromeBookmarkJob]: ...

    def ack_chrome_bookmark(
        self,
        job_id: str,
        *,
        ok: bool = True,
        error: str = "",
    ) -> bool: ...

    def list_bookmark_queue(
        self,
        *,
        status: str | None = None,
        limit: int = 100,
    ) -> list[ChromeBookmarkJob]: ...
