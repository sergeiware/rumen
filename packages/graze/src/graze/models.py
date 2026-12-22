"""Core Pydantic v2 data models for graze."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def new_id() -> str:
    """Return a compact random hexadecimal identifier."""
    return uuid4().hex


class DiscoveredItem(BaseModel):
    """Normalized item discovered from any configured source."""

    source: str
    source_id: str
    url: str
    title: str = ""
    body: str = ""
    author: str = ""
    author_handle: str = ""
    published_at: datetime | None = None
    discovered_at: datetime = Field(default_factory=utc_now)
    score: float = 0.0
    topics: list[str] = Field(default_factory=list)
    lead_urls: list[str] = Field(default_factory=list)
    parent_id: str | None = None
    pattern_name: str = ""
    profile_id: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class ExplorationRun(BaseModel):
    """Summary record for one exploration execution."""

    run_id: str = Field(default_factory=new_id)
    started_at: datetime = Field(default_factory=utc_now)
    finished_at: datetime | None = None
    status: Literal["running", "completed", "halted", "failed"] = "running"
    dry_run: bool = True
    items_discovered: int = 0
    items_new: int = 0
    actions_executed: int = 0
    stop_reason: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class ActionRecord(BaseModel):
    """Audit record for a planned or executed account action."""

    action_id: str = Field(default_factory=new_id)
    run_id: str = ""
    profile_id: str = ""
    source: str
    action_type: Literal["follow", "bookmark", "chrome_bookmark"]
    target_id: str
    target_url: str = ""
    status: Literal["planned", "executed", "skipped", "failed"] = "planned"
    dry_run: bool = True
    created_at: datetime = Field(default_factory=utc_now)
    error: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class TriageEvent(BaseModel):
    """Diagnostic record emitted when UI drift or an anomaly requires triage."""

    event_id: str = Field(default_factory=new_id)
    run_id: str = ""
    source: str = ""
    intent: str = ""
    severity: Literal["info", "warning", "error", "critical"] = "warning"
    kind: str = "drift"
    summary: str = ""
    diagnostic_dir: str = ""
    screenshot_path: str = ""
    axtree_path: str = ""
    created_at: datetime = Field(default_factory=utc_now)
    metadata: dict[str, Any] = Field(default_factory=dict)


class CircuitState(BaseModel):
    """Persisted circuit-breaker state for a profile."""

    profile_id: str
    state: Literal["CLOSED", "THROTTLED", "OPEN"] = "CLOSED"
    reason: str = ""
    opened_at: datetime | None = None
    resume_after: datetime | None = None
    consecutive_failures: int = 0
    updated_at: datetime = Field(default_factory=utc_now)


class ChallengeSignal(BaseModel):
    """Normalized HTTP or page signal inspected by the circuit breaker."""

    source: str = "twitter"
    profile_id: str = ""
    url: str = ""
    status_code: int | None = None
    error_codes: list[int] = Field(default_factory=list)
    body_snippet: str = ""
    headers: dict[str, str] = Field(default_factory=dict)


class UIMapEntry(BaseModel):
    """Versioned selector and ARIA fallback entry for a UI intent."""

    intent: str
    primary_selector: str
    fallback_selectors: list[str] = Field(default_factory=list)
    aria_role: str = ""
    aria_name: str = ""
    version: int = 1
    last_healed_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChromeBookmarkJob(BaseModel):
    """Queued bookmark item consumed by the Chrome MV3 Native Messaging host."""

    job_id: str = Field(default_factory=new_id)
    url: str
    title: str
    folder: str = "Graze"
    source: str = ""
    source_id: str = ""
    status: Literal["pending", "pulled", "acked", "failed"] = "pending"
    created_at: datetime = Field(default_factory=utc_now)
    pulled_at: datetime | None = None
    acked_at: datetime | None = None
    error: str = ""
