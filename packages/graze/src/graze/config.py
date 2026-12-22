"""Typed Pydantic v2 TOML configuration loader for graze."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SqliteStorageConfig(BaseModel):
    """SQLite storage backend configuration."""

    path: str = ""


class ProjectionConfig(BaseModel):
    """Declarative mapping for projecting discovered items into an external Postgres table."""

    model_config = ConfigDict(populate_by_name=True)

    enabled: bool = False
    schema_name: str = Field(default="", alias="schema")
    table: str = ""
    conflict_columns: list[str] = Field(default_factory=lambda: ["source", "source_id"])
    source_prefix: str = "graze:"
    column_map: dict[str, str] = Field(default_factory=dict)
    immutable_on_conflict: list[str] = Field(default_factory=lambda: ["ingested_at"])


class PostgresStorageConfig(BaseModel):
    """PostgreSQL storage backend configuration (DSN referenced by env var name only)."""

    model_config = ConfigDict(populate_by_name=True)

    dsn_env: str = "GRAZE_DATABASE_URL"
    schema_name: str = Field(default="graze", alias="schema")
    connect_timeout_seconds: int = Field(default=5, ge=1, le=120)
    projection: ProjectionConfig = Field(default_factory=ProjectionConfig)


class StorageConfig(BaseModel):
    """Config-driven backend selection, fallback, and replay behavior."""

    backend: Literal["sqlite", "postgres"] = "sqlite"
    fallback: Literal["sqlite", "none"] = "sqlite"
    replay_on_connect: bool = True
    sqlite: SqliteStorageConfig = Field(default_factory=SqliteStorageConfig)
    postgres: PostgresStorageConfig = Field(default_factory=PostgresStorageConfig)


class RunConfig(BaseModel):
    """Top-level run bounds and local storage paths."""

    max_duration_seconds: int = Field(default=1800, gt=0)
    max_total_items: int = Field(default=200, gt=0)
    dry_run: bool = True
    db_path: str = "~/.local/share/graze/graze.db"
    diagnostics_dir: str = "~/.local/state/graze/diagnostics"
    ui_map_path: str = "~/.local/state/graze/ui_map.json"


class PacingConfig(BaseModel):
    """Human-like pacing delays and rolling 24-hour budgets."""

    read_delay_mean_s: float = Field(default=5.0, ge=0.0)
    read_delay_sigma: float = Field(default=0.45, ge=0.0)
    write_delay_mean_s: float = Field(default=25.0, ge=0.0)
    write_delay_sigma: float = Field(default=0.35, ge=0.0)
    pause_every_n: int = Field(default=8, ge=0)
    pause_range_s: tuple[float, float] = (25.0, 70.0)
    daily_read_budget: int = Field(default=250, ge=0)
    daily_follow_budget: int = Field(default=15, ge=0)
    daily_bookmark_budget: int = Field(default=40, ge=0)
    soft_throttle_remaining_ratio: float = Field(default=0.15, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_pause_range(self) -> PacingConfig:
        """Ensure pause_range_s bounds are non-negative and ordered."""
        low, high = self.pause_range_s
        if low < 0.0 or high < 0.0 or low > high:
            raise ValueError("pause_range_s must satisfy 0 <= low <= high")
        return self


class ConvergenceConfig(BaseModel):
    """Novelty and watermark stopping thresholds."""

    min_novelty_rate: float = Field(default=0.10, ge=0.0, le=1.0)
    novelty_window: int = Field(default=2, ge=1)
    max_consecutive_seen: int = Field(default=12, ge=1)
    max_depth: int = Field(default=2, ge=0)


class ProfileConfig(BaseModel):
    """Isolated browser profile configuration for a source account."""

    id: str
    source: str = "twitter"
    cdp_port: int = Field(default=9222, gt=0, le=65535)
    user_data_dir: str
    enabled: bool = False


class PatternConfig(BaseModel):
    """Exploration pattern definition."""

    name: str
    kind: Literal["breadth", "depth", "profile", "search", "trending"] = "breadth"
    source: str = "twitter"
    weight: float = Field(default=0.25, gt=0.0)
    max_depth: int = Field(default=1, ge=0)
    max_items: int = Field(default=50, gt=0)
    enabled: bool = True


class TopicsConfig(BaseModel):
    """Seed topic providers and discovery limits."""

    static_topics: list[str] = Field(default_factory=list)
    rumen_sources_socket: str = ""
    memory_paths: list[str] = Field(default_factory=list)
    session_paths: list[str] = Field(default_factory=list)
    discover_new_topics: bool = True
    max_topics_per_run: int = Field(default=12, ge=1)


class ActionsConfig(BaseModel):
    """Opt-in account action gates and score thresholds."""

    allow_follow: bool = False
    allow_bookmark: bool = False
    allow_chrome_bookmark: bool = True
    chrome_export_path: str = "~/.local/share/graze/exports/chrome_bookmarks.html"
    min_score_to_bookmark: float = Field(default=0.72, ge=0.0, le=1.0)
    min_score_to_follow: float = Field(default=0.85, ge=0.0, le=1.0)


class SinksConfig(BaseModel):
    """Output sink toggles and digest artifact directories."""

    rumen_enabled: bool = True
    email_enabled: bool = False
    substack_draft_dir: str = "~/.local/share/graze/digests/substack"
    email_digest_dir: str = "~/.local/share/graze/digests/email"
    web_digest_enabled: bool = True


class TriageConfig(BaseModel):
    """Bulk relevance scorer and frontier drift triage configuration."""

    bulk_provider: Literal["heuristic", "ollama", "codex"] = "heuristic"
    ollama_model: str = "llama3.2"
    ollama_base_url: str = "http://127.0.0.1:11434"
    frontier_triage_enabled: bool = False


class PrivacyConfig(BaseModel):
    """Runtime privacy and protected-identity redaction settings."""

    protected_identities_file: str = ""


class GrazeConfig(BaseModel):
    """Root declarative configuration for graze."""

    run: RunConfig = Field(default_factory=RunConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    pacing: PacingConfig = Field(default_factory=PacingConfig)
    convergence: ConvergenceConfig = Field(default_factory=ConvergenceConfig)
    profiles: list[ProfileConfig] = Field(default_factory=list)
    patterns: list[PatternConfig] = Field(default_factory=list)
    topics: TopicsConfig = Field(default_factory=TopicsConfig)
    actions: ActionsConfig = Field(default_factory=ActionsConfig)
    sinks: SinksConfig = Field(default_factory=SinksConfig)
    triage: TriageConfig = Field(default_factory=TriageConfig)
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)

    @staticmethod
    def resolve_path(raw: str | Path) -> Path:
        """Expand environment variables and user home in a configured path."""
        expanded = os.path.expandvars(str(raw))
        return Path(expanded).expanduser()


def load_config_from_dict(data: dict[str, Any]) -> GrazeConfig:
    """Validate and construct a GrazeConfig from a parsed dictionary."""
    return GrazeConfig.model_validate(data)


def load_config(path: str | Path) -> GrazeConfig:
    """Load and validate a GrazeConfig from a TOML file."""
    config_path = GrazeConfig.resolve_path(path)
    with config_path.open("rb") as handle:
        raw_data = tomllib.load(handle)
    return load_config_from_dict(raw_data)
