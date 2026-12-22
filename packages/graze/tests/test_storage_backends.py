"""Behavior-first tests for config-driven storage backends, fallback, replay, and migration."""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from graze.cli import main as cli_main
from graze.config import load_config_from_dict
from graze.models import (
    ActionRecord,
    ChromeBookmarkJob,
    CircuitState,
    DiscoveredItem,
    ExplorationRun,
    TriageEvent,
)
from graze.storage import (
    FallbackStorageBackend,
    PostgresStorageBackend,
    ProjectionSpec,
    SqliteStorageBackend,
    StorageError,
    StorageUnavailableError,
    migrate_storage,
    open_storage_backend,
    resolve_projection_value,
    validate_sql_identifier,
)


def _sample_item(source: str = "hacker_news", source_id: str = "hn-1") -> DiscoveredItem:
    return DiscoveredItem(
        source=source,
        source_id=source_id,
        url=f"https://example.invalid/{source}/{source_id}",
        title="Modular Storage Port",
        body="Config-driven storage backend with fallback and replay.",
        author="Ada",
        author_handle="ada",
        published_at=datetime(2026, 12, 17, 10, 0, tzinfo=timezone.utc),
        discovered_at=datetime(2026, 12, 17, 11, 0, tzinfo=timezone.utc),
        score=0.88,
        topics=["storage", "postgres"],
        lead_urls=["https://example.invalid/repo"],
        pattern_name="hn_breadth",
        profile_id="public:hacker_news",
        metadata={"points": 42},
    )


class _FlakyPrimaryBackend:
    """In-memory primary backed by a second SQLite DB that can simulate outages."""

    def __init__(self, db_path: Path) -> None:
        self._inner = SqliteStorageBackend(db_path)
        self.fail_next = False

    @property
    def backend_name(self) -> str:
        return "postgres"

    def _guard(self) -> None:
        if self.fail_next:
            raise StorageUnavailableError("simulated primary outage")

    def close(self) -> None:
        self._inner.close()

    def __enter__(self) -> _FlakyPrimaryBackend:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def health_check(self) -> bool:
        return not self.fail_next and self._inner.health_check()

    def storage_status(self):
        return self._inner.storage_status()

    def table_names(self) -> set[str]:
        self._guard()
        return self._inner.table_names()

    def upsert_item(self, item: DiscoveredItem):
        self._guard()
        return self._inner.upsert_item(item)

    def has_item(self, source: str, source_id: str) -> bool:
        self._guard()
        return self._inner.has_item(source, source_id)

    def get_item(self, source: str, source_id: str):
        self._guard()
        return self._inner.get_item(source, source_id)

    def list_items(self, **kwargs):
        self._guard()
        return self._inner.list_items(**kwargs)

    def save_run(self, run: ExplorationRun) -> None:
        self._guard()
        self._inner.save_run(run)

    def get_run(self, run_id: str):
        self._guard()
        return self._inner.get_run(run_id)

    def latest_run(self):
        self._guard()
        return self._inner.latest_run()

    def list_runs(self, **kwargs):
        self._guard()
        return self._inner.list_runs(**kwargs)

    def record_action(self, action: ActionRecord) -> None:
        self._guard()
        self._inner.record_action(action)

    def has_executed_action(self, profile_id: str, source: str, action_type: str, target_id: str):
        self._guard()
        return self._inner.has_executed_action(profile_id, source, action_type, target_id)

    def list_actions(self, **kwargs):
        self._guard()
        return self._inner.list_actions(**kwargs)

    def record_budget_usage(self, profile_id: str, bucket: str, amount: int = 1, **kwargs) -> None:
        self._guard()
        self._inner.record_budget_usage(profile_id, bucket, amount, **kwargs)

    def get_budget_usage_24h(self, profile_id: str, bucket: str, **kwargs) -> int:
        self._guard()
        return self._inner.get_budget_usage_24h(profile_id, bucket, **kwargs)

    def list_budgets(self, **kwargs):
        self._guard()
        return self._inner.list_budgets(**kwargs)

    def save_circuit_state(self, state: CircuitState) -> None:
        self._guard()
        self._inner.save_circuit_state(state)

    def get_circuit_state(self, profile_id: str):
        self._guard()
        return self._inner.get_circuit_state(profile_id)

    def list_circuit_states(self):
        self._guard()
        return self._inner.list_circuit_states()

    def record_triage_event(self, event: TriageEvent) -> None:
        self._guard()
        self._inner.record_triage_event(event)

    def list_triage_events(self, **kwargs):
        self._guard()
        return self._inner.list_triage_events(**kwargs)

    def enqueue_chrome_bookmark(self, job: ChromeBookmarkJob):
        self._guard()
        return self._inner.enqueue_chrome_bookmark(job)

    def pull_bookmark_queue(self, **kwargs):
        self._guard()
        return self._inner.pull_bookmark_queue(**kwargs)

    def ack_chrome_bookmark(self, job_id: str, **kwargs) -> bool:
        self._guard()
        return self._inner.ack_chrome_bookmark(job_id, **kwargs)

    def list_bookmark_queue(self, **kwargs):
        self._guard()
        return self._inner.list_bookmark_queue(**kwargs)


def test_given_sqlite_config_when_cli_storage_status_runs_then_reports_sqlite_backend(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db_file = tmp_path / "graze.db"
    cfg_file = tmp_path / "graze.toml"
    cfg_file.write_text(
        f"""
[run]
db_path = "{db_file}"
diagnostics_dir = "{tmp_path / "diag"}"

[storage]
backend = "sqlite"
fallback = "sqlite"

[storage.sqlite]
path = "{db_file}"
""",
        encoding="utf-8",
    )

    rc = cli_main(["storage", "status", "--config", str(cfg_file), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["configured_backend"] == "sqlite"
    assert payload["active_backend"] == "sqlite"
    assert payload["fallback_active"] is False
    assert payload["pending_replay"] == 0


def test_given_postgres_config_with_unset_dsn_when_fallback_enabled_then_cli_falls_back_to_sqlite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("GRAZE_TEST_UNSET_DSN", raising=False)
    db_file = tmp_path / "fallback.db"
    cfg_file = tmp_path / "graze.toml"
    cfg_file.write_text(
        f"""
[run]
db_path = "{db_file}"
diagnostics_dir = "{tmp_path / "diag"}"

[storage]
backend = "postgres"
fallback = "sqlite"

[storage.sqlite]
path = "{db_file}"

[storage.postgres]
dsn_env = "GRAZE_TEST_UNSET_DSN"
schema = "graze"
""",
        encoding="utf-8",
    )

    rc_status = cli_main(["storage", "status", "--config", str(cfg_file), "--json"])
    assert rc_status == 0
    status = json.loads(capsys.readouterr().out)
    assert status["configured_backend"] == "postgres"
    assert status["active_backend"] == "sqlite (fallback)"
    assert status["fallback_active"] is True
    assert "GRAZE_TEST_UNSET_DSN" in status["last_primary_error"]

    rc_doc = cli_main(["doctor", "--config", str(cfg_file), "--json"])
    assert rc_doc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["storage"]["fallback_active"] is True


def test_given_postgres_config_with_no_fallback_when_dsn_unset_then_cli_exits_transient(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GRAZE_TEST_STRICT_DSN", raising=False)
    cfg_file = tmp_path / "strict.toml"
    cfg_file.write_text(
        f"""
[run]
db_path = "{tmp_path / "strict.db"}"

[storage]
backend = "postgres"
fallback = "none"

[storage.postgres]
dsn_env = "GRAZE_TEST_STRICT_DSN"
""",
        encoding="utf-8",
    )

    rc = cli_main(["storage", "status", "--config", str(cfg_file), "--json"])
    assert rc == 75


def test_given_primary_outage_when_writes_occur_then_fallback_queues_and_replays_on_recovery(
    tmp_path: Path,
) -> None:
    primary_db = tmp_path / "primary.db"
    fallback_db = tmp_path / "fallback.db"

    primary = _FlakyPrimaryBackend(primary_db)
    fallback = SqliteStorageBackend(fallback_db)
    backend = FallbackStorageBackend(
        configured_backend="postgres",
        primary=primary,
        fallback=fallback,
        fallback_enabled=True,
    )

    primary.fail_next = True
    item = _sample_item("google_news", "gn-101")
    stored, created = backend.upsert_item(item)
    assert created is True
    assert stored.source_id == "gn-101"
    run = ExplorationRun(
        run_id="run-fallback-1", status="completed", items_discovered=1, items_new=1
    )
    backend.save_run(run)
    assert backend.storage_status().fallback_active is True
    assert backend.storage_status().pending_replay == 2
    backend.close()

    recovered_primary = _FlakyPrimaryBackend(primary_db)
    reopened_fallback = SqliteStorageBackend(fallback_db)
    recovered = FallbackStorageBackend(
        configured_backend="postgres",
        primary=recovered_primary,
        fallback=reopened_fallback,
        fallback_enabled=True,
    )
    summary = recovered.replay_pending()
    assert summary.replayed == 2
    assert summary.failed == 0
    assert summary.remaining == 0
    assert recovered_primary.get_item("google_news", "gn-101") is not None
    assert recovered_primary.get_run("run-fallback-1") is not None
    recovered.close()


def test_given_sqlite_store_when_migrating_then_all_record_types_copy_idempotently(
    tmp_path: Path,
) -> None:
    src = SqliteStorageBackend(tmp_path / "src.db")
    dst = SqliteStorageBackend(tmp_path / "dst.db")
    src.upsert_item(_sample_item("hacker_news", "hn-1"))
    src.upsert_item(_sample_item("google_news", "gn-2"))
    src.save_run(ExplorationRun(run_id="r-1", status="completed", items_discovered=2, items_new=2))
    src.record_action(
        ActionRecord(
            action_id="a-1",
            run_id="r-1",
            profile_id="p1",
            source="hacker_news",
            action_type="bookmark",
            target_id="hn-1",
            status="executed",
            dry_run=False,
        )
    )
    src.record_budget_usage("p1", "read", 3)
    src.save_circuit_state(CircuitState(profile_id="p1", state="CLOSED"))
    src.record_triage_event(TriageEvent(event_id="t-1", run_id="r-1", summary="ok"))
    src.enqueue_chrome_bookmark(
        ChromeBookmarkJob(job_id="b-1", url="https://example.invalid/b1", title="B1")
    )

    first = migrate_storage(src, dst)
    second = migrate_storage(src, dst)
    assert first.items == 2
    assert first.runs == 1
    assert first.actions == 1
    assert first.circuit_states == 1
    assert first.triage_events == 1
    assert first.chrome_bookmarks == 1
    assert second.items == 2
    assert len(dst.list_items(limit=100)) == 2
    src.close()
    dst.close()


def test_given_projection_expressions_and_identifiers_when_validated_then_safe_and_accurate() -> (
    None
):
    assert validate_sql_identifier("graze_items") == "graze_items"
    with pytest.raises(StorageError):
        validate_sql_identifier("bad; DROP TABLE items")

    item = _sample_item("hacker_news", "hn-99")
    assert resolve_projection_value(item, "prefixed_source", source_prefix="graze:") == (
        "graze:hacker_news"
    )
    assert resolve_projection_value(item, "literal:active") == "active"
    link_meta = resolve_projection_value(item, "link_metadata")
    assert link_meta["graze_origin_source"] == "hacker_news"
    assert link_meta["graze_score"] == 0.88


def test_given_live_postgres_when_configured_then_cli_migrate_and_projection_succeed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    dsn = os.environ.get("GRAZE_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("no GRAZE_TEST_POSTGRES_DSN configured in environment")

    import psycopg

    test_schema = f"graze_test_{uuid.uuid4().hex[:10]}"
    proj_table = "projected_items"
    monkeypatch.setenv("GRAZE_LIVE_TEST_DSN", dsn)

    normalized = dsn.replace("postgresql+psycopg://", "postgresql://")
    with psycopg.connect(normalized) as conn:
        with conn.cursor() as cur:
            cur.execute(f'CREATE SCHEMA "{test_schema}"')
            cur.execute(
                f"""
                CREATE TABLE "{test_schema}"."{proj_table}" (
                    source TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    url TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT,
                    published_at TIMESTAMPTZ NOT NULL,
                    ingested_at TIMESTAMPTZ NOT NULL,
                    status TEXT NOT NULL,
                    tags JSONB,
                    link_metadata JSONB,
                    UNIQUE(source, source_id)
                )
                """
            )
        conn.commit()

    try:
        sqlite_seed = tmp_path / "seed.db"
        with SqliteStorageBackend(sqlite_seed) as seed:
            seed.upsert_item(_sample_item("hacker_news", "hn-live-1"))
            seed.upsert_item(_sample_item("google_news", "gn-live-2"))
            seed.save_run(ExplorationRun(run_id="live-run-1", status="completed", items_new=2))

        cfg_file = tmp_path / "live_pg.toml"
        cfg_file.write_text(
            f"""
[run]
db_path = "{sqlite_seed}"
diagnostics_dir = "{tmp_path / "diag"}"

[storage]
backend = "postgres"
fallback = "sqlite"
replay_on_connect = true

[storage.sqlite]
path = "{sqlite_seed}"

[storage.postgres]
dsn_env = "GRAZE_LIVE_TEST_DSN"
schema = "{test_schema}"

[storage.postgres.projection]
enabled = true
schema = "{test_schema}"
table = "{proj_table}"
conflict_columns = ["source", "source_id"]
source_prefix = "graze:"
immutable_on_conflict = ["ingested_at"]

[storage.postgres.projection.column_map]
source = "prefixed_source"
source_id = "source_id"
url = "url"
title = "title"
content = "body"
published_at = "published_at"
ingested_at = "discovered_at"
status = "literal:active"
tags = "topics"
link_metadata = "link_metadata"
""",
            encoding="utf-8",
        )

        rc_status = cli_main(["storage", "status", "--config", str(cfg_file), "--json"])
        assert rc_status == 0
        status = json.loads(capsys.readouterr().out)
        assert status["active_backend"] == "postgres"
        assert status["fallback_active"] is False
        assert status["projection_enabled"] is True

        rc_mig = cli_main(["storage", "migrate", "--config", str(cfg_file), "--json"])
        assert rc_mig == 0
        mig = json.loads(capsys.readouterr().out)
        assert mig["migrated"]["items"] == 2
        assert mig["migrated"]["runs"] == 1

        with psycopg.connect(normalized) as conn:
            with conn.cursor() as cur:
                cur.execute(f'SELECT COUNT(*) FROM "{test_schema}"."items"')
                assert cur.fetchone()[0] == 2
                cur.execute(f'SELECT COUNT(*) FROM "{test_schema}"."{proj_table}"')
                assert cur.fetchone()[0] == 2
                cur.execute(
                    f'SELECT source, status FROM "{test_schema}"."{proj_table}" ORDER BY source'
                )
                rows = cur.fetchall()
                assert rows == [
                    ("graze:google_news", "active"),
                    ("graze:hacker_news", "active"),
                ]

        cfg = load_config_from_dict(
            {
                "run": {"db_path": str(sqlite_seed)},
                "storage": {
                    "backend": "postgres",
                    "fallback": "sqlite",
                    "postgres": {"dsn_env": "GRAZE_LIVE_TEST_DSN", "schema": test_schema},
                },
            }
        )
        with open_storage_backend(cfg) as live_store:
            assert live_store.has_item("hacker_news", "hn-live-1")
            assert isinstance(live_store.primary, PostgresStorageBackend)
            assert ProjectionSpec().enabled is False
    finally:
        with psycopg.connect(normalized) as conn:
            with conn.cursor() as cur:
                cur.execute(f'DROP SCHEMA IF EXISTS "{test_schema}" CASCADE')
            conn.commit()
