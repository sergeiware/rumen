"""Behaviour-first tests for the capture core library, REST, CLI, MCP, and skill surfaces."""

from __future__ import annotations

import asyncio
import io
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, select
from sqlalchemy.orm import Session

from rumen.capture import (
    CAPTURE_SCHEMA,
    CAPTURE_SOURCE_NAME,
    CaptureRecord,
    CaptureRequest,
    CaptureService,
    TaskStoreUnavailableError,
    build_capture_mcp_server,
    run_capture_cli,
    run_capture_skill,
)
from rumen.grouping import group_pending
from rumen.models import Base, FeedItem, TopicEntity
from rumen.sources_api.app import TOOL_NAMES, SourcesApp
from rumen.sources_api.settings import Settings
from rumen.storage import SqlAlchemyCurationStore


class _StubCuration:
    def __init__(self, response: dict[str, Any] | Exception) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def check(self, item: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(item)
        if isinstance(self.response, Exception):
            raise self.response
        return dict(self.response)


class _RecordingTaskStore:
    def __init__(
        self,
        *,
        fail_with: Exception | None = None,
        fail_create_once: Exception | None = None,
    ) -> None:
        self.fail_with = fail_with
        self.fail_create_once = fail_create_once
        self.created: list[dict[str, Any]] = []
        self.comments: list[tuple[str, str]] = []
        self._counter = 0

    def create_task(
        self,
        *,
        title: str,
        body: str,
        issue_type: str = "task",
        labels: tuple[str, ...] = (),
        parent_id: str | None = None,
    ) -> str:
        if self.fail_with is not None:
            raise self.fail_with
        if self.fail_create_once is not None:
            exc = self.fail_create_once
            self.fail_create_once = None
            raise exc
        self._counter += 1
        task_id = f"TASK-{self._counter}"
        self.created.append(
            {
                "id": task_id,
                "title": title,
                "body": body,
                "issue_type": issue_type,
                "labels": labels,
                "parent_id": parent_id,
            }
        )
        return task_id

    def add_comment(self, task_id: str, body: str) -> None:
        if self.fail_with is not None:
            raise self.fail_with
        self.comments.append((task_id, body))

    def find_task_by_operation(self, operation_id: str) -> str | None:
        marker = f"Operation ID: {operation_id}"
        for item in self.created:
            if marker in item["body"]:
                return str(item["id"])
        return None

    def find_child_task_by_operation(self, parent_id: str, operation_id: str) -> str | None:
        marker = f"Operation ID: {operation_id}"
        for item in self.created:
            if item["parent_id"] == parent_id and marker in item["body"]:
                return str(item["id"])
        return None

    def has_comment_for_operation(self, task_id: str, operation_id: str) -> bool:
        marker = f"Operation ID: {operation_id}"
        return any(cid == task_id and marker in body for cid, body in self.comments)


def _sqlite_engine(tmp_path: Path, name: str = "capture.db"):
    engine = create_engine(f"sqlite:///{tmp_path / name}")
    Base.metadata.create_all(engine)
    return engine


def _write_sources_api_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    identities = tmp_path / "protected_identities.toml"
    identities.write_text(
        'version = 1\n\n[[identity]]\nhandles = ["anonex_fixture"]\n'
        "numeric_ids = []\nphrases = []\nurls = []\n",
        encoding="utf-8",
    )
    identities.chmod(0o600)
    monkeypatch.setenv("RUMEN_PROTECTED_IDENTITIES", str(identities))

    readers = tmp_path / "readers.toml"
    readers.write_text('logins = ["reader@example.test"]\n', encoding="utf-8")

    writers = tmp_path / "writers.toml"
    writers.write_text('logins = ["writer@example.test"]\n', encoding="utf-8")

    return Settings(
        serving_hosts=("testserver",),
        identity_header="X-Test-Login",
        allowed_logins_file=readers,
        short_link_hosts=(),
        neutral_x_label="x:saved",
        page_limit_max=50,
        excerpt_chars=240,
        egress_body_max_bytes=262144,
        capture_allowed_logins_file=writers,
    )


@pytest.mark.parametrize(
    (
        "curation_result",
        "store_error",
        "expected_outcome",
        "expected_verdict",
        "created_count",
        "comment_count",
    ),
    [
        ({"verdict": "create", "findings": []}, None, "created", "create", 1, 0),
        (
            {
                "verdict": "append_to_existing",
                "duplicate_of": {"store": "PRB", "key": "PRB-1"},
                "findings": [{"kind": "exact_url_duplicate", "target": "PRB-1"}],
            },
            None,
            "appended",
            "append_to_existing",
            0,
            1,
        ),
        (
            {
                "verdict": "review",
                "findings": [{"kind": "near_duplicate", "target": "TASK-42", "score": 0.72}],
            },
            None,
            "created_for_review",
            "review",
            1,
            0,
        ),
        ({"verdict": "unavailable", "findings": []}, None, "held_pending", "unavailable", 0, 0),
        (
            {"verdict": "create", "findings": []},
            TaskStoreUnavailableError("store down"),
            "held_pending",
            "unavailable",
            0,
            0,
        ),
    ],
)
def test_given_curation_verdict_when_capturing_new_task_then_persists_record_and_dispatches_expected_action(
    tmp_path: Path,
    curation_result: dict[str, Any],
    store_error: Exception | None,
    expected_outcome: str,
    expected_verdict: str,
    created_count: int,
    comment_count: int,
) -> None:
    engine = _sqlite_engine(tmp_path)
    curation = _StubCuration(curation_result)
    task_store = _RecordingTaskStore(fail_with=store_error)
    service = CaptureService(engine, curation=curation, task_store=task_store)
    now = datetime(2026, 12, 17, 10, 0, tzinfo=UTC)

    response = service.capture(
        CaptureRequest(
            title="Investigate vector quantization",
            url="https://example.test/posts/vq?utm_source=feed",
            notes="Worth benchmarking for index size.",
            request_idempotency="idem-verdict-1",
        ),
        now=now,
    )

    assert response.schema == CAPTURE_SCHEMA
    assert response.outcome == expected_outcome
    assert response.verdict == expected_verdict
    assert len(task_store.created) == created_count
    assert len(task_store.comments) == comment_count
    if expected_outcome == "created_for_review":
        assert "curation:review" in task_store.created[0]["labels"]
    if expected_outcome == "held_pending":
        assert response.task_id is None

    with Session(engine) as session:
        records = session.scalars(select(CaptureRecord)).all()
        items = session.scalars(select(FeedItem)).all()
    assert len(records) == 1
    assert len(items) == 1
    assert items[0].source == CAPTURE_SOURCE_NAME
    assert items[0].id == response.feed_item_id


def test_given_relate_mode_when_capturing_then_adds_marked_action_item_and_child_only_when_asked(
    tmp_path: Path,
) -> None:
    engine = _sqlite_engine(tmp_path)
    curation = _StubCuration({"verdict": "create", "findings": []})
    task_store = _RecordingTaskStore()
    service = CaptureService(engine, curation=curation, task_store=task_store)
    now = datetime(2026, 12, 17, 10, 5, tzinfo=UTC)

    comment_only = service.capture(
        CaptureRequest(
            title="Benchmark paper on graph indexing",
            url="https://example.test/graph-index",
            notes="Compare latency numbers.",
            mode="relate",
            target_task_id="TASK-500",
            action_kind="research",
            create_child=False,
            request_idempotency="idem-relate-1",
        ),
        now=now,
    )
    assert comment_only.outcome == "related"
    assert comment_only.task_id == "TASK-500"
    assert comment_only.child_task_id is None
    assert len(task_store.created) == 0
    assert len(task_store.comments) == 1
    assert task_store.comments[0][0] == "TASK-500"
    assert "[capture:action-item kind=research]" in task_store.comments[0][1]

    with_child = service.capture(
        CaptureRequest(
            title="Prototype index compaction",
            url="https://example.test/compaction",
            notes="Follow up after benchmark.",
            mode="relate",
            target_task_id="TASK-500",
            action_kind="follow_up",
            create_child=True,
            request_idempotency="idem-relate-2",
        ),
        now=now,
    )
    assert with_child.outcome == "related"
    assert with_child.task_id == "TASK-500"
    assert with_child.child_task_id == "TASK-1"
    assert len(task_store.created) == 1
    assert task_store.created[0]["parent_id"] == "TASK-500"
    assert len(task_store.comments) == 2
    assert "[capture:action-item kind=follow_up]" in task_store.comments[1][1]


def test_given_repeated_idempotency_key_when_capturing_then_returns_first_response_without_new_writes(
    tmp_path: Path,
) -> None:
    engine = _sqlite_engine(tmp_path)
    curation = _StubCuration({"verdict": "create", "findings": []})
    task_store = _RecordingTaskStore()
    service = CaptureService(engine, curation=curation, task_store=task_store)
    request = CaptureRequest(
        title="Idempotent capture",
        url="https://example.test/idempotent",
        notes="First submission.",
        request_idempotency="idem-repeat-1",
    )

    first = service.capture(request, now=datetime(2026, 12, 17, 10, 10, tzinfo=UTC))
    second = service.capture(request, now=datetime(2026, 12, 17, 10, 15, tzinfo=UTC))

    assert first.to_dict() == second.to_dict()
    assert len(task_store.created) == 1
    assert len(curation.calls) == 1
    with Session(engine) as session:
        assert len(session.scalars(select(CaptureRecord)).all()) == 1
        assert len(session.scalars(select(FeedItem)).all()) == 1


def test_given_same_request_across_rest_cli_mcp_and_skill_then_all_return_identical_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    read_engine = _sqlite_engine(tmp_path, "read.db")
    write_engine = _sqlite_engine(tmp_path, "write.db")
    settings = _write_sources_api_files(tmp_path, monkeypatch)
    curation = _StubCuration({"verdict": "create", "findings": []})
    task_store = _RecordingTaskStore()
    service = CaptureService(write_engine, curation=curation, task_store=task_store)
    app = SourcesApp(read_engine, settings, capture_service=service)

    payload = {
        "title": "Unified surface item",
        "url": "https://example.test/unified",
        "notes": "Shared across all four wrappers.",
        "mode": "new_task",
    }
    payload["idempotency_key"] = "idem-parity-1"

    with TestClient(app) as client:
        rest_res = client.post(
            "/v1/captures",
            json=payload,
            headers={"X-Test-Login": "writer@example.test"},
        )
    assert rest_res.status_code == 200
    rest_body = rest_res.json()

    cli_stdout = io.StringIO()
    cli_stderr = io.StringIO()
    cli_rc = run_capture_cli(
        [
            "--title",
            payload["title"],
            "--url",
            payload["url"],
            "--notes",
            payload["notes"],
            "--mode",
            payload["mode"],
            "--idempotency-key",
            payload["idempotency_key"],
        ],
        service=service,
        stdout=cli_stdout,
        stderr=cli_stderr,
    )
    assert cli_rc == 0, cli_stderr.getvalue()
    cli_body = json.loads(cli_stdout.getvalue())

    mcp_server = build_capture_mcp_server(service)
    mcp_res = asyncio.run(mcp_server.call_tool("capture_item", payload))
    assert mcp_res.is_error is False
    mcp_body = json.loads(mcp_res.content[0].text)

    skill_body = run_capture_skill(payload, service=service)

    assert rest_body == cli_body == mcp_body == skill_body
    assert len(task_store.created) == 1


def test_given_reader_and_writer_roles_when_accessing_api_and_remote_mcp_then_only_writer_can_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    read_engine = _sqlite_engine(tmp_path, "read_role.db")
    write_engine = _sqlite_engine(tmp_path, "write_role.db")
    settings = _write_sources_api_files(tmp_path, monkeypatch)
    curation = _StubCuration({"verdict": "create", "findings": []})
    task_store = _RecordingTaskStore()
    service = CaptureService(write_engine, curation=curation, task_store=task_store)
    app = SourcesApp(read_engine, settings, capture_service=service)

    payload = {
        "title": "Role separation check",
        "url": "https://example.test/role-sep",
    }
    payload["idempotency_key"] = "idem-role-1"

    with TestClient(app) as client:
        reader_read = client.get("/v1/items", headers={"X-Test-Login": "reader@example.test"})
        assert reader_read.status_code == 200

        reader_write = client.post(
            "/v1/captures",
            json=payload,
            headers={"X-Test-Login": "reader@example.test"},
        )
        assert reader_write.status_code == 403
        assert reader_write.json() == {"error": "forbidden"}

        writer_write = client.post(
            "/v1/captures",
            json=payload,
            headers={"X-Test-Login": "writer@example.test"},
        )
        assert writer_write.status_code == 200

    assert len(task_store.created) == 1
    assert inspect(read_engine).has_table("capture_records") is False
    with Session(read_engine) as read_session, Session(write_engine) as write_session:
        assert len(read_session.scalars(select(FeedItem)).all()) == 0
        assert len(write_session.scalars(select(CaptureRecord)).all()) == 1
        assert len(write_session.scalars(select(FeedItem)).all()) == 1

    remote_tools = asyncio.run(app.api.state.mcp_server.list_tools())
    remote_tool_names = tuple(tool.name for tool in remote_tools)
    assert remote_tool_names == TOOL_NAMES
    assert "capture_item" not in remote_tool_names


def test_given_captured_link_when_reingested_later_then_groups_with_capture_and_never_files_second_task(
    tmp_path: Path,
) -> None:
    engine = _sqlite_engine(tmp_path, "ingest_group.db")
    curation = _StubCuration({"verdict": "create", "findings": []})
    task_store = _RecordingTaskStore()
    service = CaptureService(engine, curation=curation, task_store=task_store)
    t0 = datetime(2026, 12, 17, 10, 0, tzinfo=UTC)
    t1 = datetime(2026, 12, 17, 11, 0, tzinfo=UTC)

    first = service.capture(
        CaptureRequest(
            title="Distributed consensus primer",
            url="https://www.example.test/consensus/?utm_source=newsletter",
            notes="Captured directly.",
            request_idempotency="idem-group-1",
        ),
        now=t0,
    )
    assert first.outcome == "created"
    assert first.task_id == "TASK-1"

    with Session(engine) as session:
        session.add(
            FeedItem(
                source="bookmarks",
                source_id="bm-1",
                url="https://example.test/consensus",
                title="Distributed consensus primer",
                content="Saved later in bookmarks.",
                published_at=t1,
            )
        )
        session.commit()

        store = SqlAlchemyCurationStore(session)
        with store.grouping() as grouping_store:
            group_pending(grouping_store, now=t1)

        entities = session.scalars(select(TopicEntity)).all()
        items = session.scalars(select(FeedItem).order_by(FeedItem.id.asc())).all()

    assert len(entities) == 1
    assert entities[0].source_count == 2
    assert len(items) == 2
    assert items[0].topic_entity_id == entities[0].id
    assert items[1].topic_entity_id == entities[0].id

    second = service.capture(
        CaptureRequest(
            title="Distributed consensus primer (re-captured)",
            url="https://example.test/consensus?utm_medium=social",
            notes="Re-captured with a new key.",
            request_idempotency="idem-group-2",
        ),
        now=t1,
    )
    assert second.outcome == "appended"
    assert second.task_id == "TASK-1"
    assert len(task_store.created) == 1
    assert len(task_store.comments) == 1


@pytest.mark.parametrize(
    ("duplicate_of", "expected_store", "expected_outcome", "expected_task_id", "expected_comments"),
    [
        ({"store": "PRB", "key": "PRB-1"}, "PRB", "appended", "PRB-1", 1),
        ({"store": "OTHER", "key": "OTHER-1"}, "PRB", "held_pending", None, 0),
        ("PRB-1", "PRB", "held_pending", None, 0),
        ({"store": "", "key": "PRB-1"}, None, "held_pending", None, 0),
    ],
)
def test_given_curation_check_v1_duplicate_target_when_capturing_then_validates_store_and_uses_key(
    tmp_path: Path,
    duplicate_of: Any,
    expected_store: str | None,
    expected_outcome: str,
    expected_task_id: str | None,
    expected_comments: int,
) -> None:
    engine = _sqlite_engine(tmp_path, "dup_target.db")
    curation = _StubCuration(
        {
            "schema": "curation-check/1",
            "verdict": "append_to_existing",
            "duplicate_of": duplicate_of,
            "findings": [],
        }
    )
    task_store = _RecordingTaskStore()
    service = CaptureService(
        engine, curation=curation, task_store=task_store, expected_store=expected_store
    )

    response = service.capture(
        CaptureRequest(
            title="Duplicate target validation",
            url="https://example.test/dup-target",
            request_idempotency="idem-dup-target-1",
        )
    )

    assert response.outcome == expected_outcome
    assert response.task_id == expected_task_id
    assert len(task_store.created) == 0
    assert len(task_store.comments) == expected_comments


def test_given_failed_commit_after_task_creation_when_retried_then_reconciles_without_duplicate_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = _sqlite_engine(tmp_path, "failed_commit.db")
    curation = _StubCuration({"verdict": "create", "findings": []})
    task_store = _RecordingTaskStore()
    service = CaptureService(engine, curation=curation, task_store=task_store)
    req = CaptureRequest(
        title="Commit failure recovery",
        url="https://example.test/commit-fail",
        request_idempotency="idem-commit-fail-1",
    )

    real_commit = Session.commit
    state = {"failed_once": False}

    def flaky_commit(self: Session) -> None:
        if len(task_store.created) == 1 and not state["failed_once"]:
            state["failed_once"] = True
            raise RuntimeError("simulated commit failure after create_task")
        real_commit(self)

    monkeypatch.setattr(Session, "commit", flaky_commit)
    with pytest.raises(RuntimeError, match="simulated commit failure"):
        service.capture(req)

    assert len(task_store.created) == 1

    recovered = service.capture(req)
    assert recovered.outcome == "created"
    assert recovered.task_id == "TASK-1"
    assert len(task_store.created) == 1


def test_given_concurrent_calls_with_same_key_when_capturing_then_serializes_and_creates_one_task(
    tmp_path: Path,
) -> None:
    import concurrent.futures

    engine = _sqlite_engine(tmp_path, "concurrent_capture.db")
    curation = _StubCuration({"verdict": "create", "findings": []})
    task_store = _RecordingTaskStore()
    service = CaptureService(engine, curation=curation, task_store=task_store)
    req = CaptureRequest(
        title="Concurrent capture",
        url="https://example.test/concurrent",
        request_idempotency="idem-concurrent-1",
    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(service.capture, req) for _ in range(4)]
        responses = [fut.result() for fut in futures]

    assert len(task_store.created) == 1
    first = responses[0].to_dict()
    assert all(resp.to_dict() == first for resp in responses[1:])


def test_given_partial_relate_failure_when_retried_then_skips_duplicate_comment_and_creates_child(
    tmp_path: Path,
) -> None:
    engine = _sqlite_engine(tmp_path, "partial_relate.db")
    curation = _StubCuration({"verdict": "create", "findings": []})
    task_store = _RecordingTaskStore(
        fail_create_once=TaskStoreUnavailableError("transient child creation failure")
    )
    service = CaptureService(engine, curation=curation, task_store=task_store)
    req = CaptureRequest(
        title="Partial relate recovery",
        url="https://example.test/partial-relate",
        mode="relate",
        target_task_id="TASK-77",
        action_kind="follow_up",
        create_child=True,
        request_idempotency="idem-partial-relate-1",
    )

    first = service.capture(req)
    assert first.outcome == "held_pending"
    assert first.task_id == "TASK-77"
    assert first.child_task_id is None
    assert len(task_store.comments) == 1
    assert len(task_store.created) == 0

    second = service.capture(req)
    assert second.outcome == "related"
    assert second.task_id == "TASK-77"
    assert second.child_task_id == "TASK-1"
    assert len(task_store.comments) == 1
    assert len(task_store.created) == 1
    assert task_store.created[0]["parent_id"] == "TASK-77"


@pytest.mark.parametrize("bad_create_child", ["false", "true", 1, 0, None])
def test_given_non_boolean_create_child_when_capturing_then_rejects_before_any_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_create_child: Any
) -> None:
    read_engine = _sqlite_engine(tmp_path, "bool_read.db")
    write_engine = _sqlite_engine(tmp_path, "bool_write.db")
    settings = _write_sources_api_files(tmp_path, monkeypatch)
    task_store = _RecordingTaskStore()
    service = CaptureService(
        write_engine,
        curation=_StubCuration({"verdict": "create", "findings": []}),
        task_store=task_store,
    )
    app = SourcesApp(read_engine, settings, capture_service=service)

    payload = {
        "title": "Strict boolean check",
        "mode": "relate",
        "target_task_id": "TASK-50",
        "create_child": bad_create_child,
    }
    with TestClient(app) as client:
        res = client.post(
            "/v1/captures",
            json=payload,
            headers={"X-Test-Login": "writer@example.test"},
        )

    assert res.status_code == 400
    assert res.json() == {"error": "bad_request"}
    assert len(task_store.created) == 0
    assert len(task_store.comments) == 0
    with Session(write_engine) as session:
        assert len(session.scalars(select(CaptureRecord)).all()) == 0


def test_given_server_startup_config_when_building_capture_service_then_defaults_disabled_and_enforces_distinct_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rumen.sources_api.server import StartupError, _build_capture_service

    base_settings = _write_sources_api_files(tmp_path, monkeypatch)
    read_only_settings = Settings(
        serving_hosts=base_settings.serving_hosts,
        identity_header=base_settings.identity_header,
        allowed_logins_file=base_settings.allowed_logins_file,
        short_link_hosts=base_settings.short_link_hosts,
        neutral_x_label=base_settings.neutral_x_label,
        page_limit_max=base_settings.page_limit_max,
        excerpt_chars=base_settings.excerpt_chars,
        egress_body_max_bytes=base_settings.egress_body_max_bytes,
    )
    monkeypatch.delenv("RUMEN_CAPTURE_DB_DSN", raising=False)
    assert _build_capture_service(read_only_settings) is None

    with pytest.raises(StartupError, match="capture write route requires"):
        _build_capture_service(base_settings)

    full_settings = Settings(
        serving_hosts=base_settings.serving_hosts,
        identity_header=base_settings.identity_header,
        allowed_logins_file=base_settings.allowed_logins_file,
        short_link_hosts=base_settings.short_link_hosts,
        neutral_x_label=base_settings.neutral_x_label,
        page_limit_max=base_settings.page_limit_max,
        excerpt_chars=base_settings.excerpt_chars,
        egress_body_max_bytes=base_settings.egress_body_max_bytes,
        capture_allowed_logins_file=base_settings.capture_allowed_logins_file,
        capture_beads_dir=tmp_path,
        capture_store_name="PRB",
    )
    same_dsn = f"sqlite:///{tmp_path / 'shared.db'}"
    monkeypatch.setenv("RUMEN_DB_DSN", same_dsn)
    monkeypatch.setenv("RUMEN_CAPTURE_DB_DSN", same_dsn)
    with pytest.raises(StartupError, match="must differ from RUMEN_DB_DSN"):
        _build_capture_service(full_settings)

    writer_dsn = f"sqlite:///{tmp_path / 'writer_only.db'}"
    monkeypatch.setenv("RUMEN_CAPTURE_DB_DSN", writer_dsn)
    built = _build_capture_service(full_settings)
    assert isinstance(built, CaptureService)


def test_given_rumen_cli_capture_subcommand_when_invoked_then_returns_canonical_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from rumen.cli import main as rumen_main

    dsn = f"sqlite:///{tmp_path / 'cli_capture.db'}"
    rc = rumen_main(
        [
            "capture",
            "--db-dsn",
            dsn,
            "--beads-dir",
            str(tmp_path),
            "--title",
            "CLI entrypoint capture",
            "--url",
            "https://example.test/cli-entry",
            "--idempotency-key",
            "idem-cli-entry-1",
        ]
    )
    assert rc == 0
    body = json.loads(capsys.readouterr().out)
    assert body["schema"] == CAPTURE_SCHEMA
    assert body["outcome"] == "held_pending"
    assert body["canonical_url"] == "https://example.test/cli-entry"


def test_given_two_independent_service_instances_when_capturing_same_key_concurrently_then_only_one_task_is_created(
    tmp_path: Path,
) -> None:
    import concurrent.futures
    import threading

    engine_a = _sqlite_engine(tmp_path, "shared_instances.db")
    engine_b = create_engine(f"sqlite:///{tmp_path / 'shared_instances.db'}")
    entered = threading.Event()
    release = threading.Event()

    class _SlowCuration:
        def __init__(self) -> None:
            self.calls = 0

        def check(self, _item: dict[str, Any]) -> dict[str, Any]:
            self.calls += 1
            entered.set()
            release.wait(timeout=2.0)
            return {"verdict": "create", "findings": []}

    curation = _SlowCuration()
    task_store = _RecordingTaskStore()
    service_a = CaptureService(engine_a, curation=curation, task_store=task_store)
    service_b = CaptureService(engine_b, curation=curation, task_store=task_store)
    req = CaptureRequest(
        title="Cross-instance exclusive lease",
        url="https://example.test/cross-instance",
        request_idempotency="idem-cross-instance-1",
    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fut_a = pool.submit(service_a.capture, req)
        assert entered.wait(timeout=2.0)
        fut_b = pool.submit(service_b.capture, req)
        release.set()
        res_a = fut_a.result()
        res_b = fut_b.result()

    assert len(task_store.created) == 1
    assert curation.calls == 1
    assert res_a.to_dict() == res_b.to_dict()
    assert res_a.task_id == "TASK-1"


def test_given_partial_relate_when_retried_with_different_target_then_rejects_before_side_effects(
    tmp_path: Path,
) -> None:
    from rumen.capture import CaptureValidationError

    engine = _sqlite_engine(tmp_path, "relate_binding.db")
    task_store = _RecordingTaskStore(
        fail_create_once=TaskStoreUnavailableError("child creation failed")
    )
    service = CaptureService(
        engine,
        curation=_StubCuration({"verdict": "create", "findings": []}),
        task_store=task_store,
    )
    original = CaptureRequest(
        title="Bound relate request",
        url="https://example.test/bound-relate",
        mode="relate",
        target_task_id="TASK-77",
        action_kind="follow_up",
        create_child=True,
        request_idempotency="idem-bound-relate-1",
    )

    first = service.capture(original)
    assert first.outcome == "held_pending"
    assert len(task_store.comments) == 1
    assert len(task_store.created) == 0

    mutated = CaptureRequest(
        title="Bound relate request",
        url="https://example.test/bound-relate",
        mode="relate",
        target_task_id="TASK-88",
        action_kind="follow_up",
        create_child=True,
        request_idempotency="idem-bound-relate-1",
    )
    with pytest.raises(
        CaptureValidationError, match="already bound to a different capture request"
    ):
        service.capture(mutated)

    assert len(task_store.created) == 0
    assert len(task_store.comments) == 1

    recovered = service.capture(original)
    assert recovered.outcome == "related"
    assert recovered.task_id == "TASK-77"
    assert recovered.child_task_id == "TASK-1"
    assert len(task_store.comments) == 1
    assert len(task_store.created) == 1
    assert task_store.created[0]["parent_id"] == "TASK-77"


def test_given_timeout_after_write_and_failed_lookup_when_retried_then_fails_closed_then_reconciles(
    tmp_path: Path,
) -> None:
    class _TimeoutAfterWriteStore(_RecordingTaskStore):
        def __init__(self) -> None:
            super().__init__()
            self.timeout_next_create = True
            self.fail_lookup = False

        def create_task(
            self,
            *,
            title: str,
            body: str,
            issue_type: str = "task",
            labels: tuple[str, ...] = (),
            parent_id: str | None = None,
        ) -> str:
            task_id = super().create_task(
                title=title,
                body=body,
                issue_type=issue_type,
                labels=labels,
                parent_id=parent_id,
            )
            if self.timeout_next_create:
                self.timeout_next_create = False
                raise TaskStoreUnavailableError(f"timeout after creating {task_id}")
            return task_id

        def find_task_by_operation(self, operation_id: str) -> str | None:
            if self.fail_lookup:
                raise TaskStoreUnavailableError("lookup unavailable")
            return super().find_task_by_operation(operation_id)

    engine = _sqlite_engine(tmp_path, "timeout_after_write.db")
    task_store = _TimeoutAfterWriteStore()
    service = CaptureService(
        engine,
        curation=_StubCuration({"verdict": "create", "findings": []}),
        task_store=task_store,
    )
    req = CaptureRequest(
        title="Timeout after write",
        url="https://example.test/timeout-write",
        request_idempotency="idem-timeout-write-1",
    )

    first = service.capture(req)
    assert first.outcome == "held_pending"
    assert first.task_id is None
    assert len(task_store.created) == 1

    task_store.fail_lookup = True
    during_outage = service.capture(req)
    assert during_outage.outcome == "held_pending"
    assert during_outage.task_id is None
    assert len(task_store.created) == 1

    task_store.fail_lookup = False
    reconciled = service.capture(req)
    assert reconciled.outcome == "created"
    assert reconciled.task_id == "TASK-1"
    assert len(task_store.created) == 1


def test_given_legacy_pr409_capture_records_table_when_reopened_then_upgrades_and_replays_prior_response(
    tmp_path: Path,
) -> None:
    import sqlite3
    from contextlib import closing

    db_path = tmp_path / "legacy_409.db"
    engine = create_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(engine)
    now_iso = datetime(2026, 12, 17, 10, 0, tzinfo=UTC).isoformat()

    prior_response = {
        "schema": CAPTURE_SCHEMA,
        "capture_id": "cap-legacy001",
        "mode": "new_task",
        "outcome": "created",
        "verdict": "create",
        "task_id": "TASK-LEGACY-1",
        "child_task_id": None,
        "feed_item_id": 1,
        "canonical_url": "https://example.test/legacy",
        "findings": [],
        "created_at": now_iso,
    }
    prior_response["idempotency_key"] = "idem-legacy-1"
    prior_request = {
        "title": "Legacy capture",
        "url": "https://example.test/legacy",
        "notes": "From PR 409.",
        "mode": "new_task",
        "target_task_id": None,
        "action_kind": "research",
        "create_child": False,
        "labels": [],
        "issue_type": "task",
        "source_hint": None,
    }
    prior_request["idempotency_key"] = "idem-legacy-1"

    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute(
            """
            CREATE TABLE capture_records (
                id INTEGER PRIMARY KEY,
                capture_id TEXT NOT NULL UNIQUE,
                idempotency_key TEXT NOT NULL UNIQUE,
                canonical_url TEXT NOT NULL,
                mode TEXT NOT NULL,
                outcome TEXT NOT NULL,
                verdict TEXT NOT NULL,
                task_id TEXT,
                child_task_id TEXT,
                feed_item_id INTEGER NOT NULL,
                request_json JSON NOT NULL,
                response_json JSON NOT NULL,
                created_at DATETIME NOT NULL
            )
            """
        )
        db.execute(
            """
            INSERT INTO capture_records (
                id, capture_id, idempotency_key, canonical_url, mode, outcome,
                verdict, task_id, child_task_id, feed_item_id,
                request_json, response_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                1,
                "cap-legacy001",
                "idem-legacy-1",
                "https://example.test/legacy",
                "new_task",
                "created",
                "create",
                "TASK-LEGACY-1",
                None,
                1,
                json.dumps(prior_request),
                json.dumps(prior_response),
                now_iso,
            ),
        )

    task_store = _RecordingTaskStore()
    service = CaptureService(
        engine,
        curation=_StubCuration({"verdict": "create", "findings": []}),
        task_store=task_store,
    )

    replayed = service.capture(
        CaptureRequest(
            title="Legacy capture",
            url="https://example.test/legacy",
            notes="From PR 409.",
            request_idempotency="idem-legacy-1",
        )
    )
    assert replayed.to_dict() == prior_response
    assert len(task_store.created) == 0

    fresh = service.capture(
        CaptureRequest(
            title="Post-upgrade capture",
            url="https://example.test/post-upgrade",
            request_idempotency="idem-post-upgrade-1",
        )
    )
    assert fresh.outcome == "created"
    assert fresh.task_id == "TASK-1"
    assert len(task_store.created) == 1

    with Session(engine) as session:
        rows = session.scalars(select(CaptureRecord).order_by(CaptureRecord.id.asc())).all()
    assert len(rows) == 2
    assert rows[0].operation_id == "op-cap-legacy001"
    assert rows[0].state == "finalized"
    assert rows[1].state == "finalized"


def test_given_slow_live_claimant_when_curation_exceeds_lease_ttl_then_heartbeat_prevents_takeover(
    tmp_path: Path,
) -> None:
    import concurrent.futures
    import threading
    import time

    engine_a = _sqlite_engine(tmp_path, "slow_live.db")
    engine_b = create_engine(f"sqlite:///{tmp_path / 'slow_live.db'}")
    entered = threading.Event()

    class _SlowLiveCuration:
        def __init__(self) -> None:
            self.calls = 0

        def check(self, _item: dict[str, Any]) -> dict[str, Any]:
            self.calls += 1
            entered.set()
            time.sleep(0.35)
            return {"verdict": "create", "findings": []}

    curation = _SlowLiveCuration()
    task_store = _RecordingTaskStore()
    service_a = CaptureService(
        engine_a,
        curation=curation,
        task_store=task_store,
        lease_ttl_seconds=0.25,
        claim_wait_seconds=2.0,
        renew_lease=True,
    )
    service_b = CaptureService(
        engine_b,
        curation=curation,
        task_store=task_store,
        lease_ttl_seconds=0.25,
        claim_wait_seconds=2.0,
        renew_lease=True,
    )
    req = CaptureRequest(
        title="Slow live claimant",
        url="https://example.test/slow-live",
        request_idempotency="idem-slow-live-1",
    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fut_a = pool.submit(service_a.capture, req)
        assert entered.wait(timeout=2.0)
        time.sleep(0.22)
        fut_b = pool.submit(service_b.capture, req)
        res_a = fut_a.result()
        res_b = fut_b.result()

    assert curation.calls == 1
    assert len(task_store.created) == 1
    assert res_a.task_id == "TASK-1"
    assert res_a.to_dict() == res_b.to_dict()


def test_given_stale_claimant_resuming_after_takeover_then_fencing_blocks_duplicate_task_and_overwrite(
    tmp_path: Path,
) -> None:
    import concurrent.futures
    import threading
    import time

    engine_a = _sqlite_engine(tmp_path, "stale_takeover.db")
    engine_b = create_engine(f"sqlite:///{tmp_path / 'stale_takeover.db'}")
    a_entered = threading.Event()
    a_resume = threading.Event()

    class _PausedCurationA:
        def check(self, _item: dict[str, Any]) -> dict[str, Any]:
            a_entered.set()
            a_resume.wait(timeout=5.0)
            return {"verdict": "create", "findings": []}

    task_store = _RecordingTaskStore()
    service_a = CaptureService(
        engine_a,
        curation=_PausedCurationA(),
        task_store=task_store,
        lease_ttl_seconds=0.15,
        claim_wait_seconds=2.0,
        renew_lease=False,
    )
    service_b = CaptureService(
        engine_b,
        curation=_StubCuration({"verdict": "create", "findings": []}),
        task_store=task_store,
        lease_ttl_seconds=0.25,
        claim_wait_seconds=2.0,
        renew_lease=True,
    )
    req = CaptureRequest(
        title="Stale claimant takeover",
        url="https://example.test/stale-takeover",
        request_idempotency="idem-stale-takeover-1",
    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        fut_a = pool.submit(service_a.capture, req)
        assert a_entered.wait(timeout=2.0)
        time.sleep(0.25)
        res_b = service_b.capture(req)
        a_resume.set()
        res_a = fut_a.result()

    replay = service_b.capture(req)
    assert len(task_store.created) == 1
    assert res_b.task_id == "TASK-1"
    assert res_a.to_dict() == res_b.to_dict()
    assert replay.to_dict() == res_b.to_dict()


def test_given_claimant_paused_inside_create_task_with_heartbeat_outage_then_takeover_holds_and_single_task_is_created(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import concurrent.futures
    import threading
    import time

    engine_a = _sqlite_engine(tmp_path, "inflight_create.db")
    engine_b = create_engine(f"sqlite:///{tmp_path / 'inflight_create.db'}")
    a_entered_store = threading.Event()
    a_release_store = threading.Event()
    fail_a_heartbeat = threading.Event()

    real_execute = Session.execute

    def flaky_heartbeat_execute(self: Session, statement: Any, *args: Any, **kwargs: Any) -> Any:
        if (
            fail_a_heartbeat.is_set()
            and threading.current_thread().daemon
            and self.bind is engine_a
        ):
            raise RuntimeError("transient DB failure on heartbeat renewal")
        return real_execute(self, statement, *args, **kwargs)

    monkeypatch.setattr(Session, "execute", flaky_heartbeat_execute)

    class _PausingCreateStore(_RecordingTaskStore):
        def __init__(self) -> None:
            super().__init__()
            self._paused_once = False

        def create_task(self, **kwargs: Any) -> str:
            if not self._paused_once:
                self._paused_once = True
                fail_a_heartbeat.set()
                a_entered_store.set()
                a_release_store.wait(timeout=5.0)
            return super().create_task(**kwargs)

    task_store = _PausingCreateStore()
    service_a = CaptureService(
        engine_a,
        curation=_StubCuration({"verdict": "create", "findings": []}),
        task_store=task_store,
        lease_ttl_seconds=0.25,
        claim_wait_seconds=2.0,
        renew_lease=True,
    )
    service_b = CaptureService(
        engine_b,
        curation=_StubCuration({"verdict": "create", "findings": []}),
        task_store=task_store,
        lease_ttl_seconds=0.25,
        claim_wait_seconds=2.0,
        renew_lease=True,
    )
    req = CaptureRequest(
        title="In-flight create race",
        url="https://example.test/inflight-create",
        request_idempotency="idem-inflight-create-1",
    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        fut_a = pool.submit(service_a.capture, req)
        assert a_entered_store.wait(timeout=2.0)
        time.sleep(0.45)
        res_b = service_b.capture(req)
        assert res_b.outcome == "held_pending"
        assert res_b.verdict == "in_flight"
        assert len(task_store.created) == 0
        fail_a_heartbeat.clear()
        a_release_store.set()
        res_a = fut_a.result()

    replay = service_b.capture(req)
    assert len(task_store.created) == 1
    assert res_a.outcome == "created"
    assert res_a.task_id == "TASK-1"
    assert replay.to_dict() == res_a.to_dict()


def test_given_claimant_paused_inside_relate_comment_with_heartbeat_outage_then_takeover_holds_and_single_comment_is_posted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import concurrent.futures
    import threading
    import time

    engine_a = _sqlite_engine(tmp_path, "inflight_comment.db")
    engine_b = create_engine(f"sqlite:///{tmp_path / 'inflight_comment.db'}")
    a_entered_store = threading.Event()
    a_release_store = threading.Event()
    fail_a_heartbeat = threading.Event()

    real_execute = Session.execute

    def flaky_heartbeat_execute(self: Session, statement: Any, *args: Any, **kwargs: Any) -> Any:
        if (
            fail_a_heartbeat.is_set()
            and threading.current_thread().daemon
            and self.bind is engine_a
        ):
            raise RuntimeError("transient DB failure on heartbeat renewal")
        return real_execute(self, statement, *args, **kwargs)

    monkeypatch.setattr(Session, "execute", flaky_heartbeat_execute)

    class _PausingCommentStore(_RecordingTaskStore):
        def __init__(self) -> None:
            super().__init__()
            self._paused_once = False

        def add_comment(self, task_id: str, body: str) -> None:
            if not self._paused_once:
                self._paused_once = True
                fail_a_heartbeat.set()
                a_entered_store.set()
                a_release_store.wait(timeout=5.0)
            super().add_comment(task_id, body)

    task_store = _PausingCommentStore()
    service_a = CaptureService(
        engine_a,
        curation=_StubCuration({"verdict": "create", "findings": []}),
        task_store=task_store,
        lease_ttl_seconds=0.25,
        claim_wait_seconds=2.0,
        renew_lease=True,
    )
    service_b = CaptureService(
        engine_b,
        curation=_StubCuration({"verdict": "create", "findings": []}),
        task_store=task_store,
        lease_ttl_seconds=0.25,
        claim_wait_seconds=2.0,
        renew_lease=True,
    )
    req = CaptureRequest(
        title="In-flight relate comment",
        url="https://example.test/inflight-comment",
        mode="relate",
        target_task_id="TASK-parent",
        notes="Verify single comment",
        request_idempotency="idem-inflight-comment-1",
    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        fut_a = pool.submit(service_a.capture, req)
        assert a_entered_store.wait(timeout=2.0)
        time.sleep(0.45)
        res_b = service_b.capture(req)
        assert res_b.outcome == "held_pending"
        assert res_b.verdict == "in_flight"
        assert len(task_store.comments) == 0
        fail_a_heartbeat.clear()
        a_release_store.set()
        res_a = fut_a.result()

    replay = service_b.capture(req)
    assert len(task_store.comments) == 1
    assert res_a.outcome == "related"
    assert res_a.task_id == "TASK-parent"
    assert replay.to_dict() == res_a.to_dict()


def test_given_claimant_paused_inside_relate_child_create_with_heartbeat_outage_then_takeover_holds_and_single_child_is_created(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import concurrent.futures
    import threading
    import time

    engine_a = _sqlite_engine(tmp_path, "inflight_child.db")
    engine_b = create_engine(f"sqlite:///{tmp_path / 'inflight_child.db'}")
    a_entered_store = threading.Event()
    a_release_store = threading.Event()
    fail_a_heartbeat = threading.Event()

    real_execute = Session.execute

    def flaky_heartbeat_execute(self: Session, statement: Any, *args: Any, **kwargs: Any) -> Any:
        if (
            fail_a_heartbeat.is_set()
            and threading.current_thread().daemon
            and self.bind is engine_a
        ):
            raise RuntimeError("transient DB failure on heartbeat renewal")
        return real_execute(self, statement, *args, **kwargs)

    monkeypatch.setattr(Session, "execute", flaky_heartbeat_execute)

    class _PausingChildStore(_RecordingTaskStore):
        def __init__(self) -> None:
            super().__init__()
            self._paused_once = False

        def create_task(self, **kwargs: Any) -> str:
            if not self._paused_once:
                self._paused_once = True
                fail_a_heartbeat.set()
                a_entered_store.set()
                a_release_store.wait(timeout=5.0)
            return super().create_task(**kwargs)

    task_store = _PausingChildStore()
    service_a = CaptureService(
        engine_a,
        curation=_StubCuration({"verdict": "create", "findings": []}),
        task_store=task_store,
        lease_ttl_seconds=0.25,
        claim_wait_seconds=2.0,
        renew_lease=True,
    )
    service_b = CaptureService(
        engine_b,
        curation=_StubCuration({"verdict": "create", "findings": []}),
        task_store=task_store,
        lease_ttl_seconds=0.25,
        claim_wait_seconds=2.0,
        renew_lease=True,
    )
    req = CaptureRequest(
        title="In-flight relate child",
        url="https://example.test/inflight-child",
        mode="relate",
        target_task_id="TASK-parent",
        notes="Verify single child",
        create_child=True,
        request_idempotency="idem-inflight-child-1",
    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        fut_a = pool.submit(service_a.capture, req)
        assert a_entered_store.wait(timeout=2.0)
        time.sleep(0.45)
        res_b = service_b.capture(req)
        assert res_b.outcome == "held_pending"
        assert res_b.verdict == "in_flight"
        assert len(task_store.comments) == 1
        assert len(task_store.created) == 0
        fail_a_heartbeat.clear()
        a_release_store.set()
        res_a = fut_a.result()

    replay = service_b.capture(req)
    assert len(task_store.comments) == 1
    assert len(task_store.created) == 1
    assert res_a.outcome == "related"
    assert res_a.task_id == "TASK-parent"
    assert res_a.child_task_id == "TASK-1"
    assert replay.to_dict() == res_a.to_dict()


def test_given_takeover_lookup_failure_during_inflight_create_then_dispatch_hold_persists_across_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import concurrent.futures
    import threading
    import time

    engine_a = _sqlite_engine(tmp_path, "inflight_lookup_err.db")
    engine_b = create_engine(f"sqlite:///{tmp_path / 'inflight_lookup_err.db'}")
    a_entered_store = threading.Event()
    a_release_store = threading.Event()
    fail_a_heartbeat = threading.Event()

    real_execute = Session.execute

    def flaky_heartbeat_execute(self: Session, statement: Any, *args: Any, **kwargs: Any) -> Any:
        if (
            fail_a_heartbeat.is_set()
            and threading.current_thread().daemon
            and self.bind is engine_a
        ):
            raise RuntimeError("transient DB failure on heartbeat renewal")
        return real_execute(self, statement, *args, **kwargs)

    monkeypatch.setattr(Session, "execute", flaky_heartbeat_execute)

    class _PausingLookupFlakyStore(_RecordingTaskStore):
        def __init__(self) -> None:
            super().__init__()
            self._paused_once = False
            self.fail_next_lookup = False

        def find_task_by_operation(self, operation_id: str) -> str | None:
            if self.fail_next_lookup:
                self.fail_next_lookup = False
                raise TaskStoreUnavailableError("transient lookup outage")
            return super().find_task_by_operation(operation_id)

        def create_task(self, **kwargs: Any) -> str:
            if not self._paused_once:
                self._paused_once = True
                fail_a_heartbeat.set()
                a_entered_store.set()
                a_release_store.wait(timeout=5.0)
            return super().create_task(**kwargs)

    task_store = _PausingLookupFlakyStore()
    service_a = CaptureService(
        engine_a,
        curation=_StubCuration({"verdict": "create", "findings": []}),
        task_store=task_store,
        lease_ttl_seconds=0.25,
        claim_wait_seconds=2.0,
        renew_lease=True,
    )
    service_b = CaptureService(
        engine_b,
        curation=_StubCuration({"verdict": "create", "findings": []}),
        task_store=task_store,
        lease_ttl_seconds=0.25,
        claim_wait_seconds=2.0,
        renew_lease=True,
    )
    req = CaptureRequest(
        title="Lookup outage during in-flight create",
        url="https://example.test/inflight-lookup-err",
        request_idempotency="idem-inflight-lookup-err-1",
    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        fut_a = pool.submit(service_a.capture, req)
        assert a_entered_store.wait(timeout=2.0)
        time.sleep(0.45)
        task_store.fail_next_lookup = True
        res_b1 = service_b.capture(req)
        assert res_b1.outcome == "held_pending"
        assert res_b1.verdict == "unavailable"
        assert len(task_store.created) == 0

        res_b2 = service_b.capture(req)
        assert res_b2.outcome == "held_pending"
        assert res_b2.verdict == "in_flight"
        assert len(task_store.created) == 0

        fail_a_heartbeat.clear()
        a_release_store.set()
        res_a = fut_a.result()

    replay = service_b.capture(req)
    assert len(task_store.created) == 1
    assert res_a.outcome == "created"
    assert res_a.verdict == "create"
    assert res_a.task_id == "TASK-1"
    assert replay.to_dict() == res_a.to_dict()


def test_given_claimant_paused_inside_relate_comment_with_create_child_then_recovery_advances_and_creates_single_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import concurrent.futures
    import threading
    import time

    engine_a = _sqlite_engine(tmp_path, "inflight_relate_comment_child.db")
    engine_b = create_engine(f"sqlite:///{tmp_path / 'inflight_relate_comment_child.db'}")
    a_entered_store = threading.Event()
    a_release_store = threading.Event()
    fail_a_heartbeat = threading.Event()

    real_execute = Session.execute

    def flaky_heartbeat_execute(self: Session, statement: Any, *args: Any, **kwargs: Any) -> Any:
        if (
            fail_a_heartbeat.is_set()
            and threading.current_thread().daemon
            and self.bind is engine_a
        ):
            raise RuntimeError("transient DB failure on heartbeat renewal")
        return real_execute(self, statement, *args, **kwargs)

    monkeypatch.setattr(Session, "execute", flaky_heartbeat_execute)

    class _PausingRelateCommentStore(_RecordingTaskStore):
        def __init__(self) -> None:
            super().__init__()
            self._paused_once = False

        def add_comment(self, task_id: str, body: str) -> None:
            if not self._paused_once:
                self._paused_once = True
                fail_a_heartbeat.set()
                a_entered_store.set()
                a_release_store.wait(timeout=5.0)
            super().add_comment(task_id, body)

    task_store = _PausingRelateCommentStore()
    service_a = CaptureService(
        engine_a,
        curation=_StubCuration({"verdict": "create", "findings": []}),
        task_store=task_store,
        lease_ttl_seconds=0.25,
        claim_wait_seconds=2.0,
        renew_lease=True,
    )
    service_b = CaptureService(
        engine_b,
        curation=_StubCuration({"verdict": "create", "findings": []}),
        task_store=task_store,
        lease_ttl_seconds=0.25,
        claim_wait_seconds=2.0,
        renew_lease=True,
    )
    req = CaptureRequest(
        title="Relate comment then child recovery",
        url="https://example.test/relate-comment-child",
        mode="relate",
        target_task_id="TASK-parent",
        notes="Recover comment then create child",
        create_child=True,
        request_idempotency="idem-relate-comment-child-1",
    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        fut_a = pool.submit(service_a.capture, req)
        assert a_entered_store.wait(timeout=2.0)
        time.sleep(0.45)
        res_b = service_b.capture(req)
        assert res_b.outcome == "held_pending"
        assert res_b.verdict == "in_flight"
        assert len(task_store.comments) == 0
        assert len(task_store.created) == 0
        fail_a_heartbeat.clear()
        a_release_store.set()
        res_a = fut_a.result()

    replay = service_b.capture(req)
    assert len(task_store.comments) == 1
    assert len(task_store.created) == 1
    assert res_a.outcome == "related"
    assert res_a.verdict == "relate"
    assert res_a.task_id == "TASK-parent"
    assert res_a.child_task_id == "TASK-1"
    assert replay.to_dict() == res_a.to_dict()


def test_given_claimant_paused_inside_append_to_existing_comment_then_recovery_reports_appended_not_created(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import concurrent.futures
    import threading
    import time

    engine_a = _sqlite_engine(tmp_path, "inflight_append_dup.db")
    engine_b = create_engine(f"sqlite:///{tmp_path / 'inflight_append_dup.db'}")
    a_entered_store = threading.Event()
    a_release_store = threading.Event()
    fail_a_heartbeat = threading.Event()

    real_execute = Session.execute

    def flaky_heartbeat_execute(self: Session, statement: Any, *args: Any, **kwargs: Any) -> Any:
        if (
            fail_a_heartbeat.is_set()
            and threading.current_thread().daemon
            and self.bind is engine_a
        ):
            raise RuntimeError("transient DB failure on heartbeat renewal")
        return real_execute(self, statement, *args, **kwargs)

    monkeypatch.setattr(Session, "execute", flaky_heartbeat_execute)

    class _PausingAppendCommentStore(_RecordingTaskStore):
        def __init__(self) -> None:
            super().__init__()
            self._paused_once = False

        def add_comment(self, task_id: str, body: str) -> None:
            if not self._paused_once:
                self._paused_once = True
                fail_a_heartbeat.set()
                a_entered_store.set()
                a_release_store.wait(timeout=5.0)
            super().add_comment(task_id, body)

    curation_payload = {
        "verdict": "append_to_existing",
        "duplicate_of": {"store": "KC", "key": "TASK-77"},
        "findings": [{"kind": "title_overlap", "target": "TASK-77"}],
    }
    task_store = _PausingAppendCommentStore()
    service_a = CaptureService(
        engine_a,
        curation=_StubCuration(curation_payload),
        task_store=task_store,
        expected_store="KC",
        lease_ttl_seconds=0.25,
        claim_wait_seconds=2.0,
        renew_lease=True,
    )
    service_b = CaptureService(
        engine_b,
        curation=_StubCuration(curation_payload),
        task_store=task_store,
        expected_store="KC",
        lease_ttl_seconds=0.25,
        claim_wait_seconds=2.0,
        renew_lease=True,
    )
    req = CaptureRequest(
        title="Duplicate append recovery",
        url="https://example.test/dup-append-recovery",
        request_idempotency="idem-dup-append-recovery-1",
    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        fut_a = pool.submit(service_a.capture, req)
        assert a_entered_store.wait(timeout=2.0)
        time.sleep(0.45)
        res_b = service_b.capture(req)
        assert res_b.outcome == "held_pending"
        assert res_b.verdict == "in_flight"
        assert res_b.task_id == "TASK-77"
        assert len(task_store.comments) == 0
        assert len(task_store.created) == 0
        fail_a_heartbeat.clear()
        a_release_store.set()
        res_a = fut_a.result()

    replay = service_b.capture(req)
    assert len(task_store.comments) == 1
    assert len(task_store.created) == 0
    assert res_a.outcome == "appended"
    assert res_a.verdict == "append_to_existing"
    assert res_a.task_id == "TASK-77"
    assert replay.to_dict() == res_a.to_dict()


def test_given_lost_reply_after_append_comment_and_changed_curation_target_then_retry_reconciles_original_target_only(
    tmp_path: Path,
) -> None:
    engine = _sqlite_engine(tmp_path, "lost_reply_append.db")

    class _LostReplyAppendStore(_RecordingTaskStore):
        def __init__(self) -> None:
            super().__init__()
            self._raised_once = False

        def add_comment(self, task_id: str, body: str) -> None:
            super().add_comment(task_id, body)
            if not self._raised_once:
                self._raised_once = True
                raise TaskStoreUnavailableError("lost reply after comment landed")

    curation_state = {
        "result": {
            "verdict": "append_to_existing",
            "duplicate_of": {"store": "KC", "key": "TASK-1"},
            "findings": [{"kind": "title_overlap", "target": "TASK-1"}],
        }
    }

    class _DynamicCuration:
        def check(self, _item: dict[str, Any]) -> dict[str, Any]:
            return curation_state["result"]

    task_store = _LostReplyAppendStore()
    service = CaptureService(
        engine,
        curation=_DynamicCuration(),
        task_store=task_store,
        expected_store="KC",
    )
    req = CaptureRequest(
        title="Lost reply append test",
        url="https://example.test/lost-reply-append",
        request_idempotency="idem-lost-reply-append-1",
    )

    first = service.capture(req)
    assert first.outcome == "held_pending"
    assert first.verdict == "unavailable"
    assert len(task_store.comments) == 1
    assert task_store.comments[0][0] == "TASK-1"

    curation_state["result"] = {
        "verdict": "append_to_existing",
        "duplicate_of": {"store": "KC", "key": "TASK-2"},
        "findings": [{"kind": "title_overlap", "target": "TASK-2"}],
    }

    recovered = service.capture(req)
    assert recovered.outcome == "appended"
    assert recovered.verdict == "append_to_existing"
    assert recovered.task_id == "TASK-1"
    assert list(recovered.findings) == [{"kind": "title_overlap", "target": "TASK-1"}]
    assert len(task_store.comments) == 1
    assert task_store.comments[0][0] == "TASK-1"
    assert service.capture(req).to_dict() == recovered.to_dict()


def test_given_lost_reply_after_review_task_create_then_retry_preserves_review_outcome_and_findings(
    tmp_path: Path,
) -> None:
    engine = _sqlite_engine(tmp_path, "lost_reply_review.db")

    class _LostReplyCreateStore(_RecordingTaskStore):
        def __init__(self) -> None:
            super().__init__()
            self._raised_once = False

        def create_task(self, **kwargs: Any) -> str:
            task_id = super().create_task(**kwargs)
            if not self._raised_once:
                self._raised_once = True
                raise TaskStoreUnavailableError("lost reply after task created")
            return task_id

    review_findings = [{"kind": "near_duplicate", "target": "TASK-9"}]
    task_store = _LostReplyCreateStore()
    service = CaptureService(
        engine,
        curation=_StubCuration({"verdict": "review", "findings": review_findings}),
        task_store=task_store,
    )
    req = CaptureRequest(
        title="Lost reply review create",
        url="https://example.test/lost-reply-review",
        request_idempotency="idem-lost-reply-review-1",
    )

    first = service.capture(req)
    assert first.outcome == "held_pending"
    assert first.verdict == "unavailable"
    assert len(task_store.created) == 1

    recovered = service.capture(req)
    assert recovered.outcome == "created_for_review"
    assert recovered.verdict == "review"
    assert recovered.task_id == "TASK-1"
    assert list(recovered.findings) == review_findings
    assert len(task_store.created) == 1
    assert service.capture(req).to_dict() == recovered.to_dict()


def test_given_legacy_dispatching_row_when_taken_over_by_new_service_then_holds_without_duplicate_task(
    tmp_path: Path,
) -> None:
    from datetime import UTC, datetime, timedelta

    from sqlalchemy import update

    from rumen.capture.service import STATE_LEGACY_DISPATCHING, CaptureRecord

    engine = _sqlite_engine(tmp_path, "legacy_dispatching.db")
    task_store = _RecordingTaskStore()
    service = CaptureService(
        engine,
        curation=_StubCuration({"verdict": "create", "findings": []}),
        task_store=task_store,
        lease_ttl_seconds=0.15,
        claim_wait_seconds=1.0,
    )
    req = CaptureRequest(
        title="Legacy dispatching takeover",
        url="https://example.test/legacy-dispatching",
        request_idempotency="idem-legacy-dispatching-1",
    )

    with Session(engine) as session:
        record = CaptureRecord(
            capture_id="cap-legacy-1",
            operation_id="op-legacy-1",
            request_idempotency="idem-legacy-dispatching-1",
            state=STATE_LEGACY_DISPATCHING,
            claim_owner="inst-legacy:old",
            claim_expires_at=datetime.now(UTC) - timedelta(seconds=1),
            canonical_url="https://example.test/legacy-dispatching",
            mode="new",
            outcome="in_progress",
            verdict="pending",
            task_id=None,
            child_task_id=None,
            feed_item_id=1,
            request_json=req.to_dict(),
            response_json={},
            created_at=datetime.now(UTC),
        )
        session.add(record)
        session.commit()

    held = service.capture(req)
    assert held.outcome == "held_pending"
    assert held.verdict == "in_flight"
    assert len(task_store.created) == 0

    created_id = task_store.create_task(
        title=req.title,
        body="Operation ID: op-legacy-1",
        issue_type=req.issue_type,
        labels=req.labels,
    )
    assert created_id == "TASK-1"

    with Session(engine) as session:
        session.execute(
            update(CaptureRecord)
            .where(CaptureRecord.capture_id == "cap-legacy-1")
            .values(claim_owner=None, claim_expires_at=None)
        )
        session.commit()

    reconciled = service.capture(req)
    assert reconciled.outcome == "created"
    assert reconciled.verdict == "create"
    assert reconciled.task_id == "TASK-1"
    assert len(task_store.created) == 1
    assert service.capture(req).to_dict() == reconciled.to_dict()


def test_given_write_only_store_lacking_task_lookup_when_create_raises_after_write_then_retry_holds_with_one_write(
    tmp_path: Path,
) -> None:
    class _WriteOnlyCreateStore:
        def __init__(self) -> None:
            self.created: list[dict[str, Any]] = []

        def create_task(
            self,
            *,
            title: str,
            body: str,
            issue_type: str,
            labels: tuple[str, ...],
            parent_id: str | None = None,
        ) -> str:
            self.created.append(
                {
                    "title": title,
                    "body": body,
                    "issue_type": issue_type,
                    "labels": labels,
                    "parent_id": parent_id,
                }
            )
            raise TaskStoreUnavailableError("lost reply after task creation")

        def add_comment(self, task_id: str, body: str) -> None:
            raise AssertionError("add_comment should not be called")

    engine = _sqlite_engine(tmp_path, "write_only_create.db")
    store = _WriteOnlyCreateStore()
    service = CaptureService(
        engine,
        curation=_StubCuration({"verdict": "create", "findings": []}),
        task_store=store,
    )
    req = CaptureRequest(
        title="Write-only create lost reply",
        url="https://example.test/write-only-create",
        request_idempotency="idem-write-only-create-1",
    )

    first = service.capture(req)
    second = service.capture(req)
    assert first.outcome == "held_pending"
    assert first.verdict == "unavailable"
    assert second.outcome == "held_pending"
    assert second.verdict == "unavailable"
    assert len(store.created) == 1


def test_given_write_only_store_lacking_comment_lookup_when_comment_raises_after_write_then_retry_holds_with_one_write(
    tmp_path: Path,
) -> None:
    class _WriteOnlyCommentStore:
        def __init__(self) -> None:
            self.comments: list[tuple[str, str]] = []

        def create_task(
            self,
            *,
            title: str,
            body: str,
            issue_type: str,
            labels: tuple[str, ...],
            parent_id: str | None = None,
        ) -> str:
            raise AssertionError("create_task should not be called")

        def add_comment(self, task_id: str, body: str) -> None:
            self.comments.append((task_id, body))
            raise TaskStoreUnavailableError("lost reply after comment write")

    engine = _sqlite_engine(tmp_path, "write_only_comment.db")
    store = _WriteOnlyCommentStore()
    service = CaptureService(
        engine,
        curation=_StubCuration(
            {
                "verdict": "append_to_existing",
                "duplicate_of": {"store": "KC", "key": "TASK-55"},
                "findings": [{"kind": "title_overlap", "target": "TASK-55"}],
            }
        ),
        task_store=store,
        expected_store="KC",
    )
    req = CaptureRequest(
        title="Write-only comment lost reply",
        url="https://example.test/write-only-comment",
        request_idempotency="idem-write-only-comment-1",
    )

    first = service.capture(req)
    second = service.capture(req)
    assert first.outcome == "held_pending"
    assert first.verdict == "unavailable"
    assert second.outcome == "held_pending"
    assert second.verdict == "unavailable"
    assert len(store.comments) == 1
    assert store.comments[0][0] == "TASK-55"


def test_given_write_only_store_lacking_child_lookup_when_relate_child_raises_after_write_then_retry_holds_with_one_write(
    tmp_path: Path,
) -> None:
    class _WriteOnlyChildStore:
        def __init__(self) -> None:
            self.comments: list[tuple[str, str]] = []
            self.created: list[dict[str, Any]] = []

        def add_comment(self, task_id: str, body: str) -> None:
            self.comments.append((task_id, body))

        def create_task(
            self,
            *,
            title: str,
            body: str,
            issue_type: str,
            labels: tuple[str, ...],
            parent_id: str | None = None,
        ) -> str:
            self.created.append(
                {
                    "title": title,
                    "body": body,
                    "issue_type": issue_type,
                    "labels": labels,
                    "parent_id": parent_id,
                }
            )
            raise TaskStoreUnavailableError("lost reply after child creation")

    engine = _sqlite_engine(tmp_path, "write_only_child.db")
    store = _WriteOnlyChildStore()
    service = CaptureService(
        engine,
        curation=_StubCuration({"verdict": "create", "findings": []}),
        task_store=store,
    )
    req = CaptureRequest(
        title="Write-only child lost reply",
        url="https://example.test/write-only-child",
        mode="relate",
        target_task_id="TASK-parent",
        notes="Create child on write-only store",
        create_child=True,
        request_idempotency="idem-write-only-child-1",
    )

    first = service.capture(req)
    second = service.capture(req)
    assert first.outcome == "held_pending"
    assert first.verdict == "unavailable"
    assert second.outcome == "held_pending"
    assert second.verdict == "unavailable"
    assert len(store.comments) == 1
    assert len(store.created) == 1
