"""Core capture service with DB-backed leases, request binding, reconciliation, and upgrade."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import tempfile
import threading
import time
import uuid
from contextlib import closing, contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

from sqlalchemy import Integer, Text, inspect, or_, select, text, update
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from rumen.capture.models import (
    CAPTURE_SCHEMA,
    CaptureRequest,
    CaptureResponse,
    CaptureValidationError,
    TaskStoreUnavailableError,
)
from rumen.grouping.canonicalize import canonicalize_url
from rumen.models import TS, Base, FeedItem, _json

CAPTURE_SOURCE_NAME = "capture"
STATE_RESERVED = "reserved"
STATE_LEGACY_DISPATCHING = "dispatching"
STATE_DISPATCHING_RELATE_COMMENT = "dispatching_relate_comment"
STATE_DISPATCHING_RELATE_CHILD = "dispatching_relate_child"
STATE_DISPATCHING_APPEND_COMMENT = "dispatching_append_comment"
STATE_DISPATCHING_CREATE_TASK = "dispatching_create_task"
STATE_UNCERTAIN_RELATE_COMMENT = "uncertain_relate_comment"
STATE_UNCERTAIN_RELATE_CHILD = "uncertain_relate_child"
STATE_UNCERTAIN_APPEND_COMMENT = "uncertain_append_comment"
STATE_UNCERTAIN_CREATE_TASK = "uncertain_create_task"
STATE_COMMENT_POSTED = "comment_posted"
STATE_UNCERTAIN = "uncertain"
STATE_FINALIZED = "finalized"

_DISPATCHING_STATES = frozenset(
    {
        STATE_LEGACY_DISPATCHING,
        STATE_DISPATCHING_RELATE_COMMENT,
        STATE_DISPATCHING_RELATE_CHILD,
        STATE_DISPATCHING_APPEND_COMMENT,
        STATE_DISPATCHING_CREATE_TASK,
    }
)
_UNCERTAIN_INTENT_STATES = frozenset(
    {
        STATE_UNCERTAIN_RELATE_COMMENT,
        STATE_UNCERTAIN_RELATE_CHILD,
        STATE_UNCERTAIN_APPEND_COMMENT,
        STATE_UNCERTAIN_CREATE_TASK,
    }
)
_INTENT_PRESERVING_STATES = _DISPATCHING_STATES | _UNCERTAIN_INTENT_STATES

_REQUIRED_CAPTURE_COLUMNS = frozenset(
    {
        "id",
        "capture_id",
        "operation_id",
        "idempotency_key",
        "state",
        "claim_owner",
        "claim_expires_at",
        "canonical_url",
        "mode",
        "outcome",
        "verdict",
        "task_id",
        "child_task_id",
        "feed_item_id",
        "request_json",
        "response_json",
        "created_at",
    }
)


class CaptureBase(DeclarativeBase):
    """Isolated declarative base for capture tables so core pipeline Base stays unchanged."""


class CaptureRecord(CaptureBase):
    """Durable record of an explicit capture request, lease state, and canonical response."""

    __tablename__ = "capture_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    capture_id: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    operation_id: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    request_idempotency: Mapped[str] = mapped_column(
        "idempotency_key", Text, nullable=False, unique=True
    )
    state: Mapped[str] = mapped_column(Text, nullable=False, default=STATE_RESERVED)
    claim_owner: Mapped[str | None] = mapped_column(Text)
    claim_expires_at: Mapped[datetime | None] = mapped_column(TS)
    canonical_url: Mapped[str] = mapped_column(Text, nullable=False)
    mode: Mapped[str] = mapped_column(Text, nullable=False)
    outcome: Mapped[str] = mapped_column(Text, nullable=False)
    verdict: Mapped[str] = mapped_column(Text, nullable=False)
    task_id: Mapped[str | None] = mapped_column(Text)
    child_task_id: Mapped[str | None] = mapped_column(Text)
    feed_item_id: Mapped[int] = mapped_column(Integer, nullable=False)
    request_json: Mapped[dict[str, Any]] = mapped_column(_json(), nullable=False)
    response_json: Mapped[dict[str, Any]] = mapped_column(_json(), nullable=False)
    created_at: Mapped[datetime] = mapped_column(TS, nullable=False)


class CurationPort(Protocol):
    """Programmatic curation check interface (e.g. beads-curate)."""

    def check(self, item: dict[str, Any]) -> dict[str, Any]: ...


class TaskStorePort(Protocol):
    """Task-store write interface (e.g. bd CLI)."""

    def create_task(
        self,
        *,
        title: str,
        body: str,
        issue_type: str = "task",
        labels: tuple[str, ...] = (),
        parent_id: str | None = None,
    ) -> str: ...

    def add_comment(self, task_id: str, body: str) -> None: ...


class BeadsCurateAdapter:
    """Runs the programmatic beads-curate CLI against a Beads store."""

    def __init__(
        self,
        beads_dir: Path,
        *,
        command: tuple[str, ...] = ("beads-curate",),
        timeout_seconds: float = 30.0,
    ) -> None:
        self._beads_dir = beads_dir
        self._command = command
        self._timeout_seconds = timeout_seconds

    def check(self, item: dict[str, Any]) -> dict[str, Any]:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", encoding="utf-8", delete=True
        ) as handle:
            json.dump(item, handle)
            handle.flush()
            try:
                completed = subprocess.run(
                    [
                        *self._command,
                        "check",
                        "--json",
                        "--item",
                        handle.name,
                        "--beads-dir",
                        str(self._beads_dir),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=self._timeout_seconds,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                return {"verdict": "unavailable", "findings": []}
        if completed.returncode not in {0, 3, 4, 5}:
            return {"verdict": "unavailable", "findings": []}
        try:
            payload = json.loads(completed.stdout)
        except ValueError:
            return {"verdict": "unavailable", "findings": []}
        if not isinstance(payload, dict) or not isinstance(payload.get("verdict"), str):
            return {"verdict": "unavailable", "findings": []}
        return payload


class BdTaskStoreAdapter:
    """Thin task-store writer backed by the bd CLI with fail-closed operation-ID reconciliation."""

    def __init__(
        self,
        repo_dir: Path,
        *,
        bd_bin: str = "bd",
        timeout_seconds: float = 30.0,
    ) -> None:
        self._repo_dir = repo_dir
        self._bd_bin = bd_bin
        self._timeout_seconds = timeout_seconds

    def create_task(
        self,
        *,
        title: str,
        body: str,
        issue_type: str = "task",
        labels: tuple[str, ...] = (),
        parent_id: str | None = None,
    ) -> str:
        cmd = [
            self._bd_bin,
            "create",
            title,
            "--description",
            body,
            "--type",
            issue_type,
            "--json",
        ]
        for label in labels:
            cmd.extend(["--label", label])
        if parent_id is not None:
            cmd.extend(["--parent", parent_id])
        try:
            completed = subprocess.run(
                cmd,
                cwd=self._repo_dir,
                capture_output=True,
                text=True,
                timeout=self._timeout_seconds,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise TaskStoreUnavailableError(f"bd create failed: {exc}") from exc
        if completed.returncode != 0:
            raise TaskStoreUnavailableError(
                f"bd create exited {completed.returncode}: {completed.stderr.strip()}"
            )
        try:
            payload = json.loads(completed.stdout)
        except ValueError as exc:
            raise TaskStoreUnavailableError("bd create returned non-JSON output") from exc
        task_id = payload.get("id") if isinstance(payload, dict) else None
        if not isinstance(task_id, str) or not task_id.strip():
            raise TaskStoreUnavailableError("bd create returned no task id")
        return task_id.strip()

    def add_comment(self, task_id: str, body: str) -> None:
        try:
            completed = subprocess.run(
                [self._bd_bin, "comments", "add", task_id, body],
                cwd=self._repo_dir,
                capture_output=True,
                text=True,
                timeout=self._timeout_seconds,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise TaskStoreUnavailableError(f"bd comments add failed: {exc}") from exc
        if completed.returncode != 0:
            raise TaskStoreUnavailableError(
                f"bd comments add exited {completed.returncode}: {completed.stderr.strip()}"
            )

    def find_task_by_operation(self, operation_id: str) -> str | None:
        try:
            completed = subprocess.run(
                [self._bd_bin, "list", "--all", "--json"],
                cwd=self._repo_dir,
                capture_output=True,
                text=True,
                timeout=self._timeout_seconds,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise TaskStoreUnavailableError(f"bd list failed: {exc}") from exc
        if completed.returncode != 0:
            raise TaskStoreUnavailableError(
                f"bd list exited {completed.returncode}: {completed.stderr.strip()}"
            )
        try:
            rows = json.loads(completed.stdout)
        except ValueError as exc:
            raise TaskStoreUnavailableError("bd list returned non-JSON output") from exc
        if not isinstance(rows, list):
            raise TaskStoreUnavailableError("bd list returned non-list JSON")
        marker = f"Operation ID: {operation_id}"
        for row in rows:
            if isinstance(row, dict) and marker in str(row.get("description") or ""):
                found_id = row.get("id")
                if isinstance(found_id, str) and found_id.strip():
                    return found_id.strip()
        return None

    def has_comment_for_operation(self, task_id: str, operation_id: str) -> bool:
        try:
            completed = subprocess.run(
                [self._bd_bin, "comments", task_id],
                cwd=self._repo_dir,
                capture_output=True,
                text=True,
                timeout=self._timeout_seconds,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise TaskStoreUnavailableError(f"bd comments failed: {exc}") from exc
        if completed.returncode != 0:
            raise TaskStoreUnavailableError(
                f"bd comments exited {completed.returncode}: {completed.stderr.strip()}"
            )
        return f"Operation ID: {operation_id}" in completed.stdout


def _normalize_capture_url(raw_url: str | None, capture_id: str) -> str:
    if raw_url and raw_url.strip():
        return canonicalize_url(raw_url.strip())
    return f"capture://{capture_id}"


def _derive_idempotency(request: CaptureRequest, canonical_url: str) -> str:
    if request.request_idempotency:
        return request.request_idempotency
    digest_input = json.dumps(
        {
            "title": request.title.strip(),
            "url": canonical_url if request.url else None,
            "notes": request.notes,
            "mode": request.mode,
            "target_task_id": request.target_task_id,
            "action_kind": request.action_kind,
            "create_child": request.create_child,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return "cap-" + hashlib.sha256(digest_input.encode("utf-8")).hexdigest()[:24]


def _request_binding_signature(request_dict: dict[str, Any]) -> tuple[Any, ...]:
    raw_url = request_dict.get("url")
    norm_url = (
        canonicalize_url(raw_url.strip()) if isinstance(raw_url, str) and raw_url.strip() else None
    )
    return (
        str(request_dict.get("title") or "").strip(),
        norm_url,
        str(request_dict.get("notes") or ""),
        str(request_dict.get("mode") or "new_task"),
        request_dict.get("target_task_id"),
        str(request_dict.get("action_kind") or "research"),
        bool(request_dict.get("create_child", False)),
        tuple(request_dict.get("labels") or ()),
        str(request_dict.get("issue_type") or "task"),
    )


def _format_task_body(
    request: CaptureRequest, capture_id: str, operation_id: str, canonical_url: str
) -> str:
    lines = [request.notes.strip()] if request.notes.strip() else []
    if request.url:
        lines.append(f"Source URL: {canonical_url}")
    lines.append(f"Capture ID: {capture_id}")
    lines.append(f"Operation ID: {operation_id}")
    return "\n\n".join(lines)


def _format_action_item_comment(
    request: CaptureRequest, capture_id: str, operation_id: str, canonical_url: str
) -> str:
    header = f"[capture:action-item kind={request.action_kind}] {request.title.strip()}"
    parts = [header]
    if request.url:
        parts.append(f"URL: {canonical_url}")
    if request.notes.strip():
        parts.append(f"Notes: {request.notes.strip()}")
    parts.append(f"Capture ID: {capture_id}")
    parts.append(f"Operation ID: {operation_id}")
    return "\n".join(parts)


def _format_duplicate_comment(
    request: CaptureRequest, capture_id: str, operation_id: str, canonical_url: str
) -> str:
    parts = [f"[capture:duplicate] {request.title.strip()}"]
    if request.url:
        parts.append(f"URL: {canonical_url}")
    if request.notes.strip():
        parts.append(f"Notes: {request.notes.strip()}")
    parts.append(f"Capture ID: {capture_id}")
    parts.append(f"Operation ID: {operation_id}")
    return "\n".join(parts)


def _parse_duplicate_target(duplicate_of: object, expected_store: str | None) -> str | None:
    if not isinstance(duplicate_of, dict):
        return None
    store = duplicate_of.get("store")
    target_id = duplicate_of.get("key")
    if not isinstance(store, str) or not store.strip():
        return None
    if not isinstance(target_id, str) or not target_id.strip():
        return None
    if expected_store is not None and store.strip() != expected_store.strip():
        return None
    return target_id.strip()


def _is_finalized_response_payload(raw_response: object) -> bool:
    if isinstance(raw_response, dict):
        return bool(raw_response.get("capture_id") and raw_response.get("outcome"))
    if isinstance(raw_response, str) and raw_response.strip():
        try:
            parsed = json.loads(raw_response)
        except ValueError:
            return False
        return isinstance(parsed, dict) and bool(parsed.get("capture_id") and parsed.get("outcome"))
    return False


def _upgrade_capture_records_if_needed(engine: Engine) -> None:
    inspector = inspect(engine)
    if not inspector.has_table("capture_records"):
        return
    existing_cols = {col["name"] for col in inspector.get_columns("capture_records")}
    if _REQUIRED_CAPTURE_COLUMNS.issubset(existing_cols):
        return

    if (
        engine.dialect.name == "sqlite"
        and engine.url.database
        and engine.url.database != ":memory:"
    ):
        with closing(sqlite3.connect(engine.url.database, timeout=10, isolation_level=None)) as db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN IMMEDIATE")
            try:
                cols = {
                    row["name"]
                    for row in db.execute("PRAGMA table_info(capture_records)").fetchall()
                }
                if _REQUIRED_CAPTURE_COLUMNS.issubset(cols):
                    db.execute("COMMIT")
                    return
                has_op = "operation_id" in cols
                has_state = "state" in cols
                rows = db.execute("SELECT * FROM capture_records").fetchall()
                upgraded: list[tuple[Any, ...]] = []
                for row in rows:
                    row_dict = dict(row)
                    capture_id = str(row_dict["capture_id"])
                    op_id = (
                        str(row_dict["operation_id"])
                        if has_op and row_dict.get("operation_id")
                        else f"op-{capture_id}"
                    )
                    if has_state and row_dict.get("state"):
                        row_state = str(row_dict["state"])
                    elif _is_finalized_response_payload(row_dict.get("response_json")):
                        row_state = STATE_FINALIZED
                    else:
                        row_state = STATE_UNCERTAIN
                    upgraded.append(
                        (
                            row_dict["id"],
                            capture_id,
                            op_id,
                            row_dict["idempotency_key"],
                            row_state,
                            None,
                            None,
                            row_dict["canonical_url"],
                            row_dict["mode"],
                            row_dict["outcome"],
                            row_dict["verdict"],
                            row_dict.get("task_id"),
                            row_dict.get("child_task_id"),
                            row_dict["feed_item_id"],
                            row_dict["request_json"],
                            row_dict["response_json"],
                            row_dict["created_at"],
                        )
                    )
                db.execute("DROP TABLE IF EXISTS capture_records_upgraded")
                db.execute(
                    """
                    CREATE TABLE capture_records_upgraded (
                        id INTEGER PRIMARY KEY,
                        capture_id TEXT NOT NULL UNIQUE,
                        operation_id TEXT NOT NULL UNIQUE,
                        idempotency_key TEXT NOT NULL UNIQUE,
                        state TEXT NOT NULL,
                        claim_owner TEXT,
                        claim_expires_at DATETIME,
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
                db.executemany(
                    """
                    INSERT INTO capture_records_upgraded (
                        id, capture_id, operation_id, idempotency_key, state,
                        claim_owner, claim_expires_at, canonical_url, mode, outcome,
                        verdict, task_id, child_task_id, feed_item_id,
                        request_json, response_json, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    upgraded,
                )
                db.execute("DROP TABLE capture_records")
                db.execute("ALTER TABLE capture_records_upgraded RENAME TO capture_records")
                db.execute("COMMIT")
            except BaseException:
                if db.in_transaction:
                    db.execute("ROLLBACK")
                raise
        return

    with engine.begin() as conn:
        if "operation_id" not in existing_cols:
            conn.execute(text("ALTER TABLE capture_records ADD COLUMN operation_id TEXT"))
            conn.execute(
                text(
                    "UPDATE capture_records SET operation_id = 'op-' || capture_id "
                    "WHERE operation_id IS NULL"
                )
            )
        if "state" not in existing_cols:
            conn.execute(text("ALTER TABLE capture_records ADD COLUMN state TEXT"))
            conn.execute(
                text("UPDATE capture_records SET state = :finalized WHERE state IS NULL"),
                {"finalized": STATE_FINALIZED},
            )
        if "claim_owner" not in existing_cols:
            conn.execute(text("ALTER TABLE capture_records ADD COLUMN claim_owner TEXT"))
        if "claim_expires_at" not in existing_cols:
            conn.execute(text("ALTER TABLE capture_records ADD COLUMN claim_expires_at TIMESTAMP"))


class _LeaseLostError(RuntimeError):
    """Raised when a claimant's fencing token is no longer the active owner."""


class CaptureService:
    """Core capture orchestrator backed by a dedicated write engine and fenced DB leases."""

    def __init__(
        self,
        write_engine: Engine,
        *,
        curation: CurationPort,
        task_store: TaskStorePort,
        expected_store: str | None = None,
        lease_ttl_seconds: float = 30.0,
        claim_wait_seconds: float = 5.0,
        renew_lease: bool = True,
    ) -> None:
        self._write_engine = write_engine
        self._curation = curation
        self._task_store = task_store
        self._expected_store = expected_store
        self._lease_ttl_seconds = lease_ttl_seconds
        self._claim_wait_seconds = claim_wait_seconds
        self._renew_lease = renew_lease
        self._instance_id = f"inst-{uuid.uuid4().hex[:12]}"
        Base.metadata.create_all(self._write_engine)
        _upgrade_capture_records_if_needed(self._write_engine)
        CaptureBase.metadata.create_all(self._write_engine)

    def _new_claim_fence(self) -> str:
        return f"{self._instance_id}:{uuid.uuid4().hex[:12]}"

    @contextmanager
    def _lease_heartbeat(self, record_id: int, claim_fence: str):
        if not self._renew_lease:
            yield
            return
        stop_event = threading.Event()
        interval = max(self._lease_ttl_seconds / 3.0, 0.01)

        def _beat() -> None:
            while not stop_event.wait(interval):
                now_utc = datetime.now(UTC)
                try:
                    with Session(self._write_engine, expire_on_commit=False) as session:
                        res = session.execute(
                            update(CaptureRecord)
                            .where(CaptureRecord.id == record_id)
                            .where(CaptureRecord.state != STATE_FINALIZED)
                            .where(CaptureRecord.claim_owner == claim_fence)
                            .values(
                                claim_expires_at=now_utc
                                + timedelta(seconds=self._lease_ttl_seconds)
                            )
                        )
                        session.commit()
                        if res.rowcount != 1:
                            return
                except Exception:
                    continue

        worker = threading.Thread(target=_beat, daemon=True)
        worker.start()
        try:
            yield
        finally:
            stop_event.set()
            worker.join(timeout=1.0)

    def _begin_external_write(
        self,
        record_id: int,
        claim_fence: str,
        *,
        dispatch_state: str,
        outcome: str,
        verdict: str,
        task_id: str | None = None,
        findings: list[dict[str, Any]] | None = None,
        labels: tuple[str, ...] | None = None,
    ) -> None:
        now_utc = datetime.now(UTC)
        intent_payload = {
            "intended_outcome": outcome,
            "intended_verdict": verdict,
            "findings": list(findings or []),
            "labels": list(labels) if labels is not None else [],
        }
        with Session(self._write_engine, expire_on_commit=False) as session:
            updated = session.execute(
                update(CaptureRecord)
                .where(CaptureRecord.id == record_id)
                .where(CaptureRecord.state != STATE_FINALIZED)
                .where(CaptureRecord.claim_owner == claim_fence)
                .where(CaptureRecord.claim_expires_at > now_utc)
                .values(
                    state=dispatch_state,
                    outcome=outcome,
                    verdict=verdict,
                    task_id=task_id,
                    response_json=intent_payload,
                    claim_expires_at=now_utc + timedelta(seconds=self._lease_ttl_seconds),
                )
            )
            session.commit()
            if updated.rowcount != 1:
                raise _LeaseLostError("capture claim lease expired or was taken over")

    def _transition_intent_state_and_release(
        self, record_id: int, claim_fence: str, *, next_state: str
    ) -> None:
        with Session(self._write_engine, expire_on_commit=False) as session:
            updated = session.execute(
                update(CaptureRecord)
                .where(CaptureRecord.id == record_id)
                .where(CaptureRecord.state != STATE_FINALIZED)
                .where(CaptureRecord.claim_owner == claim_fence)
                .values(
                    state=next_state,
                    claim_owner=None,
                    claim_expires_at=None,
                )
            )
            session.commit()
            if updated.rowcount != 1:
                raise _LeaseLostError("capture claim lease lost before intent state update")

    def _acquire_or_load(
        self,
        request: CaptureRequest,
        *,
        idem_value: str,
        timestamp: datetime,
    ) -> tuple[CaptureRecord, str | None, CaptureResponse | None]:
        deadline = time.monotonic() + self._claim_wait_seconds
        incoming_sig = _request_binding_signature(request.to_dict())

        while True:
            now_utc = datetime.now(UTC)
            lease_until = now_utc + timedelta(seconds=self._lease_ttl_seconds)
            claim_fence = self._new_claim_fence()
            with Session(self._write_engine, expire_on_commit=False) as session:
                existing = session.scalar(
                    select(CaptureRecord).where(CaptureRecord.request_idempotency == idem_value)
                )
                if existing is None:
                    capture_id = f"cap-{uuid.uuid4().hex[:12]}"
                    operation_id = f"op-{capture_id}"
                    canonical_url = _normalize_capture_url(request.url, capture_id)
                    feed_item = FeedItem(
                        source=CAPTURE_SOURCE_NAME,
                        source_id=capture_id,
                        url=canonical_url,
                        title=request.title.strip(),
                        content=request.notes or None,
                        published_at=timestamp,
                        link_metadata={
                            "capture_id": capture_id,
                            "operation_id": operation_id,
                            "explicit_capture": True,
                            "mode": request.mode,
                            "source_hint": request.source_hint,
                        },
                    )
                    session.add(feed_item)
                    session.flush()
                    record = CaptureRecord(
                        capture_id=capture_id,
                        operation_id=operation_id,
                        request_idempotency=idem_value,
                        state=STATE_RESERVED,
                        claim_owner=claim_fence,
                        claim_expires_at=lease_until,
                        canonical_url=canonical_url,
                        mode=request.mode,
                        outcome="in_progress",
                        verdict="pending",
                        task_id=None,
                        child_task_id=None,
                        feed_item_id=int(feed_item.id),
                        request_json=request.to_dict(),
                        response_json={},
                        created_at=timestamp,
                    )
                    session.add(record)
                    try:
                        session.commit()
                    except IntegrityError:
                        session.rollback()
                        continue
                    session.expunge(record)
                    return record, claim_fence, None

                if existing.state == STATE_FINALIZED:
                    return existing, None, CaptureResponse.from_dict(existing.response_json)

                saved_sig = _request_binding_signature(existing.request_json or {})
                if incoming_sig != saved_sig:
                    raise CaptureValidationError(
                        "idempotency_key is already bound to a different capture request"
                    )

                claimed = session.execute(
                    update(CaptureRecord)
                    .where(CaptureRecord.id == existing.id)
                    .where(CaptureRecord.state != STATE_FINALIZED)
                    .where(
                        or_(
                            CaptureRecord.claim_owner.is_(None),
                            CaptureRecord.claim_expires_at.is_(None),
                            CaptureRecord.claim_expires_at <= now_utc,
                        )
                    )
                    .values(
                        claim_owner=claim_fence,
                        claim_expires_at=lease_until,
                    )
                )
                session.commit()
                if claimed.rowcount == 1:
                    reloaded = session.get(CaptureRecord, existing.id)
                    assert reloaded is not None
                    session.expunge(reloaded)
                    return reloaded, claim_fence, None

            if time.monotonic() >= deadline:
                raise TaskStoreUnavailableError(
                    "capture operation is still held by another active worker"
                )
            time.sleep(0.02)

    def _persist_progress(
        self,
        *,
        record_id: int,
        claim_fence: str,
        state: str,
        outcome: str,
        verdict: str,
        task_id: str | None,
        child_task_id: str | None,
        response: CaptureResponse | None = None,
        release_claim: bool = False,
    ) -> None:
        with Session(self._write_engine, expire_on_commit=False) as session:
            values: dict[str, Any] = {
                "state": state,
                "outcome": outcome,
                "verdict": verdict,
                "task_id": task_id,
                "child_task_id": child_task_id,
            }
            if release_claim:
                values["claim_owner"] = None
                values["claim_expires_at"] = None
            if response is not None:
                values["response_json"] = response.to_dict()
            updated = session.execute(
                update(CaptureRecord)
                .where(CaptureRecord.id == record_id)
                .where(CaptureRecord.state != STATE_FINALIZED)
                .where(CaptureRecord.claim_owner == claim_fence)
                .values(**values)
            )
            if updated.rowcount != 1:
                session.rollback()
                raise _LeaseLostError("capture claim lease lost before progress commit")
            record = session.get(CaptureRecord, record_id)
            if record is not None:
                feed_item = session.get(FeedItem, record.feed_item_id)
                if feed_item is not None:
                    feed_item.link_metadata = {
                        **(feed_item.link_metadata or {}),
                        "outcome": outcome,
                        "verdict": verdict,
                        "task_id": task_id,
                        "child_task_id": child_task_id,
                    }
            session.commit()

    def _release_claim_best_effort(self, record_id: int, claim_fence: str) -> None:
        try:
            with Session(self._write_engine, expire_on_commit=False) as session:
                session.execute(
                    update(CaptureRecord)
                    .where(CaptureRecord.id == record_id)
                    .where(CaptureRecord.claim_owner == claim_fence)
                    .values(claim_owner=None, claim_expires_at=None)
                )
                session.commit()
        except Exception:
            return None

    def _find_existing_task(
        self, operation_id: str, *, require_authoritative: bool = False
    ) -> str | None:
        finder = getattr(self._task_store, "find_task_by_operation", None)
        if callable(finder):
            return finder(operation_id)
        if require_authoritative:
            raise TaskStoreUnavailableError(
                "task store lacks authoritative task lookup for reconciliation"
            )
        return None

    def _find_existing_child(
        self, parent_id: str, operation_id: str, *, require_authoritative: bool = False
    ) -> str | None:
        finder = getattr(self._task_store, "find_child_task_by_operation", None)
        if callable(finder):
            return finder(parent_id, operation_id)
        return self._find_existing_task(operation_id, require_authoritative=require_authoritative)

    def _has_existing_comment(
        self, task_id: str, operation_id: str, *, require_authoritative: bool = False
    ) -> bool:
        checker = getattr(self._task_store, "has_comment_for_operation", None)
        if callable(checker):
            return bool(checker(task_id, operation_id))
        if require_authoritative:
            raise TaskStoreUnavailableError(
                "task store lacks authoritative comment lookup for reconciliation"
            )
        return False

    def capture(
        self,
        request: CaptureRequest,
        *,
        now: datetime | None = None,
    ) -> CaptureResponse:
        timestamp = now or datetime.now(UTC)
        provisional_url = _normalize_capture_url(request.url, "provisional")
        idem_value = _derive_idempotency(request, provisional_url)

        for _ in range(4):
            record, claim_fence, finalized = self._acquire_or_load(
                request, idem_value=idem_value, timestamp=timestamp
            )
            if finalized is not None:
                return finalized
            assert claim_fence is not None

            committed = False
            try:
                with self._lease_heartbeat(int(record.id), claim_fence):
                    outcome, verdict, task_id, child_task_id, findings, next_state = (
                        self._dispatch_task_action(
                            record=record, request=request, claim_fence=claim_fence
                        )
                    )
                    created_at_iso = record.created_at.isoformat()
                    response = CaptureResponse(
                        schema=CAPTURE_SCHEMA,
                        capture_id=record.capture_id,
                        request_idempotency=idem_value,
                        mode=request.mode,
                        outcome=outcome,
                        verdict=verdict,
                        task_id=task_id,
                        child_task_id=child_task_id,
                        feed_item_id=int(record.feed_item_id),
                        canonical_url=record.canonical_url,
                        findings=tuple(findings),
                        created_at=created_at_iso,
                    )
                    if next_state in _INTENT_PRESERVING_STATES:
                        if next_state in _UNCERTAIN_INTENT_STATES:
                            self._transition_intent_state_and_release(
                                int(record.id), claim_fence, next_state=next_state
                            )
                        else:
                            self._release_claim_best_effort(int(record.id), claim_fence)
                        committed = True
                        return response
                    self._persist_progress(
                        record_id=int(record.id),
                        claim_fence=claim_fence,
                        state=next_state,
                        outcome=outcome,
                        verdict=verdict,
                        task_id=task_id,
                        child_task_id=child_task_id,
                        response=response,
                        release_claim=True,
                    )
                    committed = True
                    return response
            except _LeaseLostError:
                continue
            finally:
                if not committed:
                    self._release_claim_best_effort(int(record.id), claim_fence)

        raise TaskStoreUnavailableError("capture claim lease lost during execution")

    def _dispatch_task_action(
        self,
        *,
        record: CaptureRecord,
        request: CaptureRequest,
        claim_fence: str,
    ) -> tuple[str, str, str | None, str | None, list[dict[str, Any]], str]:
        record_id = int(record.id)
        capture_id = record.capture_id
        operation_id = record.operation_id
        canonical_url = record.canonical_url
        saved_intent = record.response_json if isinstance(record.response_json, dict) else {}
        saved_findings = (
            [dict(f) for f in saved_intent.get("findings", []) if isinstance(f, dict)]
            if isinstance(saved_intent.get("findings"), list)
            else []
        )
        saved_labels = (
            tuple(str(label) for label in saved_intent.get("labels", []))
            if isinstance(saved_intent.get("labels"), list) and saved_intent.get("labels")
            else request.labels
        )

        if record.state == STATE_LEGACY_DISPATCHING:
            if request.mode == "relate":
                target_id = request.target_task_id
                assert target_id is not None
                try:
                    comment_posted = self._has_existing_comment(
                        target_id, operation_id, require_authoritative=True
                    )
                except TaskStoreUnavailableError:
                    return (
                        "held_pending",
                        "unavailable",
                        target_id,
                        None,
                        [],
                        STATE_LEGACY_DISPATCHING,
                    )
                if not comment_posted:
                    return (
                        "held_pending",
                        "in_flight",
                        target_id,
                        None,
                        [],
                        STATE_LEGACY_DISPATCHING,
                    )
                if not request.create_child:
                    return "related", "relate", target_id, None, [], STATE_FINALIZED
                try:
                    child_id = self._find_existing_child(
                        target_id, operation_id, require_authoritative=True
                    )
                except TaskStoreUnavailableError:
                    return (
                        "held_pending",
                        "unavailable",
                        target_id,
                        None,
                        [],
                        STATE_LEGACY_DISPATCHING,
                    )
                if child_id is not None:
                    return "related", "relate", target_id, child_id, [], STATE_FINALIZED
                return (
                    "held_pending",
                    "in_flight",
                    target_id,
                    None,
                    [],
                    STATE_LEGACY_DISPATCHING,
                )
            try:
                created_id = self._find_existing_task(operation_id, require_authoritative=True)
            except TaskStoreUnavailableError:
                return (
                    "held_pending",
                    "unavailable",
                    record.task_id,
                    None,
                    saved_findings,
                    STATE_LEGACY_DISPATCHING,
                )
            if created_id is not None:
                return "created", "create", created_id, None, saved_findings, STATE_FINALIZED
            if record.task_id is not None:
                try:
                    already_commented = self._has_existing_comment(
                        record.task_id, operation_id, require_authoritative=True
                    )
                except TaskStoreUnavailableError:
                    return (
                        "held_pending",
                        "unavailable",
                        record.task_id,
                        None,
                        saved_findings,
                        STATE_LEGACY_DISPATCHING,
                    )
                if already_commented:
                    return (
                        "appended",
                        "append_to_existing",
                        record.task_id,
                        None,
                        saved_findings,
                        STATE_FINALIZED,
                    )
            return (
                "held_pending",
                "in_flight",
                record.task_id,
                None,
                saved_findings,
                STATE_LEGACY_DISPATCHING,
            )

        if record.state in (STATE_DISPATCHING_APPEND_COMMENT, STATE_UNCERTAIN_APPEND_COMMENT):
            target_task_id = record.task_id
            if target_task_id is None:
                return (
                    "held_pending",
                    "in_flight",
                    None,
                    None,
                    saved_findings,
                    record.state,
                )
            try:
                already_commented = self._has_existing_comment(
                    target_task_id, operation_id, require_authoritative=True
                )
            except TaskStoreUnavailableError:
                return (
                    "held_pending",
                    "unavailable",
                    target_task_id,
                    None,
                    saved_findings,
                    record.state,
                )
            if already_commented:
                return (
                    "appended",
                    "append_to_existing",
                    target_task_id,
                    None,
                    saved_findings,
                    STATE_FINALIZED,
                )
            if record.state == STATE_DISPATCHING_APPEND_COMMENT:
                return (
                    "held_pending",
                    "in_flight",
                    target_task_id,
                    None,
                    saved_findings,
                    STATE_DISPATCHING_APPEND_COMMENT,
                )
            self._begin_external_write(
                record_id,
                claim_fence,
                dispatch_state=STATE_DISPATCHING_APPEND_COMMENT,
                outcome="appended",
                verdict="append_to_existing",
                task_id=target_task_id,
                findings=saved_findings,
            )
            try:
                self._task_store.add_comment(
                    target_task_id,
                    _format_duplicate_comment(request, capture_id, operation_id, canonical_url),
                )
            except TaskStoreUnavailableError:
                return (
                    "held_pending",
                    "unavailable",
                    target_task_id,
                    None,
                    saved_findings,
                    STATE_UNCERTAIN_APPEND_COMMENT,
                )
            return (
                "appended",
                "append_to_existing",
                target_task_id,
                None,
                saved_findings,
                STATE_FINALIZED,
            )

        if record.state in (STATE_DISPATCHING_CREATE_TASK, STATE_UNCERTAIN_CREATE_TASK):
            intended_outcome = str(saved_intent.get("intended_outcome") or "created")
            intended_verdict = str(saved_intent.get("intended_verdict") or "create")
            try:
                created_id = self._find_existing_task(operation_id, require_authoritative=True)
            except TaskStoreUnavailableError:
                return (
                    "held_pending",
                    "unavailable",
                    None,
                    None,
                    saved_findings,
                    record.state,
                )
            if created_id is not None:
                return (
                    intended_outcome,
                    intended_verdict,
                    created_id,
                    None,
                    saved_findings,
                    STATE_FINALIZED,
                )
            if record.state == STATE_DISPATCHING_CREATE_TASK:
                return (
                    "held_pending",
                    "in_flight",
                    None,
                    None,
                    saved_findings,
                    STATE_DISPATCHING_CREATE_TASK,
                )
            self._begin_external_write(
                record_id,
                claim_fence,
                dispatch_state=STATE_DISPATCHING_CREATE_TASK,
                outcome=intended_outcome,
                verdict=intended_verdict,
                task_id=None,
                findings=saved_findings,
                labels=saved_labels,
            )
            try:
                created_id = self._task_store.create_task(
                    title=request.title.strip(),
                    body=_format_task_body(request, capture_id, operation_id, canonical_url),
                    issue_type=request.issue_type,
                    labels=saved_labels,
                )
                return (
                    intended_outcome,
                    intended_verdict,
                    created_id,
                    None,
                    saved_findings,
                    STATE_FINALIZED,
                )
            except TaskStoreUnavailableError:
                return (
                    "held_pending",
                    "unavailable",
                    None,
                    None,
                    saved_findings,
                    STATE_UNCERTAIN_CREATE_TASK,
                )

        if request.mode == "relate":
            target_id = request.target_task_id
            assert target_id is not None
            if record.state in (STATE_DISPATCHING_RELATE_CHILD, STATE_UNCERTAIN_RELATE_CHILD):
                try:
                    child_id = self._find_existing_child(
                        target_id, operation_id, require_authoritative=True
                    )
                except TaskStoreUnavailableError:
                    return (
                        "held_pending",
                        "unavailable",
                        target_id,
                        None,
                        [],
                        record.state,
                    )
                if child_id is not None:
                    return "related", "relate", target_id, child_id, [], STATE_FINALIZED
                if record.state == STATE_DISPATCHING_RELATE_CHILD:
                    return (
                        "held_pending",
                        "in_flight",
                        target_id,
                        None,
                        [],
                        STATE_DISPATCHING_RELATE_CHILD,
                    )
                self._begin_external_write(
                    record_id,
                    claim_fence,
                    dispatch_state=STATE_DISPATCHING_RELATE_CHILD,
                    outcome="related",
                    verdict="relate",
                    task_id=target_id,
                )
                try:
                    child_id = self._task_store.create_task(
                        title=request.title.strip(),
                        body=_format_task_body(request, capture_id, operation_id, canonical_url),
                        issue_type=request.issue_type,
                        labels=request.labels,
                        parent_id=target_id,
                    )
                except TaskStoreUnavailableError:
                    return (
                        "held_pending",
                        "unavailable",
                        target_id,
                        None,
                        [],
                        STATE_UNCERTAIN_RELATE_CHILD,
                    )
                return "related", "relate", target_id, child_id, [], STATE_FINALIZED

            if record.state in (
                STATE_DISPATCHING_RELATE_COMMENT,
                STATE_UNCERTAIN_RELATE_COMMENT,
            ):
                try:
                    comment_already_posted = self._has_existing_comment(
                        target_id, operation_id, require_authoritative=True
                    )
                except TaskStoreUnavailableError:
                    return (
                        "held_pending",
                        "unavailable",
                        target_id,
                        None,
                        [],
                        record.state,
                    )
                if not comment_already_posted:
                    if record.state == STATE_DISPATCHING_RELATE_COMMENT:
                        return (
                            "held_pending",
                            "in_flight",
                            target_id,
                            None,
                            [],
                            STATE_DISPATCHING_RELATE_COMMENT,
                        )
                    self._begin_external_write(
                        record_id,
                        claim_fence,
                        dispatch_state=STATE_DISPATCHING_RELATE_COMMENT,
                        outcome="related",
                        verdict="relate",
                        task_id=target_id,
                    )
                    comment_body = _format_action_item_comment(
                        request, capture_id, operation_id, canonical_url
                    )
                    try:
                        self._task_store.add_comment(target_id, comment_body)
                    except TaskStoreUnavailableError:
                        return (
                            "held_pending",
                            "unavailable",
                            target_id,
                            None,
                            [],
                            STATE_UNCERTAIN_RELATE_COMMENT,
                        )
                self._persist_progress(
                    record_id=record_id,
                    claim_fence=claim_fence,
                    state=STATE_COMMENT_POSTED,
                    outcome="in_progress",
                    verdict="relate",
                    task_id=target_id,
                    child_task_id=record.child_task_id,
                    release_claim=False,
                )
            else:
                try:
                    comment_already_posted = record.state == STATE_COMMENT_POSTED or (
                        self._has_existing_comment(target_id, operation_id)
                    )
                except TaskStoreUnavailableError:
                    return "held_pending", "unavailable", record.task_id, None, [], STATE_UNCERTAIN
                if not comment_already_posted:
                    self._begin_external_write(
                        record_id,
                        claim_fence,
                        dispatch_state=STATE_DISPATCHING_RELATE_COMMENT,
                        outcome="related",
                        verdict="relate",
                        task_id=target_id,
                    )
                    comment_body = _format_action_item_comment(
                        request, capture_id, operation_id, canonical_url
                    )
                    try:
                        self._task_store.add_comment(target_id, comment_body)
                    except TaskStoreUnavailableError:
                        return (
                            "held_pending",
                            "unavailable",
                            target_id,
                            None,
                            [],
                            STATE_UNCERTAIN_RELATE_COMMENT,
                        )
                    self._persist_progress(
                        record_id=record_id,
                        claim_fence=claim_fence,
                        state=STATE_COMMENT_POSTED,
                        outcome="in_progress",
                        verdict="relate",
                        task_id=target_id,
                        child_task_id=record.child_task_id,
                        release_claim=False,
                    )

            child_id = record.child_task_id
            if request.create_child and child_id is None:
                try:
                    child_id = self._find_existing_child(target_id, operation_id)
                except TaskStoreUnavailableError:
                    return (
                        "held_pending",
                        "unavailable",
                        target_id,
                        None,
                        [],
                        STATE_COMMENT_POSTED,
                    )
                if child_id is None:
                    self._begin_external_write(
                        record_id,
                        claim_fence,
                        dispatch_state=STATE_DISPATCHING_RELATE_CHILD,
                        outcome="related",
                        verdict="relate",
                        task_id=target_id,
                    )
                    try:
                        child_id = self._task_store.create_task(
                            title=request.title.strip(),
                            body=_format_task_body(
                                request, capture_id, operation_id, canonical_url
                            ),
                            issue_type=request.issue_type,
                            labels=request.labels,
                            parent_id=target_id,
                        )
                    except TaskStoreUnavailableError:
                        return (
                            "held_pending",
                            "unavailable",
                            target_id,
                            None,
                            [],
                            STATE_UNCERTAIN_RELATE_CHILD,
                        )
            return "related", "relate", target_id, child_id, [], STATE_FINALIZED

        try:
            existing_task_id = self._find_existing_task(operation_id)
        except TaskStoreUnavailableError:
            return "held_pending", "unavailable", None, None, [], STATE_UNCERTAIN
        if existing_task_id is not None:
            return "created", "create", existing_task_id, None, [], STATE_FINALIZED

        if request.url:
            with Session(self._write_engine, expire_on_commit=False) as session:
                prior_capture = session.scalar(
                    select(CaptureRecord)
                    .where(CaptureRecord.canonical_url == canonical_url)
                    .where(CaptureRecord.id != record.id)
                    .where(CaptureRecord.task_id.is_not(None))
                    .order_by(CaptureRecord.id.asc())
                )
            if prior_capture is not None and prior_capture.task_id is not None:
                finding = {
                    "kind": "exact_url_duplicate",
                    "target": prior_capture.task_id,
                }
                try:
                    already_commented = self._has_existing_comment(
                        prior_capture.task_id, operation_id
                    )
                except TaskStoreUnavailableError:
                    return "held_pending", "unavailable", None, None, [finding], STATE_UNCERTAIN
                if not already_commented:
                    self._begin_external_write(
                        record_id,
                        claim_fence,
                        dispatch_state=STATE_DISPATCHING_APPEND_COMMENT,
                        outcome="appended",
                        verdict="append_to_existing",
                        task_id=prior_capture.task_id,
                        findings=[finding],
                    )
                    try:
                        self._task_store.add_comment(
                            prior_capture.task_id,
                            _format_duplicate_comment(
                                request, capture_id, operation_id, canonical_url
                            ),
                        )
                    except TaskStoreUnavailableError:
                        return (
                            "held_pending",
                            "unavailable",
                            prior_capture.task_id,
                            None,
                            [finding],
                            STATE_UNCERTAIN_APPEND_COMMENT,
                        )
                return (
                    "appended",
                    "append_to_existing",
                    prior_capture.task_id,
                    None,
                    [finding],
                    STATE_FINALIZED,
                )

        item_payload = {
            "title": request.title.strip(),
            "body": request.notes,
            "urls": [canonical_url] if request.url else [],
            "labels": list(request.labels),
            "type": request.issue_type,
        }
        try:
            curation_result = self._curation.check(item_payload)
        except Exception:
            return "held_pending", "unavailable", None, None, [], STATE_UNCERTAIN

        verdict = str(curation_result.get("verdict") or "unavailable")
        raw_findings = curation_result.get("findings")
        findings = [dict(f) for f in raw_findings] if isinstance(raw_findings, list) else []

        if verdict == "unavailable":
            return "held_pending", "unavailable", None, None, findings, STATE_FINALIZED

        if verdict == "append_to_existing":
            target_task_id = _parse_duplicate_target(
                curation_result.get("duplicate_of"), self._expected_store
            )
            if target_task_id is None:
                return "held_pending", "unavailable", None, None, findings, STATE_FINALIZED
            try:
                already_commented = self._has_existing_comment(target_task_id, operation_id)
            except TaskStoreUnavailableError:
                return "held_pending", "unavailable", None, None, findings, STATE_UNCERTAIN
            if not already_commented:
                self._begin_external_write(
                    record_id,
                    claim_fence,
                    dispatch_state=STATE_DISPATCHING_APPEND_COMMENT,
                    outcome="appended",
                    verdict="append_to_existing",
                    task_id=target_task_id,
                    findings=findings,
                )
                try:
                    self._task_store.add_comment(
                        target_task_id,
                        _format_duplicate_comment(request, capture_id, operation_id, canonical_url),
                    )
                except TaskStoreUnavailableError:
                    return (
                        "held_pending",
                        "unavailable",
                        target_task_id,
                        None,
                        findings,
                        STATE_UNCERTAIN_APPEND_COMMENT,
                    )
            return "appended", "append_to_existing", target_task_id, None, findings, STATE_FINALIZED

        labels = request.labels
        outcome = "created"
        if verdict == "review":
            labels = tuple(dict.fromkeys((*request.labels, "curation:review")))
            outcome = "created_for_review"
        elif verdict != "create":
            return "held_pending", "unavailable", None, None, findings, STATE_FINALIZED

        self._begin_external_write(
            record_id,
            claim_fence,
            dispatch_state=STATE_DISPATCHING_CREATE_TASK,
            outcome=outcome,
            verdict=verdict,
            task_id=None,
            findings=findings,
            labels=labels,
        )
        try:
            created_id = self._task_store.create_task(
                title=request.title.strip(),
                body=_format_task_body(request, capture_id, operation_id, canonical_url),
                issue_type=request.issue_type,
                labels=labels,
            )
            return outcome, verdict, created_id, None, findings, STATE_FINALIZED
        except TaskStoreUnavailableError:
            return (
                "held_pending",
                "unavailable",
                None,
                None,
                findings,
                STATE_UNCERTAIN_CREATE_TASK,
            )
