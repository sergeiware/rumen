"""Curator bridge connecting held backlog tasks to backlog-curator intake."""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Callable
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
from typing import Any, Protocol


def _now_utc(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now(UTC)
    if now.tzinfo is None:
        return now.replace(tzinfo=UTC)
    return now.astimezone(UTC)


def _digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256(encoded).hexdigest()


def _require_non_blank(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-blank string")
    return value.strip()


def _normalize_handles(handles: object, field_name: str = "evidence_handles") -> tuple[str, ...]:
    if not isinstance(handles, (tuple, list)):
        raise ValueError(f"{field_name} must be a tuple or list of non-blank strings")
    cleaned: list[str] = []
    for item in handles:
        cleaned.append(_require_non_blank(item, field_name))
    return tuple(dict.fromkeys(cleaned))


class IntakeOrigin(StrEnum):
    LINK_EVENT = "link_event"
    REPAIR_SWEEP = "repair_sweep"


class BridgeState(StrEnum):
    PENDING = "pending"
    LEASED = "leased"
    SUBMITTED = "submitted"
    HELD_PENDING_WRITER_AUTHORITY = "held_pending_writer_authority"
    HELD_FIRSTMATE_REVIEW = "held_firstmate_review"
    DENIED = "denied"
    STALE_SUPERSEDED = "stale_superseded"
    RELEASED = "released"


class JudgmentOutcome(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


class JudgmentName(StrEnum):
    GROUNDED_EVIDENCE = "grounded_evidence"
    NON_DUPLICATE = "non_duplicate"
    DOMAIN_AND_ROUTE_VALID = "domain_and_route_valid"
    ACTIONABLE_SCOPE = "actionable_scope"
    SAFE_WITHOUT_OWNER_GATE = "safe_without_owner_gate"


@dataclass(frozen=True, slots=True)
class BridgeRoute:
    domain: str
    authorized_stores: tuple[str, ...]
    firstmate_owner: str = "reviewer"

    def __post_init__(self) -> None:
        object.__setattr__(self, "domain", _require_non_blank(self.domain, "domain"))
        object.__setattr__(
            self, "firstmate_owner", _require_non_blank(self.firstmate_owner, "firstmate_owner")
        )
        stores = _normalize_handles(self.authorized_stores, "authorized_stores")
        if not stores:
            raise ValueError("authorized_stores must contain at least one store")
        object.__setattr__(self, "authorized_stores", stores)

    def check_authorization(
        self, domain: str, store_id: str, route_domain: str | None = None
    ) -> tuple[bool, str | None]:
        if route_domain is not None and (route_domain != self.domain or route_domain != domain):
            return False, "cross_domain_route_mismatch"
        if domain != self.domain:
            return False, "cross_domain_mismatch"
        if store_id not in self.authorized_stores:
            return False, "unauthorized_store"
        return True, None


@dataclass(frozen=True, slots=True)
class HeldTaskRevision:
    domain: str
    store_id: str
    task_id: str
    task_revision: str
    evidence_revision: str
    policy_version: str = "v1"
    evidence_handles: tuple[str, ...] = ()
    candidate_id: int | None = None
    route_domain: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "domain", _require_non_blank(self.domain, "domain"))
        object.__setattr__(self, "store_id", _require_non_blank(self.store_id, "store_id"))
        object.__setattr__(self, "task_id", _require_non_blank(self.task_id, "task_id"))
        object.__setattr__(
            self, "task_revision", _require_non_blank(self.task_revision, "task_revision")
        )
        object.__setattr__(
            self,
            "evidence_revision",
            _require_non_blank(self.evidence_revision, "evidence_revision"),
        )
        object.__setattr__(
            self, "policy_version", _require_non_blank(self.policy_version, "policy_version")
        )
        object.__setattr__(
            self, "evidence_handles", _normalize_handles(self.evidence_handles, "evidence_handles")
        )
        if self.route_domain is not None:
            object.__setattr__(
                self, "route_domain", _require_non_blank(self.route_domain, "route_domain")
            )

    @property
    def revision_key(self) -> str:
        return _digest(
            [
                self.domain,
                self.store_id,
                self.task_id,
                self.task_revision,
                self.evidence_revision,
                self.policy_version,
            ]
        )

    @property
    def decision_id(self) -> str:
        return _digest(
            [
                self.domain,
                self.store_id,
                self.task_id,
                self.task_revision,
                self.evidence_revision,
            ]
        )


@dataclass(frozen=True, slots=True)
class JudgmentVerdict:
    name: JudgmentName
    outcome: JudgmentOutcome
    reason_code: str
    rationale: str
    evidence_handles: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", JudgmentName(self.name))
        object.__setattr__(self, "outcome", JudgmentOutcome(self.outcome))
        object.__setattr__(self, "reason_code", _require_non_blank(self.reason_code, "reason_code"))
        object.__setattr__(self, "rationale", _require_non_blank(self.rationale, "rationale"))
        handles = _normalize_handles(self.evidence_handles, "evidence_handles")
        if self.outcome in (JudgmentOutcome.PASS, JudgmentOutcome.FAIL) and not handles:
            raise ValueError("decisive judgment requires at least one cited evidence handle")
        object.__setattr__(self, "evidence_handles", handles)


@dataclass(frozen=True, slots=True)
class FiveJudgmentAssessment:
    grounded_evidence: JudgmentVerdict
    non_duplicate: JudgmentVerdict
    domain_and_route_valid: JudgmentVerdict
    actionable_scope: JudgmentVerdict
    safe_without_owner_gate: JudgmentVerdict
    assessor_id: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "assessor_id", _require_non_blank(self.assessor_id, "assessor_id"))
        expected = (
            (JudgmentName.GROUNDED_EVIDENCE, self.grounded_evidence),
            (JudgmentName.NON_DUPLICATE, self.non_duplicate),
            (JudgmentName.DOMAIN_AND_ROUTE_VALID, self.domain_and_route_valid),
            (JudgmentName.ACTIONABLE_SCOPE, self.actionable_scope),
            (JudgmentName.SAFE_WITHOUT_OWNER_GATE, self.safe_without_owner_gate),
        )
        for name, verdict in expected:
            if not isinstance(verdict, JudgmentVerdict):
                raise ValueError(f"{name.value} must be a JudgmentVerdict")
            if verdict.name is not name:
                raise ValueError(f"verdict slot {name.value} received {verdict.name.value}")

    @property
    def all_verdicts(self) -> tuple[JudgmentVerdict, ...]:
        return (
            self.grounded_evidence,
            self.non_duplicate,
            self.domain_and_route_valid,
            self.actionable_scope,
            self.safe_without_owner_gate,
        )

    @property
    def all_passed(self) -> bool:
        return all(verdict.outcome is JudgmentOutcome.PASS for verdict in self.all_verdicts)

    @property
    def failed(self) -> tuple[JudgmentVerdict, ...]:
        return tuple(
            verdict for verdict in self.all_verdicts if verdict.outcome is JudgmentOutcome.FAIL
        )

    @property
    def unknown(self) -> tuple[JudgmentVerdict, ...]:
        return tuple(
            verdict for verdict in self.all_verdicts if verdict.outcome is JudgmentOutcome.UNKNOWN
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "assessor_id": self.assessor_id,
            "verdicts": {
                verdict.name.value: {
                    "name": verdict.name.value,
                    "outcome": verdict.outcome.value,
                    "reason_code": verdict.reason_code,
                    "rationale": verdict.rationale,
                    "evidence_handles": list(verdict.evidence_handles),
                }
                for verdict in self.all_verdicts
            },
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> FiveJudgmentAssessment:
        if not isinstance(payload, dict):
            raise ValueError("assessment payload must be a mapping")
        verdicts_raw = payload.get("verdicts")
        if not isinstance(verdicts_raw, dict):
            raise ValueError("assessment payload requires a verdicts mapping")
        required = tuple(name.value for name in JudgmentName)
        missing = [name for name in required if name not in verdicts_raw]
        if missing:
            raise ValueError(f"assessment missing required judgments: {', '.join(missing)}")
        parsed: dict[str, JudgmentVerdict] = {}
        for name in required:
            entry = verdicts_raw[name]
            if not isinstance(entry, dict):
                raise ValueError(f"judgment {name} must be a mapping")
            parsed[name] = JudgmentVerdict(
                name=JudgmentName(entry.get("name", name)),
                outcome=JudgmentOutcome(entry["outcome"]),
                reason_code=entry.get("reason_code", ""),
                rationale=entry.get("rationale", ""),
                evidence_handles=tuple(entry.get("evidence_handles", ())),
            )
        return cls(
            grounded_evidence=parsed[JudgmentName.GROUNDED_EVIDENCE.value],
            non_duplicate=parsed[JudgmentName.NON_DUPLICATE.value],
            domain_and_route_valid=parsed[JudgmentName.DOMAIN_AND_ROUTE_VALID.value],
            actionable_scope=parsed[JudgmentName.ACTIONABLE_SCOPE.value],
            safe_without_owner_gate=parsed[JudgmentName.SAFE_WITHOUT_OWNER_GATE.value],
            assessor_id=payload.get("assessor_id", ""),
        )


@dataclass(frozen=True, slots=True)
class WriterAuthorityReceipt:
    operation_id: str
    domain: str
    store_id: str
    task_id: str
    task_revision: str
    evidence_revision: str
    decision_id: str
    owning_writer_id: str
    authority_nonce: str

    def __post_init__(self) -> None:
        for field_name in (
            "operation_id",
            "domain",
            "store_id",
            "task_id",
            "task_revision",
            "evidence_revision",
            "decision_id",
            "owning_writer_id",
            "authority_nonce",
        ):
            object.__setattr__(
                self, field_name, _require_non_blank(getattr(self, field_name), field_name)
            )

    def matches(self, task: HeldTaskRevision) -> bool:
        return (
            self.domain == task.domain
            and self.store_id == task.store_id
            and self.task_id == task.task_id
            and self.task_revision == task.task_revision
            and self.evidence_revision == task.evidence_revision
            and self.decision_id == task.decision_id
        )


@dataclass(frozen=True, slots=True)
class FirstmateReviewItem:
    review_id: str
    domain: str
    decision_id: str
    revision_key: str
    store_id: str
    task_id: str
    task_revision: str
    evidence_revision: str
    firstmate_owner: str
    exception_kind: str
    conflicting_evidence: tuple[str, ...]
    affected_targets: tuple[str, ...]
    options: tuple[str, ...]
    recommendation: str
    exact_question: str
    occurrence_count: int
    created_at: str
    updated_at: str


@dataclass(frozen=True, slots=True)
class IntakeRecord:
    revision_key: str
    decision_id: str
    domain: str
    store_id: str
    task_id: str
    task_revision: str
    evidence_revision: str
    policy_version: str
    evidence_handles: tuple[str, ...]
    candidate_id: int | None
    origins: tuple[str, ...]
    state: BridgeState
    attempt_count: int
    dispatch_count: int
    lease_owner: str | None
    lease_generation: int
    lease_expires_at: str | None
    external_receipt_id: str | None
    terminal_reason: str | None


@dataclass(frozen=True, slots=True)
class BridgeReceipt:
    decision_id: str
    revision_key: str
    domain: str
    store_id: str
    task_id: str
    task_revision: str
    evidence_revision: str
    state: BridgeState
    terminal_reason: str | None
    origins: tuple[str, ...]
    attempt_count: int
    dispatch_count: int
    external_receipt_id: str | None = None
    firstmate_review_id: str | None = None
    applied: bool = False
    requeued_revision_key: str | None = None
    writer_authority_required: bool = False


class CuratorSubmitter(Protocol):
    def submit(self, record: IntakeRecord) -> str: ...


class WriterPort(Protocol):
    def apply_release(self, task: HeldTaskRevision, receipt: WriterAuthorityReceipt) -> str: ...


AssessorFn = Callable[[HeldTaskRevision], FiveJudgmentAssessment | dict[str, Any] | None]
CurrentRevisionResolver = Callable[[HeldTaskRevision], tuple[str, str] | None]


class CuratorBridge:
    """Durable bridge between held backlog tasks and backlog-curator intake."""

    def __init__(self, journal_path: Path, route: BridgeRoute) -> None:
        self.journal_path = journal_path.resolve()
        self.route = route
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        self.journal_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.journal_path.parent, 0o700)
        db = sqlite3.connect(self.journal_path, timeout=10)
        db.row_factory = sqlite3.Row
        if self.journal_path.exists():
            os.chmod(self.journal_path, 0o600)
        return db

    def _init_schema(self) -> None:
        with closing(self._connect()) as db, db:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS bridge_intake (
                    revision_key TEXT PRIMARY KEY,
                    decision_id TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    store_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    task_revision TEXT NOT NULL,
                    evidence_revision TEXT NOT NULL,
                    policy_version TEXT NOT NULL,
                    evidence_handles_json TEXT NOT NULL,
                    candidate_id INTEGER,
                    origins_json TEXT NOT NULL,
                    state TEXT NOT NULL,
                    attempt_count INTEGER NOT NULL DEFAULT 0,
                    dispatch_count INTEGER NOT NULL DEFAULT 0,
                    lease_owner TEXT,
                    lease_generation INTEGER NOT NULL DEFAULT 0,
                    lease_expires_at TEXT,
                    external_receipt_id TEXT,
                    assessment_json TEXT,
                    terminal_reason TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS bridge_callbacks (
                    decision_id TEXT NOT NULL,
                    revision_key TEXT NOT NULL,
                    callback_digest TEXT NOT NULL,
                    outcome_state TEXT NOT NULL,
                    outcome_reason TEXT,
                    outcome_json TEXT NOT NULL,
                    recorded_at TEXT NOT NULL,
                    PRIMARY KEY (decision_id, revision_key)
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS firstmate_reviews (
                    review_id TEXT PRIMARY KEY,
                    domain TEXT NOT NULL,
                    decision_id TEXT NOT NULL,
                    revision_key TEXT NOT NULL,
                    store_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    task_revision TEXT NOT NULL,
                    evidence_revision TEXT NOT NULL,
                    firstmate_owner TEXT NOT NULL,
                    exception_kind TEXT NOT NULL,
                    conflicting_evidence_json TEXT NOT NULL,
                    affected_targets_json TEXT NOT NULL,
                    options_json TEXT NOT NULL,
                    recommendation TEXT NOT NULL,
                    exact_question TEXT NOT NULL,
                    occurrence_count INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE (domain, decision_id, revision_key)
                )
                """
            )
        os.chmod(self.journal_path, 0o600)

    def _row_to_record(self, row: sqlite3.Row) -> IntakeRecord:
        return IntakeRecord(
            revision_key=row["revision_key"],
            decision_id=row["decision_id"],
            domain=row["domain"],
            store_id=row["store_id"],
            task_id=row["task_id"],
            task_revision=row["task_revision"],
            evidence_revision=row["evidence_revision"],
            policy_version=row["policy_version"],
            evidence_handles=tuple(json.loads(row["evidence_handles_json"])),
            candidate_id=row["candidate_id"],
            origins=tuple(json.loads(row["origins_json"])),
            state=BridgeState(row["state"]),
            attempt_count=row["attempt_count"],
            dispatch_count=row["dispatch_count"],
            lease_owner=row["lease_owner"],
            lease_generation=row["lease_generation"],
            lease_expires_at=row["lease_expires_at"],
            external_receipt_id=row["external_receipt_id"],
            terminal_reason=row["terminal_reason"],
        )

    def _row_to_receipt(
        self,
        row: sqlite3.Row,
        *,
        firstmate_review_id: str | None = None,
        applied: bool = False,
        requeued_revision_key: str | None = None,
    ) -> BridgeReceipt:
        state = BridgeState(row["state"])
        return BridgeReceipt(
            decision_id=row["decision_id"],
            revision_key=row["revision_key"],
            domain=row["domain"],
            store_id=row["store_id"],
            task_id=row["task_id"],
            task_revision=row["task_revision"],
            evidence_revision=row["evidence_revision"],
            state=state,
            terminal_reason=row["terminal_reason"],
            origins=tuple(json.loads(row["origins_json"])),
            attempt_count=row["attempt_count"],
            dispatch_count=row["dispatch_count"],
            external_receipt_id=row["external_receipt_id"],
            firstmate_review_id=firstmate_review_id,
            applied=applied,
            requeued_revision_key=requeued_revision_key,
            writer_authority_required=state is BridgeState.HELD_PENDING_WRITER_AUTHORITY,
        )

    def _coalesce_firstmate_review(
        self,
        db: sqlite3.Connection,
        task: HeldTaskRevision,
        *,
        exception_kind: str,
        conflicting_evidence: tuple[str, ...],
        options: tuple[str, ...],
        recommendation: str,
        exact_question: str,
        timestamp: str,
    ) -> str:
        review_id = _digest([task.domain, task.decision_id, task.revision_key])
        affected = (f"{task.domain}:{task.store_id}:{task.task_id}",)
        existing = db.execute(
            """
            SELECT review_id, conflicting_evidence_json, occurrence_count
            FROM firstmate_reviews
            WHERE domain = ? AND decision_id = ? AND revision_key = ?
            """,
            (task.domain, task.decision_id, task.revision_key),
        ).fetchone()
        if existing is not None:
            prior = json.loads(existing["conflicting_evidence_json"])
            merged = list(dict.fromkeys([*prior, *conflicting_evidence]))
            db.execute(
                """
                UPDATE firstmate_reviews
                SET conflicting_evidence_json = ?,
                    occurrence_count = occurrence_count + 1,
                    updated_at = ?
                WHERE review_id = ?
                """,
                (json.dumps(merged, sort_keys=False), timestamp, existing["review_id"]),
            )
            return existing["review_id"]
        db.execute(
            """
            INSERT INTO firstmate_reviews (
                review_id, domain, decision_id, revision_key, store_id, task_id,
                task_revision, evidence_revision, firstmate_owner, exception_kind,
                conflicting_evidence_json, affected_targets_json, options_json,
                recommendation, exact_question, occurrence_count, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
            """,
            (
                review_id,
                task.domain,
                task.decision_id,
                task.revision_key,
                task.store_id,
                task.task_id,
                task.task_revision,
                task.evidence_revision,
                self.route.firstmate_owner,
                exception_kind,
                json.dumps(list(dict.fromkeys(conflicting_evidence))),
                json.dumps(list(affected)),
                json.dumps(list(options)),
                recommendation,
                exact_question,
                timestamp,
                timestamp,
            ),
        )
        return review_id

    def _upsert_intake(
        self,
        db: sqlite3.Connection,
        task: HeldTaskRevision,
        *,
        origin: IntakeOrigin,
        initial_state: BridgeState,
        terminal_reason: str | None,
        timestamp: str,
    ) -> sqlite3.Row:
        existing = db.execute(
            "SELECT * FROM bridge_intake WHERE revision_key = ?",
            (task.revision_key,),
        ).fetchone()
        if existing is not None:
            origins = list(dict.fromkeys([*json.loads(existing["origins_json"]), origin.value]))
            db.execute(
                """
                UPDATE bridge_intake
                SET origins_json = ?, updated_at = ?
                WHERE revision_key = ?
                """,
                (json.dumps(origins), timestamp, task.revision_key),
            )
            return db.execute(
                "SELECT * FROM bridge_intake WHERE revision_key = ?",
                (task.revision_key,),
            ).fetchone()
        db.execute(
            """
            INSERT INTO bridge_intake (
                revision_key, decision_id, domain, store_id, task_id,
                task_revision, evidence_revision, policy_version,
                evidence_handles_json, candidate_id, origins_json, state,
                attempt_count, dispatch_count, lease_owner, lease_generation,
                lease_expires_at, external_receipt_id, assessment_json,
                terminal_reason, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, NULL, 0, NULL, NULL, NULL, ?, ?, ?)
            """,
            (
                task.revision_key,
                task.decision_id,
                task.domain,
                task.store_id,
                task.task_id,
                task.task_revision,
                task.evidence_revision,
                task.policy_version,
                json.dumps(list(task.evidence_handles)),
                task.candidate_id,
                json.dumps([origin.value]),
                initial_state.value,
                terminal_reason,
                timestamp,
                timestamp,
            ),
        )
        return db.execute(
            "SELECT * FROM bridge_intake WHERE revision_key = ?",
            (task.revision_key,),
        ).fetchone()

    def enqueue(
        self,
        task: HeldTaskRevision,
        *,
        origin: IntakeOrigin,
        now: datetime | None = None,
    ) -> BridgeReceipt:
        timestamp = _now_utc(now).isoformat()
        allowed, deny_reason = self.route.check_authorization(
            task.domain, task.store_id, task.route_domain
        )
        with closing(self._connect()) as db, db:
            if not allowed:
                row = self._upsert_intake(
                    db,
                    task,
                    origin=origin,
                    initial_state=BridgeState.DENIED,
                    terminal_reason=deny_reason,
                    timestamp=timestamp,
                )
                review_id = self._coalesce_firstmate_review(
                    db,
                    task,
                    exception_kind="cross_domain_denial",
                    conflicting_evidence=(
                        f"reason:{deny_reason}",
                        f"configured_domain:{self.route.domain}",
                        f"task_domain:{task.domain}",
                        f"store_id:{task.store_id}",
                        *task.evidence_handles,
                    ),
                    options=(
                        "Keep denied and fix route or task domain",
                        "Authorize store in tracked route registry",
                    ),
                    recommendation="Keep denied until route and domain boundaries match.",
                    exact_question=(
                        f"Should {task.store_id}:{task.task_id} remain denied for "
                        f"{deny_reason} under domain {self.route.domain}?"
                    ),
                    timestamp=timestamp,
                )
                return self._row_to_receipt(row, firstmate_review_id=review_id)
            row = self._upsert_intake(
                db,
                task,
                origin=origin,
                initial_state=BridgeState.PENDING,
                terminal_reason=None,
                timestamp=timestamp,
            )
            existing_review = db.execute(
                """
                SELECT review_id FROM firstmate_reviews
                WHERE domain = ? AND decision_id = ? AND revision_key = ?
                """,
                (task.domain, task.decision_id, task.revision_key),
            ).fetchone()
            review_id = existing_review["review_id"] if existing_review is not None else None
            return self._row_to_receipt(row, firstmate_review_id=review_id)

    def claim_lease(
        self,
        revision_key: str,
        *,
        worker_id: str,
        lease_seconds: int = 300,
        now: datetime | None = None,
    ) -> int | None:
        worker = _require_non_blank(worker_id, "worker_id")
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive")
        current = _now_utc(now)
        timestamp = current.isoformat()
        expiry = (current + timedelta(seconds=lease_seconds)).isoformat()
        with closing(self._connect()) as db, db:
            row = db.execute(
                "SELECT state, lease_generation, lease_expires_at FROM bridge_intake WHERE revision_key = ?",
                (revision_key,),
            ).fetchone()
            if row is None:
                return None
            state = BridgeState(row["state"])
            if state is BridgeState.PENDING:
                eligible = True
            elif state is BridgeState.LEASED and row["lease_expires_at"] is not None:
                eligible = datetime.fromisoformat(row["lease_expires_at"]) <= current
            else:
                eligible = False
            if not eligible:
                return None
            next_gen = row["lease_generation"] + 1
            cursor = db.execute(
                """
                UPDATE bridge_intake
                SET state = ?,
                    attempt_count = attempt_count + 1,
                    lease_owner = ?,
                    lease_generation = ?,
                    lease_expires_at = ?,
                    updated_at = ?
                WHERE revision_key = ? AND lease_generation = ?
                """,
                (
                    BridgeState.LEASED.value,
                    worker,
                    next_gen,
                    expiry,
                    timestamp,
                    revision_key,
                    row["lease_generation"],
                ),
            )
            return next_gen if cursor.rowcount == 1 else None

    def dispatch_pending(
        self,
        submitter: CuratorSubmitter,
        *,
        worker_id: str,
        lease_seconds: int = 300,
        now: datetime | None = None,
    ) -> list[BridgeReceipt]:
        current = _now_utc(now)
        with closing(self._connect()) as db:
            candidates = db.execute(
                """
                SELECT revision_key, state, lease_expires_at
                FROM bridge_intake
                WHERE state IN (?, ?)
                ORDER BY created_at ASC, revision_key ASC
                """,
                (BridgeState.PENDING.value, BridgeState.LEASED.value),
            ).fetchall()
        receipts: list[BridgeReceipt] = []
        for candidate in candidates:
            state = BridgeState(candidate["state"])
            if state is BridgeState.LEASED:
                expires = candidate["lease_expires_at"]
                if expires is None or datetime.fromisoformat(expires) > current:
                    continue
            rev_key = candidate["revision_key"]
            generation = self.claim_lease(
                rev_key, worker_id=worker_id, lease_seconds=lease_seconds, now=current
            )
            if generation is None:
                continue
            with closing(self._connect()) as db:
                leased_row = db.execute(
                    "SELECT * FROM bridge_intake WHERE revision_key = ?",
                    (rev_key,),
                ).fetchone()
            record = self._row_to_record(leased_row)
            try:
                external_id = _require_non_blank(submitter.submit(record), "external_receipt_id")
            except Exception as exc:
                err_time = _now_utc(now).isoformat()
                with closing(self._connect()) as db, db:
                    db.execute(
                        """
                        UPDATE bridge_intake
                        SET terminal_reason = ?, updated_at = ?
                        WHERE revision_key = ? AND lease_generation = ?
                        """,
                        (f"submit_failed:{type(exc).__name__}", err_time, rev_key, generation),
                    )
                    updated = db.execute(
                        "SELECT * FROM bridge_intake WHERE revision_key = ?",
                        (rev_key,),
                    ).fetchone()
                receipts.append(self._row_to_receipt(updated))
                continue
            done_time = _now_utc(now).isoformat()
            with closing(self._connect()) as db, db:
                db.execute(
                    """
                    UPDATE bridge_intake
                    SET state = ?,
                        dispatch_count = dispatch_count + 1,
                        external_receipt_id = ?,
                        lease_owner = NULL,
                        lease_expires_at = NULL,
                        terminal_reason = NULL,
                        updated_at = ?
                    WHERE revision_key = ? AND lease_generation = ? AND state = ?
                    """,
                    (
                        BridgeState.SUBMITTED.value,
                        external_id,
                        done_time,
                        rev_key,
                        generation,
                        BridgeState.LEASED.value,
                    ),
                )
                updated = db.execute(
                    "SELECT * FROM bridge_intake WHERE revision_key = ?",
                    (rev_key,),
                ).fetchone()
            receipts.append(self._row_to_receipt(updated))
        return receipts

    def _record_callback(
        self,
        db: sqlite3.Connection,
        task: HeldTaskRevision,
        receipt: BridgeReceipt,
        callback_digest: str,
        timestamp: str,
    ) -> None:
        payload = asdict(receipt)
        payload["state"] = receipt.state.value
        payload["origins"] = list(receipt.origins)
        db.execute(
            """
            INSERT INTO bridge_callbacks (
                decision_id, revision_key, callback_digest,
                outcome_state, outcome_reason, outcome_json, recorded_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(decision_id, revision_key) DO UPDATE SET
                callback_digest = excluded.callback_digest,
                outcome_state = excluded.outcome_state,
                outcome_reason = excluded.outcome_reason,
                outcome_json = excluded.outcome_json,
                recorded_at = excluded.recorded_at
            WHERE bridge_callbacks.outcome_state = ?
            """,
            (
                task.decision_id,
                task.revision_key,
                callback_digest,
                receipt.state.value,
                receipt.terminal_reason,
                json.dumps(payload, sort_keys=True),
                timestamp,
                BridgeState.HELD_PENDING_WRITER_AUTHORITY.value,
            ),
        )

    def _resolve_current_revisions(
        self,
        task: HeldTaskRevision,
        *,
        current_revisions: tuple[str, str] | None,
        current_revision_resolver: CurrentRevisionResolver | None,
    ) -> tuple[tuple[str, str] | None, str | None]:
        resolved_from_arg: tuple[str, str] | None = None
        if current_revisions is not None:
            if (
                not isinstance(current_revisions, tuple)
                or len(current_revisions) != 2
                or not isinstance(current_revisions[0], str)
                or not current_revisions[0].strip()
                or not isinstance(current_revisions[1], str)
                or not current_revisions[1].strip()
            ):
                return None, "invalid_current_revisions"
            resolved_from_arg = (current_revisions[0].strip(), current_revisions[1].strip())

        resolved_from_cb: tuple[str, str] | None = None
        if current_revision_resolver is not None:
            try:
                raw_cb = current_revision_resolver(task)
            except Exception as exc:
                return None, f"current_revision_resolver_failed:{type(exc).__name__}"
            if raw_cb is None:
                return None, "missing_current_revision_verification"
            if (
                not isinstance(raw_cb, tuple)
                or len(raw_cb) != 2
                or not isinstance(raw_cb[0], str)
                or not raw_cb[0].strip()
                or not isinstance(raw_cb[1], str)
                or not raw_cb[1].strip()
            ):
                return None, "invalid_current_revisions"
            resolved_from_cb = (raw_cb[0].strip(), raw_cb[1].strip())

        if resolved_from_arg is not None and resolved_from_cb is not None:
            if resolved_from_arg != resolved_from_cb:
                return None, "conflicting_current_revisions"
            return resolved_from_arg, None
        if resolved_from_arg is not None:
            return resolved_from_arg, None
        if resolved_from_cb is not None:
            return resolved_from_cb, None
        return None, None

    def _record_stale_supersession(
        self,
        task: HeldTaskRevision,
        *,
        assessment_payload: dict[str, object],
        cb_digest: str,
        cur_task_rev: str,
        cur_ev_rev: str,
        timestamp: str,
    ) -> BridgeReceipt:
        fresh_task = HeldTaskRevision(
            domain=task.domain,
            store_id=task.store_id,
            task_id=task.task_id,
            task_revision=cur_task_rev,
            evidence_revision=cur_ev_rev,
            policy_version=task.policy_version,
            evidence_handles=task.evidence_handles,
            candidate_id=task.candidate_id,
            route_domain=task.route_domain,
        )
        with closing(self._connect()) as db, db:
            db.execute(
                """
                UPDATE bridge_intake
                SET state = ?, assessment_json = ?, terminal_reason = ?, updated_at = ?
                WHERE revision_key = ?
                """,
                (
                    BridgeState.STALE_SUPERSEDED.value,
                    json.dumps(assessment_payload, sort_keys=True),
                    "stale_revision_mismatch",
                    timestamp,
                    task.revision_key,
                ),
            )
            self._upsert_intake(
                db,
                fresh_task,
                origin=IntakeOrigin.REPAIR_SWEEP,
                initial_state=BridgeState.PENDING,
                terminal_reason=None,
                timestamp=timestamp,
            )
            review_id = self._coalesce_firstmate_review(
                db,
                task,
                exception_kind="stale_revision_conflict",
                conflicting_evidence=(
                    f"assessed_task_revision:{task.task_revision}",
                    f"current_task_revision:{cur_task_rev}",
                    f"assessed_evidence_revision:{task.evidence_revision}",
                    f"current_evidence_revision:{cur_ev_rev}",
                    *task.evidence_handles,
                ),
                options=(
                    "Discard stale decision and await fresh review of current revision",
                    "Keep task held until conflict is resolved",
                ),
                recommendation="Reject stale decision with zero effect and review fresh revision.",
                exact_question=(
                    f"Revision changed for {task.store_id}:{task.task_id}; "
                    "confirm fresh review supersedes the stale decision?"
                ),
                timestamp=timestamp,
            )
            row = db.execute(
                "SELECT * FROM bridge_intake WHERE revision_key = ?",
                (task.revision_key,),
            ).fetchone()
            receipt = self._row_to_receipt(
                row,
                firstmate_review_id=review_id,
                applied=False,
                requeued_revision_key=fresh_task.revision_key,
            )
            self._record_callback(db, task, receipt, cb_digest, timestamp)
            return receipt

    def _hold_pending_writer_authority(
        self,
        task: HeldTaskRevision,
        *,
        assessment_payload: dict[str, object],
        cb_digest: str,
        reason: str,
        timestamp: str,
    ) -> BridgeReceipt:
        with closing(self._connect()) as db, db:
            db.execute(
                """
                UPDATE bridge_intake
                SET state = ?, assessment_json = ?, terminal_reason = ?, updated_at = ?
                WHERE revision_key = ?
                """,
                (
                    BridgeState.HELD_PENDING_WRITER_AUTHORITY.value,
                    json.dumps(assessment_payload, sort_keys=True),
                    reason,
                    timestamp,
                    task.revision_key,
                ),
            )
            row = db.execute(
                "SELECT * FROM bridge_intake WHERE revision_key = ?",
                (task.revision_key,),
            ).fetchone()
            receipt = self._row_to_receipt(row, applied=False)
            self._record_callback(db, task, receipt, cb_digest, timestamp)
            return receipt

    def _execute_verified_release(
        self,
        task: HeldTaskRevision,
        *,
        assessment_payload: dict[str, object],
        cb_digest: str,
        current_revisions: tuple[str, str] | None,
        current_revision_resolver: CurrentRevisionResolver | None,
        writer_authority: WriterAuthorityReceipt | None,
        writer: WriterPort | None,
        timestamp: str,
    ) -> BridgeReceipt:
        if writer_authority is None:
            return self._hold_pending_writer_authority(
                task,
                assessment_payload=assessment_payload,
                cb_digest=cb_digest,
                reason="d4_writer_hold_no_authority_receipt",
                timestamp=timestamp,
            )

        if not writer_authority.matches(task):
            return self._hold_pending_writer_authority(
                task,
                assessment_payload=assessment_payload,
                cb_digest=cb_digest,
                reason="writer_authority_mismatch",
                timestamp=timestamp,
            )

        if writer is None:
            return self._hold_pending_writer_authority(
                task,
                assessment_payload=assessment_payload,
                cb_digest=cb_digest,
                reason="writer_port_unavailable",
                timestamp=timestamp,
            )

        resolved_revisions, rev_error = self._resolve_current_revisions(
            task,
            current_revisions=current_revisions,
            current_revision_resolver=current_revision_resolver,
        )
        if rev_error is not None:
            return self._hold_pending_writer_authority(
                task,
                assessment_payload=assessment_payload,
                cb_digest=cb_digest,
                reason=rev_error,
                timestamp=timestamp,
            )
        if resolved_revisions is None:
            return self._hold_pending_writer_authority(
                task,
                assessment_payload=assessment_payload,
                cb_digest=cb_digest,
                reason="missing_current_revision_verification",
                timestamp=timestamp,
            )
        cur_task_rev, cur_ev_rev = resolved_revisions
        if (cur_task_rev, cur_ev_rev) != (task.task_revision, task.evidence_revision):
            return self._record_stale_supersession(
                task,
                assessment_payload=assessment_payload,
                cb_digest=cb_digest,
                cur_task_rev=cur_task_rev,
                cur_ev_rev=cur_ev_rev,
                timestamp=timestamp,
            )

        external_release_id = _require_non_blank(
            writer.apply_release(task, writer_authority), "external_release_id"
        )
        with closing(self._connect()) as db, db:
            db.execute(
                """
                UPDATE bridge_intake
                SET state = ?,
                    assessment_json = ?,
                    external_receipt_id = ?,
                    terminal_reason = NULL,
                    updated_at = ?
                WHERE revision_key = ?
                """,
                (
                    BridgeState.RELEASED.value,
                    json.dumps(assessment_payload, sort_keys=True),
                    external_release_id,
                    timestamp,
                    task.revision_key,
                ),
            )
            row = db.execute(
                "SELECT * FROM bridge_intake WHERE revision_key = ?",
                (task.revision_key,),
            ).fetchone()
            receipt = self._row_to_receipt(row, applied=True)
            self._record_callback(db, task, receipt, cb_digest, timestamp)
            return receipt

    def _load_existing_callback(
        self, db: sqlite3.Connection, task: HeldTaskRevision
    ) -> BridgeReceipt | None:
        row = db.execute(
            """
            SELECT outcome_json FROM bridge_callbacks
            WHERE decision_id = ? AND revision_key = ?
            """,
            (task.decision_id, task.revision_key),
        ).fetchone()
        if row is None:
            return None
        data = json.loads(row["outcome_json"])
        return BridgeReceipt(
            decision_id=data["decision_id"],
            revision_key=data["revision_key"],
            domain=data["domain"],
            store_id=data["store_id"],
            task_id=data["task_id"],
            task_revision=data["task_revision"],
            evidence_revision=data["evidence_revision"],
            state=BridgeState(data["state"]),
            terminal_reason=data["terminal_reason"],
            origins=tuple(data["origins"]),
            attempt_count=data["attempt_count"],
            dispatch_count=data["dispatch_count"],
            external_receipt_id=data["external_receipt_id"],
            firstmate_review_id=data["firstmate_review_id"],
            applied=data["applied"],
            requeued_revision_key=data["requeued_revision_key"],
            writer_authority_required=data["writer_authority_required"],
        )

    def evaluate_and_record(
        self,
        task: HeldTaskRevision,
        *,
        assessor: AssessorFn | None,
        current_revisions: tuple[str, str] | None = None,
        current_revision_resolver: CurrentRevisionResolver | None = None,
        writer_authority: WriterAuthorityReceipt | None = None,
        writer: WriterPort | None = None,
        now: datetime | None = None,
    ) -> BridgeReceipt:
        timestamp = _now_utc(now).isoformat()
        allowed, deny_reason = self.route.check_authorization(
            task.domain, task.store_id, task.route_domain
        )
        if not allowed:
            return self.enqueue(task, origin=IntakeOrigin.REPAIR_SWEEP, now=now)

        with closing(self._connect()) as db, db:
            self._upsert_intake(
                db,
                task,
                origin=IntakeOrigin.REPAIR_SWEEP,
                initial_state=BridgeState.PENDING,
                terminal_reason=None,
                timestamp=timestamp,
            )
            existing_cb = self._load_existing_callback(db, task)
        if existing_cb is not None:
            if (
                existing_cb.state is BridgeState.HELD_PENDING_WRITER_AUTHORITY
                and writer_authority is not None
                and writer is not None
            ):
                return self.resume_held_decision(
                    task,
                    writer_authority=writer_authority,
                    writer=writer,
                    current_revisions=current_revisions,
                    current_revision_resolver=current_revision_resolver,
                    now=now,
                )
            return existing_cb

        if assessor is None:
            with closing(self._connect()) as db, db:
                db.execute(
                    """
                    UPDATE bridge_intake
                    SET state = ?, terminal_reason = ?, updated_at = ?
                    WHERE revision_key = ?
                    """,
                    (
                        BridgeState.PENDING.value,
                        "assessor_unavailable",
                        timestamp,
                        task.revision_key,
                    ),
                )
                review_id = self._coalesce_firstmate_review(
                    db,
                    task,
                    exception_kind="assessor_unavailable",
                    conflicting_evidence=("cause:assessor_unavailable", *task.evidence_handles),
                    options=(
                        "Wait for healthy assessor and retry",
                        "Keep task held pending manual review",
                    ),
                    recommendation="Keep pending with zero synthetic approval until assessor is healthy.",
                    exact_question=(
                        f"Assessor unavailable for {task.store_id}:{task.task_id} "
                        f"({task.task_revision}); retry when restored or keep held?"
                    ),
                    timestamp=timestamp,
                )
                row = db.execute(
                    "SELECT * FROM bridge_intake WHERE revision_key = ?",
                    (task.revision_key,),
                ).fetchone()
                return self._row_to_receipt(row, firstmate_review_id=review_id)

        try:
            raw_assessment = assessor(task)
        except Exception as exc:
            reason = f"assessor_failed:{type(exc).__name__}"
            with closing(self._connect()) as db, db:
                db.execute(
                    """
                    UPDATE bridge_intake
                    SET state = ?, terminal_reason = ?, updated_at = ?
                    WHERE revision_key = ?
                    """,
                    (BridgeState.PENDING.value, reason, timestamp, task.revision_key),
                )
                review_id = self._coalesce_firstmate_review(
                    db,
                    task,
                    exception_kind="assessor_failed",
                    conflicting_evidence=(f"cause:{reason}", *task.evidence_handles),
                    options=(
                        "Retry assessment after fixing assessor failure",
                        "Keep task held pending manual review",
                    ),
                    recommendation="Keep pending without synthetic success and inspect assessor error.",
                    exact_question=(
                        f"Assessor failed ({reason}) for {task.store_id}:{task.task_id}; "
                        "retry or hold?"
                    ),
                    timestamp=timestamp,
                )
                row = db.execute(
                    "SELECT * FROM bridge_intake WHERE revision_key = ?",
                    (task.revision_key,),
                ).fetchone()
                return self._row_to_receipt(row, firstmate_review_id=review_id)

        if raw_assessment is None:
            reason = "assessor_returned_none"
            with closing(self._connect()) as db, db:
                db.execute(
                    """
                    UPDATE bridge_intake
                    SET state = ?, terminal_reason = ?, updated_at = ?
                    WHERE revision_key = ?
                    """,
                    (BridgeState.PENDING.value, reason, timestamp, task.revision_key),
                )
                review_id = self._coalesce_firstmate_review(
                    db,
                    task,
                    exception_kind="assessor_unavailable",
                    conflicting_evidence=(f"cause:{reason}", *task.evidence_handles),
                    options=(
                        "Retry when assessor returns structured verdicts",
                        "Keep task held pending manual review",
                    ),
                    recommendation="Keep pending; never synthesize an approval for a null response.",
                    exact_question=(
                        f"Assessor returned no verdict for {task.store_id}:{task.task_id}; "
                        "retry or hold?"
                    ),
                    timestamp=timestamp,
                )
                row = db.execute(
                    "SELECT * FROM bridge_intake WHERE revision_key = ?",
                    (task.revision_key,),
                ).fetchone()
                return self._row_to_receipt(row, firstmate_review_id=review_id)

        return self.apply_decision_callback(
            task,
            raw_assessment,
            current_revisions=current_revisions,
            current_revision_resolver=current_revision_resolver,
            writer_authority=writer_authority,
            writer=writer,
            now=now,
        )

    def resume_held_decision(
        self,
        task: HeldTaskRevision,
        *,
        writer_authority: WriterAuthorityReceipt,
        writer: WriterPort,
        current_revisions: tuple[str, str] | None = None,
        current_revision_resolver: CurrentRevisionResolver | None = None,
        now: datetime | None = None,
    ) -> BridgeReceipt:
        timestamp = _now_utc(now).isoformat()
        allowed, _ = self.route.check_authorization(task.domain, task.store_id, task.route_domain)
        if not allowed:
            return self.enqueue(task, origin=IntakeOrigin.REPAIR_SWEEP, now=now)

        with closing(self._connect()) as db:
            existing_cb = self._load_existing_callback(db, task)
            if (
                existing_cb is not None
                and existing_cb.state is not BridgeState.HELD_PENDING_WRITER_AUTHORITY
            ):
                return existing_cb
            intake_row = db.execute(
                "SELECT * FROM bridge_intake WHERE revision_key = ?",
                (task.revision_key,),
            ).fetchone()

        if intake_row is None:
            raise KeyError(f"no held decision recorded for revision_key={task.revision_key}")

        current_state = BridgeState(intake_row["state"])
        if current_state is not BridgeState.HELD_PENDING_WRITER_AUTHORITY:
            return self._row_to_receipt(
                intake_row,
                applied=current_state is BridgeState.RELEASED,
            )

        raw_assessment_json = intake_row["assessment_json"]
        if not raw_assessment_json:
            return self._row_to_receipt(intake_row, applied=False)
        assessment = FiveJudgmentAssessment.from_dict(json.loads(raw_assessment_json))
        if not assessment.all_passed:
            return self._row_to_receipt(intake_row, applied=False)

        assessment_payload = assessment.to_dict()
        cb_digest = _digest([task.decision_id, task.revision_key, assessment_payload])
        return self._execute_verified_release(
            task,
            assessment_payload=assessment_payload,
            cb_digest=cb_digest,
            current_revisions=current_revisions,
            current_revision_resolver=current_revision_resolver,
            writer_authority=writer_authority,
            writer=writer,
            timestamp=timestamp,
        )

    def apply_decision_callback(
        self,
        task: HeldTaskRevision,
        raw_assessment: FiveJudgmentAssessment | dict[str, Any],
        *,
        current_revisions: tuple[str, str] | None = None,
        current_revision_resolver: CurrentRevisionResolver | None = None,
        writer_authority: WriterAuthorityReceipt | None = None,
        writer: WriterPort | None = None,
        now: datetime | None = None,
    ) -> BridgeReceipt:
        timestamp = _now_utc(now).isoformat()
        allowed, _ = self.route.check_authorization(task.domain, task.store_id, task.route_domain)
        if not allowed:
            return self.enqueue(task, origin=IntakeOrigin.REPAIR_SWEEP, now=now)

        with closing(self._connect()) as db, db:
            self._upsert_intake(
                db,
                task,
                origin=IntakeOrigin.REPAIR_SWEEP,
                initial_state=BridgeState.PENDING,
                terminal_reason=None,
                timestamp=timestamp,
            )
            existing_cb = self._load_existing_callback(db, task)
        if existing_cb is not None:
            if (
                existing_cb.state is BridgeState.HELD_PENDING_WRITER_AUTHORITY
                and writer_authority is not None
                and writer is not None
            ):
                return self.resume_held_decision(
                    task,
                    writer_authority=writer_authority,
                    writer=writer,
                    current_revisions=current_revisions,
                    current_revision_resolver=current_revision_resolver,
                    now=now,
                )
            return existing_cb

        try:
            assessment = (
                raw_assessment
                if isinstance(raw_assessment, FiveJudgmentAssessment)
                else FiveJudgmentAssessment.from_dict(raw_assessment)
            )
        except (ValueError, KeyError, TypeError) as exc:
            reason = f"invalid_assessment:{exc}"
            cb_digest = _digest([task.decision_id, task.revision_key, reason])
            with closing(self._connect()) as db, db:
                db.execute(
                    """
                    UPDATE bridge_intake
                    SET state = ?, terminal_reason = ?, updated_at = ?
                    WHERE revision_key = ?
                    """,
                    (
                        BridgeState.HELD_FIRSTMATE_REVIEW.value,
                        reason,
                        timestamp,
                        task.revision_key,
                    ),
                )
                review_id = self._coalesce_firstmate_review(
                    db,
                    task,
                    exception_kind="invalid_assessment",
                    conflicting_evidence=(f"validation_error:{exc}", *task.evidence_handles),
                    options=(
                        "Re-run assessor with valid rationale and evidence handles",
                        "Keep task held",
                    ),
                    recommendation="Reject malformed assessment and keep held for fresh review.",
                    exact_question=(
                        f"Assessment for {task.store_id}:{task.task_id} failed validation "
                        f"({exc}); re-evaluate or keep held?"
                    ),
                    timestamp=timestamp,
                )
                row = db.execute(
                    "SELECT * FROM bridge_intake WHERE revision_key = ?",
                    (task.revision_key,),
                ).fetchone()
                receipt = self._row_to_receipt(row, firstmate_review_id=review_id, applied=False)
                self._record_callback(db, task, receipt, cb_digest, timestamp)
                return receipt

        assessment_payload = assessment.to_dict()
        cb_digest = _digest([task.decision_id, task.revision_key, assessment_payload])

        resolved_revisions, _ = self._resolve_current_revisions(
            task,
            current_revisions=current_revisions,
            current_revision_resolver=current_revision_resolver,
        )
        if resolved_revisions is not None:
            cur_task_rev, cur_ev_rev = resolved_revisions
            if (cur_task_rev, cur_ev_rev) != (task.task_revision, task.evidence_revision):
                return self._record_stale_supersession(
                    task,
                    assessment_payload=assessment_payload,
                    cb_digest=cb_digest,
                    cur_task_rev=cur_task_rev,
                    cur_ev_rev=cur_ev_rev,
                    timestamp=timestamp,
                )

        if not assessment.all_passed:
            adverse = [
                f"{verdict.name.value}={verdict.outcome.value}:{verdict.reason_code}"
                for verdict in (*assessment.failed, *assessment.unknown)
            ]
            reason = f"judgment_not_all_passed:{','.join(adverse)}"
            cited = tuple(
                handle
                for verdict in (*assessment.failed, *assessment.unknown)
                for handle in verdict.evidence_handles
            )
            with closing(self._connect()) as db, db:
                db.execute(
                    """
                    UPDATE bridge_intake
                    SET state = ?, assessment_json = ?, terminal_reason = ?, updated_at = ?
                    WHERE revision_key = ?
                    """,
                    (
                        BridgeState.HELD_FIRSTMATE_REVIEW.value,
                        json.dumps(assessment_payload, sort_keys=True),
                        reason,
                        timestamp,
                        task.revision_key,
                    ),
                )
                review_id = self._coalesce_firstmate_review(
                    db,
                    task,
                    exception_kind="unresolved_judgment",
                    conflicting_evidence=(*adverse, *cited, *task.evidence_handles),
                    options=(
                        "Keep task held pending additional evidence",
                        "Revise task scope or close as non-actionable",
                        "Escalate owner-gated decision",
                    ),
                    recommendation="Hold task and resolve adverse or unknown judgments before release.",
                    exact_question=(
                        f"How should {task.store_id}:{task.task_id} proceed given "
                        f"{', '.join(adverse)}?"
                    ),
                    timestamp=timestamp,
                )
                row = db.execute(
                    "SELECT * FROM bridge_intake WHERE revision_key = ?",
                    (task.revision_key,),
                ).fetchone()
                receipt = self._row_to_receipt(row, firstmate_review_id=review_id, applied=False)
                self._record_callback(db, task, receipt, cb_digest, timestamp)
                return receipt

        return self._execute_verified_release(
            task,
            assessment_payload=assessment_payload,
            cb_digest=cb_digest,
            current_revisions=current_revisions,
            current_revision_resolver=current_revision_resolver,
            writer_authority=writer_authority,
            writer=writer,
            timestamp=timestamp,
        )

    def get_intake(self, revision_key: str) -> IntakeRecord | None:
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT * FROM bridge_intake WHERE revision_key = ?",
                (revision_key,),
            ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def list_intakes(
        self, *, domain: str | None = None, state: BridgeState | None = None
    ) -> list[IntakeRecord]:
        clauses: list[str] = []
        params: list[object] = []
        if domain is not None:
            clauses.append("domain = ?")
            params.append(domain)
        if state is not None:
            clauses.append("state = ?")
            params.append(state.value)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with closing(self._connect()) as db:
            rows = db.execute(
                f"SELECT * FROM bridge_intake {where} ORDER BY created_at ASC, revision_key ASC",
                params,
            ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def list_firstmate_reviews(self, *, domain: str | None = None) -> list[FirstmateReviewItem]:
        where = "WHERE domain = ?" if domain is not None else ""
        params = [domain] if domain is not None else []
        with closing(self._connect()) as db:
            rows = db.execute(
                f"SELECT * FROM firstmate_reviews {where} ORDER BY created_at ASC, review_id ASC",
                params,
            ).fetchall()
        return [
            FirstmateReviewItem(
                review_id=row["review_id"],
                domain=row["domain"],
                decision_id=row["decision_id"],
                revision_key=row["revision_key"],
                store_id=row["store_id"],
                task_id=row["task_id"],
                task_revision=row["task_revision"],
                evidence_revision=row["evidence_revision"],
                firstmate_owner=row["firstmate_owner"],
                exception_kind=row["exception_kind"],
                conflicting_evidence=tuple(json.loads(row["conflicting_evidence_json"])),
                affected_targets=tuple(json.loads(row["affected_targets_json"])),
                options=tuple(json.loads(row["options_json"])),
                recommendation=row["recommendation"],
                exact_question=row["exact_question"],
                occurrence_count=row["occurrence_count"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    def list_callbacks(self) -> list[dict[str, Any]]:
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT * FROM bridge_callbacks ORDER BY recorded_at ASC, decision_id ASC"
            ).fetchall()
        return [dict(row) for row in rows]
