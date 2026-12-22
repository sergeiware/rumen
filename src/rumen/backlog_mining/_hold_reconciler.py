"""Promotion-hold reconciler and guarded compare-and-set release controller."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

from rumen.backlog_mining._curator_bridge import (
    BridgeState,
    CuratorBridge,
    FiveJudgmentAssessment,
    HeldTaskRevision,
    WriterAuthorityReceipt,
)

PROMOTION_MARKER_PREFIX = "rumen-promotion:"
HOLD_LABELS = frozenset({"needs-human", "rumen-hold"})
FIBONACCI_ANCHORS = frozenset({1, 2, 3, 5, 8, 13, 20})
BLOCKING_LEVELS = frozenset({"none", "friction", "degraded", "derailed", "unknown"})
REACH_SCOPES = frozenset({"session", "few", "host", "pair", "multi-host", "fleet", "unknown"})


def _now_utc(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now(UTC)
    if now.tzinfo is None:
        return now.replace(tzinfo=UTC)
    return now.astimezone(UTC)


def _require_non_blank(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-blank string")
    return value.strip()


class ReconciliationOutcomeKind(StrEnum):
    RETAIN_UNRELATED = "retain_unrelated"
    RETAIN_NO_AUTHORITY = "retain_no_authority"
    RETAIN_STALE_REVISION = "retain_stale_revision"
    RELEASED = "released"
    ALREADY_RECONCILED = "already_reconciled"


@dataclass(frozen=True, slots=True)
class FleetScoringInputs:
    blocking: str
    reach: str
    value: int
    time_criticality: int
    risk_opportunity: int
    effort: int
    confidence: int

    def __post_init__(self) -> None:
        blocking = _require_non_blank(self.blocking, "blocking")
        if blocking not in BLOCKING_LEVELS:
            raise ValueError(f"blocking must be one of {sorted(BLOCKING_LEVELS)}")
        object.__setattr__(self, "blocking", blocking)

        reach = _require_non_blank(self.reach, "reach")
        if reach not in REACH_SCOPES:
            raise ValueError(f"reach must be one of {sorted(REACH_SCOPES)}")
        object.__setattr__(self, "reach", reach)

        for field_name in ("value", "time_criticality", "risk_opportunity", "effort"):
            raw = getattr(self, field_name)
            if type(raw) is not int or raw not in FIBONACCI_ANCHORS:
                raise ValueError(
                    f"{field_name} must be a fleet Fibonacci anchor in {sorted(FIBONACCI_ANCHORS)}"
                )

        if type(self.confidence) is not int or not (0 <= self.confidence <= 100):
            raise ValueError("confidence must be an integer between 0 and 100")

    def to_metadata(self) -> dict[str, Any]:
        return {
            "blocking": self.blocking,
            "reach": self.reach,
            "value": self.value,
            "time_criticality": self.time_criticality,
            "risk_opportunity": self.risk_opportunity,
            "effort": self.effort,
            "confidence": self.confidence,
        }


@dataclass(frozen=True, slots=True)
class PromotionHoldRecord:
    task_id: str
    external_ref: str | None
    priority: int
    status: str
    assignee: str
    requires_approval: bool
    autonomous_eligible: bool
    labels: tuple[str, ...]
    revision: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "task_id", _require_non_blank(self.task_id, "task_id"))
        if self.external_ref is not None:
            if not isinstance(self.external_ref, str):
                raise ValueError("external_ref must be a string or None")
            object.__setattr__(self, "external_ref", self.external_ref.strip() or None)
        if type(self.priority) is not int or self.priority not in range(5):
            raise ValueError("priority must be an integer in 0..4")
        object.__setattr__(self, "status", _require_non_blank(self.status, "status"))
        if not isinstance(self.assignee, str):
            raise ValueError("assignee must be a string")
        object.__setattr__(self, "assignee", self.assignee.strip())
        if not isinstance(self.requires_approval, bool):
            raise ValueError("requires_approval must be a bool")
        if not isinstance(self.autonomous_eligible, bool):
            raise ValueError("autonomous_eligible must be a bool")
        if not isinstance(self.labels, (tuple, list)):
            raise ValueError("labels must be a tuple or list of strings")
        normalized_labels = tuple(
            dict.fromkeys(_require_non_blank(label, "labels") for label in self.labels)
        )
        object.__setattr__(self, "labels", normalized_labels)
        object.__setattr__(self, "revision", _require_non_blank(self.revision, "revision"))
        if not isinstance(self.metadata, dict):
            raise ValueError("metadata must be a dict")
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def is_promotion_marker(self) -> bool:
        return bool(self.external_ref and self.external_ref.startswith(PROMOTION_MARKER_PREFIX))


@dataclass(frozen=True, slots=True)
class SelectorAgreement:
    native_eligible: bool
    ui_eligible: bool
    native_reasons: tuple[str, ...]
    ui_reasons: tuple[str, ...]

    @property
    def agreed(self) -> bool:
        return self.native_eligible == self.ui_eligible

    @property
    def both_eligible(self) -> bool:
        return self.native_eligible and self.ui_eligible


class SelectorPredicate:
    """Dual selector check proving native pickup and UI/queue selection agree."""

    @staticmethod
    def evaluate_native_pickup(record: PromotionHoldRecord) -> tuple[bool, tuple[str, ...]]:
        reasons: list[str] = []
        if record.status != "open":
            reasons.append("status_not_open")
        if record.assignee != "":
            reasons.append("already_assigned")
        if record.requires_approval or record.metadata.get("requires_approval") is True:
            reasons.append("requires_approval")
        if not record.autonomous_eligible or record.metadata.get("autonomous_eligible") is False:
            reasons.append("not_autonomous_eligible")
        if any(label in HOLD_LABELS for label in record.labels):
            reasons.append("hold_label_present")
        return (len(reasons) == 0), tuple(reasons)

    @staticmethod
    def evaluate_ui_queue(record: PromotionHoldRecord) -> tuple[bool, tuple[str, ...]]:
        reasons: list[str] = []
        if record.status != "open":
            reasons.append("status_not_open")
        if bool(record.assignee.strip()):
            reasons.append("already_assigned")
        if record.requires_approval or record.metadata.get("requires_approval") is True:
            reasons.append("requires_approval")
        if not record.autonomous_eligible or record.metadata.get("autonomous_eligible") is False:
            reasons.append("not_autonomous_eligible")
        if bool(set(record.labels) & HOLD_LABELS):
            reasons.append("hold_label_present")
        return (len(reasons) == 0), tuple(reasons)

    @classmethod
    def evaluate_both(cls, record: PromotionHoldRecord) -> SelectorAgreement:
        native_ok, native_reasons = cls.evaluate_native_pickup(record)
        ui_ok, ui_reasons = cls.evaluate_ui_queue(record)
        return SelectorAgreement(
            native_eligible=native_ok,
            ui_eligible=ui_ok,
            native_reasons=native_reasons,
            ui_reasons=ui_reasons,
        )


@dataclass(frozen=True, slots=True)
class ReleasePatch:
    store_id: str
    task_id: str
    expected_revision: str
    operation_id: str
    authority_receipt: WriterAuthorityReceipt
    scoring_inputs: FleetScoringInputs
    release_status: str = "open"
    remove_labels: tuple[str, ...] = ("needs-human", "rumen-hold")


@dataclass(frozen=True, slots=True)
class CasWriteResult:
    applied: bool
    reason: str
    record: PromotionHoldRecord | None
    new_revision: str | None = None


@dataclass(frozen=True, slots=True)
class ClaimResult:
    won: bool
    worker_id: str
    task_id: str
    reason: str
    revision: str | None = None
    record: PromotionHoldRecord | None = None


@dataclass(frozen=True, slots=True)
class ReconciliationOutcome:
    store_id: str
    task_id: str
    revision: str
    outcome: ReconciliationOutcomeKind
    reason: str
    new_revision: str | None = None
    operation_id: str | None = None
    authority_decision_id: str | None = None
    native_eligible_before: bool = False
    ui_eligible_before: bool = False
    native_eligible_after: bool = False
    ui_eligible_after: bool = False
    scoring_inputs: dict[str, Any] | None = None
    recorded_at: str = ""


class GuardedReleaseWriter(Protocol):
    def get_task(self, task_id: str) -> PromotionHoldRecord | None: ...

    def list_open_tasks(self) -> list[PromotionHoldRecord]: ...

    def apply_release_cas(self, patch: ReleasePatch) -> CasWriteResult: ...

    def claim(self, task_id: str, worker_id: str, expected_revision: str) -> ClaimResult: ...


class InMemoryCasTaskStore:
    """Thread-safe in-memory task store with atomic CAS release and single-winner claim."""

    def __init__(self, initial_tasks: Sequence[PromotionHoldRecord] = ()) -> None:
        self._lock = threading.Lock()
        self._tasks: dict[str, PromotionHoldRecord] = {}
        self._consumed_operations: dict[str, tuple[str, str]] = {}
        self._revision_counter = 0
        self.release_apply_count = 0
        for task in initial_tasks:
            self._tasks[task.task_id] = task

    def _next_revision(self, current_revision: str) -> str:
        self._revision_counter += 1
        return f"{current_revision}.cas{self._revision_counter}"

    def put_task(self, record: PromotionHoldRecord) -> None:
        with self._lock:
            self._tasks[record.task_id] = record

    def get_task(self, task_id: str) -> PromotionHoldRecord | None:
        with self._lock:
            return self._tasks.get(task_id)

    def list_open_tasks(self) -> list[PromotionHoldRecord]:
        with self._lock:
            return [task for task in self._tasks.values() if task.status == "open"]

    def apply_release_cas(self, patch: ReleasePatch) -> CasWriteResult:
        with self._lock:
            current = self._tasks.get(patch.task_id)
            if current is None:
                return CasWriteResult(applied=False, reason="task_not_found", record=None)
            if current.revision != patch.expected_revision:
                return CasWriteResult(applied=False, reason="stale_revision", record=current)
            if patch.operation_id in self._consumed_operations:
                return CasWriteResult(
                    applied=False, reason="operation_already_consumed", record=current
                )

            new_revision = self._next_revision(current.revision)
            new_labels = tuple(
                label for label in current.labels if label not in patch.remove_labels
            )
            new_metadata = dict(current.metadata)
            new_metadata.update(patch.scoring_inputs.to_metadata())
            new_metadata["requires_approval"] = False
            new_metadata["autonomous_eligible"] = True
            new_metadata["release_operation_id"] = patch.operation_id
            new_metadata["authority_decision_id"] = patch.authority_receipt.decision_id
            new_metadata["authority_nonce"] = patch.authority_receipt.authority_nonce
            new_metadata["owning_writer_id"] = patch.authority_receipt.owning_writer_id

            proposed = PromotionHoldRecord(
                task_id=current.task_id,
                external_ref=current.external_ref,
                priority=current.priority,
                status=patch.release_status,
                assignee=current.assignee,
                requires_approval=False,
                autonomous_eligible=True,
                labels=new_labels,
                revision=new_revision,
                metadata=new_metadata,
            )
            agreement = SelectorPredicate.evaluate_both(proposed)
            if not (agreement.agreed and agreement.both_eligible):
                return CasWriteResult(applied=False, reason="selector_ineligible", record=current)

            self._tasks[patch.task_id] = proposed
            self._consumed_operations[patch.operation_id] = (patch.task_id, new_revision)
            self.release_apply_count += 1
            return CasWriteResult(
                applied=True,
                reason="released",
                record=proposed,
                new_revision=new_revision,
            )

    def claim(self, task_id: str, worker_id: str, expected_revision: str) -> ClaimResult:
        worker = _require_non_blank(worker_id, "worker_id")
        with self._lock:
            current = self._tasks.get(task_id)
            if current is None:
                return ClaimResult(
                    won=False,
                    worker_id=worker,
                    task_id=task_id,
                    reason="task_not_found",
                )
            if current.revision != expected_revision:
                return ClaimResult(
                    won=False,
                    worker_id=worker,
                    task_id=task_id,
                    reason="stale_revision",
                    revision=current.revision,
                    record=current,
                )
            agreement = SelectorPredicate.evaluate_both(current)
            if not (agreement.agreed and agreement.both_eligible):
                return ClaimResult(
                    won=False,
                    worker_id=worker,
                    task_id=task_id,
                    reason="selector_ineligible",
                    revision=current.revision,
                    record=current,
                )
            new_revision = self._next_revision(current.revision)
            claimed = PromotionHoldRecord(
                task_id=current.task_id,
                external_ref=current.external_ref,
                priority=current.priority,
                status="in_progress",
                assignee=worker,
                requires_approval=current.requires_approval,
                autonomous_eligible=current.autonomous_eligible,
                labels=current.labels,
                revision=new_revision,
                metadata=dict(current.metadata),
            )
            self._tasks[task_id] = claimed
            return ClaimResult(
                won=True,
                worker_id=worker,
                task_id=task_id,
                reason="claimed",
                revision=new_revision,
                record=claimed,
            )


class CuratorBridgeWriterAdapter:
    """Adapter bridging CuratorBridge WriterPort calls to a GuardedReleaseWriter."""

    def __init__(
        self,
        writer: GuardedReleaseWriter,
        scoring_by_task: Mapping[str, FleetScoringInputs],
    ) -> None:
        self._writer = writer
        self._scoring_by_task = scoring_by_task

    def apply_release(self, task: HeldTaskRevision, receipt: WriterAuthorityReceipt) -> str:
        scoring = self._scoring_by_task.get(task.task_id)
        if scoring is None:
            raise ValueError(f"missing fleet scoring inputs for {task.task_id}")
        patch = ReleasePatch(
            store_id=task.store_id,
            task_id=task.task_id,
            expected_revision=task.task_revision,
            operation_id=receipt.operation_id,
            authority_receipt=receipt,
            scoring_inputs=scoring,
        )
        result = self._writer.apply_release_cas(patch)
        if not result.applied or result.new_revision is None:
            raise RuntimeError(f"guarded release failed: {result.reason}")
        return f"{receipt.operation_id}:{result.new_revision}"


class PromotionHoldReconciler:
    """Durable SQLite-backed reconciler classifying and releasing promotion holds once per revision."""

    def __init__(
        self,
        ledger_path: Path,
        *,
        store_id: str,
        domain: str,
        writer: GuardedReleaseWriter,
        bridge: CuratorBridge | None = None,
    ) -> None:
        self.ledger_path = ledger_path.resolve()
        self.store_id = _require_non_blank(store_id, "store_id")
        self.domain = _require_non_blank(domain, "domain")
        self.writer = writer
        self.bridge = bridge
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        self.ledger_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.ledger_path.parent, 0o700)
        db = sqlite3.connect(self.ledger_path, timeout=10)
        db.row_factory = sqlite3.Row
        if self.ledger_path.exists():
            os.chmod(self.ledger_path, 0o600)
        return db

    def _init_schema(self) -> None:
        with closing(self._connect()) as db, db:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS reconciliation_outcomes (
                    store_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    revision TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    new_revision TEXT,
                    operation_id TEXT,
                    authority_decision_id TEXT,
                    native_eligible_before INTEGER NOT NULL,
                    ui_eligible_before INTEGER NOT NULL,
                    native_eligible_after INTEGER NOT NULL,
                    ui_eligible_after INTEGER NOT NULL,
                    scoring_inputs_json TEXT,
                    recorded_at TEXT NOT NULL,
                    PRIMARY KEY (store_id, task_id, revision)
                )
                """
            )
        os.chmod(self.ledger_path, 0o600)

    @staticmethod
    def _row_to_outcome(row: sqlite3.Row) -> ReconciliationOutcome:
        scoring_raw = row["scoring_inputs_json"]
        return ReconciliationOutcome(
            store_id=row["store_id"],
            task_id=row["task_id"],
            revision=row["revision"],
            outcome=ReconciliationOutcomeKind(row["outcome"]),
            reason=row["reason"],
            new_revision=row["new_revision"],
            operation_id=row["operation_id"],
            authority_decision_id=row["authority_decision_id"],
            native_eligible_before=bool(row["native_eligible_before"]),
            ui_eligible_before=bool(row["ui_eligible_before"]),
            native_eligible_after=bool(row["native_eligible_after"]),
            ui_eligible_after=bool(row["ui_eligible_after"]),
            scoring_inputs=json.loads(scoring_raw) if scoring_raw is not None else None,
            recorded_at=row["recorded_at"],
        )

    def _record_outcome(self, outcome: ReconciliationOutcome) -> ReconciliationOutcome:
        scoring_json = (
            json.dumps(outcome.scoring_inputs, sort_keys=True)
            if outcome.scoring_inputs is not None
            else None
        )
        with closing(self._connect()) as db, db:
            db.execute(
                """
                INSERT INTO reconciliation_outcomes (
                    store_id, task_id, revision, outcome, reason,
                    new_revision, operation_id, authority_decision_id,
                    native_eligible_before, ui_eligible_before,
                    native_eligible_after, ui_eligible_after,
                    scoring_inputs_json, recorded_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    outcome.store_id,
                    outcome.task_id,
                    outcome.revision,
                    outcome.outcome.value,
                    outcome.reason,
                    outcome.new_revision,
                    outcome.operation_id,
                    outcome.authority_decision_id,
                    int(outcome.native_eligible_before),
                    int(outcome.ui_eligible_before),
                    int(outcome.native_eligible_after),
                    int(outcome.ui_eligible_after),
                    scoring_json,
                    outcome.recorded_at,
                ),
            )
        return outcome

    def get_outcome(self, task_id: str, revision: str) -> ReconciliationOutcome | None:
        with closing(self._connect()) as db:
            row = db.execute(
                """
                SELECT * FROM reconciliation_outcomes
                WHERE store_id = ? AND task_id = ? AND revision = ?
                """,
                (self.store_id, task_id, revision),
            ).fetchone()
        return self._row_to_outcome(row) if row is not None else None

    def list_outcomes(self) -> list[ReconciliationOutcome]:
        with closing(self._connect()) as db:
            rows = db.execute(
                """
                SELECT * FROM reconciliation_outcomes
                WHERE store_id = ?
                ORDER BY recorded_at ASC, task_id ASC, revision ASC
                """,
                (self.store_id,),
            ).fetchall()
        return [self._row_to_outcome(row) for row in rows]

    def _check_authority(
        self,
        record: PromotionHoldRecord,
        *,
        authority: WriterAuthorityReceipt | None,
        scoring_inputs: FleetScoringInputs | None,
        held_task: HeldTaskRevision | None,
        assessment: FiveJudgmentAssessment | None,
    ) -> tuple[ReconciliationOutcomeKind, str] | None:
        if authority is None:
            return ReconciliationOutcomeKind.RETAIN_NO_AUTHORITY, "missing_writer_authority"
        if held_task is None:
            return ReconciliationOutcomeKind.RETAIN_NO_AUTHORITY, "missing_held_task_revision"
        if assessment is None:
            return ReconciliationOutcomeKind.RETAIN_NO_AUTHORITY, "missing_five_judgment_assessment"
        if authority.domain != self.domain:
            return ReconciliationOutcomeKind.RETAIN_NO_AUTHORITY, "authority_domain_mismatch"
        if authority.store_id != self.store_id:
            return ReconciliationOutcomeKind.RETAIN_NO_AUTHORITY, "authority_store_mismatch"
        if authority.task_id != record.task_id:
            return ReconciliationOutcomeKind.RETAIN_NO_AUTHORITY, "authority_task_mismatch"
        if (
            held_task.domain != self.domain
            or held_task.store_id != self.store_id
            or held_task.task_id != record.task_id
        ):
            return ReconciliationOutcomeKind.RETAIN_NO_AUTHORITY, "held_task_identity_mismatch"
        if authority.task_revision != record.revision:
            return ReconciliationOutcomeKind.RETAIN_STALE_REVISION, "authority_revision_mismatch"
        if held_task.task_revision != record.revision:
            return ReconciliationOutcomeKind.RETAIN_STALE_REVISION, "held_task_revision_mismatch"
        if authority.evidence_revision != held_task.evidence_revision:
            return (
                ReconciliationOutcomeKind.RETAIN_STALE_REVISION,
                "authority_evidence_revision_mismatch",
            )
        if authority.decision_id != held_task.decision_id:
            return ReconciliationOutcomeKind.RETAIN_NO_AUTHORITY, "authority_decision_id_mismatch"
        if not authority.matches(held_task):
            return (
                ReconciliationOutcomeKind.RETAIN_NO_AUTHORITY,
                "authority_held_task_mismatch",
            )
        if not assessment.all_passed:
            return ReconciliationOutcomeKind.RETAIN_NO_AUTHORITY, "assessment_not_all_passed"
        if self.bridge is None:
            return ReconciliationOutcomeKind.RETAIN_NO_AUTHORITY, "missing_durable_bridge"
        intake = self.bridge.get_intake(held_task.revision_key)
        if intake is None:
            return ReconciliationOutcomeKind.RETAIN_NO_AUTHORITY, "bridge_decision_missing"
        if intake.decision_id != authority.decision_id:
            return (
                ReconciliationOutcomeKind.RETAIN_NO_AUTHORITY,
                "bridge_decision_id_mismatch",
            )
        if intake.state not in (
            BridgeState.HELD_PENDING_WRITER_AUTHORITY,
            BridgeState.RELEASED,
        ):
            return (
                ReconciliationOutcomeKind.RETAIN_NO_AUTHORITY,
                f"bridge_state_blocks_release:{intake.state.value}",
            )
        if scoring_inputs is None:
            return ReconciliationOutcomeKind.RETAIN_NO_AUTHORITY, "missing_fleet_scoring_inputs"
        return None

    def reconcile_task(
        self,
        record: PromotionHoldRecord,
        *,
        authority: WriterAuthorityReceipt | None = None,
        scoring_inputs: FleetScoringInputs | None = None,
        held_task: HeldTaskRevision | None = None,
        assessment: FiveJudgmentAssessment | None = None,
        now: datetime | None = None,
    ) -> ReconciliationOutcome:
        timestamp = _now_utc(now).isoformat()
        existing = self.get_outcome(record.task_id, record.revision)
        if existing is not None:
            return ReconciliationOutcome(
                store_id=existing.store_id,
                task_id=existing.task_id,
                revision=existing.revision,
                outcome=ReconciliationOutcomeKind.ALREADY_RECONCILED,
                reason=f"already_reconciled:{existing.outcome.value}",
                new_revision=existing.new_revision,
                operation_id=existing.operation_id,
                authority_decision_id=existing.authority_decision_id,
                native_eligible_before=existing.native_eligible_before,
                ui_eligible_before=existing.ui_eligible_before,
                native_eligible_after=existing.native_eligible_after,
                ui_eligible_after=existing.ui_eligible_after,
                scoring_inputs=existing.scoring_inputs,
                recorded_at=existing.recorded_at,
            )

        before = SelectorPredicate.evaluate_both(record)

        if not record.is_promotion_marker:
            return self._record_outcome(
                ReconciliationOutcome(
                    store_id=self.store_id,
                    task_id=record.task_id,
                    revision=record.revision,
                    outcome=ReconciliationOutcomeKind.RETAIN_UNRELATED,
                    reason="non_promotion_hold",
                    native_eligible_before=before.native_eligible,
                    ui_eligible_before=before.ui_eligible,
                    native_eligible_after=before.native_eligible,
                    ui_eligible_after=before.ui_eligible,
                    recorded_at=timestamp,
                )
            )

        denial = self._check_authority(
            record,
            authority=authority,
            scoring_inputs=scoring_inputs,
            held_task=held_task,
            assessment=assessment,
        )
        if denial is not None:
            kind, reason = denial
            return self._record_outcome(
                ReconciliationOutcome(
                    store_id=self.store_id,
                    task_id=record.task_id,
                    revision=record.revision,
                    outcome=kind,
                    reason=reason,
                    operation_id=authority.operation_id if authority is not None else None,
                    authority_decision_id=authority.decision_id if authority is not None else None,
                    native_eligible_before=before.native_eligible,
                    ui_eligible_before=before.ui_eligible,
                    native_eligible_after=before.native_eligible,
                    ui_eligible_after=before.ui_eligible,
                    recorded_at=timestamp,
                )
            )

        assert authority is not None and scoring_inputs is not None
        patch = ReleasePatch(
            store_id=self.store_id,
            task_id=record.task_id,
            expected_revision=record.revision,
            operation_id=authority.operation_id,
            authority_receipt=authority,
            scoring_inputs=scoring_inputs,
        )
        write_result = self.writer.apply_release_cas(patch)
        if not write_result.applied or write_result.record is None:
            after_failed = (
                SelectorPredicate.evaluate_both(write_result.record)
                if write_result.record is not None
                else before
            )
            kind = (
                ReconciliationOutcomeKind.RETAIN_STALE_REVISION
                if write_result.reason == "stale_revision"
                else ReconciliationOutcomeKind.RETAIN_NO_AUTHORITY
            )
            return self._record_outcome(
                ReconciliationOutcome(
                    store_id=self.store_id,
                    task_id=record.task_id,
                    revision=record.revision,
                    outcome=kind,
                    reason=f"writer_{write_result.reason}",
                    operation_id=authority.operation_id,
                    authority_decision_id=authority.decision_id,
                    native_eligible_before=before.native_eligible,
                    ui_eligible_before=before.ui_eligible,
                    native_eligible_after=after_failed.native_eligible,
                    ui_eligible_after=after_failed.ui_eligible,
                    recorded_at=timestamp,
                )
            )

        after = SelectorPredicate.evaluate_both(write_result.record)
        return self._record_outcome(
            ReconciliationOutcome(
                store_id=self.store_id,
                task_id=record.task_id,
                revision=record.revision,
                outcome=ReconciliationOutcomeKind.RELEASED,
                reason="authorized_cas_release",
                new_revision=write_result.new_revision,
                operation_id=authority.operation_id,
                authority_decision_id=authority.decision_id,
                native_eligible_before=before.native_eligible,
                ui_eligible_before=before.ui_eligible,
                native_eligible_after=after.native_eligible,
                ui_eligible_after=after.ui_eligible,
                scoring_inputs=scoring_inputs.to_metadata(),
                recorded_at=timestamp,
            )
        )

    def reconcile_batch(
        self,
        records: Sequence[PromotionHoldRecord],
        *,
        authorities: Mapping[str, WriterAuthorityReceipt] | None = None,
        scoring_by_task: Mapping[str, FleetScoringInputs] | None = None,
        held_tasks: Mapping[str, HeldTaskRevision] | None = None,
        assessments: Mapping[str, FiveJudgmentAssessment] | None = None,
        now: datetime | None = None,
    ) -> list[ReconciliationOutcome]:
        auth_map = authorities or {}
        score_map = scoring_by_task or {}
        held_map = held_tasks or {}
        assess_map = assessments or {}
        return [
            self.reconcile_task(
                record,
                authority=auth_map.get(record.task_id),
                scoring_inputs=score_map.get(record.task_id),
                held_task=held_map.get(record.task_id),
                assessment=assess_map.get(record.task_id),
                now=now,
            )
            for record in records
        ]
