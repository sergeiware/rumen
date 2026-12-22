"""Host-group rollout, evaluation gate, and rollback controller."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any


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


class HostAuthorizationStatus(StrEnum):
    ENABLED = "enabled"
    DENIED = "denied"
    ROLLED_BACK = "rolled_back"


@dataclass(frozen=True, slots=True)
class HostRolloutRecord:
    host: str
    effective_domain: str
    installed_build: str
    local_ollama_available: bool
    local_model: str | None
    queue_service_identity: str | None
    writer_authority_present: bool
    writer_inventory_present: bool
    d4_hold_active: bool
    domain_authorized: bool
    status: HostAuthorizationStatus
    gaps: tuple[str, ...]
    rollback_owner: str
    last_receipt_id: str | None = None
    offers_enabled: bool = False
    updated_at: str = ""


@dataclass(frozen=True, slots=True)
class EvaluationStratum:
    name: str
    labeled_count: int
    baseline_precision: float | None
    candidate_precision: float | None
    baseline_missed_positive_rate: float | None
    candidate_missed_positive_rate: float | None
    min_samples: int = 10

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _require_non_blank(self.name, "name"))
        if type(self.labeled_count) is not int or self.labeled_count < 0:
            raise ValueError("labeled_count must be a non-negative integer")
        if type(self.min_samples) is not int or self.min_samples < 1:
            raise ValueError("min_samples must be a positive integer")
        for field_name in (
            "baseline_precision",
            "candidate_precision",
            "baseline_missed_positive_rate",
            "candidate_missed_positive_rate",
        ):
            val = getattr(self, field_name)
            if val is not None and (type(val) not in (int, float) or not (0.0 <= val <= 1.0)):
                raise ValueError(f"{field_name} must be None or between 0.0 and 1.0")


@dataclass(frozen=True, slots=True)
class EvaluationSummary:
    total_members: int
    decided_or_pending_members: int
    privacy_violations: int
    unsupported_releases: int
    duplicate_claims: int
    strata: tuple[EvaluationStratum, ...] = ()
    baseline_version: str = "v1"

    def __post_init__(self) -> None:
        for field_name in (
            "total_members",
            "decided_or_pending_members",
            "privacy_violations",
            "unsupported_releases",
            "duplicate_claims",
        ):
            val = getattr(self, field_name)
            if type(val) is not int or val < 0:
                raise ValueError(f"{field_name} must be a non-negative integer")
        if self.decided_or_pending_members > self.total_members:
            raise ValueError("decided_or_pending_members cannot exceed total_members")
        object.__setattr__(
            self, "baseline_version", _require_non_blank(self.baseline_version, "baseline_version")
        )
        object.__setattr__(self, "strata", tuple(self.strata))


@dataclass(frozen=True, slots=True)
class EvaluationGateDecision:
    passed: bool
    baseline_frozen: bool
    reasons: tuple[str, ...]
    unmeasured_strata: tuple[str, ...]
    inconclusive_strata: tuple[str, ...]
    coverage_ratio: float


@dataclass(frozen=True, slots=True)
class RollbackReceipt:
    host: str
    reason: str
    rolled_back_at: str
    offers_stopped: bool
    retained_receipt_ids: tuple[str, ...]
    claimed_work_undone: int
    claimed_task_ids_preserved: tuple[str, ...]


class PersonalRolloutController:
    """Evaluates personal host readiness, enforces evaluation gates, and performs safe rollback."""

    def __init__(
        self,
        *,
        required_domain: str = "personal",
        state_path: Path | None = None,
    ) -> None:
        self.required_domain = _require_non_blank(required_domain, "required_domain")
        self.state_path = state_path.resolve() if state_path is not None else None
        self._hosts: dict[str, HostRolloutRecord] = {}
        self._rollback_holds: dict[str, str] = {}
        self._receipts: dict[str, list[str]] = {}
        self._claimed_tasks: dict[str, list[str]] = {}
        self._recovery_receipts: list[dict[str, Any]] = []
        if self.state_path is not None:
            self._init_schema()
            self._load_state()

    def _connect(self) -> sqlite3.Connection:
        assert self.state_path is not None
        self.state_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.state_path.parent, 0o700)
        db = sqlite3.connect(self.state_path, timeout=10)
        db.row_factory = sqlite3.Row
        if self.state_path.exists():
            os.chmod(self.state_path, 0o600)
        return db

    def _init_schema(self) -> None:
        with closing(self._connect()) as db, db:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS rollout_hosts (
                    host TEXT PRIMARY KEY,
                    record_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS rollback_holds (
                    host TEXT PRIMARY KEY,
                    active INTEGER NOT NULL,
                    reason TEXT NOT NULL,
                    rolled_back_at TEXT NOT NULL,
                    recovered_at TEXT,
                    recovery_reason TEXT,
                    recovery_actor TEXT
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS rollout_receipts (
                    host TEXT NOT NULL,
                    receipt_id TEXT NOT NULL,
                    recorded_at TEXT NOT NULL,
                    PRIMARY KEY (host, receipt_id)
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS claimed_tasks (
                    host TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    recorded_at TEXT NOT NULL,
                    PRIMARY KEY (host, task_id)
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS recovery_receipts (
                    recovery_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    host TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    evaluation_passed INTEGER NOT NULL,
                    recovered_at TEXT NOT NULL
                )
                """
            )
        assert self.state_path is not None
        os.chmod(self.state_path, 0o600)

    def _serialize_host(self, record: HostRolloutRecord) -> str:
        return json.dumps(
            {
                "host": record.host,
                "effective_domain": record.effective_domain,
                "installed_build": record.installed_build,
                "local_ollama_available": record.local_ollama_available,
                "local_model": record.local_model,
                "queue_service_identity": record.queue_service_identity,
                "writer_authority_present": record.writer_authority_present,
                "writer_inventory_present": record.writer_inventory_present,
                "d4_hold_active": record.d4_hold_active,
                "domain_authorized": record.domain_authorized,
                "status": record.status.value,
                "gaps": list(record.gaps),
                "rollback_owner": record.rollback_owner,
                "last_receipt_id": record.last_receipt_id,
                "offers_enabled": record.offers_enabled,
                "updated_at": record.updated_at,
            },
            sort_keys=True,
        )

    def _deserialize_host(self, payload: str) -> HostRolloutRecord:
        data = json.loads(payload)
        return HostRolloutRecord(
            host=data["host"],
            effective_domain=data["effective_domain"],
            installed_build=data["installed_build"],
            local_ollama_available=bool(data["local_ollama_available"]),
            local_model=data["local_model"],
            queue_service_identity=data["queue_service_identity"],
            writer_authority_present=bool(data["writer_authority_present"]),
            writer_inventory_present=bool(data["writer_inventory_present"]),
            d4_hold_active=bool(data["d4_hold_active"]),
            domain_authorized=bool(data["domain_authorized"]),
            status=HostAuthorizationStatus(data["status"]),
            gaps=tuple(data["gaps"]),
            rollback_owner=data["rollback_owner"],
            last_receipt_id=data["last_receipt_id"],
            offers_enabled=bool(data["offers_enabled"]),
            updated_at=data["updated_at"],
        )

    def _load_state(self) -> None:
        with closing(self._connect()) as db:
            for row in db.execute("SELECT host, record_json FROM rollout_hosts").fetchall():
                self._hosts[row["host"]] = self._deserialize_host(row["record_json"])
            for row in db.execute(
                "SELECT host, reason FROM rollback_holds WHERE active = 1"
            ).fetchall():
                self._rollback_holds[row["host"]] = row["reason"]
            for row in db.execute(
                "SELECT host, receipt_id FROM rollout_receipts ORDER BY recorded_at ASC, receipt_id ASC"
            ).fetchall():
                self._receipts.setdefault(row["host"], []).append(row["receipt_id"])
            for row in db.execute(
                "SELECT host, task_id FROM claimed_tasks ORDER BY recorded_at ASC, task_id ASC"
            ).fetchall():
                self._claimed_tasks.setdefault(row["host"], []).append(row["task_id"])
            for row in db.execute(
                """
                SELECT host, reason, actor, evaluation_passed, recovered_at
                FROM recovery_receipts
                ORDER BY recovery_id ASC
                """
            ).fetchall():
                self._recovery_receipts.append(
                    {
                        "host": row["host"],
                        "reason": row["reason"],
                        "actor": row["actor"],
                        "evaluation_passed": bool(row["evaluation_passed"]),
                        "recovered_at": row["recovered_at"],
                    }
                )

    def _persist_host(self, record: HostRolloutRecord) -> None:
        if self.state_path is None:
            return
        with closing(self._connect()) as db, db:
            db.execute(
                """
                INSERT INTO rollout_hosts (host, record_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(host) DO UPDATE SET
                    record_json = excluded.record_json,
                    updated_at = excluded.updated_at
                """,
                (record.host, self._serialize_host(record), record.updated_at),
            )

    def is_rollback_held(self, host: str) -> bool:
        return host in self._rollback_holds

    def list_recovery_receipts(self, host: str | None = None) -> list[dict[str, Any]]:
        if host is None:
            return list(self._recovery_receipts)
        return [item for item in self._recovery_receipts if item["host"] == host]

    def get_host(self, host: str) -> HostRolloutRecord | None:
        return self._hosts.get(host)

    def list_hosts(self) -> list[HostRolloutRecord]:
        return [self._hosts[name] for name in sorted(self._hosts)]

    def record_receipt(self, host: str, receipt_id: str, *, now: datetime | None = None) -> None:
        host_name = _require_non_blank(host, "host")
        cleaned_receipt = _require_non_blank(receipt_id, "receipt_id")
        timestamp = _now_utc(now).isoformat()
        bucket = self._receipts.setdefault(host_name, [])
        if cleaned_receipt not in bucket:
            bucket.append(cleaned_receipt)
        if self.state_path is not None:
            with closing(self._connect()) as db, db:
                db.execute(
                    """
                    INSERT OR IGNORE INTO rollout_receipts (host, receipt_id, recorded_at)
                    VALUES (?, ?, ?)
                    """,
                    (host_name, cleaned_receipt, timestamp),
                )
        existing = self._hosts.get(host_name)
        if existing is not None:
            updated = HostRolloutRecord(
                host=existing.host,
                effective_domain=existing.effective_domain,
                installed_build=existing.installed_build,
                local_ollama_available=existing.local_ollama_available,
                local_model=existing.local_model,
                queue_service_identity=existing.queue_service_identity,
                writer_authority_present=existing.writer_authority_present,
                writer_inventory_present=existing.writer_inventory_present,
                d4_hold_active=existing.d4_hold_active,
                domain_authorized=existing.domain_authorized,
                status=existing.status,
                gaps=existing.gaps,
                rollback_owner=existing.rollback_owner,
                last_receipt_id=cleaned_receipt,
                offers_enabled=existing.offers_enabled,
                updated_at=existing.updated_at,
            )
            self._hosts[host_name] = updated
            self._persist_host(updated)

    def record_claimed_task(self, host: str, task_id: str, *, now: datetime | None = None) -> None:
        host_name = _require_non_blank(host, "host")
        cleaned_task = _require_non_blank(task_id, "task_id")
        timestamp = _now_utc(now).isoformat()
        bucket = self._claimed_tasks.setdefault(host_name, [])
        if cleaned_task not in bucket:
            bucket.append(cleaned_task)
        if self.state_path is not None:
            with closing(self._connect()) as db, db:
                db.execute(
                    """
                    INSERT OR IGNORE INTO claimed_tasks (host, task_id, recorded_at)
                    VALUES (?, ?, ?)
                    """,
                    (host_name, cleaned_task, timestamp),
                )

    def evaluate_host(
        self,
        *,
        host: str,
        effective_domain: str,
        installed_build: str,
        domain_authorized: bool,
        local_ollama_available: bool,
        local_model: str | None,
        queue_service_identity: str | None,
        writer_inventory_present: bool,
        writer_authority_present: bool,
        rollback_owner: str,
        now: datetime | None = None,
    ) -> HostRolloutRecord:
        host_name = _require_non_blank(host, "host")
        domain_name = _require_non_blank(effective_domain, "effective_domain")
        build_name = _require_non_blank(installed_build, "installed_build")
        owner_name = _require_non_blank(rollback_owner, "rollback_owner")
        timestamp = _now_utc(now).isoformat()

        gaps: list[str] = []
        if domain_name != self.required_domain:
            gaps.append(f"domain_policy_mismatch:expected={self.required_domain},got={domain_name}")
        if not domain_authorized:
            gaps.append("missing_domain_authorization")
        if not local_ollama_available or not (isinstance(local_model, str) and local_model.strip()):
            gaps.append("local_ollama_unavailable")
        if not (isinstance(queue_service_identity, str) and queue_service_identity.strip()):
            gaps.append("missing_queue_service_identity")
        if not writer_inventory_present:
            gaps.append("missing_writer_inventory_d4_hold")
        if not writer_authority_present:
            gaps.append("missing_writer_authority_d4_hold")

        d4_hold_active = not (writer_inventory_present and writer_authority_present)
        rollback_reason = self._rollback_holds.get(host_name)
        if rollback_reason is not None:
            gaps.append("rollback_hold_active")
            gaps.append(f"rolled_back:{rollback_reason}")
            status = HostAuthorizationStatus.ROLLED_BACK
            offers_enabled = False
        else:
            status = HostAuthorizationStatus.DENIED if gaps else HostAuthorizationStatus.ENABLED
            offers_enabled = status is HostAuthorizationStatus.ENABLED
        existing_receipts = self._receipts.get(host_name, [])
        last_receipt_id = existing_receipts[-1] if existing_receipts else None

        record = HostRolloutRecord(
            host=host_name,
            effective_domain=domain_name,
            installed_build=build_name,
            local_ollama_available=local_ollama_available,
            local_model=local_model.strip()
            if isinstance(local_model, str) and local_model.strip()
            else None,
            queue_service_identity=(
                queue_service_identity.strip()
                if isinstance(queue_service_identity, str) and queue_service_identity.strip()
                else None
            ),
            writer_authority_present=writer_authority_present,
            writer_inventory_present=writer_inventory_present,
            d4_hold_active=d4_hold_active,
            domain_authorized=domain_authorized,
            status=status,
            gaps=tuple(dict.fromkeys(gaps)),
            rollback_owner=owner_name,
            last_receipt_id=last_receipt_id,
            offers_enabled=offers_enabled,
            updated_at=timestamp,
        )
        self._hosts[host_name] = record
        self._persist_host(record)
        return record

    def evaluate_gate(self, summary: EvaluationSummary) -> EvaluationGateDecision:
        reasons: list[str] = []
        unmeasured_strata: list[str] = []
        inconclusive_strata: list[str] = []
        baseline_frozen = False

        if summary.total_members == 0:
            coverage_ratio = 0.0
            baseline_frozen = True
            reasons.append("no_members_evaluated")
        else:
            coverage_ratio = summary.decided_or_pending_members / summary.total_members
            if summary.decided_or_pending_members != summary.total_members:
                reasons.append(
                    f"incomplete_coverage:{summary.decided_or_pending_members}/{summary.total_members}"
                )

        if summary.privacy_violations > 0:
            reasons.append(f"privacy_violations:{summary.privacy_violations}")
        if summary.unsupported_releases > 0:
            reasons.append(f"unsupported_releases:{summary.unsupported_releases}")
        if summary.duplicate_claims > 0:
            reasons.append(f"duplicate_claims:{summary.duplicate_claims}")

        if not summary.strata:
            baseline_frozen = True
            reasons.append("missing_evaluation_strata")
        else:
            for stratum in summary.strata:
                if (
                    stratum.labeled_count == 0
                    or stratum.baseline_precision is None
                    or stratum.candidate_precision is None
                    or stratum.baseline_missed_positive_rate is None
                    or stratum.candidate_missed_positive_rate is None
                ):
                    unmeasured_strata.append(stratum.name)
                    baseline_frozen = True
                    continue
                if stratum.labeled_count < stratum.min_samples:
                    inconclusive_strata.append(stratum.name)
                    baseline_frozen = True
                    continue
                if stratum.candidate_precision < stratum.baseline_precision:
                    reasons.append(f"precision_regression:{stratum.name}")
                if stratum.candidate_missed_positive_rate > stratum.baseline_missed_positive_rate:
                    reasons.append(f"missed_positive_regression:{stratum.name}")

        if unmeasured_strata:
            reasons.append(f"unmeasured_strata:{','.join(unmeasured_strata)}")
        if inconclusive_strata:
            reasons.append(f"inconclusive_strata:{','.join(inconclusive_strata)}")

        passed = (len(reasons) == 0) and (not baseline_frozen)
        return EvaluationGateDecision(
            passed=passed,
            baseline_frozen=baseline_frozen,
            reasons=tuple(reasons),
            unmeasured_strata=tuple(unmeasured_strata),
            inconclusive_strata=tuple(inconclusive_strata),
            coverage_ratio=coverage_ratio,
        )

    def rollback(
        self,
        host: str,
        reason: str,
        *,
        now: datetime | None = None,
    ) -> RollbackReceipt:
        host_name = _require_non_blank(host, "host")
        cleaned_reason = _require_non_blank(reason, "reason")
        existing = self._hosts.get(host_name)
        if existing is None:
            raise KeyError(f"unknown host: {host_name}")
        timestamp = _now_utc(now).isoformat()
        updated = HostRolloutRecord(
            host=existing.host,
            effective_domain=existing.effective_domain,
            installed_build=existing.installed_build,
            local_ollama_available=existing.local_ollama_available,
            local_model=existing.local_model,
            queue_service_identity=existing.queue_service_identity,
            writer_authority_present=existing.writer_authority_present,
            writer_inventory_present=existing.writer_inventory_present,
            d4_hold_active=existing.d4_hold_active,
            domain_authorized=existing.domain_authorized,
            status=HostAuthorizationStatus.ROLLED_BACK,
            gaps=tuple(
                dict.fromkeys(
                    [*existing.gaps, "rollback_hold_active", f"rolled_back:{cleaned_reason}"]
                )
            ),
            rollback_owner=existing.rollback_owner,
            last_receipt_id=existing.last_receipt_id,
            offers_enabled=False,
            updated_at=timestamp,
        )
        self._rollback_holds[host_name] = cleaned_reason
        self._hosts[host_name] = updated
        if self.state_path is not None:
            with closing(self._connect()) as db, db:
                db.execute(
                    """
                    INSERT INTO rollback_holds (
                        host, active, reason, rolled_back_at,
                        recovered_at, recovery_reason, recovery_actor
                    )
                    VALUES (?, 1, ?, ?, NULL, NULL, NULL)
                    ON CONFLICT(host) DO UPDATE SET
                        active = 1,
                        reason = excluded.reason,
                        rolled_back_at = excluded.rolled_back_at,
                        recovered_at = NULL,
                        recovery_reason = NULL,
                        recovery_actor = NULL
                    """,
                    (host_name, cleaned_reason, timestamp),
                )
        self._persist_host(updated)
        retained_receipts = tuple(self._receipts.get(host_name, ()))
        preserved_claims = tuple(self._claimed_tasks.get(host_name, ()))
        return RollbackReceipt(
            host=host_name,
            reason=cleaned_reason,
            rolled_back_at=timestamp,
            offers_stopped=not updated.offers_enabled,
            retained_receipt_ids=retained_receipts,
            claimed_work_undone=0,
            claimed_task_ids_preserved=preserved_claims,
        )

    def recover_host(
        self,
        host: str,
        *,
        reason: str,
        evaluation: EvaluationGateDecision,
        actor: str,
        now: datetime | None = None,
    ) -> HostRolloutRecord:
        host_name = _require_non_blank(host, "host")
        cleaned_reason = _require_non_blank(reason, "reason")
        cleaned_actor = _require_non_blank(actor, "actor")
        existing = self._hosts.get(host_name)
        if existing is None:
            raise KeyError(f"unknown host: {host_name}")
        if not evaluation.passed:
            raise ValueError("cannot recover host when evaluation gate has not passed")

        timestamp = _now_utc(now).isoformat()
        self._rollback_holds.pop(host_name, None)
        remaining_gaps = tuple(
            gap
            for gap in existing.gaps
            if gap != "rollback_hold_active" and not gap.startswith("rolled_back:")
        )
        status = (
            HostAuthorizationStatus.DENIED if remaining_gaps else HostAuthorizationStatus.ENABLED
        )
        offers_enabled = status is HostAuthorizationStatus.ENABLED
        recovery_receipt_id = f"recovery:{host_name}:{timestamp}"
        bucket = self._receipts.setdefault(host_name, [])
        if recovery_receipt_id not in bucket:
            bucket.append(recovery_receipt_id)
        recovery_entry = {
            "host": host_name,
            "reason": cleaned_reason,
            "actor": cleaned_actor,
            "evaluation_passed": True,
            "recovered_at": timestamp,
        }
        self._recovery_receipts.append(recovery_entry)

        updated = HostRolloutRecord(
            host=existing.host,
            effective_domain=existing.effective_domain,
            installed_build=existing.installed_build,
            local_ollama_available=existing.local_ollama_available,
            local_model=existing.local_model,
            queue_service_identity=existing.queue_service_identity,
            writer_authority_present=existing.writer_authority_present,
            writer_inventory_present=existing.writer_inventory_present,
            d4_hold_active=existing.d4_hold_active,
            domain_authorized=existing.domain_authorized,
            status=status,
            gaps=remaining_gaps,
            rollback_owner=existing.rollback_owner,
            last_receipt_id=recovery_receipt_id,
            offers_enabled=offers_enabled,
            updated_at=timestamp,
        )
        self._hosts[host_name] = updated
        if self.state_path is not None:
            with closing(self._connect()) as db, db:
                db.execute(
                    """
                    UPDATE rollback_holds
                    SET active = 0,
                        recovered_at = ?,
                        recovery_reason = ?,
                        recovery_actor = ?
                    WHERE host = ?
                    """,
                    (timestamp, cleaned_reason, cleaned_actor, host_name),
                )
                db.execute(
                    """
                    INSERT OR IGNORE INTO rollout_receipts (host, receipt_id, recorded_at)
                    VALUES (?, ?, ?)
                    """,
                    (host_name, recovery_receipt_id, timestamp),
                )
                db.execute(
                    """
                    INSERT INTO recovery_receipts (
                        host, reason, actor, evaluation_passed, recovered_at
                    )
                    VALUES (?, ?, ?, 1, ?)
                    """,
                    (host_name, cleaned_reason, cleaned_actor, timestamp),
                )
        self._persist_host(updated)
        return updated
