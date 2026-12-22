from __future__ import annotations

import json
import os
import subprocess
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

STATUSES = ("open", "in_progress", "blocked", "deferred", "closed")
CLOSED = "closed"
_STORE_SELECTION_VARIABLES = frozenset(
    {"BEADS_DB", "BEADS_DIR", "BEADS_DATABASE", "GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR"}
)

Runner = Callable[..., subprocess.CompletedProcess[str]]


class InventoryError(ValueError):
    pass


@dataclass(frozen=True)
class Issue:
    key: str
    title: str
    status: str
    issue_type: str = "task"
    description: str = ""
    acceptance_criteria: str = ""
    labels: tuple[str, ...] = ()
    parent: str | None = None
    external_ref: str | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)

    @property
    def is_open(self) -> bool:
        return self.status != CLOSED


@dataclass(frozen=True)
class Inventory:
    store: str
    issues: tuple[Issue, ...] = ()
    checked_at: datetime | None = None
    complete: bool = False
    unavailable_reason: str | None = None

    @classmethod
    def unavailable(cls, store: str, reason: str) -> Inventory:
        return cls(store=store, unavailable_reason=reason)

    def problem(self, *, now: datetime, max_age_seconds: float) -> str | None:
        if self.unavailable_reason is not None:
            return f"inventory unavailable: {self.unavailable_reason}"
        if not self.complete:
            return "inventory incomplete"
        if self.checked_at is None:
            return "inventory has no checked_at time"
        age = (now - self.checked_at).total_seconds()
        if age > max_age_seconds:
            return f"inventory stale: checked {int(age)}s ago, limit {int(max_age_seconds)}s"
        return None

    def to_json(self) -> dict[str, object]:
        return {
            "store": self.store,
            "checked_at": None if self.checked_at is None else _iso(self.checked_at),
            "complete": self.complete and self.unavailable_reason is None,
        }


def issue_from_row(row: object) -> Issue:
    if not isinstance(row, Mapping):
        raise InventoryError("inventory record is not an object")
    key, title, status = row.get("id"), row.get("title"), row.get("status")
    if not all(isinstance(value, str) and value for value in (key, title, status)):
        raise InventoryError("inventory record lacks id, title or status")
    labels = row.get("labels") or []
    if not isinstance(labels, list) or not all(isinstance(label, str) for label in labels):
        raise InventoryError("inventory record has invalid labels")
    metadata = row.get("metadata") or {}
    if not isinstance(metadata, Mapping):
        raise InventoryError("inventory record has invalid metadata")
    return Issue(
        key=key,
        title=title,
        status=status,
        issue_type=_text(row.get("issue_type")) or "task",
        description=_text(row.get("description")),
        acceptance_criteria=_text(row.get("acceptance_criteria")),
        labels=tuple(labels),
        parent=_text(row.get("parent")) or None,
        external_ref=_text(row.get("external_ref")) or None,
        metadata=dict(metadata),
    )


def default_store_name(issues: Sequence[Issue]) -> str:
    prefixes = Counter(issue.key.rsplit("-", 1)[0] for issue in issues if "-" in issue.key)
    return prefixes.most_common(1)[0][0] if prefixes else "beads"


def store_environment() -> dict[str, str]:
    return {
        key: value for key, value in os.environ.items() if key not in _STORE_SELECTION_VARIABLES
    }


def bd_prefix(executable: str, directory: Path) -> list[str]:
    return [executable, "-C", str(directory)]


def read_beads(
    directory: Path,
    *,
    store: str | None = None,
    executable: str = "bd",
    runner: Runner = subprocess.run,
) -> Inventory:
    if not (directory / ".beads").is_dir():
        return Inventory.unavailable(store or "beads", "selected directory has no Beads store")
    try:
        rows = [row for status in STATUSES for row in _list(directory, status, executable, runner)]
        issues = tuple(issue_from_row(row) for row in rows)
    except (OSError, subprocess.SubprocessError, InventoryError, json.JSONDecodeError) as exc:
        return Inventory.unavailable(store or "beads", _reason(exc))
    return Inventory(
        store=store or default_store_name(issues),
        issues=issues,
        checked_at=datetime.now(UTC),
        complete=True,
    )


def load_snapshot(payload: object) -> Inventory:
    if not isinstance(payload, Mapping):
        raise InventoryError("inventory snapshot is not an object")
    rows = payload.get("issues")
    if not isinstance(rows, list):
        raise InventoryError("inventory snapshot lacks an issues array")
    issues = tuple(issue_from_row(row) for row in rows)
    checked_at = payload.get("checked_at")
    return Inventory(
        store=_text(payload.get("store")) or default_store_name(issues),
        issues=issues,
        checked_at=_parse_time(checked_at) if isinstance(checked_at, str) else None,
        complete=payload.get("complete") is True,
    )


def _list(directory: Path, status: str, executable: str, runner: Runner) -> list[object]:
    completed = runner(
        [*bd_prefix(executable, directory), "list", "--status", status, "--json", "--limit", "0"],
        check=True,
        capture_output=True,
        text=True,
        cwd=directory,
        env=store_environment(),
    )
    payload = json.loads(completed.stdout)
    if not isinstance(payload, list):
        raise InventoryError("bd list did not return a JSON array")
    return payload


def _reason(exc: BaseException) -> str:
    if isinstance(exc, subprocess.CalledProcessError):
        return f"bd list exited {exc.returncode}"
    if isinstance(exc, json.JSONDecodeError):
        return "bd list printed unparsable JSON"
    if isinstance(exc, InventoryError):
        return str(exc)
    return f"bd list failed: {type(exc).__name__}"


def _parse_time(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise InventoryError("inventory snapshot has an invalid checked_at") from exc
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _iso(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _text(value: object) -> str:
    return value if isinstance(value, str) else ""
