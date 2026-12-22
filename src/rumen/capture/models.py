"""Canonical request and response models for the rumen capture surface."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

CAPTURE_SCHEMA = "rumen-capture/1"
CaptureMode = Literal["new_task", "relate"]
ActionKind = Literal["research", "follow_up"]

VALID_MODES: frozenset[str] = frozenset({"new_task", "relate"})
VALID_ACTION_KINDS: frozenset[str] = frozenset({"research", "follow_up"})


class CaptureError(RuntimeError):
    """Base error for capture operations."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class CaptureValidationError(CaptureError):
    """Raised when a capture request fails validation."""

    def __init__(self, message: str) -> None:
        super().__init__("bad_request", message)


class TaskStoreUnavailableError(CaptureError):
    """Raised when the external task store cannot be reached."""

    def __init__(self, message: str) -> None:
        super().__init__("unavailable", message)


@dataclass(frozen=True, slots=True)
class CaptureRequest:
    """Normalized capture request shared across REST, CLI, MCP, and skills."""

    title: str
    url: str | None = None
    notes: str = ""
    mode: CaptureMode = "new_task"
    target_task_id: str | None = None
    action_kind: ActionKind = "research"
    create_child: bool = False
    labels: tuple[str, ...] = ()
    issue_type: str = "task"
    request_idempotency: str | None = None
    source_hint: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.title, str) or not self.title.strip():
            raise CaptureValidationError("title must be a non-empty string")
        if self.mode not in VALID_MODES:
            raise CaptureValidationError(f"unsupported capture mode: {self.mode!r}")
        if self.action_kind not in VALID_ACTION_KINDS:
            raise CaptureValidationError(f"unsupported action_kind: {self.action_kind!r}")
        if self.mode == "relate" and (
            not isinstance(self.target_task_id, str) or not self.target_task_id.strip()
        ):
            raise CaptureValidationError("relate mode requires a non-empty target_task_id")
        if self.url is not None and not isinstance(self.url, str):
            raise CaptureValidationError("url must be a string or None")
        if not isinstance(self.notes, str):
            raise CaptureValidationError("notes must be a string")
        if not isinstance(self.create_child, bool):
            raise CaptureValidationError("create_child must be a boolean")
        if self.request_idempotency is not None and (
            not isinstance(self.request_idempotency, str) or not self.request_idempotency.strip()
        ):
            raise CaptureValidationError("idempotency_key must be a non-empty string when provided")

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CaptureRequest:
        if not isinstance(payload, dict):
            raise CaptureValidationError("capture payload must be a JSON object")
        raw_labels = payload.get("labels") or ()
        if not isinstance(raw_labels, (list, tuple)) or not all(
            isinstance(label, str) and label.strip() for label in raw_labels
        ):
            raise CaptureValidationError("labels must be a list of non-empty strings")
        url_val = payload.get("url")
        if isinstance(url_val, str) and not url_val.strip():
            url_val = None
        target_val = payload.get("target_task_id")
        if isinstance(target_val, str):
            target_val = target_val.strip() or None
        idem_val = payload.get("idempotency_key")
        if isinstance(idem_val, str):
            idem_val = idem_val.strip() or None
        raw_create_child = payload.get("create_child", False)
        if not isinstance(raw_create_child, bool):
            raise CaptureValidationError("create_child must be a boolean")
        return cls(
            title=payload.get("title", ""),
            url=url_val.strip() if isinstance(url_val, str) else url_val,
            notes=payload.get("notes") or "",
            mode=payload.get("mode") or "new_task",
            target_task_id=target_val,
            action_kind=payload.get("action_kind") or "research",
            create_child=raw_create_child,
            labels=tuple(label.strip() for label in raw_labels),
            issue_type=str(payload.get("issue_type") or "task").strip() or "task",
            request_idempotency=idem_val,
            source_hint=(
                str(payload["source_hint"]).strip()
                if payload.get("source_hint") is not None
                else None
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title.strip(),
            "url": self.url.strip() if self.url else None,
            "notes": self.notes,
            "mode": self.mode,
            "target_task_id": self.target_task_id,
            "action_kind": self.action_kind,
            "create_child": self.create_child,
            "labels": list(self.labels),
            "issue_type": self.issue_type,
            "idempotency_key": self.request_idempotency,
            "source_hint": self.source_hint,
        }


@dataclass(frozen=True, slots=True)
class CaptureResponse:
    """Canonical response returned identically by REST, CLI, MCP, and skills."""

    capture_id: str
    request_idempotency: str
    mode: CaptureMode
    outcome: str
    verdict: str
    task_id: str | None
    child_task_id: str | None
    feed_item_id: int
    canonical_url: str
    findings: tuple[dict[str, Any], ...]
    created_at: str
    schema: str = CAPTURE_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "capture_id": self.capture_id,
            "idempotency_key": self.request_idempotency,
            "mode": self.mode,
            "outcome": self.outcome,
            "verdict": self.verdict,
            "task_id": self.task_id,
            "child_task_id": self.child_task_id,
            "feed_item_id": self.feed_item_id,
            "canonical_url": self.canonical_url,
            "findings": [dict(finding) for finding in self.findings],
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CaptureResponse:
        return cls(
            schema=str(payload.get("schema", CAPTURE_SCHEMA)),
            capture_id=str(payload["capture_id"]),
            request_idempotency=str(payload["idempotency_key"]),
            mode=payload["mode"],
            outcome=str(payload["outcome"]),
            verdict=str(payload["verdict"]),
            task_id=payload.get("task_id"),
            child_task_id=payload.get("child_task_id"),
            feed_item_id=int(payload["feed_item_id"]),
            canonical_url=str(payload["canonical_url"]),
            findings=tuple(dict(f) for f in payload.get("findings") or ()),
            created_at=str(payload["created_at"]),
        )
