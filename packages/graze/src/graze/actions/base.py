"""Protocols and shared data models for budget-gated account actions."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol


@dataclass(frozen=True)
class ActionRequest:
    action_type: str
    target_id: str
    target_url: str = ""
    title: str = ""
    profile_id: str = ""
    score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ActionOutcome:
    action_type: str
    target_id: str
    status: str
    dry_run: bool
    reason: str = ""
    profile_id: str = ""
    executed_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    metadata: dict[str, Any] = field(default_factory=dict)


class ActionStoreProtocol(Protocol):
    def has_action(self, action_type: str, target_id: str, profile_id: str = "") -> bool: ...

    def count_actions_since(
        self,
        action_type: str,
        since: datetime,
        profile_id: str = "",
    ) -> int: ...

    def record_action(self, outcome: ActionOutcome) -> None: ...


class InMemoryActionStore:
    def __init__(self) -> None:
        self._records: list[ActionOutcome] = []

    @property
    def records(self) -> list[ActionOutcome]:
        return list(self._records)

    def has_action(self, action_type: str, target_id: str, profile_id: str = "") -> bool:
        for rec in self._records:
            if (
                rec.action_type == action_type
                and rec.target_id == target_id
                and rec.profile_id == profile_id
                and rec.status == "executed"
            ):
                return True
        return False

    def count_actions_since(
        self,
        action_type: str,
        since: datetime,
        profile_id: str = "",
    ) -> int:
        total = 0
        for rec in self._records:
            if (
                rec.action_type == action_type
                and rec.profile_id == profile_id
                and rec.status == "executed"
                and rec.executed_at >= since
            ):
                total += 1
        return total

    def record_action(self, outcome: ActionOutcome) -> None:
        self._records.append(outcome)


class ActionExecutor(Protocol):
    action_type: str

    async def execute(self, request: ActionRequest) -> ActionOutcome: ...
