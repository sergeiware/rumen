"""Backend-neutral grouping projections and batch operations."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import NamedTuple, Protocol


@dataclass(frozen=True, slots=True)
class PendingGroupItem:
    id: int
    url: str
    title: str
    content: str | None
    link_metadata: dict | None
    source: str = ""
    source_id: str = ""


@dataclass(slots=True)
class PreparedGroupItem:
    id: int
    canonical_url: str | None
    stable_id_kind: str | None
    stable_id_value: str | None
    embedding: bytes | None = None


@dataclass(frozen=True, slots=True)
class ResidueEntity:
    id: int
    stable_id_value: str | None
    embedding: bytes | None


class ResidueDecision(NamedTuple):
    similarity: float
    keep_id: int
    other_id: int
    absorb: bool | None


class GroupingOperations(Protocol):
    def pending_group_items(self) -> list[PendingGroupItem]: ...

    def grouping_aliases(self) -> dict[tuple[str, str], str]: ...

    def prepare_group_items(self, prepared: Sequence[PreparedGroupItem]) -> None: ...

    def attach_identity_batch(self, item_ids: Sequence[int]) -> tuple[int, int]:
        """Commit grouped pointers and return (created entities, identity merges)."""
        ...

    def separate_release_streams(self, now: datetime) -> tuple[int, int]:
        """Split merged release items into one entity each; auto-reject review pairs that involve
        release items or have waited more than STALE_PAIR_DAYS.

        Returns (items split out, review candidates resolved as distinct). Idempotent.
        """
        ...

    def residue_group_entities(self, cutoff: datetime) -> list[ResidueEntity]: ...

    def apply_residue_batch(
        self, decisions: Sequence[ResidueDecision], offset: int, batch_size: int
    ) -> tuple[int | None, int, int]:
        """Commit residue decisions and return (next offset, absorptions, review candidates)."""
        ...
