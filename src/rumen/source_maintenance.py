"""Narrow lifecycle-maintenance protocol used by pipeline orchestration."""

from __future__ import annotations

from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from datetime import datetime
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

from sqlalchemy.orm import Session

from rumen.models import SourceMaintenanceRun


class SourceMaintainer(Protocol):
    def source_name(self) -> str: ...

    def maintain(self, session: Session) -> SourceMaintenanceRun: ...


if TYPE_CHECKING:
    from rumen.youtube_enrichment import TranscriptTrack


class MaintenanceOperations(Protocol):
    """Storage operations for source lifecycle work."""

    def reconcile_youtube_membership(
        self,
        source: str,
        playlist_id: str,
        video_ids: AbstractSet[str],
        *,
        transcripts_enabled: bool,
        now: datetime,
    ) -> tuple[int, int]: ...

    def due_youtube_metadata(
        self, playlist_id: str, due_before: datetime
    ) -> list[tuple[int, str]]: ...

    def apply_youtube_metadata(
        self, state_ids: Sequence[int], details: dict[str, dict] | None, now: datetime
    ) -> int: ...

    def due_youtube_transcripts(self, playlist_id: str, now: datetime) -> list[tuple[int, str]]: ...

    def record_youtube_transcript_failure(
        self,
        state_id: int,
        status: Literal["not_found", "blocked", "retry"],
        error: str,
        now: datetime,
        *,
        retry_limit: int,
        recheck_days: int,
    ) -> str: ...

    def save_youtube_transcript(
        self,
        state_id: int,
        track: TranscriptTrack,
        provider_name: str,
        provider_version: str,
        now: datetime,
    ) -> bool: ...

    def start_source_maintenance(self, source: str, started_at: datetime) -> int: ...

    def purge_expired_reddit(self, source: str, cutoff: datetime) -> int: ...

    def reddit_revalidation_ids(self, source: str) -> list[tuple[int, str]]: ...

    def finish_reddit_maintenance(
        self,
        run_id: int,
        removed: Sequence[int],
        checked: int,
        expired: int,
        reasons: dict[str, int],
        completed_at: datetime,
    ) -> None: ...

    def fail_reddit_maintenance(
        self, run_id: int, expired: int, reasons: dict[str, int], completed_at: datetime
    ) -> bool: ...

    def terminate_reddit_source(self, source: str) -> int: ...


@runtime_checkable
class StoreSourceMaintainer(Protocol):
    def source_name(self) -> str: ...

    def maintain_source(self, store: MaintenanceOperations) -> str: ...
