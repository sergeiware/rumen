"""Database-aware YouTube metadata lifecycle and optional transcript enrichment."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Protocol

from sqlalchemy.orm import Session

from rumen.adapters.youtube import YouTubePlaylistAdapter
from rumen.source_maintenance import MaintenanceOperations
from rumen.storage import SqlAlchemyCurationStore


def _utcnow() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True, slots=True)
class TranscriptTrack:
    language: str
    kind: str
    text: str


class TranscriptProvider(Protocol):
    """Small provider boundary: list tracks and return their validated text."""

    name: str
    version: str

    def list_tracks(self, video_id: str) -> Iterable[TranscriptTrack]: ...


class TranscriptNotFoundError(RuntimeError):
    pass


class TranscriptTransientError(RuntimeError):
    pass


class TranscriptBlockedError(RuntimeError):
    pass


class YouTubeTranscriptApiProvider:
    """Pinned optional ``youtube-transcript-api`` wrapper; imported only when enabled."""

    name = "youtube-transcript-api"
    version = "1.2.4"

    def list_tracks(self, video_id: str) -> Iterable[TranscriptTrack]:
        try:
            from youtube_transcript_api import (
                IpBlocked,
                NoTranscriptFound,
                RequestBlocked,
                TranscriptsDisabled,
                YouTubeTranscriptApi,
            )
        except ImportError as exc:
            raise TranscriptBlockedError("provider_unavailable") from exc
        try:
            transcript_list = YouTubeTranscriptApi().list(video_id)
            tracks = []
            for transcript in transcript_list:
                fetched = transcript.fetch()
                text = " ".join(part.text for part in fetched).strip()
                if not text:
                    raise TranscriptBlockedError("provider_contract")
                tracks.append(
                    TranscriptTrack(
                        language=transcript.language_code,
                        kind="generated" if transcript.is_generated else "manual",
                        text=text,
                    )
                )
            return tracks
        except (TranscriptNotFoundError, TranscriptTransientError, TranscriptBlockedError):
            raise
        except (NoTranscriptFound, TranscriptsDisabled) as exc:
            raise TranscriptNotFoundError("not_found") from exc
        except (RequestBlocked, IpBlocked) as exc:
            raise TranscriptBlockedError("blocked") from exc
        except Exception as exc:
            raise TranscriptTransientError("provider_transient") from exc


@dataclass(slots=True)
class YouTubeMaintenanceResult:
    states_created: int = 0
    metadata_refreshed: int = 0
    metadata_failures: int = 0
    removals: int = 0
    transcript_created: int = 0
    transcript_not_found: int = 0
    transcript_retries: int = 0
    transcript_blocked: int = 0
    warnings: list[str] | None = None

    def __post_init__(self) -> None:
        if self.warnings is None:
            self.warnings = []


def reconcile_youtube_discovery(
    session: Session, adapter: YouTubePlaylistAdapter, *, now: datetime | None = None
) -> YouTubeMaintenanceResult:
    return reconcile_youtube_membership(SqlAlchemyCurationStore(session), adapter, now=now)


def reconcile_youtube_membership(
    store: MaintenanceOperations, adapter: YouTubePlaylistAdapter, *, now: datetime | None = None
) -> YouTubeMaintenanceResult:
    """Create state for persisted discovery pointers and reconcile only complete scans."""
    now = now or _utcnow()
    result = YouTubeMaintenanceResult()
    if adapter.last_complete_video_ids is None:
        return result
    result.states_created, result.removals = store.reconcile_youtube_membership(
        adapter.source_name(),
        adapter.playlist_id,
        adapter.last_complete_video_ids,
        transcripts_enabled=adapter.transcript_mode == "unofficial_captions",
        now=now,
    )
    return result


def run_youtube_maintenance(
    session: Session, adapter: YouTubePlaylistAdapter, *, now: datetime | None = None
) -> YouTubeMaintenanceResult:
    return refresh_youtube_metadata(SqlAlchemyCurationStore(session), adapter, now=now)


def refresh_youtube_metadata(
    store: MaintenanceOperations, adapter: YouTubePlaylistAdapter, *, now: datetime | None = None
) -> YouTubeMaintenanceResult:
    """Refresh due provider metadata while leaving a failed batch independently retryable."""
    now = now or _utcnow()
    result = YouTubeMaintenanceResult()
    due_before = now - timedelta(days=adapter.metadata_refresh_days)
    states = store.due_youtube_metadata(adapter.playlist_id, due_before)
    for start in range(0, len(states), 50):
        batch = states[start : start + 50]
        try:
            envelope = adapter.client.video_details([video_id for _, video_id in batch])
            details = _details_by_id(envelope)
        except Exception:  # noqa: BLE001 - stored error code must be secret-safe and stable
            details = None
            result.metadata_failures += len(batch)
        result.metadata_refreshed += store.apply_youtube_metadata(
            [state_id for state_id, _ in batch], details, now
        )
    return result


def _details_by_id(envelope: object) -> dict[str, dict]:
    if not isinstance(envelope, dict) or not isinstance(envelope.get("items"), list):
        raise ValueError("malformed detail envelope")
    details: dict[str, dict] = {}
    for detail in envelope["items"]:
        if not isinstance(detail, dict) or not isinstance(detail.get("id"), str):
            raise ValueError("malformed detail")
        if not all(
            isinstance(detail.get(key), dict) for key in ("snippet", "contentDetails", "status")
        ):
            raise ValueError("malformed detail")
        details[detail["id"]] = detail
    return details


def run_transcript_enrichment(
    session: Session,
    adapter: YouTubePlaylistAdapter,
    provider: TranscriptProvider,
    *,
    now: datetime | None = None,
    retry_limit: int = 3,
    recheck_days: int = 7,
) -> YouTubeMaintenanceResult:
    return enrich_youtube_transcripts(
        SqlAlchemyCurationStore(session),
        adapter,
        provider,
        now=now,
        retry_limit=retry_limit,
        recheck_days=recheck_days,
    )


def enrich_youtube_transcripts(
    store: MaintenanceOperations,
    adapter: YouTubePlaylistAdapter,
    provider: TranscriptProvider,
    *,
    now: datetime | None = None,
    retry_limit: int = 3,
    recheck_days: int = 7,
) -> YouTubeMaintenanceResult:
    """Create a sibling pointer for each due selected caption without touching discovery."""
    now = now or _utcnow()
    result = YouTubeMaintenanceResult()
    if adapter.transcript_mode != "unofficial_captions":
        return result
    for state_id, video_id in store.due_youtube_transcripts(adapter.playlist_id, now):
        try:
            track = _select_track(
                provider.list_tracks(video_id),
                adapter.transcript_languages,
                adapter.prefer_manual_transcript,
            )
            if track is None:
                raise TranscriptNotFoundError("not_found")
        except TranscriptNotFoundError:
            store.record_youtube_transcript_failure(
                state_id,
                "not_found",
                "transcript_not_found",
                now,
                retry_limit=retry_limit,
                recheck_days=recheck_days,
            )
            result.transcript_not_found += 1
        except TranscriptBlockedError as exc:
            store.record_youtube_transcript_failure(
                state_id,
                "blocked",
                str(exc) or "transcript_blocked",
                now,
                retry_limit=retry_limit,
                recheck_days=recheck_days,
            )
            result.transcript_blocked += 1
            result.warnings.append(f"youtube transcript blocked for {adapter.playlist_id}")
        except Exception:  # noqa: BLE001 - provider boundary
            status = store.record_youtube_transcript_failure(
                state_id,
                "retry",
                "transcript_transient",
                now,
                retry_limit=retry_limit,
                recheck_days=recheck_days,
            )
            if status == "blocked":
                result.transcript_blocked += 1
            else:
                result.transcript_retries += 1
        else:
            result.transcript_created += store.save_youtube_transcript(
                state_id, track, provider.name, provider.version, now
            )
    return result


def _select_track(
    tracks: Iterable[TranscriptTrack], languages: list[str], prefer_manual: bool
) -> TranscriptTrack | None:
    available = list(tracks)
    for language in languages:
        matches = [
            track for track in available if track.language == language and track.text.strip()
        ]
        if matches:
            if prefer_manual:
                return next((track for track in matches if track.kind == "manual"), matches[0])
            return matches[0]
    return None
