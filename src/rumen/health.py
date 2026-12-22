"""Per-source freshness verdict for the scheduled pull.

A source is stale when its newest completed run is older than the allowed age, or it
has run recently but never completed. Sources with no run inside the lookback window are
retired and not reported.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy.orm import Session

from rumen.storage import CurationStore, SqlAlchemyCurationStore

DEFAULT_MAX_AGE_HOURS = 36.0
DEFAULT_LOOKBACK_DAYS = 30


@dataclass(frozen=True)
class SourceHealth:
    source: str
    last_ok: datetime | None
    age_hours: float | None
    last_status: str
    stale: bool


@dataclass(frozen=True)
class HealthReport:
    sources: list[SourceHealth]
    digest_generated_at: datetime | None
    digest_age_hours: float | None
    digest_stale: bool

    @property
    def healthy(self) -> bool:
        return not self.digest_stale and not any(s.stale for s in self.sources)


def _aware(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def check_health(
    session: Session | CurationStore,
    *,
    max_age_hours: float = DEFAULT_MAX_AGE_HOURS,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    digest_max_age_hours: float | None = None,
    now: datetime | None = None,
) -> HealthReport:
    now = now or datetime.now(UTC)
    store = SqlAlchemyCurationStore(session) if isinstance(session, Session) else session
    snapshot = store.feed_health_snapshot(now - timedelta(days=lookback_days))
    sources: list[SourceHealth] = []
    for source in snapshot.sources:
        last_ok = _aware(source.last_ok) if source.last_ok else None
        age = (now - last_ok).total_seconds() / 3600 if last_ok else None
        sources.append(
            SourceHealth(
                source=source.source,
                last_ok=last_ok,
                age_hours=age,
                last_status=source.last_status or "unknown",
                stale=age is None or age > max_age_hours,
            )
        )
    digest_raw = snapshot.digest_generated_at
    digest_at = _aware(digest_raw) if digest_raw else None
    digest_age = (now - digest_at).total_seconds() / 3600 if digest_at else None
    digest_stale = digest_max_age_hours is not None and (
        digest_age is None or digest_age > digest_max_age_hours
    )
    return HealthReport(sources, digest_at, digest_age, digest_stale)
