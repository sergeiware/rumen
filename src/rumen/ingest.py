"""Ingestion orchestration — high-water-mark bookkeeping over source adapters (T-03).

``run_ingestion`` computes the incremental ``since`` from the last *completed* run for
the source, persists new ``RawItem``s into ``feed_items`` (deduped on ``(source, source_id)``),
and records a ``feed_runs`` row. Adapter failures are isolated: a raising adapter records a
``failed`` run (with ``error_message``) and does **not** advance the high-water mark, so the
next run retries from the last good cursor and a scheduler retry never double-ingests.
"""

from __future__ import annotations

import urllib.error
from datetime import UTC, datetime
from math import isfinite

from sqlalchemy.orm import Session

from rumen.adapters.base import (
    ChangeSourceAdapter,
    FetchResult,
    RawItem,
    SourceAdapter,
    StatefulFetchError,
    StatefulSourceAdapter,
)
from rumen.models import FeedRun
from rumen.storage import IngestOperations, IngestRun, SqlAlchemyCurationStore

FAILURE_CLASS_TRANSIENT = "transient"
FAILURE_CLASS_CREDENTIAL = "credential"


def _utcnow() -> datetime:
    return datetime.now(UTC)


def classify_failure(exc: BaseException) -> str | None:
    """Name a failure's class from its cause chain, or ``None`` when it is not recognised.

    ``credential``: the source answered HTTP 401 or 403, so a retry cannot succeed until
    the credential is replaced. ``transient``: a timeout, a refused or dropped connection,
    an unreachable host, or an HTTP 429 or 5xx, which a later delivery can clear. Anything
    else (a missing file, a malformed response, a bug) is permanent and stays unclassified.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, urllib.error.HTTPError):
            if current.code in (401, 403):
                return FAILURE_CLASS_CREDENTIAL
            if current.code == 429 or current.code >= 500:
                return FAILURE_CLASS_TRANSIENT
            return None
        if isinstance(current, (urllib.error.URLError, TimeoutError, ConnectionError)):
            return FAILURE_CLASS_TRANSIENT
        current = current.__cause__ or current.__context__
    return None


def last_high_water_mark(session: Session, source: str) -> datetime | None:
    """Return the ``high_water_mark`` of the most recent *completed* run for ``source``.

    Failed/running runs are ignored so a failure never advances (or regresses) the cursor.
    """
    hwm, _ = last_completed_context(session, source)
    return hwm


def last_completed_context(session: Session, source: str) -> tuple[datetime | None, dict | None]:
    """Return the latest completed high-water mark and copied opaque source state."""
    return SqlAlchemyCurationStore(session).last_completed_context(source)


def _is_bounded_json(value: object, *, depth: int = 0) -> bool:
    """Reject non-JSON and unbounded adapter payloads before database persistence."""
    if depth > 8:
        return False
    if value is None or isinstance(value, (bool, int)):
        return True
    if isinstance(value, float):
        return isfinite(value)
    if isinstance(value, str):
        return len(value) <= 4096
    if isinstance(value, list):
        return len(value) <= 100 and all(_is_bounded_json(item, depth=depth + 1) for item in value)
    if isinstance(value, dict):
        return len(value) <= 100 and all(
            isinstance(key, str) and len(key) <= 128 and _is_bounded_json(item, depth=depth + 1)
            for key, item in value.items()
        )
    return False


def _validate_fetch_result(result: object) -> FetchResult:
    if not isinstance(result, FetchResult):
        raise TypeError("stateful adapter must return FetchResult")
    if not isinstance(result.items, list) or not all(
        isinstance(item, RawItem) for item in result.items
    ):
        raise TypeError("stateful adapter FetchResult.items must be a list of RawItem")
    if not isinstance(result.next_state, dict) or not _is_bounded_json(result.next_state):
        raise TypeError("stateful adapter FetchResult.next_state must be a bounded JSON object")
    if not isinstance(result.diagnostics, dict) or not _is_bounded_json(result.diagnostics):
        raise TypeError("stateful adapter FetchResult.diagnostics must be a bounded JSON object")
    if result.high_water_mark is not None and not isinstance(result.high_water_mark, datetime):
        raise TypeError("stateful adapter FetchResult.high_water_mark must be a datetime")
    if not isinstance(result.preserve_high_water_mark, bool):
        raise TypeError("stateful adapter FetchResult.preserve_high_water_mark must be a bool")
    return result


def run_ingestion(
    session: Session,
    adapter: SourceAdapter | ChangeSourceAdapter,
    *,
    since: datetime | None = None,
    commit_batch_size: int = 500,
) -> FeedRun:
    """Compatibility entry point that returns the caller's ORM run row."""
    store = SqlAlchemyCurationStore(session)
    if isinstance(adapter, ChangeSourceAdapter):
        ingest_changes(store, adapter, since=since, commit_batch_size=commit_batch_size)
    else:
        ingest_source(store, adapter, since=since, commit_batch_size=commit_batch_size)
    return store.legacy_ingest_run()


def ingest_source(
    store: IngestOperations,
    adapter: SourceAdapter,
    *,
    since: datetime | None = None,
    commit_batch_size: int = 500,
) -> IngestRun:
    """Fetch an append source and publish its cursor only after all batches succeed."""
    source = adapter.source_name()
    previous_state: dict | None = None
    if since is None:
        since, previous_state = store.last_completed_context(source)

    run = store.start_ingest_run(source, _utcnow())
    try:
        if isinstance(adapter, StatefulSourceAdapter):
            result = _validate_fetch_result(adapter.fetch_new_with_state(since, previous_state))
            items = result.items
        else:
            items = adapter.fetch_new(since)
            result = None
    except StatefulFetchError as exc:
        run.status = "failed"
        run.error_message = str(exc)
        run.diagnostics = exc.diagnostics if _is_bounded_json(exc.diagnostics) else None
        run.completed_at = _utcnow()
        store.finish_ingest_run(run, write_diagnostics=True)
        return run
    except Exception as exc:  # noqa: BLE001 — isolate adapter failures per Risk #1
        run.status = "failed"
        run.error_message = str(exc)
        failure_class = classify_failure(exc)
        if failure_class is not None:
            run.diagnostics = {"failure_class": failure_class}
        run.completed_at = _utcnow()
        store.finish_ingest_run(run)
        return run

    cursor = since
    offset = inserted = 0
    while offset < len(items):
        batch = store.append_ingest_batch(
            source, items, offset=offset, cursor=cursor, batch_size=commit_batch_size
        )
        offset, cursor = batch.next_offset, batch.cursor
        inserted += batch.inserted

    if result is not None and result.high_water_mark is not None:
        cursor = result.high_water_mark
    elif result is not None and result.preserve_high_water_mark:
        cursor = since
    run.items_fetched = len(items)
    run.items_passed_filter = inserted
    run.high_water_mark = cursor.isoformat() if cursor else None
    run.completed_at = _utcnow()
    warning = getattr(adapter, "last_staleness_warning", None)
    if warning:
        run.status = "failed"
        run.error_message = warning
    else:
        run.status = "completed"
        if result is not None:
            run.source_state = result.next_state
            run.diagnostics = result.diagnostics
    store.finish_ingest_run(run)
    return run


def ingest_changes(
    store: IngestOperations,
    adapter: ChangeSourceAdapter,
    *,
    since: datetime | None = None,
    commit_batch_size: int = 500,
) -> IngestRun:
    source = adapter.source_name()
    if since is None:
        since, _ = store.last_completed_context(source)
    run = store.start_ingest_run(source, _utcnow())
    try:
        return _run_changes(store, source, adapter, run, since, commit_batch_size)
    except StatefulFetchError as exc:
        run.error_message = str(exc)
        run.diagnostics = exc.diagnostics if _is_bounded_json(exc.diagnostics) else None
    except Exception as exc:  # noqa: BLE001 — isolate adapter failures per Risk #1
        run.error_message = str(exc)
        failure_class = classify_failure(exc)
        if failure_class is not None:
            run.diagnostics = {"failure_class": failure_class}
    run.status, run.completed_at, run.high_water_mark = "failed", _utcnow(), None
    store.finish_ingest_run(run, write_diagnostics=True)
    return run


def _run_changes(
    store: IngestOperations,
    source: str,
    adapter: ChangeSourceAdapter,
    run: IngestRun,
    since: datetime | None,
    commit_batch_size: int,
) -> IngestRun:
    """Apply an ordered mutable-source log; publish its cursor only at completion."""
    try:
        changes = adapter.fetch_changes(since)
        if changes != sorted(changes, key=lambda change: change.occurred_at):
            raise ValueError("change adapter returned non-monotonic changes")
        if since is not None and any(change.occurred_at <= since for change in changes):
            raise ValueError("change adapter returned a change at or before the cursor")
        offset = applied = 0
        while offset < len(changes):
            offset, applied = store.apply_source_changes(
                source, changes, offset=offset, applied=applied, batch_size=commit_batch_size
            )
        cursor = changes[-1].occurred_at if changes else since
        run.items_fetched, run.items_passed_filter = len(changes), applied
        run.high_water_mark = cursor.isoformat() if cursor else None
        run.completed_at, run.status = _utcnow(), "completed"
        store.finish_ingest_run(run)
    except Exception as exc:  # noqa: BLE001
        run.status, run.error_message, run.completed_at, run.high_water_mark = (
            "failed",
            str(exc),
            _utcnow(),
            None,
        )
        store.finish_ingest_run(run)
    return run
