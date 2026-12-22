from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import Session

from rumen.adapters.base import RawItem, SourceChange
from rumen.ingest import run_ingestion
from rumen.models import Base, FeedItem, FeedRun


class _Changes:
    def __init__(self, changes):
        self.changes = changes

    def source_name(self):
        return "paperpile:personal"

    def fetch_changes(self, since):
        return [change for change in self.changes if since is None or change.occurred_at > since]


def _change(op: str, at: datetime, revision: str, title: str = "Paper") -> SourceChange:
    item = (
        None
        if op == "tombstone"
        else RawItem("paperpile:personal", "work", "paperpile://personal/work", title, at)
    )
    return SourceChange(op, "work", at, revision, item)


@pytest.fixture
def change_session():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        yield session


def test_changes_when_upsert_edit_tombstone_restore_then_converges_on_one_active_projection(
    change_session,
) -> None:
    start = datetime(2026, 9, 1, tzinfo=UTC)
    adapter = _Changes(
        [
            _change("upsert", start, "one"),
            _change("upsert", start + timedelta(seconds=1), "two", "Edited"),
            _change("tombstone", start + timedelta(seconds=2), "two"),
            _change("upsert", start + timedelta(seconds=3), "three", "Restored"),
        ]
    )
    run = run_ingestion(change_session, adapter)
    row = change_session.scalar(select(FeedItem))
    assert run.status == "completed"
    assert (
        row.title == "Restored"
        and row.source_deleted_at is None
        and row.source_revision_digest == "three"
    )
    assert change_session.query(FeedItem).count() == 1


def test_given_interrupted_source_batch_when_restarted_then_last_complete_cursor_is_used(
    change_session,
) -> None:
    start = datetime(2026, 9, 1, tzinfo=UTC)
    first, second = start + timedelta(seconds=1), start + timedelta(seconds=2)
    run_ingestion(change_session, _Changes([_change("upsert", start, "one")]))
    changes = [
        _change("upsert", first, "two", "Edited"),
        _change("tombstone", second, "two"),
    ]
    committed = interrupted = False
    engine = change_session.get_bind()

    def interrupt_next_db_operation(*_args):
        nonlocal interrupted
        if committed and not interrupted:
            interrupted = True
            raise RuntimeError("interrupted after first commit")

    def record_commit(_conn):
        nonlocal committed
        committed = True

    event.listen(engine, "commit", record_commit)
    event.listen(engine, "before_cursor_execute", interrupt_next_db_operation)
    try:
        failed = run_ingestion(change_session, _Changes(changes), commit_batch_size=1)
    finally:
        event.remove(engine, "before_cursor_execute", interrupt_next_db_operation)
        event.remove(engine, "commit", record_commit)
    assert failed.status == "failed"
    assert failed.error_message == "interrupted after first commit"
    assert failed.high_water_mark is None

    with Session(engine) as restarted:
        partial = restarted.scalar(select(FeedItem))
        assert partial.title == "Edited"
        assert partial.source_deleted_at is None
        completed_watermarks = restarted.scalars(
            select(FeedRun.high_water_mark).where(FeedRun.status == "completed")
        ).all()
        assert completed_watermarks == [start.isoformat()]

        seen = []

        class RecordingChanges(_Changes):
            def fetch_changes(self, since):
                seen.append(since)
                return super().fetch_changes(since)

        run = run_ingestion(restarted, RecordingChanges(changes), commit_batch_size=1)
        assert seen == [start]
        assert run.status == "completed"
        assert run.high_water_mark == second.isoformat()
        assert restarted.scalar(select(FeedItem)).id == partial.id
        assert partial.status == "deleted"
