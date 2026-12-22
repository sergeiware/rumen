"""`rumen feed health`: per-source freshness verdict usable as a scheduled staleness check."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

from rumen.cli import run
from rumen.models import Digest, FeedRun


def _run_row(source: str, status: str, age: timedelta) -> FeedRun:
    started = datetime.now(UTC) - age
    return FeedRun(source=source, started_at=started, completed_at=started, status=status)


def test_given_every_source_recently_succeeded_when_checking_health_then_exit_zero(
    session, capsys
) -> None:
    session.add_all(
        [
            _run_row("bookmarks", "completed", timedelta(hours=2)),
            _run_row("reddit:ai", "completed", timedelta(hours=5)),
        ]
    )
    session.commit()

    assert run(["feed", "health"], session) == 0

    out = capsys.readouterr().out
    assert "bookmarks\tok" in out
    assert "reddit:ai\tok" in out


def test_given_a_source_last_succeeded_too_long_ago_when_checking_health_then_exit_one(
    session, capsys
) -> None:
    session.add_all(
        [
            _run_row("bookmarks", "completed", timedelta(hours=2)),
            _run_row("hf_daily_papers", "completed", timedelta(hours=60)),
            _run_row("hf_daily_papers", "failed", timedelta(hours=1)),
        ]
    )
    session.commit()

    assert run(["feed", "health", "--max-age-hours", "36"], session) == 1

    out = capsys.readouterr().out
    assert "hf_daily_papers\tSTALE" in out
    assert "bookmarks\tok" in out


def test_given_a_source_that_never_succeeded_when_checking_health_then_it_is_stale(
    session, capsys
) -> None:
    session.add(_run_row("github_stars:x", "failed", timedelta(hours=1)))
    session.commit()

    assert run(["feed", "health"], session) == 1

    assert "github_stars:x\tSTALE\tlast_ok=never" in capsys.readouterr().out


def test_given_a_source_not_run_for_a_long_time_when_checking_health_then_it_is_not_reported(
    session, capsys
) -> None:
    session.add_all(
        [
            _run_row("bookmarks", "completed", timedelta(hours=2)),
            _run_row("retired_source", "completed", timedelta(days=90)),
        ]
    )
    session.commit()

    assert run(["feed", "health"], session) == 0

    assert "retired_source" not in capsys.readouterr().out


def test_given_json_when_checking_health_then_it_reports_each_source_and_the_verdict(
    session, capsys
) -> None:
    session.add(_run_row("bookmarks", "completed", timedelta(hours=2)))
    session.commit()

    assert run(["feed", "health", "--json"], session) == 0

    report = json.loads(capsys.readouterr().out)
    assert report["healthy"] is True
    assert report["sources"][0]["source"] == "bookmarks"
    assert report["sources"][0]["stale"] is False


def test_given_a_digest_age_limit_when_the_digest_is_old_then_health_fails(session, capsys) -> None:
    session.add(_run_row("bookmarks", "completed", timedelta(hours=2)))
    old = datetime.now(UTC) - timedelta(days=100)
    session.add(
        Digest(
            period_start=old,
            period_end=old,
            content_json={},
            content_markdown="x",
            generated_at=old,
        )
    )
    session.commit()

    assert run(["feed", "health"], session) == 0
    assert run(["feed", "health", "--digest-max-age-hours", "72"], session) == 1
    assert "digest\tSTALE" in capsys.readouterr().out
