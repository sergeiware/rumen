"""T-09: rumen CLI surface — views, digest, unknown-view failure path."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from unittest.mock import Mock

import pytest

from rumen.cli import run
from rumen.config import load_config
from rumen.models import Digest, FeedItem, FeedView, SourceMaintenanceRun

_NOW = datetime(2026, 7, 10, tzinfo=UTC)


@pytest.fixture
def host_pinned_config(tmp_path):
    bookmarks = tmp_path / "Bookmarks"
    bookmarks.write_text(json.dumps({"roots": {}}))
    config = tmp_path / "rumen.json"
    config.write_text(
        json.dumps(
            {
                "classifier_escalation_alarm_threshold": 0.25,
                "sources": [
                    {
                        "type": "chrome_bookmarks",
                        "bookmarks_path": str(bookmarks),
                        "profile": "Default",
                    },
                    {"type": "hf_daily_papers", "host": "old-host"},
                ],
            }
        )
    )
    return config


@pytest.mark.parametrize("ai_host", ["new-host", None, "", "OLD-HOST", "old-host"])
def test_given_host_pinned_source_when_loading_config_then_reports_only_mismatches(
    host_pinned_config, monkeypatch, caplog, ai_host
):
    if ai_host is None:
        monkeypatch.delenv("AI_HOST", raising=False)
    else:
        monkeypatch.setenv("AI_HOST", ai_host)

    with caplog.at_level(logging.WARNING, logger="rumen.config"):
        config = load_config(host_pinned_config)

    skipped = ai_host != "old-host"
    assert [adapter.source_name() for adapter in config.adapters] == (
        ["chrome_bookmarks:Default"] if skipped else ["chrome_bookmarks:Default", "hf_daily"]
    )
    assert config.skipped_for_host == (
        [{"type": "hf_daily_papers", "host": "old-host"}] if skipped else []
    )
    records = [record for record in caplog.records if record.name == "rumen.config"]
    assert len(records) == int(skipped)
    if skipped:
        assert records[0].levelno == logging.WARNING
        assert "hf_daily_papers" in records[0].getMessage()
        assert "old-host" in records[0].getMessage()
        assert repr(ai_host or None) in records[0].getMessage()


@pytest.mark.parametrize("ai_host", ["new-host", None, ""])
@pytest.mark.parametrize("entrypoint", ["run", "main"])
def test_given_host_mismatch_when_running_then_json_and_one_warning_report_skip(
    session, host_pinned_config, monkeypatch, caplog, capsys, ai_host, entrypoint
):
    from rumen.cli import main

    if ai_host is None:
        monkeypatch.delenv("AI_HOST", raising=False)
    else:
        monkeypatch.setenv("AI_HOST", ai_host)
    argv = ["run", "--config", str(host_pinned_config)]

    with caplog.at_level(logging.WARNING, logger="rumen.config"):
        code = run(argv, session) if entrypoint == "run" else main(argv)

    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["ok"] is True
    assert payload["ingested"] == {"chrome_bookmarks:Default": 0}
    assert payload["skipped_for_host"] == [{"type": "hf_daily_papers", "host": "old-host"}]
    records = [record for record in caplog.records if record.name == "rumen.config"]
    assert len(records) == 1
    assert records[0].levelno == logging.WARNING


@pytest.fixture
def offline_run_config(tmp_path, monkeypatch):
    token_env = "RUMEN_TEST_MISSING_GITHUB_TOKEN"
    monkeypatch.delenv(token_env, raising=False)
    bookmarks = tmp_path / "Bookmarks"
    config = tmp_path / "rumen.json"
    config.write_text(
        json.dumps(
            {
                "classifier_escalation_alarm_threshold": 0.25,
                "sources": [
                    {
                        "type": "github_stars_list",
                        "token_env": token_env,
                        "list_name": "Offline",
                    },
                    {
                        "type": "chrome_bookmarks",
                        "bookmarks_path": str(bookmarks),
                        "profile": "Default",
                    },
                ],
            }
        )
    )
    return config, bookmarks


def test_given_one_failed_source_when_running_then_exits_zero_and_reports_failure(
    session, offline_run_config, capsys
) -> None:
    config, bookmarks = offline_run_config
    bookmarks.write_text(
        json.dumps(
            {
                "roots": {
                    "bookmark_bar": {
                        "children": [
                            {
                                "type": "url",
                                "guid": "11111111-1111-4111-8111-111111111111",
                                "name": "Example",
                                "url": "https://example.test/",
                                "date_added": "13420000000000000",
                            }
                        ]
                    }
                }
            }
        )
    )
    failed_source = "github_stars_list:Offline"
    healthy_source = "chrome_bookmarks:Default"

    assert run(["run", "--config", str(config)], session) == 0
    output = capsys.readouterr()
    summary = json.loads(output.out)
    assert summary["ok"] is True
    assert summary["ingested"][healthy_source] == 1
    assert summary["failed_sources"] == [failed_source]
    assert "warning:" in output.err and failed_source in output.err

    assert run(["feed", "health", "--json"], session) == 1
    health = json.loads(capsys.readouterr().out)
    assert {source["source"]: source["last_status"] for source in health["sources"]} == {
        failed_source: "failed",
        healthy_source: "completed",
    }


def test_given_all_sources_failed_when_running_then_exits_nonzero_and_reports_failures(
    session, offline_run_config, capsys
) -> None:
    config, _ = offline_run_config

    assert run(["run", "--config", str(config)], session) == 1
    output = capsys.readouterr()
    summary = json.loads(output.out)
    assert summary["ok"] is False
    assert summary["failed_sources"] == ["github_stars_list:Offline", "chrome_bookmarks:Default"]
    assert "warning:" in output.err
    assert all(source in output.err for source in summary["failed_sources"])


def _seed(session) -> None:
    session.add(FeedView(name="AI/ML", filter_json={"category": ["tool", "paper"]}))
    for sid, cat in [("t1", "tool"), ("pol1", "politics")]:
        session.add(
            FeedItem(
                source="s",
                source_id=sid,
                url=f"u/{sid}",
                title=sid,
                category=cat,
                published_at=_NOW,
            )
        )
    session.commit()


def test_cli_items_view_filters(session, capsys) -> None:
    _seed(session)
    code = run(["feed", "items", "--view", "AI/ML"], session)
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert {i["category"] for i in out} == {"tool"}


def test_cli_items_ad_hoc_category(session, capsys) -> None:
    _seed(session)
    code = run(["feed", "items", "--category", "politics"], session)
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert {i["category"] for i in out} == {"politics"}


def test_cli_unknown_view_exits_nonzero_with_message(session, capsys) -> None:
    _seed(session)
    code = run(["feed", "items", "--view", "nope"], session)
    assert code == 1
    assert "no such view" in capsys.readouterr().err


def test_cli_digest_outputs_latest(session, capsys) -> None:
    session.add(
        Digest(
            period_start=_NOW,
            period_end=_NOW,
            content_json={"active_tool_updates": []},
            content_markdown="# d",
        )
    )
    session.commit()
    code = run(["feed", "digest"], session)
    assert code == 0
    assert "active_tool_updates" in capsys.readouterr().out


def test_cli_digest_missing_exits_nonzero(session, capsys) -> None:
    code = run(["feed", "digest"], session)
    assert code == 1


def test_cli_run_with_digest_flag_is_end_to_end(session, capsys, tmp_path) -> None:
    cfg = tmp_path / "rumen.json"
    cfg.write_text(
        json.dumps(
            {
                "sources": [],
                "classifier_escalation_alarm_threshold": 0.25,
                "llm_command": [
                    "python3",
                    "-c",
                    (
                        "import sys; sys.stdin.read(); "
                        'print(\'{"active_tool_updates":[],"immediate_techniques":[],'
                        '"horizon_developments":[]}\')'
                    ),
                ],
            }
        )
    )
    code = run(["run", "--config", str(cfg), "--digest"], session)
    assert code == 0
    assert json.loads(capsys.readouterr().out.splitlines()[0])["skipped_for_host"] == []
    assert session.query(Digest).count() == 1


def test_cli_run_digest_flag_without_llm_produces_extractive_digest(session, tmp_path) -> None:
    cfg = tmp_path / "rumen.json"
    cfg.write_text(json.dumps({"sources": [], "classifier_escalation_alarm_threshold": 0.25}))
    code = run(["run", "--config", str(cfg), "--digest"], session)
    assert code == 0
    assert session.query(Digest).count() == 1


def test_cli_digest_without_llm_produces_extractive_digest(session, tmp_path) -> None:
    cfg = tmp_path / "rumen.json"
    cfg.write_text(json.dumps({"sources": [], "classifier_escalation_alarm_threshold": 0.25}))
    code = run(["digest", "--config", str(cfg)], session)
    assert code == 0
    assert session.query(Digest).count() == 1


def test_cli_reddit_purge_without_confirmation_has_no_mutation(session, capsys) -> None:
    session.add(
        FeedItem(
            source="reddit:ai",
            source_id="t3_one",
            url="https://example.test",
            title="title",
            published_at=_NOW,
        )
    )
    session.commit()
    assert run(["reddit", "purge", "--profile", "ai"], session) == 1
    assert "requires --confirm" in capsys.readouterr().err
    assert session.query(FeedItem).filter_by(source="reddit:ai").count() == 1


def test_cli_feed_status_shows_content_free_maintenance_counts(session, capsys) -> None:
    session.add(
        SourceMaintenanceRun(
            source="reddit:ai",
            started_at=_NOW,
            completed_at=_NOW,
            status="completed",
            items_checked=4,
            items_purged=1,
            reason_counts={"removed": 1},
        )
    )
    session.commit()
    assert run(["feed", "status"], session) == 0
    assert "maintenance=completed\tchecked=4\tpurged=1" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("argv", "exit_code"),
    [
        (["--help"], 0),
        (["feed", "--help"], 0),
        (["feed", "items", "--help"], 0),
        ([], 2),
        (["unknown"], 2),
        (["feed", "items", "--limit", "invalid"], 2),
        (["run", "--config"], 2),
        (["--version"], 2),
    ],
)
def test_given_no_database_when_main_parses_help_or_invalid_arguments_then_storage_is_untouched(
    monkeypatch, capsys, argv, exit_code
) -> None:
    from rumen.cli import main

    monkeypatch.delenv("RUMEN_DB_DSN", raising=False)
    monkeypatch.setenv("RUMEN_CONFIG", "missing-config.json")
    storage = Mock(side_effect=AssertionError("storage must not open"))
    engine = Mock(side_effect=AssertionError("engine must not be created"))
    migration = Mock(side_effect=AssertionError("migrations must not run"))
    monkeypatch.setattr("rumen.storage.open_storage", storage)
    monkeypatch.setattr("rumen.db.engine.create_engine", engine)
    monkeypatch.setattr("rumen.db.migrate.upgrade_to_head", migration)
    with pytest.raises(SystemExit) as raised:
        main(argv)
    assert raised.value.code == exit_code
    output = capsys.readouterr()
    assert "usage:" in (output.out if exit_code == 0 else output.err)
    storage.assert_not_called()
    engine.assert_not_called()
    migration.assert_not_called()
