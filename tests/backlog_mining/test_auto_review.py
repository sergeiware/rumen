from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import sys
from contextlib import suppress
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from rumen.backlog_mining.repository import CandidateRepository
from rumen.cli import main
from rumen.config import load_config
from rumen.db.migrate import upgrade_to_head
from rumen.models import BacklogCandidate
from tests.backlog_mining.test_promotion import fake_bd as fake_bd
from tests.backlog_mining.test_promotion import held_release as held_release
from tests.backlog_mining.test_promotion import release_cli as release_cli


def _config(directory, *judge_commands, **overrides):
    path = directory / "review.json"
    path.write_text(
        json.dumps(
            {
                "classifier_escalation_alarm_threshold": 0.25,
                "actionability_llm_commands": [
                    [sys.executable, "-c", command] for command in judge_commands
                ],
                **overrides,
            }
        )
    )
    return path


def _judge(score, *, value=1, risk=1, job_size=1):
    return (
        "import json, sys; json.load(sys.stdin); print("
        + repr(
            json.dumps(
                {
                    "score": score,
                    "rationale": "Evidence supports the score",
                    "wsjf": {
                        "value": value,
                        "time_criticality": 1,
                        "risk_reduction": risk,
                        "job_size": job_size,
                    },
                }
            )
        )
        + ")"
    )


def _draft(engine, *, store_path=None):
    upgrade_to_head(engine)
    with Session(engine) as session:
        candidate = CandidateRepository(session).create_candidate(
            fingerprint="auto-review-candidate",
            source_snapshot={"source_claims": [{"url": "https://example.test/source"}]},
            content_snapshot={"title": "Evaluate the source"},
            assessment={},
            configuration_snapshot={"task_store": "beads", "task_store_path": store_path},
        )
        candidate_id = candidate.id
        session.commit()
    return candidate_id


def _review(config, capsys):
    assert main(["backlog", "auto-review", "--config", str(config)]) == 0
    return json.loads(capsys.readouterr().out)


def _show(candidate_id, capsys):
    assert main(["backlog", "show", str(candidate_id)]) == 0
    return json.loads(capsys.readouterr().out)


@pytest.mark.parametrize(
    ("score", "state", "action"),
    [(75, "accepted", "accept"), (35, "deferred", "defer"), (55, "draft", None)],
)
def test_given_configured_thresholds_when_reviewed_then_records_only_decisive_scores(
    sqlite_engine, tmp_path, capsys, score, state, action
):
    candidate_id = _draft(sqlite_engine)
    config = _config(
        tmp_path, _judge(score), backlog_auto_accept_score=75, backlog_auto_defer_score=35
    )
    _review(config, capsys)
    candidate = _show(candidate_id, capsys)
    assert candidate["candidate"]["state"] == state
    history = candidate["disposition_history"]
    if action is None:
        assert history == []
    else:
        (entry,) = history
        assert (entry["action"], entry["actor"], entry["rationale"]) == (
            action,
            "rumen-auto-review",
            "Evidence supports the score",
        )


@pytest.mark.parametrize("judge", ['print(\'{"outcome":"abstain"}\')', "raise SystemExit(9)"])
def test_given_judge_abstention_or_error_when_reviewed_then_draft_stays_unreviewed(
    sqlite_engine, tmp_path, capsys, judge
):
    candidate_id = _draft(sqlite_engine)
    _review(_config(tmp_path, judge), capsys)
    candidate = _show(candidate_id, capsys)
    assert candidate["candidate"]["state"] == "draft"
    assert candidate["disposition_history"] == []


def test_given_fallback_accepts_when_reviewed_again_then_disposition_is_unchanged(
    sqlite_engine, tmp_path, capsys
):
    candidate_id = _draft(sqlite_engine)
    config = _config(tmp_path, "raise SystemExit(9)", _judge(70))
    _review(config, capsys)
    initial = _show(candidate_id, capsys)
    assert initial["candidate"]["state"] == "accepted"
    _review(_config(tmp_path, _judge(40)), capsys)
    assert _show(candidate_id, capsys) == initial


def test_given_auto_accepted_draft_when_released_then_flip_uses_capped_wsjf(
    held_release, session, capsys
):
    command, state, _, _, candidate_id = held_release
    candidate = session.get(BacklogCandidate, candidate_id)
    candidate.state = "draft"
    candidate.configuration_snapshot = {
        **candidate.configuration_snapshot,
        "task_store_path": str(state.parent),
    }
    session.commit()
    config = _config(
        state.parent,
        _judge(100, value=10, risk=10),
        backlog_task_store_paths={"target": "."},
    )
    result = _review(config, capsys)
    assert result["release_targets"] == [str(state.parent)]
    assert main(command) == 0
    assert [row["action"] for row in json.loads(capsys.readouterr().out)] == ["flip"]
    assert json.loads(state.read_text())["tasks"]["TASK-1"]["priority"] == 2


def test_given_equal_thresholds_when_reviewed_then_config_error_names_both_keys(tmp_path, capsys):
    config = _config(tmp_path, backlog_auto_accept_score=40, backlog_auto_defer_score=40)
    assert main(["backlog", "auto-review", "--config", str(config)]) == 78
    error = capsys.readouterr().err
    assert "backlog_auto_accept_score" in error
    assert "backlog_auto_defer_score" in error


def test_given_omitted_rank_limit_when_loading_config_then_default_is_sixty(tmp_path):
    """Pin the config loader’s default without seeding a ranked mining corpus."""
    assert load_config(_config(tmp_path)).backlog_max_rank_position == 60


def test_given_configured_stores_when_ops_runs_then_only_accepted_targets_are_released(
    fake_bd, sqlite_engine, tmp_path, monkeypatch
):
    root = Path(__file__).resolve().parents[2]
    ops_script = root / "scripts" / "ops" / "backlog_review_run.sh"
    if not ops_script.exists():
        pytest.skip("private ops script not included in public export")
    _, state, _ = fake_bd
    target = tmp_path / "store with spaces"
    other = tmp_path / "unused"
    other.mkdir()
    candidate_id = _draft(sqlite_engine, store_path=str(target))
    config = _config(
        tmp_path,
        _judge(70),
        database={"dsn": str(sqlite_engine.url)},
        backlog_task_store_paths={"target": target.name, "unused": other.name},
    )
    uv = tmp_path / "uv"
    uv.write_text('#!/bin/bash\nshift\nexec "$@"\n')
    rumen = tmp_path / "rumen"
    rumen.write_text(f'#!/bin/bash\nexec {shlex.quote(sys.executable)} -m rumen.cli "$@"\n')
    for executable in (uv, rumen):
        executable.chmod(0o755)
    (target / ".beads").mkdir(parents=True)
    monkeypatch.setenv("PYTHONPATH", str(root / "src"))
    monkeypatch.setenv(
        "PATH", os.pathsep.join(map(str, (tmp_path, Path(sys.executable).parent, "/usr/bin")))
    )
    for directory, name in ((target, "target"), (other, "unused")):
        (directory / ".beads").mkdir(exist_ok=True)
        (directory / ".beads/metadata.json").write_text(json.dumps({"dolt_database": name}))
    (tmp_path / "config").mkdir()
    (tmp_path / "config/backlog_routes.toml").write_text(
        'domain="fixture"\nexclude=[]\n[stores]\ntarget="target"\nunused="unused"\n[routes]\n'
    )
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("RUMEN_ROOT", str(tmp_path))
    monkeypatch.setenv("RUMEN_CONFIG", str(config))
    monkeypatch.delenv("RUMEN_DB_DSN", raising=False)
    monkeypatch.delenv("RUMEN_DB_SCHEMA", raising=False)

    def run_ops():
        command = [str(root / "scripts" / "ops" / "backlog_review_run.sh")]
        with subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        ) as process:
            try:
                stdout, stderr = process.communicate(timeout=30)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.communicate(timeout=2)
                except subprocess.TimeoutExpired:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    process.communicate()
                raise
            return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)

    result = run_ops()
    assert (result.returncode, result.stdout.splitlines()[-1]) == (
        0,
        "RUMEN_RUN_STATUS: backlog_review=0:ok",
    )
    (filed,) = json.loads(state.read_text())["tasks"].values()
    assert filed["external_ref"] == f"kc:{candidate_id}"

    monkeypatch.setenv("RUMEN_CONFIG", str(tmp_path / "missing.json"))
    result = run_ops()
    assert (result.returncode, result.stdout.strip()) == (
        78,
        "RUMEN_RUN_STATUS: backlog_review=78:config",
    )

    monkeypatch.setenv("RUMEN_CONFIG", str(config))
    monkeypatch.setenv("PROMOTION_FAIL_ONCE", "list")
    result = run_ops()
    assert (result.returncode, result.stdout.strip()) == (
        75,
        "RUMEN_RUN_STATUS: backlog_review=75:transient",
    )


def test_given_changed_source_when_judge_returns_then_old_score_cannot_release(
    sqlite_engine, tmp_path, monkeypatch, capsys
):
    from rumen.backlog_mining.judge import LlmActionabilityJudge

    candidate_id = _draft(sqlite_engine)
    original = LlmActionabilityJudge.score_draft

    def racing_score(self, evidence):
        with Session(sqlite_engine) as session:
            session.get(BacklogCandidate, candidate_id).source_snapshot = {}
            session.commit()
        return original(self, evidence)

    monkeypatch.setattr(LlmActionabilityJudge, "score_draft", racing_score)
    result = _review(_config(tmp_path, _judge(95)), capsys)
    assert result["pending"][0]["reason"] == "stale"
    assert result["accepted"] == 0
    assert _show(candidate_id, capsys)["disposition_history"] == []


def test_given_borderline_when_review_repeats_then_receipt_is_stable_and_minimal(
    sqlite_engine, tmp_path, capsys
):
    candidate_id = _draft(sqlite_engine)
    config = _config(tmp_path, _judge(55))
    (case,) = _review(config, capsys)["pending"]
    assert _review(config, capsys)["pending"] == [case]
    assert set(case) == {"candidate_id", "revision", "reason", "rubric"}
    assert case["candidate_id"] == candidate_id
    assert case["reason"] == "borderline"
    assert len(case["revision"]) == 64
    assert "https" not in json.dumps(case)


def test_given_require_human_approval_false_when_auto_review_runs_then_releases_automatically(
    sqlite_engine, tmp_path, fake_bd, monkeypatch, capsys
):
    bd_bin, state, _ = fake_bd
    store_dir = tmp_path / "target_store"
    (store_dir / ".beads").mkdir(parents=True)
    (store_dir / ".beads/metadata.json").write_text(json.dumps({"dolt_database": "target"}))
    monkeypatch.setenv(
        "PATH", os.pathsep.join((str(Path(bd_bin).parent), os.environ.get("PATH", "")))
    )
    candidate_id = _draft(sqlite_engine, store_path=str(store_dir))
    config = _config(
        tmp_path,
        _judge(95),
        backlog_task_store_paths={"example": str(store_dir)},
        backlog_require_human_approval=False,
    )
    payload = _review(config, capsys)
    assert payload["accepted"] == 1
    assert str(store_dir) in payload["auto_released"]
    (filed,) = json.loads(state.read_text())["tasks"].values()
    assert filed["external_ref"] == f"kc:{candidate_id}"


def test_given_non_boolean_require_human_approval_when_auto_review_runs_then_exits_config(
    tmp_path, capsys
):
    config = _config(tmp_path, _judge(95), backlog_require_human_approval="no")
    assert main(["backlog", "auto-review", "--config", str(config)]) == os.EX_CONFIG
    assert "invalid backlog auto-review configuration" in capsys.readouterr().err
