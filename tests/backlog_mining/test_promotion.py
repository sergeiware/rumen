"""Promotion-executor decision-table and real-subprocess coverage."""

from __future__ import annotations

import inspect
import json
import shlex
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from rumen.backlog_mining.promotion import (
    PromotionError,
    PromotionExecutor,
    PromotionRequest,
    _canonical_bytes,
)
from rumen.backlog_mining.repository import (
    CandidateRepository,
    CandidateTaskLinkRepository,
    LifecycleConflictError,
)
from rumen.cli import _build_parser, main, run
from rumen.models import BacklogCandidatePromotion


def _candidate(session, *, fingerprint=None):
    candidate = CandidateRepository(session).create_candidate(
        fingerprint=fingerprint or f"promotion-{session.query(BacklogCandidatePromotion).count()}",
        source_snapshot={"source_claims": [{"url": "https://example.test/source"}]},
        content_snapshot={"title": "Promoted candidate"},
        assessment={"valid": True},
        configuration_snapshot={"task_store": "beads"},
    )
    candidate.state = "accepted"
    return candidate


def test_review_cli_when_promotion_is_requested_then_keeps_existing_disposition_arguments() -> None:
    args = _build_parser().parse_args(
        [
            "backlog",
            "review",
            "17",
            "--action",
            "accept",
            "--actor",
            "reviewer",
            "--rationale",
            "ready",
            "--promote-as",
            "related",
            "--existing-task",
            "beads:TASK-1",
        ]
    )
    assert (args.action, args.actor, args.rationale, args.promote_as, args.existing_task) == (
        "accept",
        "reviewer",
        "ready",
        "related",
        "beads:TASK-1",
    )


@pytest.fixture
def fake_bd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[str, Path, Path]:
    state = tmp_path / "store.json"
    log = tmp_path / "commands.jsonl"
    state.write_text(json.dumps({"next": 2, "tasks": {}}))
    executable = tmp_path / "bd"
    executable.write_text(
        """#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
state_path = Path(os.environ['PROMOTION_BD_STATE'])
log_path = Path(os.environ['PROMOTION_BD_LOG'])
args = sys.argv[1:]
if args[:1] == ['-C']: args = args[2:]
with log_path.open('a') as out: out.write(json.dumps(args) + '\\n')
state = json.loads(state_path.read_text())
tasks = state['tasks']
def value(name, default=None):
    try: return args[args.index(name) + 1]
    except ValueError: return default
def save(): state_path.write_text(json.dumps(state))
def emit(value): print(json.dumps(value))
verb = args[0]
if os.environ.get('PROMOTION_FAIL_ONCE') == verb and not state.get('_failed_once'):
    state['_failed_once'] = True; save(); raise SystemExit('injected failure')
if verb == 'list':
    status = value('--status')
    emit([task for task in tasks.values() if status is None or task['status'] == status])
elif verb == 'show':
    task = tasks[args[1]]
    mutation = os.environ.get('PROMOTION_MUTATE_AFTER_SHOW')
    if mutation and task.pop('_first_show', False):
        result = dict(task)
        if mutation == 'revision': task['revision'] = 'revision-8'
        elif mutation == 'released':
            task['revision'] = 'revision-8'
            task['status'] = 'open'
            task['labels'] = [label for label in task['labels'] if label != 'needs-human']
        else: task['description'] = 'human changed this field'
        save()
        emit([result])
    else: emit([task])
elif verb == 'create':
    task_id = f"TASK-{state['next']}"; state['next'] += 1
    task = {'id': task_id, 'title': value('--title'), 'description': value('--description'),
            'status': value('--status', 'open'), 'priority': int(value('--priority', '2')), 'parent': None,
            'external_ref': value('--external-ref'),
            'issue_type': value('--type', 'task'), 'labels': value('--labels', '').split(',') if value('--labels') else [],
            'metadata': json.loads(value('--metadata', '{}'))}
    tasks[task_id] = task; save(); print(task_id)
elif verb == 'update':
    if args[1] == '--help':
        print('      --if-status string   Require current status'); raise SystemExit(0)
    task = tasks[args[1]]
    if '--if-status' in args and task['status'] != value('--if-status'): raise SystemExit(13)
    if '--if-revision' in args and str(task['revision']) != value('--if-revision'): raise SystemExit(13)
    for option, field in (('--title', 'title'), ('--description', 'description'), ('--status', 'status'), ('--parent', 'parent')):
        if option in args: task[field] = value(option)
    if '--priority' in args: task['priority'] = int(value('--priority'))
    if '--remove-label' in args: task['labels'].remove(value('--remove-label'))
    if '--body-file' in args: task['description'] = Path(value('--body-file')).read_text()
    save(); print('updated')
elif verb == 'close':
    tasks[args[1]]['status'] = 'closed'; save(); print('closed')
elif verb == 'reopen':
    tasks[args[1]]['status'] = 'open'; save(); print('reopened')
elif verb == 'comments':
    if args[1] == 'add':
        assert args[2] in tasks
        if os.environ.get('PROMOTION_FAIL_AFTER_COMMENT') == 'before':
            raise SystemExit('injected failure before append')
        state.setdefault('comments', {}).setdefault(args[2], []).append({'text': args[3]})
        save()
        if os.environ.get('PROMOTION_FAIL_AFTER_COMMENT') == '1':
            raise SystemExit('injected failure after append')
        print('commented')
    else: emit(state.get('comments', {}).get(args[1], []))
else: raise SystemExit(f'unsupported {args}')
"""
    )
    executable.chmod(0o755)
    monkeypatch.setenv("PROMOTION_BD_STATE", str(state))
    monkeypatch.setenv("PROMOTION_BD_LOG", str(log))
    return str(executable), state, log


@pytest.mark.skipif(
    shutil.which("bd") is None,
    reason="bd (Beads CLI) is a private fleet dev tool, not present on public CI runners",
)
def test_given_real_bd_when_revision_is_replayed_then_guard_refuses_it(tmp_path: Path) -> None:
    """Keep the subprocess fixture aligned with the real Beads JSON contract."""
    store = tmp_path / "beads-store"
    store.mkdir()
    subprocess.run(
        ["bd", "init", "--prefix", "KCP", "--non-interactive", "--skip-agents", "--skip-hooks"],
        check=True,
        cwd=store,
        capture_output=True,
        text=True,
    )
    created = subprocess.run(
        ["bd", "create", "--title", "shape probe", "--external-ref", "shape-probe", "--silent"],
        check=True,
        cwd=store,
        capture_output=True,
        text=True,
    )
    task_id = created.stdout.strip()
    shown = json.loads(
        subprocess.run(
            ["bd", "show", task_id, "--json"],
            check=True,
            cwd=store,
            capture_output=True,
            text=True,
        ).stdout
    )
    listed = json.loads(
        subprocess.run(
            ["bd", "list", "--all", "--limit", "0", "--external-ref", "shape-probe", "--json"],
            check=True,
            cwd=store,
            capture_output=True,
            text=True,
        ).stdout
    )

    assert isinstance(shown, list) and len(shown) == 1 and shown[0]["id"] == task_id
    assert isinstance(listed, list) and len(listed) == 1 and listed[0]["id"] == task_id
    update = [
        "bd",
        "update",
        task_id,
        "--if-revision",
        str(shown[0]["revision"]),
        "--status",
        "deferred",
    ]
    subprocess.run(update, check=True, cwd=store, capture_output=True, text=True)
    stale = subprocess.run(update, check=False, cwd=store, capture_output=True, text=True)
    assert stale.returncode == 13


def _seed_task(state: Path, *, status: str = "open", parent: str | None = None) -> None:
    payload = json.loads(state.read_text())
    payload["tasks"]["TASK-1"] = {
        "id": "TASK-1",
        "title": "Existing",
        "description": "Existing body",
        "status": status,
        "priority": 2,
        "parent": parent,
        "external_ref": None,
        "issue_type": "task",
    }
    state.write_text(json.dumps(payload))


def _commands(log: Path) -> list[list[str]]:
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


@pytest.fixture
def release_cli(fake_bd, monkeypatch):
    _, state, log = fake_bd
    directory = state.parent
    (directory / ".beads").mkdir()
    monkeypatch.chdir(directory)
    monkeypatch.delenv("RUMEN_CONFIG", raising=False)
    monkeypatch.setenv("PATH", f"{directory}:{Path(sys.executable).parent}:/usr/bin:/bin")
    command = [
        "backlog",
        "release",
        "--store-directory",
        str(directory),
        "--actor",
        "reviewer@host",
        "--rationale",
        "Evidence is sufficient",
    ]
    return command, state, log


@pytest.fixture
def held_release(session, release_cli):
    command, state, log = release_cli
    candidate_id = _candidate(session).id
    CandidateTaskLinkRepository(session).upsert_link(
        candidate_id=candidate_id, task_store="beads", external_task_key="TASK-1"
    )
    session.commit()
    _seed_task(state, status="deferred", parent="TASK-7")
    before = json.loads(state.read_text())
    before["tasks"]["TASK-1"].update(
        external_ref=f"rumen-promotion:automatic-held:{candidate_id}:new",
        labels=["needs-human", "keep"],
        metadata={"requires_approval": True, "autonomous_eligible": False},
        revision="revision-7",
    )
    state.write_text(json.dumps(before))
    return command, state, log, before, candidate_id


def test_given_approved_held_task_when_released_then_one_guarded_update_and_attributed_comment(
    held_release, capsys
):
    command, state, log, before, candidate_id = held_release
    assert main([*command[:-4], "--dry-run"]) == 0
    assert [row["action"] for row in json.loads(capsys.readouterr().out)] == ["flip"]
    for missing in (command[:-2], [*command[:-4], *command[-2:]]):
        assert main(missing) == 1
        assert "--actor and --rationale" in capsys.readouterr().err
    assert json.loads(state.read_text()) == before

    assert main(command) == 0
    assert [row["action"] for row in json.loads(capsys.readouterr().out)] == ["flip"]
    updated = json.loads(state.read_text())
    assert updated["tasks"] == {
        "TASK-1": {**before["tasks"]["TASK-1"], "status": "open", "labels": ["keep"], "priority": 3}
    }
    (comment,) = updated["comments"]["TASK-1"]
    assert comment["text"].startswith(f"kc:{candidate_id}\n")
    assert "reviewer@host" in comment["text"]
    assert "Evidence is sufficient" in comment["text"]
    calls = _commands(log)
    update, append = [
        call
        for call in calls
        if call[0] == "create" or call[:2] in (["update", "TASK-1"], ["comments", "add"])
    ]
    assert calls[: calls.index(update)].count(["show", "TASK-1", "--json"]) == 2
    assert update[update.index("--if-revision") + 1] == "revision-7"
    assert append[2] == "TASK-1"


def test_given_changed_or_non_held_task_when_released_then_no_flip(
    held_release, monkeypatch, capsys
):
    command, state, log, before, _ = held_release
    before["tasks"]["TASK-1"]["_first_show"] = True
    state.write_text(json.dumps(before))
    monkeypatch.setenv("PROMOTION_MUTATE_AFTER_SHOW", "revision")

    assert main(command) == 0
    assert [row["action"] for row in json.loads(capsys.readouterr().out)] == ["skip"]
    del before["tasks"]["TASK-1"]["_first_show"]
    before["tasks"]["TASK-1"]["revision"] = "revision-8"
    assert json.loads(state.read_text()) == before
    calls = _commands(log)
    assert sum(call[:2] == ["update", "TASK-1"] for call in calls) == 1
    assert not any(call[:2] == ["comments", "add"] for call in calls)

    task = before["tasks"]["TASK-1"]
    for disqualifying_field in (
        {"status": "in_progress"},
        {"labels": ["keep"]},
        {"external_ref": "unrelated"},
    ):
        state.write_text(json.dumps({**before, "tasks": {"TASK-1": task | disqualifying_field}}))
        assert main([*command, "--dry-run"]) == 0
        assert [row["action"] for row in json.loads(capsys.readouterr().out)] == ["comment"]
    non_held = json.loads(state.read_text())
    assert main(command) == 0
    after = json.loads(state.read_text())
    assert after["tasks"] == non_held["tasks"]
    assert len(after["comments"]["TASK-1"]) == 1


def test_given_concurrent_release_when_revision_guard_loses_then_no_audit_comment_is_added(
    held_release, monkeypatch, capsys
):
    command, state, log, before, _ = held_release
    task = before["tasks"]["TASK-1"]
    state.write_text(json.dumps({**before, "tasks": {"TASK-1": task | {"_first_show": True}}}))
    monkeypatch.setenv("PROMOTION_MUTATE_AFTER_SHOW", "released")

    assert main(command) == 0
    assert [row["action"] for row in json.loads(capsys.readouterr().out)] == ["skip"]
    after = json.loads(state.read_text())
    assert after["tasks"]["TASK-1"] == task | {
        "status": "open",
        "labels": ["keep"],
        "revision": "revision-8",
    }
    assert "comments" not in after
    calls = _commands(log)
    (update,) = [call for call in calls if call[:2] == ["update", "TASK-1"]]
    assert update[update.index("--if-revision") + 1] == "revision-7"


def test_given_flip_precedes_interrupted_comment_when_retried_then_release_completes_once(
    held_release, monkeypatch, capsys
):
    command, state, log, _, _ = held_release
    with monkeypatch.context() as environment:
        environment.setenv("PROMOTION_FAIL_AFTER_COMMENT", "before")
        assert main(command) == 1
    interrupted = json.loads(state.read_text())
    assert interrupted["tasks"]["TASK-1"]["status"] == "open"
    assert "comments" not in interrupted

    assert main(command) == 0
    released = json.loads(state.read_text())
    assert len(released["comments"]["TASK-1"]) == 1
    assert sum(call[:2] == ["update", "TASK-1"] for call in _commands(log)) == 1
    capsys.readouterr()
    before = state.stat()
    assert main(command) == 0
    assert [row["action"] for row in json.loads(capsys.readouterr().out)] == ["skip"]
    assert json.loads(state.read_text()) == released
    after = state.stat()
    assert (before.st_ino, before.st_mtime_ns) == (after.st_ino, after.st_mtime_ns)


def test_given_mixed_drafts_when_released_twice_then_only_unfiled_approval_is_created(
    session, release_cli, capsys
):
    command, state, log = release_cli
    approved_id = _candidate(session).id
    draft = _candidate(session, fingerprint="pending-draft")
    draft.state = "draft"
    session.flush()
    draft_id = draft.id
    already_filed = _candidate(session, fingerprint="previously-filed")
    already_filed.state = "edited"
    session.flush()
    filed_id = already_filed.id
    session.commit()
    _seed_task(state)
    seed = json.loads(state.read_text())
    seed["tasks"]["TASK-1"]["external_ref"] = f"kc:{filed_id}"
    state.write_text(json.dumps(seed))

    assert main([*command, "--dry-run"]) == 0
    preview = {entry["candidate_id"]: entry for entry in json.loads(capsys.readouterr().out)}
    assert {key: entry["action"] for key, entry in preview.items()} == {
        approved_id: "create",
        filed_id: "skip",
    }
    assert draft_id not in preview
    assert state.read_text() == json.dumps(seed)

    assert main(command) == main(command) == 0
    tasks = json.loads(state.read_text())["tasks"]
    assert {task["external_ref"] for task in tasks.values()} == {
        f"kc:{approved_id}",
        f"kc:{filed_id}",
    }
    assert len(tasks) == 2
    assert [call[0] for call in _commands(log)].count("create") == 1
    created = next(task for task in tasks.values() if task["external_ref"] == f"kc:{approved_id}")
    assert created["priority"] == 3
    assert {"backlog-mined", "source:backlog-mining"} <= set(created["labels"])


def test_given_linked_approval_when_released_then_every_task_field_is_unchanged_and_one_comment_added(
    session, release_cli, monkeypatch, capsys
):
    command, state, log = release_cli
    candidate = _candidate(session)
    CandidateTaskLinkRepository(session).upsert_link(
        candidate_id=candidate.id, task_store="beads", external_task_key="TASK-1"
    )
    session.commit()
    _seed_task(state, status="in_progress", parent="TASK-7")
    before = json.loads(state.read_text())
    before["tasks"]["TASK-1"].update(
        labels=["keep"], metadata={"keep": True}, updated_at="unchanged"
    )
    before["comments"] = {"TASK-1": [{"text": "Existing comment"}]}
    state.write_text(json.dumps(before))

    assert main([*command, "--dry-run"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert [(entry["action"], entry["target"]) for entry in preview] == [
        ("comment", "beads:TASK-1")
    ]
    assert json.loads(state.read_text()) == before

    with monkeypatch.context() as environment:
        environment.setenv("PROMOTION_FAIL_AFTER_COMMENT", "1")
        assert main(command) == 1
    assert "retry rumen backlog release" in capsys.readouterr().err
    assert main(command) == main(command) == 0
    after = json.loads(state.read_text())
    assert after["tasks"] == before["tasks"]
    existing, added = after["comments"]["TASK-1"]
    assert existing == before["comments"]["TASK-1"][0]
    assert added["text"].startswith(f"kc:{candidate.id}\n")
    assert "Promoted candidate" in added["text"]
    assert "https://example.test/source" in added["text"]
    assert sum(call[:2] == ["comments", "add"] for call in _commands(log)) == 1


def test_given_target_changes_during_release_when_rechecked_then_no_comment_is_appended(
    session, release_cli, monkeypatch, capsys
):
    command, state, log = release_cli
    candidate_id = _candidate(session).id
    for key in ("TASK-1", "TASK-7"):
        CandidateTaskLinkRepository(session).upsert_link(
            candidate_id=candidate_id, task_store="beads", external_task_key=key
        )
    session.commit()
    _seed_task(state)
    before = json.loads(state.read_text())
    before["tasks"]["TASK-1"]["_first_show"] = True
    state.write_text(json.dumps(before))
    monkeypatch.setenv("PROMOTION_MUTATE_AFTER_SHOW", "1")

    assert main(command) == 1
    assert "multiple task links" in capsys.readouterr().err
    assert (
        main([*command, "--candidate", str(candidate_id), "--existing-task", "beads:TASK-1"]) == 1
    )
    assert "changed fields description" in capsys.readouterr().err
    assert (
        json.loads(state.read_text())["tasks"]["TASK-1"]["description"]
        == "human changed this field"
    )
    assert not any(call[:2] == ["comments", "add"] for call in _commands(log))


def test_given_unfiled_approval_when_released_twice_then_one_task_and_no_local_lock(
    session, release_cli
):
    command, state, log = release_cli
    _candidate(session)
    session.commit()
    assert main(command) == main(command) == 0
    assert not list((state.parent / ".beads").glob("*.lock"))
    assert len(json.loads(state.read_text())["tasks"]) == 1
    assert [call[0] for call in _commands(log)].count("create") == 1


def test_given_cli_new_promotion_when_reviewed_then_existing_output_and_defaults_are_preserved(
    session, fake_bd, monkeypatch, capsys
):
    _, state, _ = fake_bd
    monkeypatch.setenv("PATH", f"{state.parent}:{Path(sys.executable).parent}:/usr/bin:/bin")
    candidate_id = _candidate(session).id

    assert (
        run(
            [
                "backlog",
                "review",
                str(candidate_id),
                "--action",
                "accept",
                "--actor",
                "reviewer",
                "--rationale",
                "Ready",
                "--promote-as",
                "new",
                "--operation-id",
                "cli-review",
            ],
            session,
        )
        == 0
    )
    output = json.loads(capsys.readouterr().out)
    assert output["candidate_id"] == candidate_id
    assert output["promotion"] == {"operation_id": "cli-review", "state": "completed"}
    task = json.loads(state.read_text())["tasks"]["TASK-2"]
    assert (task["priority"], task["labels"]) == (2, [])


def _link(session, candidate, *, closure: str = "unknown") -> None:
    CandidateTaskLinkRepository(session).upsert_link(
        candidate_id=candidate.id,
        task_store="beads",
        external_task_key="TASK-1",
        closure_class=closure,
    )


def test_operation_lease_when_resumed_or_finished_then_serializes_and_clears(session) -> None:
    candidate = _candidate(session)
    repo = CandidateTaskLinkRepository(session)
    repo.begin_operation(
        operation_id="same",
        candidate_id=candidate.id,
        actor="reviewer",
        primitives=["new"],
        requested_payload={},
    )
    with pytest.raises(LifecycleConflictError, match="does not match"):
        repo.begin_operation(
            operation_id="same",
            candidate_id=candidate.id,
            actor="other",
            primitives=[],
            requested_payload={},
        )
    with pytest.raises(LifecycleConflictError, match="does not match"):
        repo.begin_operation(
            operation_id="same",
            candidate_id=candidate.id,
            actor="reviewer",
            primitives=["new"],
            requested_payload={"different": True},
        )
    with pytest.raises(LifecycleConflictError):
        repo.begin_operation(
            operation_id="other",
            candidate_id=candidate.id,
            actor="reviewer",
            primitives=[],
            requested_payload={},
        )
    assert repo.complete_operation("same").lease_expires_at is None
    failed = repo.begin_operation(
        operation_id="failed",
        candidate_id=candidate.id,
        actor="reviewer",
        primitives=[],
        requested_payload={},
    )
    assert repo.fail_operation("failed", error_payload={"error": "no"}).lease_expires_at is None
    assert failed.state == "failed"
    assert (
        repo.begin_operation(
            operation_id="failed",
            candidate_id=candidate.id,
            actor="reviewer",
            primitives=[],
            requested_payload={},
        ).state
        == "pending"
    )


def test_operation_lease_when_operation_id_belongs_to_another_candidate_then_rejects(
    session,
) -> None:
    first = _candidate(session)
    second = CandidateRepository(session).create_candidate(
        fingerprint="different-promotion-candidate",
        source_snapshot={"source_claims": [{"url": "https://example.test/other"}]},
        content_snapshot={"title": "Other candidate"},
        assessment={"valid": True},
        configuration_snapshot={"task_store": "beads"},
    )
    repo = CandidateTaskLinkRepository(session)
    repo.begin_operation(
        operation_id="candidate-bound",
        candidate_id=first.id,
        actor="reviewer",
        primitives=["new"],
        requested_payload={"primitive": "new"},
    )

    with pytest.raises(LifecycleConflictError, match="does not match"):
        repo.begin_operation(
            operation_id="candidate-bound",
            candidate_id=second.id,
            actor="reviewer",
            primitives=["new"],
            requested_payload={"primitive": "new"},
        )


def test_marker_lookup_when_recovering_then_queries_all_statuses_without_a_page_limit(
    session, fake_bd
) -> None:
    executable, _, log = fake_bd
    executor = PromotionExecutor(session, executable=executable)

    assert executor._marker_matches("rumen-promotion:operation:new") == []

    assert _commands(log) == [
        [
            "list",
            "--all",
            "--limit",
            "0",
            "--external-ref",
            "rumen-promotion:operation:new",
            "--json",
        ]
    ]


def test_shared_epic_when_approved_plan_has_no_explicit_operation_id_then_rejects_before_write(
    session, fake_bd, tmp_path
) -> None:
    executable, state, log = fake_bd
    _seed_task(state)
    candidate = _candidate(session)
    _link(session, candidate)
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(_plan(candidate, "plan-op", "Existing")))

    with pytest.raises(PromotionError, match="explicit --operation-id"):
        PromotionExecutor(session, executable=executable).execute(
            candidate,
            PromotionRequest(
                primitive="shared-epic",
                actor="reviewer",
                existing_task="beads:TASK-1",
                approved_plan=str(plan_file),
                confirm_plan=sha256(
                    _canonical_bytes(_plan(candidate, "plan-op", "Existing"))
                ).hexdigest(),
            ),
        )
    assert not {command[0] for command in _commands(log)} & {"create", "update"}


def test_shared_epic_when_marker_adopts_non_epic_then_fails_before_reparenting(
    session, fake_bd, tmp_path
) -> None:
    executable, state, log = fake_bd
    _seed_task(state)
    candidate = _candidate(session)
    _link(session, candidate)
    plan = _plan(candidate, "wrong-epic", "Existing")
    payload = json.loads(state.read_text())
    payload["tasks"]["TASK-2"] = {
        "id": "TASK-2",
        "title": "Not an epic",
        "description": "",
        "status": "open",
        "priority": 2,
        "parent": None,
        "external_ref": plan["new_epic"]["external_ref"],
        "issue_type": "task",
    }
    state.write_text(json.dumps(payload))
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(plan))

    with pytest.raises(PromotionError, match="not an epic"):
        PromotionExecutor(session, executable=executable).execute(
            candidate,
            PromotionRequest(
                primitive="shared-epic",
                actor="reviewer",
                existing_task="beads:TASK-1",
                operation_id="wrong-epic",
                approved_plan=str(plan_file),
                confirm_plan=sha256(_canonical_bytes(plan)).hexdigest(),
            ),
        )
    assert json.loads(state.read_text())["tasks"]["TASK-1"]["parent"] is None
    assert not any(command[:2] == ["update", "TASK-1"] for command in _commands(log))


def test_failed_create_operation_when_retried_then_adopts_marker_and_completes(
    session, fake_bd
) -> None:
    executable, state, log = fake_bd
    candidate = _candidate(session)
    repo = CandidateTaskLinkRepository(session)
    repo.begin_operation(
        operation_id="failed-recovery",
        candidate_id=candidate.id,
        actor="reviewer",
        primitives=["new"],
        requested_payload={
            "primitive": "new",
            "actor": "reviewer",
            "operation_id": "failed-recovery",
        },
    )
    repo.fail_operation("failed-recovery", error_payload={"error": "interrupted"})
    payload = json.loads(state.read_text())
    payload["tasks"]["TASK-1"] = {
        "id": "TASK-1",
        "title": "Recovered create",
        "description": "",
        "status": "closed",
        "priority": 2,
        "parent": None,
        "external_ref": "rumen-promotion:failed-recovery:new",
        "issue_type": "task",
    }
    state.write_text(json.dumps(payload))

    result = PromotionExecutor(session, executable=executable).execute(
        candidate,
        PromotionRequest(primitive="new", actor="reviewer", operation_id="failed-recovery"),
    )

    assert result["state"] == "completed"
    assert "create" not in [command[0] for command in _commands(log)]


def test_shared_epic_when_a_parent_step_fails_then_resumes_from_durable_create_receipts(
    session, fake_bd, monkeypatch, tmp_path
) -> None:
    executable, state, log = fake_bd
    _seed_task(state)
    candidate = _candidate(session)
    _link(session, candidate)
    plan = _plan(candidate, "epic-recovery", "Existing")
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(plan))
    request = PromotionRequest(
        primitive="shared-epic",
        actor="reviewer",
        existing_task="beads:TASK-1",
        operation_id="epic-recovery",
        approved_plan=str(plan_file),
        confirm_plan=sha256(_canonical_bytes(plan)).hexdigest(),
    )
    monkeypatch.setenv("PROMOTION_FAIL_ONCE", "update")

    with pytest.raises(PromotionError, match="returned non-zero"):
        PromotionExecutor(session, executable=executable).execute(candidate, request)

    attempt = session.query(BacklogCandidatePromotion).one()
    assert attempt.state == "failed"
    assert [receipt["step"] for receipt in attempt.step_receipts] == [
        "create:epic",
        "create:new-child",
    ]
    monkeypatch.delenv("PROMOTION_FAIL_ONCE")
    result = PromotionExecutor(session, executable=executable).execute(candidate, request)

    assert result["state"] == "completed"
    assert [command[0] for command in _commands(log)].count("create") == 2
    assert json.loads(state.read_text())["tasks"]["TASK-1"]["parent"] is not None


def test_update_reopen_when_reopen_fails_then_resumes_from_durable_update_receipt(
    session, fake_bd, monkeypatch, tmp_path
) -> None:
    executable, state, log = fake_bd
    _seed_task(state, status="closed")
    candidate = _candidate(session)
    _link(session, candidate, closure="rejected")
    body = tmp_path / "body.md"
    body.write_text("revised")
    request = PromotionRequest(
        primitive="update",
        actor="reviewer",
        existing_task="beads:TASK-1",
        body_file=str(body),
        task_status="open",
        reason="reconsidered",
        operation_id="update-recovery",
    )
    monkeypatch.setenv("PROMOTION_FAIL_ONCE", "reopen")

    with pytest.raises(PromotionError, match="returned non-zero"):
        PromotionExecutor(session, executable=executable).execute(candidate, request)

    attempt = session.query(BacklogCandidatePromotion).one()
    assert attempt.state == "failed"
    assert [receipt["step"] for receipt in attempt.step_receipts] == ["update"]
    monkeypatch.delenv("PROMOTION_FAIL_ONCE")
    result = PromotionExecutor(session, executable=executable).execute(candidate, request)

    assert result["state"] == "completed"
    assert [command[0] for command in _commands(log)].count("update") == 1
    assert json.loads(state.read_text())["tasks"]["TASK-1"]["status"] == "open"


def test_shared_epic_when_failure_follows_both_parent_steps_then_resumes_with_the_original_plan(
    session, fake_bd, monkeypatch, tmp_path
) -> None:
    executable, state, _ = fake_bd
    _seed_task(state)
    candidate = _candidate(session)
    _link(session, candidate)
    plan = _plan(candidate, "topology-recovery", "Existing")
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(plan))
    request = PromotionRequest(
        primitive="shared-epic",
        actor="reviewer",
        existing_task="beads:TASK-1",
        operation_id="topology-recovery",
        approved_plan=str(plan_file),
        confirm_plan=sha256(_canonical_bytes(plan)).hexdigest(),
    )
    executor = PromotionExecutor(session, executable=executable)
    original_persist_links = executor._persist_links

    def fail_after_external_steps(_operation):
        raise PromotionError("injected receipt persistence interruption")

    monkeypatch.setattr(executor, "_persist_links", fail_after_external_steps)
    with pytest.raises(PromotionError, match="injected receipt persistence interruption"):
        executor.execute(candidate, request)
    monkeypatch.setattr(executor, "_persist_links", original_persist_links)

    assert executor.execute(candidate, request)["state"] == "completed"


def test_r1_when_new_is_selected_then_creates_and_links_without_external_relationship(
    session, fake_bd
) -> None:
    executable, state, _ = fake_bd
    candidate = _candidate(session)
    result = PromotionExecutor(session, executable=executable).execute(
        candidate, PromotionRequest(primitive="new", actor="reviewer", operation_id="new-op")
    )
    assert result["state"] == "completed"
    created = next(
        task for task in json.loads(state.read_text())["tasks"].values() if task["id"] != "TASK-1"
    )
    assert created["external_ref"] == "rumen-promotion:new-op:new"
    assert (
        CandidateTaskLinkRepository(session).links_for_candidate(candidate.id)[0].external_task_key
        == created["id"]
    )


def test_promotion_when_candidate_selects_store_then_runs_in_that_store(
    session, fake_bd, tmp_path: Path
) -> None:
    executable, _, _ = fake_bd
    store = tmp_path / "selected"
    store.mkdir()
    (store / ".beads").mkdir()
    observed = tmp_path / "working-directories"
    wrapper = tmp_path / "bd-wrapper"
    wrapper.write_text(
        f'#!/bin/sh\npwd >> {shlex.quote(str(observed))}\nexec {shlex.quote(executable)} "$@"\n'
    )
    wrapper.chmod(0o755)
    candidate = _candidate(session)
    candidate.configuration_snapshot = {"task_store": "beads", "task_store_path": str(store)}
    result = PromotionExecutor(session, executable=str(wrapper)).execute(
        candidate, PromotionRequest(primitive="new", actor="reviewer", operation_id="store-op")
    )
    assert result["state"] == "completed"
    assert observed.read_text().splitlines()
    assert set(observed.read_text().splitlines()) == {str(store)}


def test_promotion_when_two_stores_are_selected_then_creates_in_each_selected_store(
    session, fake_bd, tmp_path: Path
) -> None:
    executable, _, _ = fake_bd
    wrapper = tmp_path / "bd-stores"
    wrapper.write_text(
        '#!/bin/sh\nexport PROMOTION_BD_STATE="$PWD/store.json"\n'
        'export PROMOTION_BD_LOG="$PWD/log.jsonl"\n'
        f'exec {shlex.quote(executable)} "$@"\n'
    )
    wrapper.chmod(0o755)
    for name in ("first", "second"):
        store = tmp_path / name
        store.mkdir()
        (store / ".beads").mkdir()
        (store / "store.json").write_text(json.dumps({"next": 2, "tasks": {}}))
        candidate = _candidate(session)
        candidate.configuration_snapshot = {"task_store": "beads", "task_store_path": str(store)}
        result = PromotionExecutor(session, executable=str(wrapper)).execute(
            candidate, PromotionRequest(primitive="new", actor="reviewer", operation_id=name)
        )
        assert result["state"] == "completed"
    first = json.loads((tmp_path / "first" / "store.json").read_text())["tasks"]
    second = json.loads((tmp_path / "second" / "store.json").read_text())["tasks"]
    assert [task["external_ref"] for task in first.values()] == ["rumen-promotion:first:new"]
    assert [task["external_ref"] for task in second.values()] == ["rumen-promotion:second:new"]


def test_automatic_promotion_when_create_succeeds_before_crash_then_adopts_held_task(
    session, fake_bd, tmp_path, monkeypatch
) -> None:
    executable, state, _ = fake_bd
    store = tmp_path / "store"
    store.mkdir()
    (store / ".beads").mkdir()
    candidate = _candidate(session)
    candidate.state = "draft"
    candidate.configuration_snapshot = {"task_store": "beads", "task_store_path": str(store)}
    request = PromotionRequest(
        primitive="new", actor="miner", operation_id="automatic-held:test", automatic_held=True
    )
    executor = PromotionExecutor(session, executable=executable)
    original = executor._record_step

    def crash(*_args):
        raise RuntimeError("interrupted after create")

    monkeypatch.setattr(executor, "_record_step", crash)
    with pytest.raises(PromotionError, match="interrupted after create"):
        executor.execute(candidate, request)
    monkeypatch.setattr(executor, "_record_step", original)
    assert executor.execute(candidate, request)["state"] == "completed"
    tasks = list(json.loads(state.read_text())["tasks"].values())
    assert len(tasks) == 1
    assert tasks[0]["status"] == "deferred"
    assert tasks[0]["labels"] == ["needs-human"]
    assert tasks[0]["metadata"] == {"requires_approval": True, "autonomous_eligible": False}


def test_automatic_promotion_when_prior_task_loses_hold_then_refuses_adoption(
    session, fake_bd, tmp_path
) -> None:
    executable, state, _ = fake_bd
    store = tmp_path / "store"
    store.mkdir()
    (store / ".beads").mkdir()
    candidate = _candidate(session)
    candidate.state = "draft"
    candidate.configuration_snapshot = {"task_store": "beads", "task_store_path": str(store)}
    request = PromotionRequest(
        primitive="new", actor="miner", operation_id="automatic-held:unsafe", automatic_held=True
    )
    data = json.loads(state.read_text())
    data["tasks"]["TASK-1"] = {
        "id": "TASK-1",
        "title": "Unsafe",
        "status": "open",
        "labels": [],
        "metadata": {},
        "external_ref": "rumen-promotion:automatic-held:unsafe:new",
    }
    state.write_text(json.dumps(data))
    journal = CandidateTaskLinkRepository(session)
    journal.begin_operation(
        operation_id=request.operation_id,
        candidate_id=candidate.id,
        actor=request.actor,
        primitives=["new"],
        requested_payload=PromotionExecutor._payload(request, None),
    )
    journal.checkpoint_operation(
        request.operation_id,
        step_receipts=[{"step": "create:new", "task": "TASK-1"}],
        correlation_markers={"new": "rumen-promotion:automatic-held:unsafe:new"},
    )
    with pytest.raises(PromotionError, match="required hold"):
        PromotionExecutor(session, executable=executable).execute(candidate, request)
    assert len(json.loads(state.read_text())["tasks"]) == 1


def test_automatic_promotion_when_two_retries_race_then_creates_only_one_task(
    session, fake_bd, tmp_path
) -> None:
    executable, state, _ = fake_bd
    store = tmp_path / "store"
    store.mkdir()
    (store / ".beads").mkdir()
    candidate = _candidate(session)
    candidate.state = "draft"
    candidate.configuration_snapshot = {"task_store": "beads", "task_store_path": str(store)}
    session.commit()
    candidate_id = candidate.id
    engine = session.get_bind()
    session.rollback()

    def run():
        with Session(engine) as worker:
            from rumen.models import BacklogCandidate

            item = worker.get(BacklogCandidate, candidate_id)
            try:
                return PromotionExecutor(worker, executable=executable).execute(
                    item,
                    PromotionRequest(
                        primitive="new",
                        actor="miner",
                        operation_id="automatic-held:race",
                        automatic_held=True,
                    ),
                )
            except PromotionError as exc:
                assert "already running" in str(exc)
                return {"state": "retry"}

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: run(), range(2)))
    assert any(result["state"] == "completed" for result in results)
    assert run()["state"] == "completed"
    assert len(json.loads(state.read_text())["tasks"]) == 1


def test_mining_when_journal_is_pending_then_recovers_before_filtering(
    session, fake_bd, tmp_path, monkeypatch
) -> None:
    from rumen.backlog_mining import promotion
    from rumen.backlog_mining.service import BacklogMiningService
    from rumen.config import PipelineConfig

    executable, state, _ = fake_bd
    store = tmp_path / "store"
    store.mkdir()
    (store / ".beads").mkdir()
    candidate = _candidate(session)
    candidate.state = "draft"
    candidate.configuration_snapshot = {"task_store": "beads", "task_store_path": str(store)}
    request = PromotionRequest(
        primitive="new",
        actor="rumen-backlog-mining",
        operation_id=f"automatic-held:{candidate.id}",
        automatic_held=True,
    )
    journal = CandidateTaskLinkRepository(session)
    journal.begin_operation(
        operation_id=request.operation_id,
        candidate_id=candidate.id,
        actor=request.actor,
        primitives=["new"],
        requested_payload=PromotionExecutor._payload(request, None),
    )
    original = promotion.PromotionExecutor

    class TestExecutor(original):
        def __init__(self, db_session):
            super().__init__(db_session, executable=executable)

    monkeypatch.setattr(promotion, "PromotionExecutor", TestExecutor)
    result = BacklogMiningService(session, PipelineConfig(backlog_auto_held_creation=True)).mine()
    assert result.counts["eligible"] == 0
    assert len(json.loads(state.read_text())["tasks"]) == 1
    assert session.query(BacklogCandidatePromotion).one().state == "completed"


def test_mining_when_actionable_then_creates_a_held_task_in_target_store(
    session, fake_bd, tmp_path, monkeypatch
) -> None:
    from datetime import UTC, datetime

    from rumen.backlog_mining import promotion
    from rumen.backlog_mining.judge import JudgeResult
    from rumen.backlog_mining.service import BacklogMiningService
    from rumen.backlog_mining.task_store import TaskInventory
    from rumen.config import PipelineConfig, TargetTemplate
    from rumen.models import FeedItem, TopicEntity

    executable, state, _ = fake_bd
    store = tmp_path / "store"
    store.mkdir()
    (store / ".beads").mkdir()
    now = datetime(2026, 9, 13, tzinfo=UTC)
    entity = TopicEntity(
        canonical_title="Example",
        canonical_url="https://example.test/item",
        stable_id_kind="url",
        stable_id_value="item",
        category="engineering",
        earliest_seen=now,
        source_count=1,
        relevance_score=0.9,
        rank_position=0,
        is_exploration=0,
    )
    session.add(entity)
    session.flush()
    session.add(
        FeedItem(
            source="test",
            source_id="item",
            url="https://example.test/source",
            title="Source",
            content="evidence",
            published_at=now,
            topic_entity_id=entity.id,
            category="engineering",
            classification_method="rule",
        )
    )
    session.commit()

    class Judge:
        def evaluate(self, packet, target):
            return JudgeResult(
                "actionable",
                {
                    "title": "Outcome",
                    "claim_ids": ["source"],
                    "rationale": "Useful outcome",
                    "acceptance_criteria": [
                        {"check": "Inspect output", "expected_result": "Works"}
                    ],
                },
                {"claims": [{"id": "source", "kind": "source", "evidence_id": "source:1"}]},
                {"invocation_id": "g", "provider_request_id": "g", "context_id": "g"},
            )

    class Reader:
        def list_inventory(self):
            return TaskInventory(items=(), complete=True, fresh=True)

    original = promotion.PromotionExecutor

    class TestExecutor(original):
        def __init__(self, db_session):
            super().__init__(db_session, executable=executable)

    monkeypatch.setattr(promotion, "PromotionExecutor", TestExecutor)
    config = PipelineConfig(
        category_to_target_template={"engineering": TargetTemplate("personal", "beads", "v1")},
        backlog_task_store_paths={"personal": store},
        backlog_auto_held_creation=True,
    )
    result = BacklogMiningService(session, config, Judge(), task_store_reader=Reader()).mine(
        now=now
    )
    assert result.counts["drafted"] == 1
    task = next(iter(json.loads(state.read_text())["tasks"].values()))
    assert task["status"] == "deferred"
    assert task["metadata"]["requires_approval"] is True


def test_retry_when_create_precedes_receipt_then_adopts_one_marker_without_duplicate_write(
    session, fake_bd
) -> None:
    executable, state, log = fake_bd
    candidate = _candidate(session)
    CandidateTaskLinkRepository(session).begin_operation(
        operation_id="recover-op",
        candidate_id=candidate.id,
        actor="reviewer",
        primitives=["new"],
        requested_payload={
            "primitive": "new",
            "actor": "reviewer",
            "operation_id": "recover-op",
        },
    )
    payload = json.loads(state.read_text())
    payload["tasks"]["TASK-1"] = {
        "id": "TASK-1",
        "title": "Already created",
        "description": "body",
        "status": "open",
        "priority": 2,
        "parent": None,
        "external_ref": "rumen-promotion:recover-op:new",
    }
    state.write_text(json.dumps(payload))

    result = PromotionExecutor(session, executable=executable).execute(
        candidate, PromotionRequest(primitive="new", actor="reviewer", operation_id="recover-op")
    )

    assert result["state"] == "completed"
    assert "create" not in [command[0] for command in _commands(log)]


def test_r2_and_r7_when_related_is_selected_then_creates_related_without_editing_closed_unknown(
    session, fake_bd
) -> None:
    executable, state, log = fake_bd
    _seed_task(state, status="closed")
    candidate = _candidate(session)
    _link(session, candidate)
    PromotionExecutor(session, executable=executable).execute(
        candidate,
        PromotionRequest(
            primitive="related",
            actor="reviewer",
            existing_task="beads:TASK-1",
            operation_id="related-op",
        ),
    )
    assert any(
        command[0] == "create" and "relates-to:TASK-1" in command for command in _commands(log)
    )
    assert json.loads(state.read_text())["tasks"]["TASK-1"]["status"] == "closed"


@pytest.mark.parametrize("primitive", ["update", "status"])
def test_r3_when_implemented_task_is_selected_then_rejects_mutation_before_a_beads_write(
    session, fake_bd, tmp_path, primitive
) -> None:
    executable, state, log = fake_bd
    _seed_task(state, status="closed")
    candidate = _candidate(session)
    _link(session, candidate, closure="implemented")
    body = tmp_path / "body.md"
    body.write_text("new")
    request = PromotionRequest(
        primitive=primitive,
        actor="reviewer",
        existing_task="beads:TASK-1",
        body_file=str(body),
        task_status="open",
        reason="revive",
    )
    with pytest.raises(PromotionError, match="completed implemented"):
        PromotionExecutor(session, executable=executable).execute(candidate, request)
    assert not {command[0] for command in _commands(log)} & {
        "create",
        "update",
        "close",
        "reopen",
        "dep",
    }


def test_r4_when_rejected_task_is_updated_and_reopened_then_runs_both_operations(
    session, fake_bd, tmp_path
) -> None:
    executable, state, log = fake_bd
    _seed_task(state, status="closed")
    candidate = _candidate(session)
    _link(session, candidate, closure="rejected")
    body = tmp_path / "body.md"
    body.write_text("evolved body")
    PromotionExecutor(session, executable=executable).execute(
        candidate,
        PromotionRequest(
            primitive="update",
            actor="reviewer",
            existing_task="beads:TASK-1",
            body_file=str(body),
            task_status="open",
            reason="evolved",
            operation_id="rejected-op",
        ),
    )
    assert [command[0] for command in _commands(log) if command[0] in {"update", "reopen"}] == [
        "update",
        "reopen",
    ]
    assert json.loads(state.read_text())["tasks"]["TASK-1"]["status"] == "open"


def test_r5_when_not_done_then_all_five_choices_are_explicitly_supported(
    session, fake_bd, tmp_path
) -> None:
    executable, state, _ = fake_bd
    _seed_task(state)
    candidate = _candidate(session)
    _link(session, candidate)
    executor = PromotionExecutor(session, executable=executable)
    executor.execute(
        candidate, PromotionRequest(primitive="new", actor="reviewer", operation_id="r5-new")
    )
    executor.execute(
        candidate,
        PromotionRequest(
            primitive="related",
            actor="reviewer",
            existing_task="beads:TASK-1",
            operation_id="r5-related",
        ),
    )
    body = tmp_path / "body.md"
    body.write_text("changed")
    executor.execute(
        candidate,
        PromotionRequest(
            primitive="update",
            actor="reviewer",
            existing_task="beads:TASK-1",
            body_file=str(body),
            operation_id="r5-update",
        ),
    )
    executor.execute(
        candidate,
        PromotionRequest(
            primitive="status",
            actor="reviewer",
            existing_task="beads:TASK-1",
            task_status="blocked",
            reason="waiting",
            operation_id="r5-status",
        ),
    )
    child = tmp_path / "child.md"
    child.write_text("child")
    epic = tmp_path / "epic.md"
    epic.write_text("epic")
    plan = _plan(candidate, "r5-epic", "Promoted candidate")
    plan["new_child"]["description"] = child.read_text()
    plan["new_epic"]["description"] = epic.read_text()
    digest = sha256(_canonical_bytes(plan)).hexdigest()
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(plan))
    executor.execute(
        candidate,
        PromotionRequest(
            primitive="shared-epic",
            actor="reviewer",
            existing_task="beads:TASK-1",
            operation_id="r5-epic",
            approved_plan=str(plan_file),
            confirm_plan=digest,
        ),
    )
    assert json.loads(state.read_text())["tasks"]["TASK-1"]["parent"] is not None


def test_r6_when_multiple_links_and_no_selection_then_issues_no_beads_write(
    session, fake_bd
) -> None:
    executable, state, log = fake_bd
    _seed_task(state)
    candidate = _candidate(session)
    _link(session, candidate)
    CandidateTaskLinkRepository(session).upsert_link(
        candidate_id=candidate.id, task_store="beads", external_task_key="TASK-2"
    )
    with pytest.raises(PromotionError, match="explicit --existing-task"):
        PromotionExecutor(session, executable=executable).execute(
            candidate, PromotionRequest(primitive="related", actor="reviewer")
        )
    assert not {command[0] for command in _commands(log)} & {
        "create",
        "update",
        "close",
        "reopen",
        "dep",
    }


def test_guard_when_field_changes_after_confirmation_then_fails_before_mutation(
    session, fake_bd, tmp_path, monkeypatch
) -> None:
    executable, state, log = fake_bd
    _seed_task(state)
    payload = json.loads(state.read_text())
    payload["tasks"]["TASK-1"]["_first_show"] = True
    state.write_text(json.dumps(payload))
    monkeypatch.setenv("PROMOTION_MUTATE_AFTER_SHOW", "1")
    candidate = _candidate(session)
    _link(session, candidate)
    body = tmp_path / "body.md"
    body.write_text("new")
    with pytest.raises(PromotionError, match="description.*fresh confirmation"):
        PromotionExecutor(session, executable=executable).execute(
            candidate,
            PromotionRequest(
                primitive="update",
                actor="reviewer",
                existing_task="beads:TASK-1",
                body_file=str(body),
                operation_id="guard-op",
            ),
        )
    assert "update" not in [command[0] for command in _commands(log)]
    assert session.query(BacklogCandidatePromotion).one().state == "failed"


def test_write_boundary_when_promotion_runs_then_only_promotion_issues_write_subprocesses(
    session, fake_bd, monkeypatch
) -> None:
    executable, _, _ = fake_bd
    candidate = _candidate(session)
    calls: list[tuple[list[str], set[str]]] = []
    real_run = subprocess.run

    def observed_run(command, *args, **kwargs):
        calls.append((command, {frame.filename for frame in inspect.stack()}))
        return real_run(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", observed_run)
    PromotionExecutor(session, executable=executable).execute(
        candidate, PromotionRequest(primitive="new", actor="reviewer")
    )
    writes = [
        (command, sources)
        for command, sources in calls
        if command[1] in {"create", "update", "close", "reopen", "dep"}
    ]
    assert writes and all(
        source.endswith("/backlog_mining/promotion.py")
        for _, sources in writes
        for source in [
            next(path for path in sources if path.endswith("/backlog_mining/promotion.py"))
        ]
    )
    assert all(
        command[1] in {"list", "show", "create", "update", "close", "reopen", "dep"}
        for command, _ in calls
    )


def _plan(candidate, operation_id: str, title: str) -> dict:
    marker = f"rumen-promotion:{operation_id}"
    return {
        "version": 1,
        "candidate": {"id": candidate.id, "fingerprint": candidate.fingerprint},
        "operation_id": operation_id,
        "task_store": "beads",
        "new_child": {
            "title": "Child",
            "description": "child",
            "priority": 2,
            "status": "open",
            "task_store": "beads",
            "external_ref": f"{marker}:new-child",
        },
        "existing_child": {
            "task_store": "beads",
            "external_task_key": "TASK-1",
            "title": title,
            "parent": None,
            "closure_class": "unknown",
        },
        "new_epic": {
            "title": "Epic",
            "description": "epic",
            "priority": 1,
            "status": "open",
            "task_store": "beads",
            "external_ref": f"{marker}:epic",
        },
        "child_topology": {
            "new_child_external_ref": f"{marker}:new-child",
            "existing_child": "beads:TASK-1",
            "epic_external_ref": f"{marker}:epic",
            "replaces_existing_parent": False,
        },
    }
