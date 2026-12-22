"""Behavioural tests for the private backlog-curator bridge."""

from __future__ import annotations

import stat
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from rumen.backlog_mining._curator_bridge import (
    BridgeRoute,
    BridgeState,
    CuratorBridge,
    FiveJudgmentAssessment,
    HeldTaskRevision,
    IntakeOrigin,
    IntakeRecord,
    JudgmentName,
    JudgmentOutcome,
    JudgmentVerdict,
    WriterAuthorityReceipt,
)


def _route() -> BridgeRoute:
    return BridgeRoute(
        domain="personal",
        authorized_stores=("target-store", "knowledge-curation"),
        firstmate_owner="firstmate-owner",
    )


def _task(
    *,
    domain: str = "personal",
    store_id: str = "target-store",
    task_id: str = "TASK-101",
    task_revision: str = "t-rev-1",
    evidence_revision: str = "e-rev-1",
    route_domain: str | None = None,
) -> HeldTaskRevision:
    return HeldTaskRevision(
        domain=domain,
        store_id=store_id,
        task_id=task_id,
        task_revision=task_revision,
        evidence_revision=evidence_revision,
        evidence_handles=("ev:claim-1", "ev:link-2"),
        candidate_id=42,
        route_domain=route_domain,
    )


def _verdict(
    name: JudgmentName,
    *,
    outcome: JudgmentOutcome = JudgmentOutcome.PASS,
    reason_code: str = "verified",
    rationale: str = "Evidence confirms this criterion.",
    evidence_handles: tuple[str, ...] = ("ev:claim-1",),
) -> JudgmentVerdict:
    return JudgmentVerdict(
        name=name,
        outcome=outcome,
        reason_code=reason_code,
        rationale=rationale,
        evidence_handles=evidence_handles,
    )


def _all_pass_assessment(assessor_id: str = "ollama:qwen3") -> FiveJudgmentAssessment:
    return FiveJudgmentAssessment(
        grounded_evidence=_verdict(JudgmentName.GROUNDED_EVIDENCE),
        non_duplicate=_verdict(JudgmentName.NON_DUPLICATE),
        domain_and_route_valid=_verdict(JudgmentName.DOMAIN_AND_ROUTE_VALID),
        actionable_scope=_verdict(JudgmentName.ACTIONABLE_SCOPE),
        safe_without_owner_gate=_verdict(JudgmentName.SAFE_WITHOUT_OWNER_GATE),
        assessor_id=assessor_id,
    )


class _RecordingSubmitter:
    def __init__(self, *, fail_times: int = 0) -> None:
        self.calls: list[IntakeRecord] = []
        self.fail_times = fail_times

    def submit(self, record: IntakeRecord) -> str:
        self.calls.append(record)
        if self.fail_times > 0:
            self.fail_times -= 1
            raise RuntimeError("transient queue error")
        return f"curator-job-{len(self.calls)}"


class _RecordingWriter:
    def __init__(self) -> None:
        self.calls: list[tuple[HeldTaskRevision, WriterAuthorityReceipt]] = []

    def apply_release(self, task: HeldTaskRevision, receipt: WriterAuthorityReceipt) -> str:
        self.calls.append((task, receipt))
        return f"release-op-{len(self.calls)}"


def test_given_new_bridge_when_initialized_then_journal_permissions_are_restricted(
    tmp_path: Path,
) -> None:
    journal = tmp_path / "private-state" / "bridge.sqlite3"
    CuratorBridge(journal, _route())
    assert stat.S_IMODE(journal.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(journal.stat().st_mode) == 0o600


def test_given_event_and_sweep_for_same_revision_when_enqueued_then_coalesced_to_single_dispatch(
    tmp_path: Path,
) -> None:
    bridge = CuratorBridge(tmp_path / "state" / "bridge.sqlite3", _route())
    task = _task()
    t0 = datetime(2026, 12, 17, 1, 0, tzinfo=UTC)

    first = bridge.enqueue(task, origin=IntakeOrigin.LINK_EVENT, now=t0)
    second = bridge.enqueue(task, origin=IntakeOrigin.REPAIR_SWEEP, now=t0 + timedelta(seconds=5))

    assert first.revision_key == second.revision_key
    assert first.decision_id == second.decision_id
    assert second.origins == ("link_event", "repair_sweep")
    assert len(bridge.list_intakes()) == 1

    submitter = _RecordingSubmitter()
    dispatched = bridge.dispatch_pending(submitter, worker_id="worker-a", now=t0)
    assert len(dispatched) == 1
    assert dispatched[0].state is BridgeState.SUBMITTED
    assert dispatched[0].dispatch_count == 1
    assert len(submitter.calls) == 1

    bridge.enqueue(task, origin=IntakeOrigin.REPAIR_SWEEP, now=t0 + timedelta(minutes=1))
    assert (
        bridge.dispatch_pending(submitter, worker_id="worker-b", now=t0 + timedelta(minutes=1))
        == []
    )
    assert len(submitter.calls) == 1
    assert bridge.list_firstmate_reviews() == []


def test_given_all_five_judgments_pass_when_no_writer_authority_then_d4_hold_prevents_mutation(
    tmp_path: Path,
) -> None:
    bridge = CuratorBridge(tmp_path / "state" / "bridge.sqlite3", _route())
    task = _task()
    writer = _RecordingWriter()

    receipt = bridge.evaluate_and_record(
        task,
        assessor=lambda _: _all_pass_assessment(),
        current_revisions=(task.task_revision, task.evidence_revision),
        writer_authority=None,
        writer=writer,
    )

    assert receipt.state is BridgeState.HELD_PENDING_WRITER_AUTHORITY
    assert receipt.terminal_reason == "d4_writer_hold_no_authority_receipt"
    assert receipt.writer_authority_required is True
    assert receipt.applied is False
    assert writer.calls == []


def test_given_all_five_judgments_pass_when_writer_authority_matches_then_release_applies_once(
    tmp_path: Path,
) -> None:
    bridge = CuratorBridge(tmp_path / "state" / "bridge.sqlite3", _route())
    task = _task()
    writer = _RecordingWriter()
    authority = WriterAuthorityReceipt(
        operation_id="op-release-1",
        domain=task.domain,
        store_id=task.store_id,
        task_id=task.task_id,
        task_revision=task.task_revision,
        evidence_revision=task.evidence_revision,
        decision_id=task.decision_id,
        owning_writer_id="beads-owner-host-a",
        authority_nonce="nonce-999",
    )

    receipt = bridge.evaluate_and_record(
        task,
        assessor=lambda _: _all_pass_assessment(),
        current_revisions=(task.task_revision, task.evidence_revision),
        writer_authority=authority,
        writer=writer,
    )

    assert receipt.state is BridgeState.RELEASED
    assert receipt.applied is True
    assert receipt.external_receipt_id == "release-op-1"
    assert len(writer.calls) == 1


def test_given_mismatched_writer_authority_when_applied_then_refused_with_zero_mutation(
    tmp_path: Path,
) -> None:
    bridge = CuratorBridge(tmp_path / "state" / "bridge.sqlite3", _route())
    task = _task()
    writer = _RecordingWriter()
    wrong_authority = WriterAuthorityReceipt(
        operation_id="op-release-wrong",
        domain=task.domain,
        store_id=task.store_id,
        task_id=task.task_id,
        task_revision="other-rev",
        evidence_revision=task.evidence_revision,
        decision_id=task.decision_id,
        owning_writer_id="beads-owner-host-a",
        authority_nonce="nonce-bad",
    )

    receipt = bridge.apply_decision_callback(
        task,
        _all_pass_assessment(),
        current_revisions=(task.task_revision, task.evidence_revision),
        writer_authority=wrong_authority,
        writer=writer,
    )

    assert receipt.state is BridgeState.HELD_PENDING_WRITER_AUTHORITY
    assert receipt.terminal_reason == "writer_authority_mismatch"
    assert receipt.applied is False
    assert writer.calls == []


def test_given_adverse_judgment_when_evaluated_then_held_with_firstmate_review(
    tmp_path: Path,
) -> None:
    bridge = CuratorBridge(tmp_path / "state" / "bridge.sqlite3", _route())
    task = _task()
    assessment = FiveJudgmentAssessment(
        grounded_evidence=_verdict(JudgmentName.GROUNDED_EVIDENCE),
        non_duplicate=_verdict(
            JudgmentName.NON_DUPLICATE,
            outcome=JudgmentOutcome.FAIL,
            reason_code="duplicate_of_existing",
            rationale="Matches open issue TASK-88 with identical scope.",
            evidence_handles=("ev:issue-TASK-88",),
        ),
        domain_and_route_valid=_verdict(JudgmentName.DOMAIN_AND_ROUTE_VALID),
        actionable_scope=_verdict(JudgmentName.ACTIONABLE_SCOPE),
        safe_without_owner_gate=_verdict(JudgmentName.SAFE_WITHOUT_OWNER_GATE),
        assessor_id="ollama:qwen3",
    )

    receipt = bridge.evaluate_and_record(
        task,
        assessor=lambda _: assessment,
        current_revisions=(task.task_revision, task.evidence_revision),
    )

    assert receipt.state is BridgeState.HELD_FIRSTMATE_REVIEW
    assert "non_duplicate=fail:duplicate_of_existing" in (receipt.terminal_reason or "")
    assert receipt.firstmate_review_id is not None
    reviews = bridge.list_firstmate_reviews()
    assert len(reviews) == 1
    assert reviews[0].exception_kind == "unresolved_judgment"
    assert "ev:issue-TASK-88" in reviews[0].conflicting_evidence
    assert reviews[0].firstmate_owner == "firstmate-owner"


def test_given_blank_rationale_when_constructing_or_applying_then_rejected_fail_closed(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="rationale"):
        JudgmentVerdict(
            name=JudgmentName.GROUNDED_EVIDENCE,
            outcome=JudgmentOutcome.PASS,
            reason_code="verified",
            rationale="   ",
            evidence_handles=("ev:claim-1",),
        )

    bridge = CuratorBridge(tmp_path / "state" / "bridge.sqlite3", _route())
    task = _task()
    raw_payload = _all_pass_assessment().to_dict()
    verdicts = raw_payload["verdicts"]
    assert isinstance(verdicts, dict)
    verdicts["actionable_scope"]["rationale"] = "   "

    receipt = bridge.apply_decision_callback(task, raw_payload)

    assert receipt.state is BridgeState.HELD_FIRSTMATE_REVIEW
    assert "invalid_assessment" in (receipt.terminal_reason or "")
    assert receipt.applied is False
    assert len(bridge.list_firstmate_reviews()) == 1


@pytest.mark.parametrize(
    ("assessor", "expected_reason"),
    [
        (None, "assessor_unavailable"),
        (lambda _: None, "assessor_returned_none"),
        (lambda _: (_ for _ in ()).throw(RuntimeError("offline")), "assessor_failed:RuntimeError"),
    ],
)
def test_given_missing_or_failing_assessor_when_evaluated_then_pending_with_no_synthetic_success(
    tmp_path: Path,
    assessor,
    expected_reason: str,
) -> None:
    bridge = CuratorBridge(tmp_path / "state" / "bridge.sqlite3", _route())
    task = _task()

    receipt = bridge.evaluate_and_record(task, assessor=assessor)

    assert receipt.state is BridgeState.PENDING
    assert receipt.terminal_reason == expected_reason
    assert receipt.applied is False
    assert bridge.list_callbacks() == []

    recovered = bridge.evaluate_and_record(
        task,
        assessor=lambda _: _all_pass_assessment(),
        current_revisions=(task.task_revision, task.evidence_revision),
    )
    assert recovered.state is BridgeState.HELD_PENDING_WRITER_AUTHORITY


@pytest.mark.parametrize(
    ("current_revisions",),
    [
        (("t-rev-2", "e-rev-1"),),
        (("t-rev-1", "e-rev-2"),),
    ],
)
def test_given_stale_revision_when_decision_applied_then_rejected_with_zero_effect_and_requeued(
    tmp_path: Path,
    current_revisions: tuple[str, str],
) -> None:
    bridge = CuratorBridge(tmp_path / "state" / "bridge.sqlite3", _route())
    task = _task()
    writer = _RecordingWriter()
    authority = WriterAuthorityReceipt(
        operation_id="op-stale",
        domain=task.domain,
        store_id=task.store_id,
        task_id=task.task_id,
        task_revision=task.task_revision,
        evidence_revision=task.evidence_revision,
        decision_id=task.decision_id,
        owning_writer_id="beads-owner-host-a",
        authority_nonce="nonce-stale",
    )

    receipt = bridge.apply_decision_callback(
        task,
        _all_pass_assessment(),
        current_revisions=current_revisions,
        writer_authority=authority,
        writer=writer,
    )

    assert receipt.state is BridgeState.STALE_SUPERSEDED
    assert receipt.terminal_reason == "stale_revision_mismatch"
    assert receipt.applied is False
    assert receipt.requeued_revision_key is not None
    assert writer.calls == []

    fresh = bridge.get_intake(receipt.requeued_revision_key)
    assert fresh is not None
    assert fresh.state is BridgeState.PENDING
    assert (fresh.task_revision, fresh.evidence_revision) == current_revisions


@pytest.mark.parametrize(
    ("task_kwargs", "expected_reason"),
    [
        ({"domain": "employer"}, "cross_domain_mismatch"),
        ({"store_id": "unauthorized-repo"}, "unauthorized_store"),
        ({"route_domain": "employer"}, "cross_domain_route_mismatch"),
    ],
)
def test_given_cross_domain_or_unauthorized_store_when_enqueued_then_denied_with_zero_dispatch(
    tmp_path: Path,
    task_kwargs: dict[str, str],
    expected_reason: str,
) -> None:
    bridge = CuratorBridge(tmp_path / "state" / "bridge.sqlite3", _route())
    bad_task = _task(**task_kwargs)
    submitter = _RecordingSubmitter()

    receipt = bridge.enqueue(bad_task, origin=IntakeOrigin.LINK_EVENT)

    assert receipt.state is BridgeState.DENIED
    assert receipt.terminal_reason == expected_reason
    assert receipt.dispatch_count == 0
    assert bridge.dispatch_pending(submitter, worker_id="worker-a") == []
    assert submitter.calls == []
    reviews = bridge.list_firstmate_reviews()
    assert len(reviews) == 1
    assert reviews[0].exception_kind == "cross_domain_denial"


def test_given_duplicate_callback_when_replayed_then_exactly_one_outcome_recorded(
    tmp_path: Path,
) -> None:
    bridge = CuratorBridge(tmp_path / "state" / "bridge.sqlite3", _route())
    task = _task()
    writer = _RecordingWriter()
    authority = WriterAuthorityReceipt(
        operation_id="op-idem-1",
        domain=task.domain,
        store_id=task.store_id,
        task_id=task.task_id,
        task_revision=task.task_revision,
        evidence_revision=task.evidence_revision,
        decision_id=task.decision_id,
        owning_writer_id="beads-owner-host-a",
        authority_nonce="nonce-idem",
    )

    first = bridge.apply_decision_callback(
        task,
        _all_pass_assessment(),
        current_revisions=(task.task_revision, task.evidence_revision),
        writer_authority=authority,
        writer=writer,
    )
    second = bridge.apply_decision_callback(
        task,
        _all_pass_assessment(),
        current_revisions=(task.task_revision, task.evidence_revision),
        writer_authority=authority,
        writer=writer,
    )

    assert first == second
    assert len(writer.calls) == 1
    assert len(bridge.list_callbacks()) == 1


def test_given_crashed_worker_lease_when_expired_then_sweep_recovers_without_duplicating(
    tmp_path: Path,
) -> None:
    bridge = CuratorBridge(tmp_path / "state" / "bridge.sqlite3", _route())
    task = _task()
    t0 = datetime(2026, 12, 17, 2, 0, tzinfo=UTC)

    enqueued = bridge.enqueue(task, origin=IntakeOrigin.LINK_EVENT, now=t0)
    assert bridge.get_intake(enqueued.revision_key) is not None

    gen = bridge.claim_lease(
        enqueued.revision_key, worker_id="crashed-worker", lease_seconds=60, now=t0
    )
    assert gen == 1

    submitter = _RecordingSubmitter()
    assert (
        bridge.dispatch_pending(submitter, worker_id="sweep-1", now=t0 + timedelta(seconds=30))
        == []
    )
    assert submitter.calls == []

    recovered = bridge.dispatch_pending(
        submitter, worker_id="sweep-2", now=t0 + timedelta(seconds=61)
    )
    assert len(recovered) == 1
    assert recovered[0].state is BridgeState.SUBMITTED
    assert recovered[0].attempt_count == 2
    assert recovered[0].dispatch_count == 1
    assert len(submitter.calls) == 1

    assert (
        bridge.dispatch_pending(submitter, worker_id="sweep-3", now=t0 + timedelta(minutes=10))
        == []
    )
    assert len(submitter.calls) == 1


def test_given_repeated_exceptions_when_coalesced_then_one_firstmate_item_and_unrelated_moves(
    tmp_path: Path,
) -> None:
    bridge = CuratorBridge(tmp_path / "state" / "bridge.sqlite3", _route())
    failing_task = _task(task_id="TASK-201")
    healthy_task = _task(task_id="TASK-202", task_revision="t-rev-h1", evidence_revision="e-rev-h1")

    r1 = bridge.evaluate_and_record(failing_task, assessor=None)
    r2 = bridge.evaluate_and_record(
        failing_task,
        assessor=lambda _: (_ for _ in ()).throw(TimeoutError("timed out")),
    )
    assert r1.firstmate_review_id == r2.firstmate_review_id

    reviews = bridge.list_firstmate_reviews(domain="personal")
    assert len(reviews) == 1
    review = reviews[0]
    assert review.occurrence_count == 2
    assert "cause:assessor_unavailable" in review.conflicting_evidence
    assert "cause:assessor_failed:TimeoutError" in review.conflicting_evidence
    assert review.affected_targets == ("personal:target-store:TASK-201",)
    assert len(review.options) >= 2
    assert review.recommendation
    assert review.exact_question

    healthy_receipt = bridge.evaluate_and_record(
        healthy_task,
        assessor=lambda _: _all_pass_assessment(),
        current_revisions=(healthy_task.task_revision, healthy_task.evidence_revision),
    )
    assert healthy_receipt.state is BridgeState.HELD_PENDING_WRITER_AUTHORITY
    assert len(bridge.list_firstmate_reviews(domain="personal")) == 1


def _authority(
    task: HeldTaskRevision, operation_id: str = "op-release-late"
) -> WriterAuthorityReceipt:
    return WriterAuthorityReceipt(
        operation_id=operation_id,
        domain=task.domain,
        store_id=task.store_id,
        task_id=task.task_id,
        task_revision=task.task_revision,
        evidence_revision=task.evidence_revision,
        decision_id=task.decision_id,
        owning_writer_id="beads-owner-host-a",
        authority_nonce="nonce-late-1",
    )


def test_given_held_pending_authority_when_restarted_and_authority_arrives_then_resumes_and_releases_once(
    tmp_path: Path,
) -> None:
    journal_path = tmp_path / "state" / "bridge.sqlite3"
    bridge_before_restart = CuratorBridge(journal_path, _route())
    task = _task(task_id="TASK-301")
    writer = _RecordingWriter()

    held = bridge_before_restart.evaluate_and_record(
        task,
        assessor=lambda _: _all_pass_assessment(),
        current_revisions=(task.task_revision, task.evidence_revision),
        writer_authority=None,
        writer=writer,
    )
    assert held.state is BridgeState.HELD_PENDING_WRITER_AUTHORITY
    assert held.applied is False
    assert writer.calls == []

    bridge_after_restart = CuratorBridge(journal_path, _route())
    authority = _authority(task, operation_id="op-resume-1")
    resumed = bridge_after_restart.resume_held_decision(
        task,
        writer_authority=authority,
        writer=writer,
        current_revisions=(task.task_revision, task.evidence_revision),
    )
    assert resumed.state is BridgeState.RELEASED
    assert resumed.applied is True
    assert resumed.external_receipt_id == "release-op-1"
    assert len(writer.calls) == 1

    replay_resume = bridge_after_restart.resume_held_decision(
        task,
        writer_authority=authority,
        writer=writer,
        current_revisions=(task.task_revision, task.evidence_revision),
    )
    assert replay_resume.state is BridgeState.RELEASED
    assert replay_resume.external_receipt_id == "release-op-1"
    assert len(writer.calls) == 1

    bridge_third_instance = CuratorBridge(journal_path, _route())
    replay_eval = bridge_third_instance.evaluate_and_record(
        task,
        assessor=lambda _: (_ for _ in ()).throw(AssertionError("assessor must not re-run")),
        current_revisions=(task.task_revision, task.evidence_revision),
        writer_authority=authority,
        writer=writer,
    )
    assert replay_eval.state is BridgeState.RELEASED
    assert replay_eval.external_receipt_id == "release-op-1"
    assert len(writer.calls) == 1


@pytest.mark.parametrize("via", ["evaluate_and_record", "apply_decision_callback"])
def test_given_held_pending_authority_when_re_delivered_with_authority_then_transitions_to_released_once(
    tmp_path: Path,
    via: str,
) -> None:
    bridge = CuratorBridge(tmp_path / "state" / "bridge.sqlite3", _route())
    task = _task(task_id=f"TASK-302-{via}")
    writer = _RecordingWriter()
    authority = _authority(task, operation_id=f"op-late-{via}")

    held = bridge.evaluate_and_record(
        task,
        assessor=lambda _: _all_pass_assessment(),
        current_revisions=(task.task_revision, task.evidence_revision),
        writer_authority=None,
        writer=writer,
    )
    assert held.state is BridgeState.HELD_PENDING_WRITER_AUTHORITY
    assert writer.calls == []

    if via == "evaluate_and_record":
        released = bridge.evaluate_and_record(
            task,
            assessor=lambda _: (_ for _ in ()).throw(AssertionError("assessor must not re-run")),
            current_revisions=(task.task_revision, task.evidence_revision),
            writer_authority=authority,
            writer=writer,
        )
        replay = bridge.evaluate_and_record(
            task,
            assessor=lambda _: (_ for _ in ()).throw(AssertionError("assessor must not re-run")),
            current_revisions=(task.task_revision, task.evidence_revision),
            writer_authority=authority,
            writer=writer,
        )
    else:
        released = bridge.apply_decision_callback(
            task,
            _all_pass_assessment(),
            current_revisions=(task.task_revision, task.evidence_revision),
            writer_authority=authority,
            writer=writer,
        )
        replay = bridge.apply_decision_callback(
            task,
            _all_pass_assessment(),
            current_revisions=(task.task_revision, task.evidence_revision),
            writer_authority=authority,
            writer=writer,
        )

    assert released.state is BridgeState.RELEASED
    assert released.applied is True
    assert replay.state is BridgeState.RELEASED
    assert replay.external_receipt_id == released.external_receipt_id
    assert len(writer.calls) == 1


def test_given_write_attempt_without_current_revision_verification_when_applied_then_fails_closed_with_zero_writes(
    tmp_path: Path,
) -> None:
    bridge = CuratorBridge(tmp_path / "state" / "bridge.sqlite3", _route())
    task = _task(task_id="TASK-303")
    writer = _RecordingWriter()
    authority = _authority(task, operation_id="op-no-rev")

    denied = bridge.apply_decision_callback(
        task,
        _all_pass_assessment(),
        current_revisions=None,
        writer_authority=authority,
        writer=writer,
    )
    assert denied.state is BridgeState.HELD_PENDING_WRITER_AUTHORITY
    assert denied.terminal_reason == "missing_current_revision_verification"
    assert denied.applied is False
    assert writer.calls == []

    denied_resume = bridge.resume_held_decision(
        task,
        writer_authority=authority,
        writer=writer,
        current_revisions=None,
    )
    assert denied_resume.state is BridgeState.HELD_PENDING_WRITER_AUTHORITY
    assert denied_resume.terminal_reason == "missing_current_revision_verification"
    assert denied_resume.applied is False
    assert writer.calls == []

    released = bridge.resume_held_decision(
        task,
        writer_authority=authority,
        writer=writer,
        current_revision_resolver=lambda t: (t.task_revision, t.evidence_revision),
    )
    assert released.state is BridgeState.RELEASED
    assert released.applied is True
    assert len(writer.calls) == 1


@pytest.mark.parametrize(
    "mismatched_revisions",
    [
        ("t-rev-changed", "e-rev-1"),
        ("t-rev-1", "e-rev-changed"),
    ],
)
def test_given_mismatched_revisions_on_resume_when_resumed_then_superseded_with_zero_writes(
    tmp_path: Path,
    mismatched_revisions: tuple[str, str],
) -> None:
    bridge = CuratorBridge(tmp_path / "state" / "bridge.sqlite3", _route())
    task = _task(task_id="TASK-304")
    writer = _RecordingWriter()
    authority = _authority(task, operation_id="op-stale-resume")

    held = bridge.evaluate_and_record(
        task,
        assessor=lambda _: _all_pass_assessment(),
        current_revisions=(task.task_revision, task.evidence_revision),
    )
    assert held.state is BridgeState.HELD_PENDING_WRITER_AUTHORITY

    superseded = bridge.resume_held_decision(
        task,
        writer_authority=authority,
        writer=writer,
        current_revision_resolver=lambda _: mismatched_revisions,
    )
    assert superseded.state is BridgeState.STALE_SUPERSEDED
    assert superseded.terminal_reason == "stale_revision_mismatch"
    assert superseded.applied is False
    assert superseded.requeued_revision_key is not None
    assert writer.calls == []
