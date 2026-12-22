"""Behavioural tests for the private promotion-hold reconciler and guarded CAS release."""

from __future__ import annotations

import json
import stat
import threading
import tomllib
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import pytest

from rumen.backlog_mining._curator_bridge import (
    BridgeRoute,
    BridgeState,
    CuratorBridge,
    FiveJudgmentAssessment,
    HeldTaskRevision,
    JudgmentName,
    JudgmentOutcome,
    JudgmentVerdict,
    WriterAuthorityReceipt,
)
from rumen.backlog_mining._hold_reconciler import (
    CuratorBridgeWriterAdapter,
    FleetScoringInputs,
    InMemoryCasTaskStore,
    PromotionHoldReconciler,
    PromotionHoldRecord,
    ReconciliationOutcomeKind,
    SelectorPredicate,
)


def _route() -> BridgeRoute:
    return BridgeRoute(
        domain="personal",
        authorized_stores=("target-store",),
        firstmate_owner="firstmate-owner",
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


def _scoring() -> FleetScoringInputs:
    return FleetScoringInputs(
        blocking="none",
        reach="session",
        value=5,
        time_criticality=3,
        risk_opportunity=3,
        effort=2,
        confidence=85,
    )


def _held_record(
    task_id: str,
    *,
    external_ref: str | None = "rumen-promotion:automatic-held:op-1",
    priority: int = 3,
    status: str = "open",
    assignee: str = "",
    requires_approval: bool = True,
    autonomous_eligible: bool = False,
    labels: tuple[str, ...] = ("backlog-mined",),
    revision: str = "rev-1",
    metadata: dict[str, object] | None = None,
) -> PromotionHoldRecord:
    base_meta = {
        "requires_approval": requires_approval,
        "autonomous_eligible": autonomous_eligible,
    }
    if metadata is not None:
        base_meta.update(metadata)
    return PromotionHoldRecord(
        task_id=task_id,
        external_ref=external_ref,
        priority=priority,
        status=status,
        assignee=assignee,
        requires_approval=requires_approval,
        autonomous_eligible=autonomous_eligible,
        labels=labels,
        revision=revision,
        metadata=base_meta,
    )


def _held_task_revision(task_id: str, revision: str = "rev-1") -> HeldTaskRevision:
    return HeldTaskRevision(
        domain="personal",
        store_id="target-store",
        task_id=task_id,
        task_revision=revision,
        evidence_revision="ev-rev-1",
        evidence_handles=("ev:claim-1",),
    )


def _authority_for(
    task: HeldTaskRevision,
    *,
    operation_id: str | None = None,
) -> WriterAuthorityReceipt:
    return WriterAuthorityReceipt(
        operation_id=operation_id or f"op-release-{task.task_id}",
        domain=task.domain,
        store_id=task.store_id,
        task_id=task.task_id,
        task_revision=task.task_revision,
        evidence_revision=task.evidence_revision,
        decision_id=task.decision_id,
        owning_writer_id="owning-writer-1",
        authority_nonce=f"nonce-{task.task_id}",
    )


def _wired_bridge(tmp_path: Path, tasks: list[HeldTaskRevision]) -> CuratorBridge:
    bridge = CuratorBridge(tmp_path / "bridge" / "journal.sqlite3", _route())
    for held in tasks:
        receipt = bridge.evaluate_and_record(
            held,
            assessor=lambda _: _all_pass_assessment(),
            current_revisions=(held.task_revision, held.evidence_revision),
        )
        assert receipt.state is BridgeState.HELD_PENDING_WRITER_AUTHORITY
    return bridge


def test_given_eight_p3_promotion_holds_and_unrelated_holds_when_reconciled_then_all_classified_with_one_outcome_per_revision(
    tmp_path: Path,
) -> None:
    eight_holds = [
        _held_record(
            f"TASK-10{i}",
            external_ref=f"rumen-promotion:automatic-held:batch-{i}",
            priority=3,
            status="open",
            requires_approval=True,
            autonomous_eligible=False,
            labels=("backlog-mined",),
            revision=f"rev-{i}",
        )
        for i in range(1, 9)
    ]
    unrelated_holds = [
        _held_record(
            "TASK-201",
            external_ref=None,
            priority=2,
            status="open",
            requires_approval=True,
            autonomous_eligible=False,
            labels=("manual-hold",),
            revision="rev-u1",
        ),
        _held_record(
            "TASK-202",
            external_ref="manual:ops-gate",
            priority=3,
            status="open",
            requires_approval=True,
            autonomous_eligible=False,
            labels=("needs-human",),
            revision="rev-u2",
        ),
    ]
    all_records = [*eight_holds, *unrelated_holds]
    store = InMemoryCasTaskStore(all_records)

    authorities: dict[str, WriterAuthorityReceipt] = {}
    scoring_by_task: dict[str, FleetScoringInputs] = {}
    held_tasks: dict[str, HeldTaskRevision] = {}
    assessments: dict[str, FiveJudgmentAssessment] = {}
    for record in eight_holds[:3]:
        held = _held_task_revision(record.task_id, record.revision)
        held_tasks[record.task_id] = held
        authorities[record.task_id] = _authority_for(held)
        scoring_by_task[record.task_id] = _scoring()
        assessments[record.task_id] = _all_pass_assessment()

    bridge = _wired_bridge(tmp_path, list(held_tasks.values()))
    ledger_path = tmp_path / "private_state" / "reconciler.sqlite3"
    reconciler = PromotionHoldReconciler(
        ledger_path,
        store_id="target-store",
        domain="personal",
        writer=store,
        bridge=bridge,
    )

    now = datetime(2026, 12, 17, 1, 0, tzinfo=UTC)
    outcomes = reconciler.reconcile_batch(
        all_records,
        authorities=authorities,
        scoring_by_task=scoring_by_task,
        held_tasks=held_tasks,
        assessments=assessments,
        now=now,
    )

    assert len(outcomes) == 10
    by_task = {item.task_id: item for item in outcomes}

    for i in range(1, 4):
        task_id = f"TASK-10{i}"
        assert by_task[task_id].outcome is ReconciliationOutcomeKind.RELEASED
        assert by_task[task_id].native_eligible_before is False
        assert by_task[task_id].ui_eligible_before is False
        assert by_task[task_id].native_eligible_after is True
        assert by_task[task_id].ui_eligible_after is True
        updated = store.get_task(task_id)
        assert updated is not None
        assert updated.requires_approval is False
        assert updated.autonomous_eligible is True
        assert updated.revision == by_task[task_id].new_revision

    for i in range(4, 9):
        task_id = f"TASK-10{i}"
        assert by_task[task_id].outcome is ReconciliationOutcomeKind.RETAIN_NO_AUTHORITY
        assert by_task[task_id].reason == "missing_writer_authority"
        retained = store.get_task(task_id)
        assert retained is not None
        assert retained.requires_approval is True
        assert retained.autonomous_eligible is False
        assert retained.revision == f"rev-{i}"

    for task_id in ("TASK-201", "TASK-202"):
        assert by_task[task_id].outcome is ReconciliationOutcomeKind.RETAIN_UNRELATED
        assert by_task[task_id].reason == "non_promotion_hold"
        untouched = store.get_task(task_id)
        assert untouched is not None
        assert untouched.requires_approval is True
        assert untouched.autonomous_eligible is False

    assert store.release_apply_count == 3
    assert len(reconciler.list_outcomes()) == 10
    assert stat.S_IMODE(ledger_path.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(ledger_path.stat().st_mode) == 0o600


def test_given_authorized_release_when_applied_then_scoring_materialized_flags_cleared_and_reconcile_is_idempotent(
    tmp_path: Path,
) -> None:
    record = _held_record(
        "TASK-101",
        status="deferred",
        labels=("needs-human", "backlog-mined", "keep-me"),
        revision="rev-10",
    )
    store = InMemoryCasTaskStore([record])
    held = _held_task_revision("TASK-101", "rev-10")
    bridge = _wired_bridge(tmp_path, [held])
    reconciler = PromotionHoldReconciler(
        tmp_path / "state" / "ledger.sqlite3",
        store_id="target-store",
        domain="personal",
        writer=store,
        bridge=bridge,
    )
    authority = _authority_for(held)
    scoring = _scoring()

    first = reconciler.reconcile_task(
        record,
        authority=authority,
        scoring_inputs=scoring,
        held_task=held,
        assessment=_all_pass_assessment(),
    )
    assert first.outcome is ReconciliationOutcomeKind.RELEASED
    assert first.new_revision is not None
    assert first.new_revision != "rev-10"
    assert first.scoring_inputs == scoring.to_metadata()

    released = store.get_task("TASK-101")
    assert released is not None
    assert released.status == "open"
    assert released.requires_approval is False
    assert released.autonomous_eligible is True
    assert "needs-human" not in released.labels
    assert "backlog-mined" in released.labels
    assert "keep-me" in released.labels
    for key, value in scoring.to_metadata().items():
        assert released.metadata[key] == value
    assert released.metadata["requires_approval"] is False
    assert released.metadata["autonomous_eligible"] is True
    assert released.metadata["release_operation_id"] == authority.operation_id
    assert released.metadata["authority_decision_id"] == authority.decision_id

    replay = reconciler.reconcile_task(
        record,
        authority=authority,
        scoring_inputs=scoring,
        held_task=held,
        assessment=_all_pass_assessment(),
    )
    assert replay.outcome is ReconciliationOutcomeKind.ALREADY_RECONCILED
    assert replay.reason == "already_reconciled:released"
    assert replay.new_revision == first.new_revision
    assert store.release_apply_count == 1
    assert len(reconciler.list_outcomes()) == 1


def test_given_dual_selectors_when_checked_before_and_after_release_then_native_and_ui_always_agree() -> (
    None
):
    held_open_flags = _held_record(
        "TASK-101", status="open", requires_approval=True, autonomous_eligible=False
    )
    held_deferred = _held_record("TASK-102", status="deferred", labels=("needs-human",))
    held_label_only = _held_record(
        "TASK-103",
        status="open",
        requires_approval=False,
        autonomous_eligible=True,
        labels=("needs-human",),
    )
    assigned_open = _held_record(
        "TASK-104",
        status="open",
        assignee="worker-1",
        requires_approval=False,
        autonomous_eligible=True,
        labels=("backlog-mined",),
    )
    metadata_mismatch = _held_record(
        "TASK-105",
        status="open",
        requires_approval=False,
        autonomous_eligible=True,
        labels=("backlog-mined",),
        metadata={"requires_approval": True, "autonomous_eligible": False},
    )
    clean_released = _held_record(
        "TASK-106",
        status="open",
        assignee="",
        requires_approval=False,
        autonomous_eligible=True,
        labels=("backlog-mined",),
    )

    for ineligible in (
        held_open_flags,
        held_deferred,
        held_label_only,
        assigned_open,
        metadata_mismatch,
    ):
        check = SelectorPredicate.evaluate_both(ineligible)
        assert check.agreed is True
        assert check.both_eligible is False
        assert check.native_reasons
        assert check.ui_reasons

    eligible_check = SelectorPredicate.evaluate_both(clean_released)
    assert eligible_check.agreed is True
    assert eligible_check.both_eligible is True
    assert eligible_check.native_reasons == ()
    assert eligible_check.ui_reasons == ()


def test_given_stale_revision_when_releasing_then_cas_fails_closed_with_zero_mutation(
    tmp_path: Path,
) -> None:
    initial = _held_record("TASK-101", revision="rev-1")
    store = InMemoryCasTaskStore([initial])
    held_102 = _held_task_revision("TASK-102", "rev-1")
    bridge = _wired_bridge(tmp_path, [held_102])
    reconciler = PromotionHoldReconciler(
        tmp_path / "state" / "ledger.sqlite3",
        store_id="target-store",
        domain="personal",
        writer=store,
        bridge=bridge,
    )

    stale_held = _held_task_revision("TASK-101", "rev-0")
    stale_auth = _authority_for(stale_held, operation_id="op-stale-auth")
    out_auth_mismatch = reconciler.reconcile_task(
        initial,
        authority=stale_auth,
        scoring_inputs=_scoring(),
        held_task=stale_held,
        assessment=_all_pass_assessment(),
    )
    assert out_auth_mismatch.outcome is ReconciliationOutcomeKind.RETAIN_STALE_REVISION
    assert out_auth_mismatch.reason == "authority_revision_mismatch"
    assert store.release_apply_count == 0
    assert store.get_task("TASK-101") == initial

    concurrent_snapshot = _held_record("TASK-102", revision="rev-1")
    store.put_task(concurrent_snapshot)
    newer_state = _held_record("TASK-102", revision="rev-2", priority=1)
    store.put_task(newer_state)

    auth_102 = _authority_for(held_102, operation_id="op-concurrent-stale")
    out_cas_mismatch = reconciler.reconcile_task(
        concurrent_snapshot,
        authority=auth_102,
        scoring_inputs=_scoring(),
        held_task=held_102,
        assessment=_all_pass_assessment(),
    )
    assert out_cas_mismatch.outcome is ReconciliationOutcomeKind.RETAIN_STALE_REVISION
    assert out_cas_mismatch.reason == "writer_stale_revision"
    assert store.release_apply_count == 0
    assert store.get_task("TASK-102") == newer_state


def test_given_released_task_when_multiple_workers_race_to_claim_then_strictly_one_wins(
    tmp_path: Path,
) -> None:
    record = _held_record("TASK-101", revision="rev-1")
    store = InMemoryCasTaskStore([record])

    pre_release_claim = store.claim("TASK-101", "early-worker", "rev-1")
    assert pre_release_claim.won is False
    assert pre_release_claim.reason == "selector_ineligible"

    held = _held_task_revision("TASK-101", "rev-1")
    bridge = _wired_bridge(tmp_path, [held])
    reconciler = PromotionHoldReconciler(
        tmp_path / "state" / "ledger.sqlite3",
        store_id="target-store",
        domain="personal",
        writer=store,
        bridge=bridge,
    )
    outcome = reconciler.reconcile_task(
        record,
        authority=_authority_for(held),
        scoring_inputs=_scoring(),
        held_task=held,
        assessment=_all_pass_assessment(),
    )
    assert outcome.outcome is ReconciliationOutcomeKind.RELEASED
    assert outcome.new_revision is not None
    released_revision = outcome.new_revision

    worker_count = 8
    barrier = threading.Barrier(worker_count)

    def _attempt(worker_index: int) -> object:
        barrier.wait()
        return store.claim("TASK-101", f"worker-{worker_index}", released_revision)

    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        results = list(pool.map(_attempt, range(1, worker_count + 1)))

    winners = [res for res in results if res.won]
    losers = [res for res in results if not res.won]

    assert len(winners) == 1
    assert len(losers) == worker_count - 1
    assert all(loser.reason == "stale_revision" for loser in losers)

    winner = winners[0]
    final_task = store.get_task("TASK-101")
    assert final_task is not None
    assert final_task.assignee == winner.worker_id
    assert final_task.status == "in_progress"
    assert final_task.revision == winner.revision

    post_claim_selectors = SelectorPredicate.evaluate_both(final_task)
    assert post_claim_selectors.agreed is True
    assert post_claim_selectors.both_eligible is False


def test_given_curator_bridge_with_writer_adapter_when_evaluated_then_bridge_releases_through_cas_store(
    tmp_path: Path,
) -> None:
    bridge = CuratorBridge(tmp_path / "bridge" / "journal.sqlite3", _route())
    record = _held_record("TASK-101", revision="rev-1")
    adverse_record = _held_record("TASK-102", revision="rev-1")
    store = InMemoryCasTaskStore([record, adverse_record])

    held_ok = _held_task_revision("TASK-101", "rev-1")
    auth_ok = _authority_for(held_ok)
    adapter = CuratorBridgeWriterAdapter(store, {"TASK-101": _scoring()})

    receipt = bridge.evaluate_and_record(
        held_ok,
        assessor=lambda _: _all_pass_assessment(),
        current_revisions=(held_ok.task_revision, held_ok.evidence_revision),
        writer_authority=auth_ok,
        writer=adapter,
    )
    assert receipt.state is BridgeState.RELEASED
    assert receipt.applied is True

    released = store.get_task("TASK-101")
    assert released is not None
    assert SelectorPredicate.evaluate_both(released).both_eligible is True

    held_bad = _held_task_revision("TASK-102", "rev-1")
    adverse = FiveJudgmentAssessment(
        grounded_evidence=_verdict(JudgmentName.GROUNDED_EVIDENCE),
        non_duplicate=_verdict(
            JudgmentName.NON_DUPLICATE,
            outcome=JudgmentOutcome.FAIL,
            reason_code="duplicate_existing",
        ),
        domain_and_route_valid=_verdict(JudgmentName.DOMAIN_AND_ROUTE_VALID),
        actionable_scope=_verdict(JudgmentName.ACTIONABLE_SCOPE),
        safe_without_owner_gate=_verdict(JudgmentName.SAFE_WITHOUT_OWNER_GATE),
        assessor_id="ollama:qwen3",
    )
    bridge_receipt = bridge.evaluate_and_record(
        held_bad,
        assessor=lambda _: adverse,
        current_revisions=(held_bad.task_revision, held_bad.evidence_revision),
    )
    assert bridge_receipt.state is BridgeState.HELD_FIRSTMATE_REVIEW

    reconciler = PromotionHoldReconciler(
        tmp_path / "ledger" / "reconciler.sqlite3",
        store_id="target-store",
        domain="personal",
        writer=store,
        bridge=bridge,
    )
    blocked = reconciler.reconcile_task(
        adverse_record,
        authority=_authority_for(held_bad),
        scoring_inputs=_scoring(),
        held_task=held_bad,
        assessment=_all_pass_assessment(),
    )
    assert blocked.outcome is ReconciliationOutcomeKind.RETAIN_NO_AUTHORITY
    assert blocked.reason == "bridge_state_blocks_release:held_firstmate_review"
    assert store.get_task("TASK-102") == adverse_record


@pytest.mark.parametrize(
    "kwargs",
    [
        {
            "blocking": "invalid",
            "reach": "session",
            "value": 5,
            "time_criticality": 3,
            "risk_opportunity": 3,
            "effort": 2,
            "confidence": 80,
        },
        {
            "blocking": "none",
            "reach": "global",
            "value": 5,
            "time_criticality": 3,
            "risk_opportunity": 3,
            "effort": 2,
            "confidence": 80,
        },
        {
            "blocking": "none",
            "reach": "session",
            "value": 4,
            "time_criticality": 3,
            "risk_opportunity": 3,
            "effort": 2,
            "confidence": 80,
        },
        {
            "blocking": "none",
            "reach": "session",
            "value": True,
            "time_criticality": 3,
            "risk_opportunity": 3,
            "effort": 2,
            "confidence": 80,
        },
        {
            "blocking": "none",
            "reach": "session",
            "value": 5,
            "time_criticality": 3,
            "risk_opportunity": 3,
            "effort": 0,
            "confidence": 80,
        },
        {
            "blocking": "none",
            "reach": "session",
            "value": 5,
            "time_criticality": 3,
            "risk_opportunity": 3,
            "effort": 2,
            "confidence": 101,
        },
        {
            "blocking": "none",
            "reach": "session",
            "value": 5,
            "time_criticality": 3,
            "risk_opportunity": 3,
            "effort": 2,
            "confidence": -1,
        },
    ],
)
def test_given_invalid_fleet_scoring_inputs_when_constructed_then_validation_rejects_bad_anchors_and_scales(
    kwargs: dict[str, object],
) -> None:
    with pytest.raises(ValueError):
        FleetScoringInputs(**kwargs)


def test_given_public_export_manifest_and_pyproject_when_checked_then_reconciler_files_are_public() -> (
    None
):
    root = Path(__file__).parents[2]
    manifest_path = root / "export/public-surface-manifest.json"
    if not manifest_path.exists():
        pytest.skip("public export checkout does not include downstream manifest")
    manifest = json.loads(manifest_path.read_text())
    private_paths = set(manifest["paths"]["private"])
    public_paths = set(manifest["paths"]["public"])

    expected_public = (
        "src/rumen/backlog_mining/_hold_reconciler.py",
        "tests/backlog_mining/test_hold_reconciler.py",
    )
    for rel_path in expected_public:
        assert rel_path in public_paths
        assert rel_path not in private_paths

    pyproject = tomllib.loads((root / "pyproject.toml").read_text())
    excludes = set(pyproject["tool"]["hatch"]["build"]["exclude"])
    for rel_path in expected_public:
        assert f"/{rel_path}" not in excludes


def test_given_omitted_held_task_or_assessment_when_reconciling_then_retained_with_zero_writes(
    tmp_path: Path,
) -> None:
    rec_no_held = _held_record("TASK-401", revision="rev-1")
    rec_no_assess = _held_record("TASK-402", revision="rev-1")
    store = InMemoryCasTaskStore([rec_no_held, rec_no_assess])
    reconciler = PromotionHoldReconciler(
        tmp_path / "state" / "ledger.sqlite3",
        store_id="target-store",
        domain="personal",
        writer=store,
    )

    held_401 = _held_task_revision("TASK-401", "rev-1")
    forged_auth_401 = WriterAuthorityReceipt(
        operation_id="op-forged-401",
        domain=held_401.domain,
        store_id=held_401.store_id,
        task_id=held_401.task_id,
        task_revision=held_401.task_revision,
        evidence_revision="forged-ev-rev",
        decision_id="forged-decision-id",
        owning_writer_id="owning-writer-1",
        authority_nonce="nonce-401",
    )
    out_no_held = reconciler.reconcile_task(
        rec_no_held,
        authority=forged_auth_401,
        scoring_inputs=_scoring(),
        held_task=None,
        assessment=_all_pass_assessment(),
    )
    assert out_no_held.outcome is ReconciliationOutcomeKind.RETAIN_NO_AUTHORITY
    assert out_no_held.reason == "missing_held_task_revision"
    assert store.release_apply_count == 0
    assert store.get_task("TASK-401") == rec_no_held

    held_402 = _held_task_revision("TASK-402", "rev-1")
    out_no_assess = reconciler.reconcile_task(
        rec_no_assess,
        authority=_authority_for(held_402),
        scoring_inputs=_scoring(),
        held_task=held_402,
        assessment=None,
    )
    assert out_no_assess.outcome is ReconciliationOutcomeKind.RETAIN_NO_AUTHORITY
    assert out_no_assess.reason == "missing_five_judgment_assessment"
    assert store.release_apply_count == 0
    assert store.get_task("TASK-402") == rec_no_assess


def test_given_mismatched_evidence_revision_or_decision_id_when_reconciling_then_retained_with_zero_writes(
    tmp_path: Path,
) -> None:
    rec_bad_ev = _held_record("TASK-403", revision="rev-1")
    rec_bad_dec = _held_record("TASK-404", revision="rev-1")
    store = InMemoryCasTaskStore([rec_bad_ev, rec_bad_dec])
    reconciler = PromotionHoldReconciler(
        tmp_path / "state" / "ledger.sqlite3",
        store_id="target-store",
        domain="personal",
        writer=store,
    )

    held_403 = _held_task_revision("TASK-403", "rev-1")
    bad_ev_auth = WriterAuthorityReceipt(
        operation_id="op-bad-ev",
        domain=held_403.domain,
        store_id=held_403.store_id,
        task_id=held_403.task_id,
        task_revision=held_403.task_revision,
        evidence_revision="ev-rev-stale",
        decision_id=held_403.decision_id,
        owning_writer_id="owning-writer-1",
        authority_nonce="nonce-403",
    )
    out_bad_ev = reconciler.reconcile_task(
        rec_bad_ev,
        authority=bad_ev_auth,
        scoring_inputs=_scoring(),
        held_task=held_403,
        assessment=_all_pass_assessment(),
    )
    assert out_bad_ev.outcome is ReconciliationOutcomeKind.RETAIN_STALE_REVISION
    assert out_bad_ev.reason == "authority_evidence_revision_mismatch"
    assert store.release_apply_count == 0
    assert store.get_task("TASK-403") == rec_bad_ev

    held_404 = _held_task_revision("TASK-404", "rev-1")
    bad_dec_auth = WriterAuthorityReceipt(
        operation_id="op-bad-dec",
        domain=held_404.domain,
        store_id=held_404.store_id,
        task_id=held_404.task_id,
        task_revision=held_404.task_revision,
        evidence_revision=held_404.evidence_revision,
        decision_id="unrelated-decision-id",
        owning_writer_id="owning-writer-1",
        authority_nonce="nonce-404",
    )
    out_bad_dec = reconciler.reconcile_task(
        rec_bad_dec,
        authority=bad_dec_auth,
        scoring_inputs=_scoring(),
        held_task=held_404,
        assessment=_all_pass_assessment(),
    )
    assert out_bad_dec.outcome is ReconciliationOutcomeKind.RETAIN_NO_AUTHORITY
    assert out_bad_dec.reason == "authority_decision_id_mismatch"
    assert store.release_apply_count == 0
    assert store.get_task("TASK-404") == rec_bad_dec


def test_given_pending_or_missing_bridge_decision_when_reconciling_then_retained_with_zero_writes(
    tmp_path: Path,
) -> None:
    bridge = CuratorBridge(tmp_path / "bridge" / "journal.sqlite3", _route())
    rec_pending = _held_record("TASK-405", revision="rev-1")
    rec_missing = _held_record("TASK-406", revision="rev-1")
    store = InMemoryCasTaskStore([rec_pending, rec_missing])

    held_pending = _held_task_revision("TASK-405", "rev-1")
    pending_receipt = bridge.evaluate_and_record(held_pending, assessor=None)
    assert pending_receipt.state is BridgeState.PENDING

    reconciler = PromotionHoldReconciler(
        tmp_path / "state" / "ledger.sqlite3",
        store_id="target-store",
        domain="personal",
        writer=store,
        bridge=bridge,
    )

    out_pending = reconciler.reconcile_task(
        rec_pending,
        authority=_authority_for(held_pending),
        scoring_inputs=_scoring(),
        held_task=held_pending,
        assessment=_all_pass_assessment(),
    )
    assert out_pending.outcome is ReconciliationOutcomeKind.RETAIN_NO_AUTHORITY
    assert out_pending.reason == "bridge_state_blocks_release:pending"
    assert store.release_apply_count == 0
    assert store.get_task("TASK-405") == rec_pending

    held_missing = _held_task_revision("TASK-406", "rev-1")
    out_missing = reconciler.reconcile_task(
        rec_missing,
        authority=_authority_for(held_missing),
        scoring_inputs=_scoring(),
        held_task=held_missing,
        assessment=_all_pass_assessment(),
    )
    assert out_missing.outcome is ReconciliationOutcomeKind.RETAIN_NO_AUTHORITY
    assert out_missing.reason == "bridge_decision_missing"
    assert store.release_apply_count == 0
    assert store.get_task("TASK-406") == rec_missing


def test_given_absent_bridge_when_reconciling_then_retained_with_zero_writes(
    tmp_path: Path,
) -> None:
    record = _held_record("TASK-407", revision="rev-1")
    store = InMemoryCasTaskStore([record])
    reconciler = PromotionHoldReconciler(
        tmp_path / "state" / "ledger.sqlite3",
        store_id="target-store",
        domain="personal",
        writer=store,
        bridge=None,
    )
    held = _held_task_revision("TASK-407", "rev-1")
    outcome = reconciler.reconcile_task(
        record,
        authority=_authority_for(held),
        scoring_inputs=_scoring(),
        held_task=held,
        assessment=_all_pass_assessment(),
    )
    assert outcome.outcome is ReconciliationOutcomeKind.RETAIN_NO_AUTHORITY
    assert outcome.reason == "missing_durable_bridge"
    assert outcome.new_revision is None
    assert outcome.native_eligible_after is False
    assert outcome.ui_eligible_after is False
    assert store.release_apply_count == 0
    assert store.get_task("TASK-407") == record
