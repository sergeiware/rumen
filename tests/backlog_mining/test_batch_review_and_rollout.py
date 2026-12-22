"""Behavioural tests for private Stages 1-3 batch review pipeline and Stage 6 personal rollout."""

from __future__ import annotations

import importlib.util
import json
import sqlite3
import stat
import subprocess
import sys
from contextlib import closing
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import pytest

from rumen.backlog_mining._batch_review_pipeline import (
    BatchManifest,
    BatchReconciliationError,
    BatchReviewLedger,
    CachedRepresentation,
    HttpFetchResult,
    LinkStatus,
    ManifestMember,
    ReasonedReviewEngine,
    ReviewAction,
    ReviewCandidate,
    ReviewProposal,
    ScopedLinkObserver,
    TopicGapClassifier,
    TopicMappingGap,
)
from rumen.backlog_mining._personal_rollout import (
    EvaluationStratum,
    EvaluationSummary,
    HostAuthorizationStatus,
    PersonalRolloutController,
)


def _sample_manifest(batch_id: str = "batch-1") -> BatchManifest:
    return BatchManifest(
        batch_id=batch_id,
        domain="personal",
        source="bookmarks",
        start_sequence=1,
        end_sequence=3,
        base_sha="abc1234",
        policy_revision="pol-v1",
        members=(
            ManifestMember(
                member_id="mem-1",
                domain="personal",
                source="bookmarks",
                item_id="item-1",
                item_revision="rev-1",
                sequence_no=1,
                family_id="fam-1",
                evidence_revision="ev-1",
            ),
            ManifestMember(
                member_id="mem-2",
                domain="personal",
                source="bookmarks",
                item_id="item-2",
                item_revision="rev-1",
                sequence_no=2,
                family_id="fam-2",
                evidence_revision="ev-2",
            ),
            ManifestMember(
                member_id="mem-3",
                domain="personal",
                source="bookmarks",
                item_id="item-3",
                item_revision="rev-1",
                sequence_no=3,
                family_id="fam-3",
                evidence_revision="ev-3",
            ),
        ),
    )


def _sample_candidate(
    member_id: str = "mem-1",
    evidence_revision: str = "ev-1",
) -> ReviewCandidate:
    return ReviewCandidate(
        member_id=member_id,
        family_id="fam-1",
        base_sha="abc1234",
        evidence_revision=evidence_revision,
        policy_revision="pol-v1",
        existing_tasks=("TASK-101",),
        existing_docs=("docs/manual.md",),
        existing_code_refs=("src/module.py",),
    )


def _sample_proposal(
    *,
    action: ReviewAction = ReviewAction.CREATE,
    score: float | None = 80.0,
    rationale: str = "Verified gap against current tasks and docs.",
    reason_code: str = "grounded_improvement",
    target_ref: str | None = None,
) -> ReviewProposal:
    return ReviewProposal(
        action=action,
        score=score,
        rationale=rationale,
        reason_code=reason_code,
        alternatives=("defer", "no"),
        confidence=0.85,
        actor_model="ollama:local-model",
        reconsideration_trigger="revisit_on_new_evidence",
        target_ref=target_ref,
    )


def test_given_manifest_when_replayed_after_crash_then_cursor_advances_without_duplicate_intents(
    tmp_path: Path,
) -> None:
    ledger_dir = tmp_path / "private-ledger"
    ledger_path = ledger_dir / "batch_review.sqlite3"
    ledger = BatchReviewLedger(ledger_path)
    manifest = _sample_manifest()
    now = datetime(2026, 12, 17, 1, 0, tzinfo=UTC)

    assert stat.S_IMODE(ledger_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(ledger_path.stat().st_mode) == 0o600
    assert ledger.get_cursor("personal", "bookmarks") == 0

    with pytest.raises(RuntimeError, match="simulated_crash_before_cursor_advance"):
        ledger.replay_range(manifest, fail_before_cursor_advance=True, now=now)

    assert ledger.get_cursor("personal", "bookmarks") == 0
    assert len(ledger.list_intents("personal", "bookmarks")) == 3

    created_on_recovery, advanced = ledger.replay_range(manifest, now=now)
    assert created_on_recovery == 0
    assert advanced is True
    assert ledger.get_cursor("personal", "bookmarks") == 3
    assert len(ledger.list_intents("personal", "bookmarks")) == 3

    stale_cas = ledger.advance_cursor_cas(
        "personal",
        "bookmarks",
        expected_sequence=0,
        new_sequence=5,
        now=now,
    )
    assert stale_cas is False
    assert ledger.get_cursor("personal", "bookmarks") == 3


def test_given_batch_manifest_when_reconciling_then_exact_partition_passes_and_missing_or_overlap_fails(
    tmp_path: Path,
) -> None:
    ledger = BatchReviewLedger(tmp_path / "ledger.sqlite3")
    manifest = _sample_manifest("batch-reconcile")
    ledger.replay_range(manifest)

    engine = ReasonedReviewEngine()
    engine.evaluate(
        _sample_candidate("mem-1", "ev-1"),
        _sample_proposal(action=ReviewAction.CREATE, score=75.0),
        ledger=ledger,
        batch_id=manifest.batch_id,
    )
    engine.evaluate(
        _sample_candidate("mem-2", "ev-2"),
        _sample_proposal(action=ReviewAction.CREATE, score=55.0),
        ledger=ledger,
        batch_id=manifest.batch_id,
    )

    with pytest.raises(BatchReconciliationError, match="missing_ids=\\['mem-3'\\]"):
        ledger.reconcile_batch(manifest.batch_id)

    engine.evaluate(
        _sample_candidate("mem-3", "ev-3"),
        _sample_proposal(action=ReviewAction.NO, score=None, rationale="Covered by TASK-101."),
        ledger=ledger,
        batch_id=manifest.batch_id,
    )
    report = ledger.reconcile_batch(manifest.batch_id)
    assert report.reconciled is True
    assert report.decided_ids == frozenset({"mem-1", "mem-3"})
    assert report.pending_ids == frozenset({"mem-2"})
    assert (report.decided_ids | report.pending_ids) == manifest.member_ids
    assert (report.decided_ids & report.pending_ids) == frozenset()

    ledger.record_pending(
        manifest.batch_id,
        "mem-1",
        cause="injected_overlap",
        clear_decision=False,
    )
    with pytest.raises(BatchReconciliationError, match="double_counted_ids=\\['mem-1'\\]"):
        ledger.reconcile_batch(manifest.batch_id)


@pytest.mark.parametrize(
    ("bad_url", "resolved_ips", "expected_reason"),
    [
        ("file:///etc/passwd", ("93.184.216.34",), "unsafe_scheme"),
        ("javascript:alert(1)", ("93.184.216.34",), "unsafe_scheme"),
        ("https://user:secret@docs.example.org/page", ("93.184.216.34",), "embedded_credentials"),
        ("https://127.0.0.1/status", ("127.0.0.1",), "disallowed_ip_address"),
        ("https://internal.example.org/a", ("10.0.0.5",), "disallowed_ip_address"),
        ("https://meta.example.org/latest", ("169.254.169.254",), "disallowed_ip_address"),
    ],
)
def test_given_unsafe_url_when_observing_then_rejected_without_fetch(
    bad_url: str,
    resolved_ips: tuple[str, ...],
    expected_reason: str,
) -> None:
    fetch_calls: list[str] = []

    def fetcher(url: str, headers: dict[str, str]) -> HttpFetchResult:
        fetch_calls.append(url)
        return HttpFetchResult(status_code=200, body=b"should not run")

    observer = ScopedLinkObserver(
        resolver=lambda _host: resolved_ips,
        fetcher=fetcher,
    )
    obs = observer.observe(bad_url)
    assert obs.status is LinkStatus.UNSAFE
    assert obs.reason == expected_reason
    assert fetch_calls == []


def test_given_cross_scope_redirect_when_observing_then_rejected_as_unsafe() -> None:
    def fetcher(url: str, _headers: dict[str, str]) -> HttpFetchResult:
        return HttpFetchResult(
            status_code=302,
            headers={"Location": "https://other-host.example.net/steal"},
        )

    observer = ScopedLinkObserver(
        allowed_hosts=("docs.example.org",),
        resolver=lambda _host: ("93.184.216.34",),
        fetcher=fetcher,
    )
    obs = observer.observe("https://docs.example.org/spec")
    assert obs.status is LinkStatus.UNSAFE
    assert obs.reason == "unapproved_cross_scope_redirect"


def test_given_http_200_and_304_when_observing_then_claim_verification_and_cache_are_required() -> (
    None
):
    body = b"Claim: deterministic replay prevents duplicate intents."
    body_hash = sha256(body).hexdigest()

    observer_200 = ScopedLinkObserver(
        allowed_hosts=("docs.example.org",),
        resolver=lambda _host: ("93.184.216.34",),
        fetcher=lambda _url, _headers: HttpFetchResult(
            status_code=200,
            body=body,
            headers={"ETag": '"etag-v1"'},
        ),
    )

    bare_200 = observer_200.observe("https://docs.example.org/spec")
    assert bare_200.http_status == 200
    assert bare_200.status is not LinkStatus.VERIFIED
    assert bare_200.status is LinkStatus.UNAVAILABLE
    assert bare_200.representation_hash == body_hash

    verified_200 = observer_200.observe(
        "https://docs.example.org/spec",
        claim_verifier=lambda raw: (
            (LinkStatus.VERIFIED, "section#replay", "claim_matched")
            if b"deterministic replay" in raw
            else (LinkStatus.CONTRADICTED, "section#replay", "claim_missing")
        ),
    )
    assert verified_200.status is LinkStatus.VERIFIED
    assert verified_200.claim_locator == "section#replay"
    assert verified_200.validator == '"etag-v1"'
    assert verified_200.representation_hash == body_hash
    assert verified_200.checked_at

    observer_304 = ScopedLinkObserver(
        allowed_hosts=("docs.example.org",),
        resolver=lambda _host: ("93.184.216.34",),
        fetcher=lambda _url, _headers: HttpFetchResult(
            status_code=304,
            headers={"ETag": '"etag-v1"'},
        ),
    )
    uncached_304 = observer_304.observe("https://docs.example.org/spec")
    assert uncached_304.http_status == 304
    assert uncached_304.status is LinkStatus.UNAVAILABLE
    assert uncached_304.reason == "http_304_without_cached_representation"

    cached = CachedRepresentation(
        validator='"etag-v1"',
        representation_hash=body_hash,
        body=body,
    )
    cached_304 = observer_304.observe(
        "https://docs.example.org/spec",
        cached=cached,
        claim_verifier=lambda raw: (LinkStatus.VERIFIED, "section#replay", "cached_claim_matched"),
    )
    assert cached_304.http_status == 304
    assert cached_304.status is LinkStatus.VERIFIED
    assert cached_304.validator == '"etag-v1"'
    assert cached_304.representation_hash == body_hash


def test_given_topic_gaps_when_classified_then_ambiguity_cycles_binding_holds_and_idempotency_enforced() -> (
    None
):
    gaps = (
        TopicMappingGap(
            gap_id="g-1",
            scheme="skos-local",
            language="en",
            family="systems",
            label="Queue",
            entity_id="concept-a",
            broader_entity_id="concept-b",
            previous_binding="target-store:old",
            new_binding="target-store:new",
            prior_link_count=4,
        ),
        TopicMappingGap(
            gap_id="g-2",
            scheme="skos-local",
            language="en",
            family="systems",
            label="queue",
            entity_id="concept-b",
            broader_entity_id="concept-a",
        ),
        TopicMappingGap(
            gap_id="g-3",
            scheme="skos-local",
            language="en",
            family="systems",
            label="Work Queue",
            entity_id="concept-a",
        ),
    )

    classifier = TopicGapClassifier()
    first = classifier.classify(gaps)
    assert len(first.groups) == 1
    assert first.groups[0].scheme == "skos-local"
    assert first.groups[0].language == "en"
    assert first.groups[0].family == "systems"
    assert len(first.new_family_keys) == 1

    ambiguous_kinds = {issue.kind for issue in first.ambiguous_aliases}
    assert "ambiguous_label_multi_entity" in ambiguous_kinds
    assert "ambiguous_alias_multi_label" in ambiguous_kinds

    assert len(first.cycle_rejections) == 1
    assert first.cycle_rejections[0].kind == "broader_edge_cycle"
    assert first.cycle_rejections[0].affected_ids == ("concept-a", "concept-b")

    assert len(first.held_binding_changes) == 1
    assert first.held_binding_changes[0].kind == "changed_binding_held"
    assert first.held_binding_changes[0].held is True

    replay = classifier.classify(gaps)
    assert replay.new_family_keys == ()
    assert replay.groups == first.groups


def test_given_scores_and_blank_rationale_when_evaluating_then_thresholds_and_rationale_enforced() -> (
    None
):
    engine = ReasonedReviewEngine()
    candidate = _sample_candidate()

    with pytest.raises(ValueError, match="rationale must be a non-blank string"):
        _sample_proposal(rationale="   ")

    deferred = engine.evaluate(
        candidate,
        _sample_proposal(action=ReviewAction.CREATE, score=40.0),
    )
    assert deferred.is_decided is True
    assert deferred.action is ReviewAction.DEFER

    borderline = engine.evaluate(
        candidate,
        _sample_proposal(action=ReviewAction.CREATE, score=55.0),
    )
    assert borderline.is_pending is True
    assert borderline.pending_cause == "borderline_score"
    assert borderline.action is None

    accepted = engine.evaluate(
        candidate,
        _sample_proposal(action=ReviewAction.CREATE, score=70.0),
    )
    assert accepted.is_decided is True
    assert accepted.action is ReviewAction.CREATE


def test_given_refusal_stale_evidence_and_patch_actions_when_evaluating_then_edits_guarded(
    tmp_path: Path,
) -> None:
    ledger = BatchReviewLedger(tmp_path / "review.sqlite3")
    manifest = _sample_manifest("batch-stage3")
    ledger.replay_range(manifest)
    engine = ReasonedReviewEngine()
    applied_edits: list[tuple[str, ReviewAction, str | None]] = []

    def record_edit(decision) -> None:
        applied_edits.append((decision.member_id, decision.action, decision.target_ref))

    refusal = engine.evaluate(
        _sample_candidate("mem-1", "ev-1"),
        _sample_proposal(
            action=ReviewAction.NO,
            score=None,
            rationale="Existing task TASK-101 already covers this change.",
            reason_code="already_covered",
        ),
        ledger=ledger,
        batch_id=manifest.batch_id,
        apply_edit=record_edit,
    )
    assert refusal.is_decided is True
    assert refusal.is_refusal is True
    assert applied_edits == []

    stale = engine.evaluate(
        _sample_candidate("mem-2", "ev-2"),
        _sample_proposal(
            action=ReviewAction.PATCH_CODE,
            score=88.0,
            target_ref="src/module.py",
        ),
        current_evidence_revision="ev-2-changed",
        ledger=ledger,
        batch_id=manifest.batch_id,
        apply_edit=record_edit,
    )
    assert stale.is_pending is True
    assert stale.pending_cause == "stale_evidence"
    assert applied_edits == []

    for action, target_ref in (
        (ReviewAction.AMEND_TASK, "TASK-101"),
        (ReviewAction.PATCH_DOCS, "docs/manual.md"),
        (ReviewAction.PATCH_CODE, "src/module.py"),
    ):
        decision = engine.evaluate(
            _sample_candidate("mem-3", "ev-3"),
            _sample_proposal(action=action, score=85.0, target_ref=target_ref),
            current_evidence_revision="ev-3",
            ledger=ledger,
            batch_id=manifest.batch_id,
            apply_edit=record_edit,
        )
        assert decision.is_decided is True
        assert decision.action is action

    assert applied_edits == [
        ("mem-3", ReviewAction.AMEND_TASK, "TASK-101"),
        ("mem-3", ReviewAction.PATCH_DOCS, "docs/manual.md"),
        ("mem-3", ReviewAction.PATCH_CODE, "src/module.py"),
    ]
    report = ledger.reconcile_batch(manifest.batch_id)
    assert report.reconciled is True


def test_given_hosts_when_evaluating_rollout_then_authorized_enabled_and_missing_writer_denied_with_d4_hold() -> (
    None
):
    controller = PersonalRolloutController(required_domain="personal")

    enabled = controller.evaluate_host(
        host="host-a",
        effective_domain="personal",
        installed_build="0.2.1",
        domain_authorized=True,
        local_ollama_available=True,
        local_model="local-qwen",
        queue_service_identity="queue-svc-a",
        writer_inventory_present=True,
        writer_authority_present=True,
        rollback_owner="firstmate-owner",
    )
    assert enabled.status is HostAuthorizationStatus.ENABLED
    assert enabled.offers_enabled is True
    assert enabled.d4_hold_active is False
    assert enabled.gaps == ()

    denied = controller.evaluate_host(
        host="host-b",
        effective_domain="personal",
        installed_build="0.2.1",
        domain_authorized=False,
        local_ollama_available=False,
        local_model=None,
        queue_service_identity=None,
        writer_inventory_present=False,
        writer_authority_present=False,
        rollback_owner="firstmate-owner",
    )
    assert denied.status is HostAuthorizationStatus.DENIED
    assert denied.offers_enabled is False
    assert denied.d4_hold_active is True
    assert set(denied.gaps) == {
        "missing_domain_authorization",
        "local_ollama_unavailable",
        "missing_queue_service_identity",
        "missing_writer_inventory_d4_hold",
        "missing_writer_authority_d4_hold",
    }


def test_given_evaluation_summaries_when_checking_gate_then_enforces_invariants_regressions_and_baseline_freeze() -> (
    None
):
    controller = PersonalRolloutController()

    passing = controller.evaluate_gate(
        EvaluationSummary(
            total_members=20,
            decided_or_pending_members=20,
            privacy_violations=0,
            unsupported_releases=0,
            duplicate_claims=0,
            strata=(
                EvaluationStratum(
                    name="engineering",
                    labeled_count=20,
                    baseline_precision=0.80,
                    candidate_precision=0.85,
                    baseline_missed_positive_rate=0.10,
                    candidate_missed_positive_rate=0.08,
                ),
            ),
        )
    )
    assert passing.passed is True
    assert passing.baseline_frozen is False
    assert passing.coverage_ratio == 1.0

    failing_invariants = controller.evaluate_gate(
        EvaluationSummary(
            total_members=20,
            decided_or_pending_members=19,
            privacy_violations=1,
            unsupported_releases=1,
            duplicate_claims=1,
            strata=(
                EvaluationStratum(
                    name="engineering",
                    labeled_count=20,
                    baseline_precision=0.80,
                    candidate_precision=0.70,
                    baseline_missed_positive_rate=0.10,
                    candidate_missed_positive_rate=0.15,
                ),
            ),
        )
    )
    assert failing_invariants.passed is False
    assert any("incomplete_coverage" in r for r in failing_invariants.reasons)
    assert any("privacy_violations" in r for r in failing_invariants.reasons)
    assert any("unsupported_releases" in r for r in failing_invariants.reasons)
    assert any("duplicate_claims" in r for r in failing_invariants.reasons)
    assert "precision_regression:engineering" in failing_invariants.reasons
    assert "missed_positive_regression:engineering" in failing_invariants.reasons

    frozen_inconclusive = controller.evaluate_gate(
        EvaluationSummary(
            total_members=10,
            decided_or_pending_members=10,
            privacy_violations=0,
            unsupported_releases=0,
            duplicate_claims=0,
            strata=(
                EvaluationStratum(
                    name="small-stratum",
                    labeled_count=3,
                    baseline_precision=0.80,
                    candidate_precision=0.90,
                    baseline_missed_positive_rate=0.10,
                    candidate_missed_positive_rate=0.05,
                    min_samples=10,
                ),
                EvaluationStratum(
                    name="empty-stratum",
                    labeled_count=0,
                    baseline_precision=None,
                    candidate_precision=None,
                    baseline_missed_positive_rate=None,
                    candidate_missed_positive_rate=None,
                ),
            ),
        )
    )
    assert frozen_inconclusive.passed is False
    assert frozen_inconclusive.baseline_frozen is True
    assert frozen_inconclusive.inconclusive_strata == ("small-stratum",)
    assert frozen_inconclusive.unmeasured_strata == ("empty-stratum",)


def test_given_enabled_host_when_rolled_back_then_offers_stop_receipts_retained_and_claims_preserved() -> (
    None
):
    controller = PersonalRolloutController()
    controller.evaluate_host(
        host="host-a",
        effective_domain="personal",
        installed_build="0.2.1",
        domain_authorized=True,
        local_ollama_available=True,
        local_model="local-qwen",
        queue_service_identity="queue-svc-a",
        writer_inventory_present=True,
        writer_authority_present=True,
        rollback_owner="firstmate-owner",
    )
    controller.record_receipt("host-a", "rcpt-001")
    controller.record_receipt("host-a", "rcpt-002")
    controller.record_claimed_task("host-a", "TASK-101")
    controller.record_claimed_task("host-a", "TASK-102")

    receipt = controller.rollback("host-a", "policy_breach_detected")
    host_after = controller.get_host("host-a")
    assert host_after is not None
    assert host_after.status is HostAuthorizationStatus.ROLLED_BACK
    assert host_after.offers_enabled is False
    assert receipt.offers_stopped is True
    assert receipt.retained_receipt_ids == ("rcpt-001", "rcpt-002")
    assert receipt.claimed_work_undone == 0
    assert receipt.claimed_task_ids_preserved == ("TASK-101", "TASK-102")


def test_given_rollout_check_cli_when_invoked_then_outputs_valid_json_receipt_and_preserves_d4_hold(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "scripts/ops/curation_rollout_check.py"
    if not script_path.exists():
        pytest.skip("private ops script not included in public export")
    completed = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--state-path",
            str(tmp_path / "rollout_state.sqlite3"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["mode"] == "diagnostic"
    assert payload["d4_writer_hold_active"] is True
    assert payload["offers_enabled"] is False
    assert payload["status"] == "denied"
    assert "backlog_routes" in payload["checks"]
    assert "review_db" in payload["checks"]
    assert "ollama" in payload["checks"]
    assert payload["checks"]["writer_authority"]["d4_hold_active"] is True


def test_given_unchecked_cursor_advance_when_batch_missing_wrong_scope_noncontiguous_or_missing_intents_then_rejected(
    tmp_path: Path,
) -> None:
    ledger = BatchReviewLedger(tmp_path / "ledger.sqlite3")
    manifest = _sample_manifest("batch-1")
    now = datetime(2026, 12, 17, 1, 0, tzinfo=UTC)

    assert (
        ledger.advance_cursor_cas(
            "personal",
            "bookmarks",
            expected_sequence=0,
            new_sequence=99,
            batch_id=None,
            now=now,
        )
        is False
    )
    assert ledger.get_cursor("personal", "bookmarks") == 0

    assert (
        ledger.advance_cursor_cas(
            "personal",
            "bookmarks",
            expected_sequence=0,
            new_sequence=99,
            batch_id="nonexistent-batch",
            now=now,
        )
        is False
    )
    assert ledger.get_cursor("personal", "bookmarks") == 0

    ledger.persist_manifest_and_intents(manifest, now=now)

    assert (
        ledger.advance_cursor_cas(
            "other-domain",
            "bookmarks",
            expected_sequence=0,
            new_sequence=3,
            batch_id=manifest.batch_id,
            now=now,
        )
        is False
    )
    assert (
        ledger.advance_cursor_cas(
            "personal",
            "other-source",
            expected_sequence=0,
            new_sequence=3,
            batch_id=manifest.batch_id,
            now=now,
        )
        is False
    )
    assert ledger.get_cursor("personal", "bookmarks") == 0

    assert (
        ledger.advance_cursor_cas(
            "personal",
            "bookmarks",
            expected_sequence=0,
            new_sequence=99,
            batch_id=manifest.batch_id,
            now=now,
        )
        is False
    )
    assert ledger.get_cursor("personal", "bookmarks") == 0

    gapped_manifest = BatchManifest(
        batch_id="batch-gapped",
        domain="personal",
        source="bookmarks",
        start_sequence=5,
        end_sequence=6,
        base_sha="abc1234",
        policy_revision="pol-v1",
        members=(
            ManifestMember(
                member_id="mem-5",
                domain="personal",
                source="bookmarks",
                item_id="item-5",
                item_revision="rev-1",
                sequence_no=5,
                family_id="fam-5",
                evidence_revision="ev-5",
            ),
            ManifestMember(
                member_id="mem-6",
                domain="personal",
                source="bookmarks",
                item_id="item-6",
                item_revision="rev-1",
                sequence_no=6,
                family_id="fam-6",
                evidence_revision="ev-6",
            ),
        ),
    )
    ledger.persist_manifest_and_intents(gapped_manifest, now=now)
    assert (
        ledger.advance_cursor_cas(
            "personal",
            "bookmarks",
            expected_sequence=0,
            new_sequence=6,
            batch_id=gapped_manifest.batch_id,
            now=now,
        )
        is False
    )
    assert ledger.get_cursor("personal", "bookmarks") == 0

    with closing(sqlite3.connect(ledger.db_path)) as db, db:
        db.execute(
            "DELETE FROM member_intents WHERE domain = ? AND source = ? AND member_id = ?",
            ("personal", "bookmarks", "mem-2"),
        )
    assert (
        ledger.advance_cursor_cas(
            "personal",
            "bookmarks",
            expected_sequence=0,
            new_sequence=3,
            batch_id=manifest.batch_id,
            now=now,
        )
        is False
    )
    assert ledger.get_cursor("personal", "bookmarks") == 0

    ledger.persist_manifest_and_intents(manifest, now=now)
    assert (
        ledger.advance_cursor_cas(
            "personal",
            "bookmarks",
            expected_sequence=0,
            new_sequence=3,
            batch_id=manifest.batch_id,
            now=now,
        )
        is True
    )
    assert ledger.get_cursor("personal", "bookmarks") == 3


def test_given_rolled_back_host_when_refreshed_restarted_and_recovered_then_hold_persists_until_passing_gate(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "rollout-state"
    state_db = state_dir / "rollout.sqlite3"
    controller = PersonalRolloutController(required_domain="personal", state_path=state_db)

    assert stat.S_IMODE(state_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(state_db.stat().st_mode) == 0o600

    host_kwargs = {
        "host": "host-a",
        "effective_domain": "personal",
        "installed_build": "0.2.1",
        "domain_authorized": True,
        "local_ollama_available": True,
        "local_model": "local-qwen",
        "queue_service_identity": "queue-svc-a",
        "writer_inventory_present": True,
        "writer_authority_present": True,
        "rollback_owner": "firstmate-owner",
    }

    enabled = controller.evaluate_host(**host_kwargs)
    assert enabled.status is HostAuthorizationStatus.ENABLED
    assert enabled.offers_enabled is True

    controller.rollback("host-a", "regression_detected")

    refreshed = controller.evaluate_host(**host_kwargs)
    assert refreshed.status is HostAuthorizationStatus.ROLLED_BACK
    assert refreshed.offers_enabled is False
    assert "rollback_hold_active" in refreshed.gaps

    restarted = PersonalRolloutController(required_domain="personal", state_path=state_db)
    assert restarted.is_rollback_held("host-a") is True
    refreshed_after_restart = restarted.evaluate_host(**host_kwargs)
    assert refreshed_after_restart.status is HostAuthorizationStatus.ROLLED_BACK
    assert refreshed_after_restart.offers_enabled is False
    assert "rollback_hold_active" in refreshed_after_restart.gaps

    failing_gate = restarted.evaluate_gate(
        EvaluationSummary(
            total_members=10,
            decided_or_pending_members=9,
            privacy_violations=0,
            unsupported_releases=0,
            duplicate_claims=0,
            strata=(),
        )
    )
    assert failing_gate.passed is False
    with pytest.raises(ValueError, match="evaluation gate has not passed"):
        restarted.recover_host(
            "host-a",
            reason="premature_recovery",
            evaluation=failing_gate,
            actor="operator-a",
        )
    assert restarted.is_rollback_held("host-a") is True
    assert restarted.list_recovery_receipts("host-a") == []

    passing_gate = restarted.evaluate_gate(
        EvaluationSummary(
            total_members=20,
            decided_or_pending_members=20,
            privacy_violations=0,
            unsupported_releases=0,
            duplicate_claims=0,
            strata=(
                EvaluationStratum(
                    name="engineering",
                    labeled_count=20,
                    baseline_precision=0.80,
                    candidate_precision=0.86,
                    baseline_missed_positive_rate=0.10,
                    candidate_missed_positive_rate=0.07,
                ),
            ),
        )
    )
    assert passing_gate.passed is True

    recovered = restarted.recover_host(
        "host-a",
        reason="gate_verified_green",
        evaluation=passing_gate,
        actor="operator-a",
    )
    assert recovered.status is HostAuthorizationStatus.ENABLED
    assert recovered.offers_enabled is True
    assert "rollback_hold_active" not in recovered.gaps
    assert restarted.is_rollback_held("host-a") is False

    third_instance = PersonalRolloutController(required_domain="personal", state_path=state_db)
    assert third_instance.is_rollback_held("host-a") is False
    receipts = third_instance.list_recovery_receipts("host-a")
    assert len(receipts) == 1
    assert receipts[0]["reason"] == "gate_verified_green"
    assert receipts[0]["actor"] == "operator-a"
    assert receipts[0]["evaluation_passed"] is True


def _load_rollout_check_module():
    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "scripts/ops/curation_rollout_check.py"
    if not script_path.exists():
        pytest.skip("private ops script not included in public export")
    spec = importlib.util.spec_from_file_location("curation_rollout_check_mod", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_given_rollout_check_probes_when_ollama_and_config_vary_then_reports_real_state_and_shadow_batch(
    tmp_path: Path,
) -> None:
    mod = _load_rollout_check_module()
    fake_repo = tmp_path / "repo"
    (fake_repo / "config").mkdir(parents=True)
    (fake_repo / "config/backlog_routes.toml").write_text(
        'domain = "personal"\n[stores]\n"primary-store" = "/tmp/store"\n',
        encoding="utf-8",
    )
    curation_cfg = fake_repo / "config/backlog_curation.toml"
    curation_cfg.write_text(
        'queue_service_identity = "queue-svc-local"\n'
        'writer_inventory = ["writer-primary"]\n'
        "writer_authority_present = false\n",
        encoding="utf-8",
    )
    scheduler_state = tmp_path / "scheduler_status.json"
    scheduler_state.write_text(json.dumps({"status": "running"}), encoding="utf-8")

    def healthy_ollama(_url: str, _timeout: float) -> bytes:
        return json.dumps({"models": [{"name": "qwen3:8b"}, {"name": "llama3:8b"}]}).encode("utf-8")

    receipt_ok = mod.collect_rollout_receipt(
        repo_root=fake_repo,
        review_db_path=tmp_path / "missing_review.sqlite3",
        curation_config_path=curation_cfg,
        scheduler_state_path=scheduler_state,
        rollout_state_path=tmp_path / "rollout_state_ok.sqlite3",
        host="host-test",
        ollama_fetcher=healthy_ollama,
        shadow_batch=True,
    )
    assert receipt_ok["mode"] == "diagnostic"
    assert receipt_ok["checks"]["ollama"]["available"] is True
    assert receipt_ok["checks"]["ollama"]["reachable"] is True
    assert receipt_ok["checks"]["ollama"]["models"] == ["llama3:8b", "qwen3:8b"]
    assert receipt_ok["checks"]["ollama"]["selected_model"] == "llama3:8b"
    assert receipt_ok["checks"]["curation_config"]["queue_service_identity"] == "queue-svc-local"
    assert receipt_ok["checks"]["writer_authority"]["inventory_present"] is True
    assert receipt_ok["checks"]["writer_authority"]["authority_present"] is False
    assert receipt_ok["d4_writer_hold_active"] is True
    assert receipt_ok["offers_enabled"] is False
    assert "missing_writer_authority_d4_hold" in receipt_ok["gaps"]
    assert "missing_queue_service_identity" not in receipt_ok["gaps"]

    shadow = receipt_ok["shadow_batch"]
    assert shadow["executed"] is True
    assert shadow["read_only"] is True
    assert shadow["live_stores_mutated"] is False
    assert shadow["reconciled"] is True
    assert shadow["cursor_after"] == 2
    assert shadow["bridge_state"] == "held_pending_writer_authority"
    assert shadow["bridge_applied"] is False
    assert shadow["d4_hold_preserved"] is True

    def unreachable_ollama(_url: str, _timeout: float) -> bytes:
        raise ConnectionRefusedError("connection refused")

    receipt_down = mod.collect_rollout_receipt(
        repo_root=fake_repo,
        review_db_path=tmp_path / "missing_review.sqlite3",
        curation_config_path=tmp_path / "absent_config.toml",
        scheduler_state_path=tmp_path / "absent_scheduler.json",
        rollout_state_path=tmp_path / "rollout_state_down.sqlite3",
        host="host-test",
        ollama_fetcher=unreachable_ollama,
        shadow_batch=False,
    )
    assert receipt_down["checks"]["ollama"]["available"] is False
    assert receipt_down["checks"]["ollama"]["reachable"] is False
    assert receipt_down["checks"]["ollama"]["models"] == []
    assert "ConnectionRefusedError" in (receipt_down["checks"]["ollama"]["error"] or "")
    assert "local_ollama_unavailable" in receipt_down["gaps"]
    assert "missing_queue_service_identity" in receipt_down["gaps"]
    assert "missing_writer_inventory_d4_hold" in receipt_down["gaps"]
    assert "shadow_batch" not in receipt_down

    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "scripts/ops/curation_rollout_check.py"
    completed = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--shadow-batch",
            "--state-path",
            str(tmp_path / "cli_rollout_state.sqlite3"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    cli_payload = json.loads(completed.stdout)
    assert cli_payload["mode"] == "diagnostic"
    assert cli_payload["d4_writer_hold_active"] is True
    assert cli_payload["shadow_batch"]["reconciled"] is True
    assert cli_payload["shadow_batch"]["d4_hold_preserved"] is True


def test_given_reused_member_id_with_new_revision_in_next_batch_when_persisted_and_advanced_then_exact_revision_intent_required(
    tmp_path: Path,
) -> None:
    ledger = BatchReviewLedger(tmp_path / "ledger.sqlite3")
    now = datetime(2026, 12, 17, 2, 0, tzinfo=UTC)

    batch_1 = _sample_manifest("batch-1")
    created_1, advanced_1 = ledger.replay_range(batch_1, now=now)
    assert created_1 == 3
    assert advanced_1 is True
    assert ledger.get_cursor("personal", "bookmarks") == 3

    batch_2 = BatchManifest(
        batch_id="batch-2",
        domain="personal",
        source="bookmarks",
        start_sequence=4,
        end_sequence=4,
        base_sha="def5678",
        policy_revision="pol-v1",
        members=(
            ManifestMember(
                member_id="mem-1",
                domain="personal",
                source="bookmarks",
                item_id="item-1",
                item_revision="rev-2",
                sequence_no=4,
                family_id="fam-1",
                evidence_revision="ev-1-v2",
            ),
        ),
    )

    created_2 = ledger.persist_manifest_and_intents(batch_2, now=now)
    assert created_2 == 1
    intents = ledger.list_intents("personal", "bookmarks")
    assert len(intents) == 4
    seq4_intents = [row for row in intents if row["batch_id"] == "batch-2"]
    assert len(seq4_intents) == 1
    assert seq4_intents[0]["sequence_no"] == 4
    assert seq4_intents[0]["member_id"] == "mem-1"
    assert seq4_intents[0]["item_revision"] == "rev-2"
    assert seq4_intents[0]["evidence_revision"] == "ev-1-v2"

    created_replay = ledger.persist_manifest_and_intents(batch_2, now=now)
    assert created_replay == 0
    assert len(ledger.list_intents("personal", "bookmarks")) == 4

    conflicting_batch_2 = BatchManifest(
        batch_id="batch-2",
        domain="personal",
        source="bookmarks",
        start_sequence=4,
        end_sequence=4,
        base_sha="def5678",
        policy_revision="pol-v1",
        members=(
            ManifestMember(
                member_id="mem-1",
                domain="personal",
                source="bookmarks",
                item_id="item-1",
                item_revision="rev-3",
                sequence_no=4,
                family_id="fam-1",
                evidence_revision="ev-1-v3",
            ),
        ),
    )
    with pytest.raises(ValueError, match="conflicting manifest member revision"):
        ledger.persist_manifest_and_intents(conflicting_batch_2, now=now)

    with closing(sqlite3.connect(ledger.db_path)) as db, db:
        db.execute(
            "DELETE FROM member_intents WHERE batch_id = ? AND member_id = ?",
            ("batch-2", "mem-1"),
        )
    assert (
        ledger.advance_cursor_cas(
            "personal",
            "bookmarks",
            expected_sequence=3,
            new_sequence=4,
            batch_id="batch-2",
            now=now,
        )
        is False
    )
    assert ledger.get_cursor("personal", "bookmarks") == 3

    with closing(sqlite3.connect(ledger.db_path)) as db, db:
        db.execute(
            """
            INSERT INTO member_intents (
                domain, source, batch_id, sequence_no, member_id,
                item_id, item_revision, evidence_revision, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "personal",
                "bookmarks",
                "batch-2",
                4,
                "mem-1",
                "item-1",
                "rev-2",
                "ev-wrong",
                now.isoformat(),
            ),
        )
    assert (
        ledger.advance_cursor_cas(
            "personal",
            "bookmarks",
            expected_sequence=3,
            new_sequence=4,
            batch_id="batch-2",
            now=now,
        )
        is False
    )
    assert ledger.get_cursor("personal", "bookmarks") == 3

    with closing(sqlite3.connect(ledger.db_path)) as db, db:
        db.execute(
            "DELETE FROM member_intents WHERE batch_id = ? AND member_id = ?",
            ("batch-2", "mem-1"),
        )
    assert ledger.persist_manifest_and_intents(batch_2, now=now) == 1
    assert (
        ledger.advance_cursor_cas(
            "personal",
            "bookmarks",
            expected_sequence=3,
            new_sequence=4,
            batch_id="batch-2",
            now=now,
        )
        is True
    )
    assert ledger.get_cursor("personal", "bookmarks") == 4


def test_given_persisted_rollback_hold_in_shared_state_when_rollout_check_runs_then_reports_rolled_back_until_gated_recovery(
    tmp_path: Path,
) -> None:
    mod = _load_rollout_check_module()
    shared_state = tmp_path / "shared_state" / "rollout_state.sqlite3"
    fake_repo = tmp_path / "repo"
    (fake_repo / "config").mkdir(parents=True)
    (fake_repo / "config/backlog_routes.toml").write_text(
        'domain = "personal"\n[stores]\n"primary-store" = "/tmp/store"\n',
        encoding="utf-8",
    )
    curation_cfg = fake_repo / "config/backlog_curation.toml"
    curation_cfg.write_text(
        'queue_service_identity = "queue-svc-local"\n'
        'writer_inventory = ["writer-primary"]\n'
        "writer_authority_present = false\n",
        encoding="utf-8",
    )
    scheduler_state = tmp_path / "scheduler_status.json"
    scheduler_state.write_text(json.dumps({"status": "running"}), encoding="utf-8")

    def healthy_ollama(_url: str, _timeout: float) -> bytes:
        return json.dumps({"models": [{"name": "qwen3:8b"}]}).encode("utf-8")

    controller = PersonalRolloutController(required_domain="personal", state_path=shared_state)
    controller.evaluate_host(
        host="host-shared",
        effective_domain="personal",
        installed_build="0.2.1",
        domain_authorized=True,
        local_ollama_available=True,
        local_model="qwen3:8b",
        queue_service_identity="queue-svc-local",
        writer_inventory_present=True,
        writer_authority_present=True,
        rollback_owner="firstmate-owner",
    )
    controller.rollback("host-shared", "shared_ledger_regression")

    rolled_back_receipt = mod.collect_rollout_receipt(
        repo_root=fake_repo,
        review_db_path=tmp_path / "missing_review.sqlite3",
        curation_config_path=curation_cfg,
        scheduler_state_path=scheduler_state,
        rollout_state_path=shared_state,
        host="host-shared",
        ollama_fetcher=healthy_ollama,
        shadow_batch=False,
    )
    assert rolled_back_receipt["mode"] == "diagnostic"
    assert rolled_back_receipt["status"] == "rolled_back"
    assert rolled_back_receipt["offers_enabled"] is False
    assert "rollback_hold_active" in rolled_back_receipt["gaps"]
    assert rolled_back_receipt["d4_writer_hold_active"] is True

    restarted_controller = PersonalRolloutController(
        required_domain="personal",
        state_path=shared_state,
    )
    passing_gate = restarted_controller.evaluate_gate(
        EvaluationSummary(
            total_members=20,
            decided_or_pending_members=20,
            privacy_violations=0,
            unsupported_releases=0,
            duplicate_claims=0,
            strata=(
                EvaluationStratum(
                    name="engineering",
                    labeled_count=20,
                    baseline_precision=0.80,
                    candidate_precision=0.86,
                    baseline_missed_positive_rate=0.10,
                    candidate_missed_positive_rate=0.07,
                ),
            ),
        )
    )
    assert passing_gate.passed is True
    restarted_controller.recover_host(
        "host-shared",
        reason="verified_green_gate",
        evaluation=passing_gate,
        actor="operator-a",
    )

    recovered_receipt = mod.collect_rollout_receipt(
        repo_root=fake_repo,
        review_db_path=tmp_path / "missing_review.sqlite3",
        curation_config_path=curation_cfg,
        scheduler_state_path=scheduler_state,
        rollout_state_path=shared_state,
        host="host-shared",
        ollama_fetcher=healthy_ollama,
        shadow_batch=False,
    )
    assert recovered_receipt["mode"] == "diagnostic"
    assert recovered_receipt["status"] == "denied"
    assert recovered_receipt["offers_enabled"] is False
    assert "rollback_hold_active" not in recovered_receipt["gaps"]
    assert recovered_receipt["d4_writer_hold_active"] is True


def _seed_legacy_534ca97_ledger(db_path: Path, *, now: datetime) -> BatchManifest:
    manifest = _sample_manifest()
    ts = now.isoformat()
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute(
            """
            CREATE TABLE source_cursors (
                domain TEXT NOT NULL,
                source TEXT NOT NULL,
                committed_sequence INTEGER NOT NULL,
                last_batch_id TEXT,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (domain, source)
            )
            """
        )
        db.execute(
            """
            CREATE TABLE batch_manifests (
                batch_id TEXT PRIMARY KEY,
                domain TEXT NOT NULL,
                source TEXT NOT NULL,
                start_sequence INTEGER NOT NULL,
                end_sequence INTEGER NOT NULL,
                base_sha TEXT NOT NULL,
                policy_revision TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        db.execute(
            """
            CREATE TABLE manifest_members (
                batch_id TEXT NOT NULL,
                member_id TEXT NOT NULL,
                domain TEXT NOT NULL,
                source TEXT NOT NULL,
                item_id TEXT NOT NULL,
                item_revision TEXT NOT NULL,
                sequence_no INTEGER NOT NULL,
                family_id TEXT,
                evidence_revision TEXT,
                is_tombstone INTEGER NOT NULL DEFAULT 0,
                urls_json TEXT NOT NULL,
                PRIMARY KEY (batch_id, member_id)
            )
            """
        )
        db.execute(
            """
            CREATE TABLE member_intents (
                domain TEXT NOT NULL,
                source TEXT NOT NULL,
                member_id TEXT NOT NULL,
                batch_id TEXT NOT NULL,
                sequence_no INTEGER NOT NULL,
                item_id TEXT NOT NULL,
                item_revision TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (domain, source, member_id)
            )
            """
        )
        db.execute(
            """
            INSERT INTO source_cursors (domain, source, committed_sequence, last_batch_id, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (manifest.domain, manifest.source, 3, manifest.batch_id, ts),
        )
        db.execute(
            """
            INSERT INTO batch_manifests (
                batch_id, domain, source, start_sequence, end_sequence,
                base_sha, policy_revision, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                manifest.batch_id,
                manifest.domain,
                manifest.source,
                manifest.start_sequence,
                manifest.end_sequence,
                manifest.base_sha,
                manifest.policy_revision,
                ts,
            ),
        )
        for member in manifest.members:
            db.execute(
                """
                INSERT INTO manifest_members (
                    batch_id, member_id, domain, source, item_id, item_revision,
                    sequence_no, family_id, evidence_revision, is_tombstone, urls_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    manifest.batch_id,
                    member.member_id,
                    member.domain,
                    member.source,
                    member.item_id,
                    member.item_revision,
                    member.sequence_no,
                    member.family_id,
                    member.evidence_revision,
                    int(member.is_tombstone),
                    json.dumps(list(member.urls)),
                ),
            )
            db.execute(
                """
                INSERT INTO member_intents (
                    domain, source, member_id, batch_id, sequence_no,
                    item_id, item_revision, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    member.domain,
                    member.source,
                    member.member_id,
                    manifest.batch_id,
                    member.sequence_no,
                    member.item_id,
                    member.item_revision,
                    ts,
                ),
            )
    return manifest


def test_given_legacy_member_intents_table_when_reopened_then_upgrades_transactionally_and_supports_replay_and_changed_revisions(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 12, 17, 8, 30, tzinfo=UTC)
    db_path = tmp_path / "legacy_ledger.sqlite3"
    manifest = _seed_legacy_534ca97_ledger(db_path, now=now)

    ledger = BatchReviewLedger(db_path)

    with closing(sqlite3.connect(db_path)) as db:
        db.row_factory = sqlite3.Row
        table_info = db.execute("PRAGMA table_info(member_intents)").fetchall()
        pk_columns = [
            row["name"]
            for row in sorted(table_info, key=lambda r: int(r["pk"]))
            if int(row["pk"]) > 0
        ]
    assert pk_columns == [
        "domain",
        "source",
        "batch_id",
        "sequence_no",
        "member_id",
        "item_revision",
        "evidence_revision",
    ]

    intents = ledger.list_intents("personal", "bookmarks")
    assert len(intents) == 3
    assert [row["evidence_revision"] for row in intents] == ["ev-1", "ev-2", "ev-3"]

    assert ledger.persist_manifest_and_intents(manifest, now=now) == 0

    changed_batch = BatchManifest(
        batch_id="batch-2",
        domain="personal",
        source="bookmarks",
        start_sequence=4,
        end_sequence=4,
        base_sha="def5678",
        policy_revision="pol-v1",
        members=(
            ManifestMember(
                member_id="mem-1",
                domain="personal",
                source="bookmarks",
                item_id="item-1",
                item_revision="rev-2",
                sequence_no=4,
                family_id="fam-1",
                evidence_revision="ev-1-v2",
            ),
        ),
    )
    assert ledger.persist_manifest_and_intents(changed_batch, now=now) == 1
    assert len(ledger.list_intents("personal", "bookmarks")) == 4
    assert (
        ledger.advance_cursor_cas(
            "personal",
            "bookmarks",
            expected_sequence=3,
            new_sequence=4,
            batch_id="batch-2",
            now=now,
        )
        is True
    )
    assert ledger.get_cursor("personal", "bookmarks") == 4


def test_given_ambiguous_or_orphaned_legacy_member_intents_when_reopened_then_fails_closed_without_partial_upgrade(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 12, 17, 8, 30, tzinfo=UTC)

    orphaned_db = tmp_path / "orphaned_legacy.sqlite3"
    _seed_legacy_534ca97_ledger(orphaned_db, now=now)
    with closing(sqlite3.connect(orphaned_db)) as db, db:
        db.execute("DELETE FROM manifest_members WHERE member_id = ?", ("mem-2",))
    with pytest.raises(ValueError, match="ambiguous or missing manifest_members row"):
        BatchReviewLedger(orphaned_db)
    with closing(sqlite3.connect(orphaned_db)) as db:
        cols = {row[1] for row in db.execute("PRAGMA table_info(member_intents)").fetchall()}
    assert "evidence_revision" not in cols

    mismatched_db = tmp_path / "mismatched_legacy.sqlite3"
    _seed_legacy_534ca97_ledger(mismatched_db, now=now)
    with closing(sqlite3.connect(mismatched_db)) as db, db:
        db.execute(
            "UPDATE manifest_members SET item_revision = ? WHERE member_id = ?",
            ("rev-conflict", "mem-1"),
        )
    with pytest.raises(ValueError, match="mismatched manifest_members metadata"):
        BatchReviewLedger(mismatched_db)
    with closing(sqlite3.connect(mismatched_db)) as db:
        cols = {row[1] for row in db.execute("PRAGMA table_info(member_intents)").fetchall()}
    assert "evidence_revision" not in cols


def test_given_concurrent_writer_during_legacy_upgrade_then_writer_is_blocked_and_no_commit_is_lost(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 12, 17, 9, 0, tzinfo=UTC)
    db_path = tmp_path / "concurrent_legacy.sqlite3"
    manifest = _seed_legacy_534ca97_ledger(db_path, now=now)

    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute("DELETE FROM member_intents WHERE member_id = ?", ("mem-3",))

    observed: dict[str, object] = {}

    class _ProbingLedger(BatchReviewLedger):
        def _after_member_intents_staged(self, db: sqlite3.Connection) -> None:
            observed["in_transaction"] = db.in_transaction
            with closing(sqlite3.connect(self.db_path, timeout=0.05)) as writer:
                try:
                    writer.execute(
                        """
                        INSERT INTO member_intents (
                            domain, source, member_id, batch_id, sequence_no,
                            item_id, item_revision, created_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            manifest.domain,
                            manifest.source,
                            "mem-3",
                            manifest.batch_id,
                            3,
                            "item-3",
                            "rev-1",
                            now.isoformat(),
                        ),
                    )
                    writer.commit()
                    observed["writer_blocked"] = False
                except sqlite3.OperationalError as exc:
                    observed["writer_blocked"] = True
                    observed["writer_error"] = str(exc)

    ledger = _ProbingLedger(db_path)

    assert observed["in_transaction"] is True
    assert observed["writer_blocked"] is True
    assert "locked" in str(observed["writer_error"]).lower()
    assert len(ledger.list_intents("personal", "bookmarks")) == 2
    assert ledger.persist_manifest_and_intents(manifest, now=now) == 1
    assert len(ledger.list_intents("personal", "bookmarks")) == 3


def test_given_failure_after_staging_during_legacy_upgrade_then_full_transaction_rolls_back(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 12, 17, 9, 0, tzinfo=UTC)
    db_path = tmp_path / "rollback_legacy.sqlite3"
    _seed_legacy_534ca97_ledger(db_path, now=now)

    staged_seen: dict[str, object] = {}

    class _FailingAfterStageLedger(BatchReviewLedger):
        def _after_member_intents_staged(self, db: sqlite3.Connection) -> None:
            staged_seen["in_transaction"] = db.in_transaction
            staged_seen["staged_count"] = int(
                db.execute("SELECT COUNT(*) FROM member_intents_upgraded").fetchone()[0]
            )
            raise RuntimeError("injected post-staging failure")

    with pytest.raises(RuntimeError, match="injected post-staging failure"):
        _FailingAfterStageLedger(db_path)

    assert staged_seen == {"in_transaction": True, "staged_count": 3}

    with closing(sqlite3.connect(db_path)) as db:
        tables = {
            row[0]
            for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
        }
        cols = {row[1] for row in db.execute("PRAGMA table_info(member_intents)").fetchall()}
        count = int(db.execute("SELECT COUNT(*) FROM member_intents").fetchone()[0])
    assert "member_intents_upgraded" not in tables
    assert "evidence_revision" not in cols
    assert count == 3
