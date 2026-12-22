"""Triage existing draft candidates through the configured actionability judge."""

from __future__ import annotations

import json
from hashlib import sha256
from math import log10
from pathlib import Path
from typing import Any

from rumen.backlog_mining.judge import LlmActionabilityJudge
from rumen.backlog_mining.promotion import PromotionExecutor
from rumen.config import PipelineConfig
from rumen.storage import CurationStore

ACTOR = "rumen-auto-review"


def _assessment(result: dict[str, Any] | None) -> tuple[float, str, int] | None:
    if result is None:
        return None
    score, rationale, wsjf = (result.get(key) for key in ("score", "rationale", "wsjf"))
    if type(score) not in (int, float) or not 0 <= score <= 100:
        return None
    if not isinstance(rationale, str) or not rationale.strip() or not isinstance(wsjf, dict):
        return None
    keys = ("value", "time_criticality", "risk_reduction", "job_size")
    if set(wsjf) != set(keys):
        return None
    inputs = [wsjf[key] for key in keys]
    if any(type(value) is not int or not 1 <= value <= 10 for value in inputs):
        return None
    value, time_criticality, risk_reduction, job_size = inputs
    ratio = (value + time_criticality + risk_reduction) / job_size
    priority = 2 if 10 * log10(ratio) + 50 >= 46 else 3
    return score, rationale, priority


def review_revision(evidence: object) -> str:
    return sha256(json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def auto_review(store: CurationStore, config: PipelineConfig) -> dict[str, object]:
    judge = LlmActionabilityJudge(
        config.actionability_command_factory, max_calls=config.actionability_max_calls
    )
    pending = []
    counts = {"accepted": 0, "deferred": 0, "left_draft": 0}
    with store.backlog_review() as review:
        drafts = review.list_backlog_candidates(state="draft")
    for draft in drafts:
        identifier = str(draft["id"])
        with store.backlog_review() as review:
            evidence = review.backlog_candidate_review(identifier)
        candidate = evidence["candidate"]
        if candidate["state"] != "draft":
            continue
        revision = review_revision(evidence)
        response = judge.score_draft(
            {
                "draft": candidate["content_snapshot"],
                "source_claims": evidence["internal_context"]["source_snapshot"].get(
                    "source_claims", []
                ),
            }
        )
        result = _assessment(response)
        if (
            result is None
            or config.backlog_auto_defer_score < result[0] < config.backlog_auto_accept_score
        ):
            case = {"candidate_id": candidate["id"], "revision": revision, "reason": "unscored"}
            if result is not None and response is not None:
                case.update(reason="borderline", rubric=response["wsjf"])
            pending.append(case)
            counts["left_draft"] += 1
            continue
        score, rationale, priority = result
        accepted = score >= config.backlog_auto_accept_score
        with store.backlog_review(write=True) as review:
            current = review.backlog_candidate_review(identifier, lock_id=candidate["id"])
            if review_revision(current) != revision:
                pending.append(
                    {"candidate_id": candidate["id"], "revision": revision, "reason": "stale"}
                )
                counts["left_draft"] += int(current["candidate"]["state"] == "draft")
                continue
            review.record_backlog_disposition(
                identifier,
                action="accept" if accepted else "defer",
                actor=ACTOR,
                rationale=rationale,
                payload={"release_priority": priority} if accepted else None,
            )
        counts["accepted" if accepted else "deferred"] += 1
    with store.backlog_review() as review:
        targets = PromotionExecutor(review).accepted_release_targets(
            config.backlog_task_store_paths.values()
        )
    auto_released: dict[str, Any] = {}
    if not config.backlog_require_human_approval:
        for directory in targets:
            with store.backlog_review() as review:
                auto_released[directory] = PromotionExecutor(review).release(
                    Path(directory),
                    candidate_id=None,
                    existing_task=None,
                    dry_run=False,
                    actor=ACTOR,
                    rationale="Auto-released by rumen-auto-review (backlog_require_human_approval=false)",
                )
    result_payload: dict[str, object] = {**counts, "release_targets": targets, "pending": pending}
    if not config.backlog_require_human_approval:
        result_payload["auto_released"] = auto_released
    return result_payload
