"""Phase-2 mining: evidence packets, trusted routing, and durable review records."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from sqlalchemy.orm import Session

from rumen.backlog_mining.judge import (
    ActionabilityJudge,
    JudgeResult,
    LlmActionabilityJudge,
)
from rumen.backlog_mining.notifications import NotificationChannel
from rumen.backlog_mining.task_store import (
    BeadsTaskStoreReader,
    TaskInventory,
    TaskInventoryItem,
    TaskStoreReader,
)
from rumen.config import (
    PipelineConfig,
    TargetTemplate,
    create_category_mapping_result,
    mapping_confidence,
    verify_backlog_routes,
)
from rumen.storage import (
    MiningCandidate,
    MiningSource,
    MiningTopic,
    SqlAlchemyCurationStore,
    project_mining_topic,
)

if TYPE_CHECKING:
    from rumen.models import TopicEntity
    from rumen.storage import BacklogMiningOperations, CurationStore, MiningFamilyDisposition


@dataclass(slots=True)
class MiningResult:
    run_id: int
    counts: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TargetResolution:
    target: TargetTemplate | None
    event: str | None
    category: str | None
    confidence: float
    trusted_category: bool

    def __iter__(self):
        yield self.target
        yield self.event

    def __getitem__(self, index: int) -> TargetTemplate | None | str:
        return (self.target, self.event)[index]


class BacklogMiningFailure(RuntimeError):
    """A failed run with the precise durable row that must receive alert telemetry."""

    def __init__(self, run_id: int, cause: BaseException) -> None:
        super().__init__(str(cause))
        self.run_id = run_id
        self.cause = cause


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _stable_identity(entity: MiningTopic) -> dict[str, Any]:
    return {
        "id": entity.id,
        "stable_id_kind": entity.stable_id_kind,
        "stable_id_value": entity.stable_id_value,
        "canonical_url": entity.canonical_url,
    }


def _canonical_inventory_match_identity(
    entity: MiningTopic, target: TargetTemplate, item: TaskInventoryItem
) -> str:
    return json.dumps(
        {
            "topic_entity_id": entity.id,
            "target_identity": target.target_identity,
            "task_store": item.task_store,
            "external_task_key": item.external_task_key,
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def _excerpt(item: MiningSource) -> str | None:
    content = (item.content or "").strip()
    return content[:1000] if content else None


class BacklogMiningService:
    def __init__(
        self,
        session: Session | CurationStore,
        config: PipelineConfig,
        judge: ActionabilityJudge | None = None,
        *,
        task_store_reader: TaskStoreReader | None = None,
        channel: NotificationChannel | None = None,
    ) -> None:
        self.store = SqlAlchemyCurationStore(session) if isinstance(session, Session) else session
        self.config = config
        self.judge = judge or LlmActionabilityJudge(
            config.actionability_command_factory, max_calls=config.actionability_max_calls
        )
        self.task_store_reader = task_store_reader
        self.channel = channel
        self._candidate_phase_started = False

    def mine(self, *, now: datetime | None = None, digest_period_days: int = 7) -> MiningResult:
        with self.store.backlog_mining() as operations:
            self._operations = operations
            try:
                return self._mine(now=now or _utcnow(), digest_period_days=digest_period_days)
            finally:
                del self._operations

    def _mine(self, *, now: datetime, digest_period_days: int) -> MiningResult:
        operations = self._operations
        run_id = operations.start_run(self._config_snapshot())
        self._candidate_phase_started = False
        counts: dict[str, int] = {
            "eligible": 0,
            "drafted": 0,
            "abstained": 0,
            "skipped": 0,
            "suppressed": 0,
            "existing_family": 0,
            "family_reviews": 0,
            "mapping_reviews": 0,
            "mapping_created": 0,
            "mapping_conflicts": 0,
        }
        try:
            verify_backlog_routes(self.config)
            if self.config.backlog_auto_held_creation:
                operations.resume_automatic_promotions()
            resolved = self._resolve_all_targets_before_candidate_writes(
                run_id, now=now, digest_period_days=digest_period_days, counts=counts
            )
            self._candidate_phase_started = True
            for entity_id, packet, resolution in resolved:
                if resolution.event == "review":
                    continue
                target = resolution.target
                if target is None:
                    self._count_skip(counts, "no_target")
                    continue
                inventory = self._inventory_for(target)
                if not inventory.available:
                    self._count_skip(counts, "task_inventory_unavailable")
                    continue
                evidence = self._candidate_evidence(packet)
                disposition, incomplete = operations.observe_candidate_family(
                    entity_id,
                    target.target_identity,
                    inventory,
                    run_id,
                    evidence,
                    check_incomplete=self.config.backlog_auto_held_creation,
                )
                if disposition is None:
                    disposition = self._route_discovered_inventory_match(
                        operations.topic(entity_id), target, packet, inventory, run_id, evidence
                    )
                if disposition is not None:
                    counts["existing_family"] += 1
                    if disposition == "closed_review":
                        counts["family_reviews"] += 1
                        self._notify(
                            "Rumen backlog task requires review",
                            f"Closed task observed for candidate family of entity {entity_id}.",
                        )
                    continue
                if incomplete:
                    self._count_skip(counts, "incomplete_draft")
                    continue
                result = self.judge.evaluate(packet, target)
                if result.outcome != "actionable" or result.candidate_draft is None:
                    counts["abstained"] += 1
                    continue
                verify_backlog_routes(self.config)
                fingerprint = self._fingerprint(entity_id, target.target_identity, result)
                candidate, suppressed = operations.create_draft(
                    fingerprint=fingerprint,
                    target_identity=target.target_identity,
                    topic_entity_id=entity_id,
                    digest_id=packet["digest"]["id"] if packet["digest"] else None,
                    source_snapshot=packet,
                    content_snapshot=result.candidate_draft,
                    assessment={
                        **result.assessment,
                        "generator_provenance": result.generator_provenance,
                        "evaluator_provenance": result.evaluator_provenance,
                    },
                    configuration_snapshot={
                        "route_revision": self.config.backlog_route_revision,
                        "target_identity": target.target_identity,
                        "beads_repo_identity": target.beads_repo_identity,
                        "task_store": target.task_store,
                        "task_store_path": str(
                            self.config.backlog_task_store_paths[target.beads_repo_identity]
                        )
                        if target.beads_repo_identity in self.config.backlog_task_store_paths
                        else None,
                        "template_revision": target.template_revision,
                    },
                    evidence=evidence,
                )
                if self.config.backlog_auto_held_creation:
                    missing = self._automatic_draft_missing_fields(candidate)
                    if missing:
                        operations.record_incomplete_draft(candidate.id, missing)
                    else:
                        self._promote_automatic(candidate)
                if not suppressed:
                    counts["drafted"] += 1
                else:
                    counts["suppressed"] += 1
            operations.complete_run(run_id, counts, _utcnow())
            return MiningResult(run_id, counts)
        except Exception as exc:
            operations.fail_run(
                run_id, counts, {"type": type(exc).__name__, "message": str(exc)}, _utcnow()
            )
            raise BacklogMiningFailure(run_id, exc) from exc
        finally:
            self._candidate_phase_started = False

    def _promote_automatic(self, candidate: MiningCandidate) -> None:
        self._operations.promote_automatic(candidate.id)

    def _automatic_draft_missing_fields(self, candidate: MiningCandidate) -> list[str]:
        draft = candidate.content_snapshot
        missing = [
            name
            for name in ("title", "rationale")
            if not isinstance(draft.get(name), str) or not draft[name].strip()
        ]
        criteria = draft.get("acceptance_criteria")
        if (
            not isinstance(criteria, list)
            or not criteria
            or not all(
                isinstance(item, dict)
                and all(
                    isinstance(item.get(key), str) and item[key].strip()
                    for key in ("check", "expected_result")
                )
                for item in criteria
            )
        ):
            missing.append("acceptance_criteria")
        if not self._operations.has_candidate_evidence_links(candidate.id):
            missing.append("evidence")
        return missing

    def _resolve_all_targets_before_candidate_writes(
        self,
        run_id: int,
        *,
        now: datetime,
        digest_period_days: int,
        counts: dict[str, int],
    ) -> list[tuple[int, dict[str, Any], TargetResolution]]:
        """Persist durable mapping receipts before the run accumulates candidate work.

        A mapping may already be durable in configuration, so its database receipt must
        survive later candidate rollback.  Resolving every mapping in this preflight
        phase makes that narrow commit occur before this session contains any candidate
        write; candidate creation then remains one rollback unit through the run boundary.
        """
        resolved: list[tuple[int, dict[str, Any], TargetResolution]] = []
        operations = self._operations
        revision = self.config.backlog_route_revision
        notified, linked = operations.routing_history(revision) if revision else (set(), {})
        for entity_id in operations.ranked_topic_ids():
            entity = operations.topic(entity_id)
            packet, reason = self._build_source_packet(
                operations, entity, now=now, digest_period_days=digest_period_days
            )
            if reason is not None:
                self._count_skip(counts, reason)
                continue
            assert packet is not None
            counts["eligible"] += 1
            if revision and not entity.category:
                self._count_skip(counts, "missing_category")
                continue
            if entity.category and entity.category.casefold() in {
                name.casefold() for name in self.config.backlog_excluded_categories
            }:
                self._count_skip(counts, "excluded_category")
                continue
            resolution = self._resolve_topic_target(operations, entity.id, entity.category)
            if resolution.target and linked.get(entity_id, set()) - {
                resolution.target.target_identity
            }:
                resolution = TargetResolution(
                    None, "review", entity.category, 0.0, resolution.trusted_category
                )
                counts["mapping_conflicts"] += 1
            if resolution.event in {"created", "resolved_conflict", "review"}:
                self._record_mapping_decision(
                    run_id, entity_id, resolution, notify=resolution.category not in notified
                )
                if revision and resolution.event == "review":
                    notified.add(resolution.category)
            if resolution.event == "created":
                counts["mapping_created"] += 1
            if resolution.event == "resolved_conflict":
                counts["mapping_conflicts"] += 1
            if resolution.event == "review":
                counts["mapping_reviews"] += 1
            resolved.append((entity_id, packet, resolution))
        return resolved

    @staticmethod
    def _count_skip(counts: dict[str, int], reason: str) -> None:
        counts["skipped"] += 1
        key = f"skipped:{reason}"
        counts[key] = counts.get(key, 0) + 1

    def build_source_packet(
        self, entity: TopicEntity, *, now: datetime, digest_period_days: int = 7
    ) -> tuple[dict[str, Any] | None, str | None]:
        with self.store.backlog_mining() as operations:
            return self._build_source_packet(
                operations,
                project_mining_topic(entity),
                now=now,
                digest_period_days=digest_period_days,
            )

    def _build_source_packet(
        self,
        operations: BacklogMiningOperations,
        entity: MiningTopic,
        *,
        now: datetime,
        digest_period_days: int,
    ) -> tuple[dict[str, Any] | None, str | None]:
        if (
            entity.rank_position is None
            or entity.rank_position > self.config.backlog_max_rank_position
        ):
            return None, "outside_rank_window"
        cutoff = now - timedelta(days=self.config.backlog_max_age_days)
        items = operations.sources(entity.id)
        if not items or any(item.published_at < cutoff for item in items):
            return None, "stale_source_claim"
        claims = [
            {"id": item.id, "url": item.url, "quote_or_excerpt": _excerpt(item)} for item in items
        ]
        if any(claim["quote_or_excerpt"] is None for claim in claims):
            return None, "no_usable_fresh_source_claim"
        digest = operations.current_digest(
            entity.id,
            period_start=now - timedelta(days=digest_period_days),
            period_end=now,
        )
        return {
            "entity_identity": _stable_identity(entity),
            "source_claims": claims,
            "rank_metadata": {
                "relevance_score": entity.relevance_score,
                "rank_position": entity.rank_position,
                "is_exploration": entity.is_exploration,
                "updated_at": entity.updated_at.isoformat(),
            },
            "digest": digest,
        }, None

    def _resolve_target(self, entity: TopicEntity) -> TargetResolution:
        with self.store.backlog_mining() as operations:
            return self._resolve_topic_target(operations, entity.id, entity.category)

    def _resolve_topic_target(
        self, operations: BacklogMiningOperations, entity_id: int, category: str | None
    ) -> TargetResolution:
        target = self.config.category_to_target_template.get(category or "")
        if target is not None:
            return TargetResolution(
                target, None, category, 0.0, operations.trusted_category(entity_id, category)
            )
        confidence = mapping_confidence(self.config, category)
        trusted_category = operations.trusted_category(entity_id, category)
        if (
            category is not None
            and category in self.config.auto_mappable_categories
            and trusted_category
            and self.config.auto_create_mapping
            and confidence == 1.0
            and confidence >= self.config.auto_create_mapping_confidence_threshold
        ):
            write = create_category_mapping_result(self.config, category)
            return TargetResolution(
                write.target,
                "created" if write.created else "resolved_conflict",
                category,
                confidence,
                trusted_category,
            )
        return TargetResolution(None, "review", category, confidence, trusted_category)

    def _inventory_for(self, target: TargetTemplate) -> TaskInventory:
        directory = self.config.backlog_task_store_paths.get(target.beads_repo_identity)
        if self.config.backlog_task_store_paths and directory is None:
            return TaskInventory.unavailable("no configured task store path for target repository")
        reader = self.task_store_reader or BeadsTaskStoreReader(
            target.task_store, directory=directory
        )
        try:
            return reader.list_inventory()
        except Exception as exc:
            return TaskInventory.unavailable(str(exc))

    def _route_discovered_inventory_match(
        self,
        entity: MiningTopic,
        target: TargetTemplate,
        packet: dict[str, Any],
        inventory: TaskInventory,
        run_id: int,
        evidence: list[dict[str, Any]],
    ) -> MiningFamilyDisposition | None:
        """Attach one deterministic fresh-inventory match before model assessment.

        A title match is deliberately exact after whitespace/case normalization.  It
        avoids inventing a semantic similarity score at the task-store boundary; an
        ambiguous inventory result is left for the ordinary human-review path.
        """
        expected_title = self._normalized_inventory_title(entity.canonical_title)
        matches = [
            item
            for item in inventory.items
            if item.task_store == target.task_store
            and self._normalized_inventory_title(item.title) == expected_title
        ]
        if len(matches) != 1:
            return None
        item = matches[0]
        fingerprint = hashlib.sha256(
            _canonical_inventory_match_identity(entity, target, item).encode("utf-8")
        ).hexdigest()
        is_closed = item.state.casefold() in {"closed", "done", "resolved", "archived"}
        self._operations.record_discovered_match(
            run_id,
            item,
            inventory.checked_at,
            is_closed=is_closed,
            fingerprint=fingerprint,
            topic_entity_id=entity.id,
            target_identity=target.target_identity,
            digest_id=packet["digest"]["id"] if packet["digest"] else None,
            source_snapshot=packet,
            content_snapshot={"inventory_match_title": item.title},
            assessment={"outcome": "inventory_match", "match_method": "canonical_title_exact"},
            configuration_snapshot={
                "target_identity": target.target_identity,
                "beads_repo_identity": target.beads_repo_identity,
                "task_store": target.task_store,
                "template_revision": target.template_revision,
            },
            evidence=evidence,
        )
        return "closed_review" if is_closed else "open_unlinked"

    @staticmethod
    def _normalized_inventory_title(title: str) -> str:
        return " ".join(title.casefold().split())

    def _record_mapping_decision(
        self, run_id: int, entity_id: int, resolution: TargetResolution, *, notify: bool = True
    ) -> None:
        if self._candidate_phase_started:
            raise RuntimeError("mapping decisions must be recorded before candidate writes begin")
        status = {
            "created": "auto_created",
            "resolved_conflict": "resolved_conflict",
            "review": "review_required",
        }[resolution.event or "review"]
        self._operations.stage_mapping_review(
            mining_run_id=run_id,
            topic_entity_id=entity_id,
            category=resolution.category,
            status=status,
            confidence=resolution.confidence,
            threshold=self.config.auto_create_mapping_confidence_threshold,
            target_identity=resolution.target.target_identity if resolution.target else None,
            decision_inputs={
                "route_revision": self.config.backlog_route_revision,
                "auto_create_mapping": self.config.auto_create_mapping,
                "auto_mappable_categories": list(self.config.auto_mappable_categories),
                "trusted_category": resolution.trusted_category,
                "default_target_template": self.config.default_target_template.target_identity
                if self.config.default_target_template
                else None,
            },
        )
        notification = None
        if resolution.event == "review" and notify:
            notification = self._notify(
                "Rumen backlog mapping requires review",
                f"Category {resolution.category!r} was not auto-mapped for entity {entity_id}.",
            )
        self._operations.publish_mapping_review(notification)

    def _notify(self, subject: str, body: str) -> tuple[str, str | None]:
        if self.channel is None:
            return "not_configured", None
        try:
            return ("sent" if self.channel.send(subject, body) else "delivery_failed"), None
        except Exception as exc:
            return "alert_error", repr(exc)

    @staticmethod
    def _fingerprint(entity_id: int, target_identity: str, result: JudgeResult) -> str:
        normalized = json.dumps(result.candidate_draft, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(f"{entity_id}|{target_identity}|{normalized}".encode()).hexdigest()

    @staticmethod
    def _candidate_evidence(packet: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            {
                "kind": "source_claim",
                "feed_item_id": claim["id"],
                "excerpt": claim["quote_or_excerpt"],
                "metadata": {"url": claim["url"]},
            }
            for claim in packet["source_claims"]
        ]

    def _config_snapshot(self) -> dict[str, Any]:
        return {
            "route_revision": self.config.backlog_route_revision,
            "category_to_target_template": {
                key: value.target_identity
                for key, value in self.config.category_to_target_template.items()
            },
            "auto_create_mapping": self.config.auto_create_mapping,
            "auto_create_mapping_confidence_threshold": self.config.auto_create_mapping_confidence_threshold,
            "auto_mappable_categories": list(self.config.auto_mappable_categories),
            "default_target_template": self.config.default_target_template.target_identity
            if self.config.default_target_template
            else None,
        }
