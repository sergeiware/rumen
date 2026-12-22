"""Live per-facet Tier-0 → HMC → Tier-2 classification cascade."""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from sqlalchemy.orm import Session

from rumen.classifier.tier0_rules import (
    Tier0Input,
    classify_tier0,
    tier0_expected_facets,
)
from rumen.classifier.tier1_embedding import DEFAULT_TAU_CLASS
from rumen.classifier.tier2_llm import classify_tier2
from rumen.llm import BudgetedLlmCommand, LlmCommand

if TYPE_CHECKING:
    from rumen.models import ClassifierMetricSnapshot, FeedItem, SkosConcept
    from rumen.taxonomy.hmc.fit import FacetFitReport

logger = logging.getLogger(__name__)


class ClassificationError(RuntimeError):
    """A mutation failed, so the currently uncommitted D-14 batch was rolled back."""


@dataclass(slots=True)
class FacetAssignment:
    facet: str
    concept_confidences: dict[int, float]
    method: str


@dataclass(slots=True)
class FacetDecision:
    """One eligible per-facet cascade outcome, retained only for batch telemetry."""

    facet: str
    tier0_resolved: bool = False
    tier1_scores: tuple[float, ...] = ()
    tier1_accepted: bool = False
    tier2_attempted: bool = False
    tier2_resolved: bool = False
    tier2_budget_refused: bool = False
    unclassified: bool = False


@dataclass(slots=True)
class ClassificationResult:
    assignments: list[FacetAssignment]
    decisions: list[FacetDecision]
    category: str | None
    confidence: float | None
    method: str | None


@dataclass(frozen=True, slots=True)
class ClassificationItem:
    id: int
    source: str
    url: str
    stable_id_kind: str | None
    title: str
    content: str | None
    category: str | None


@dataclass(frozen=True, slots=True)
class ClassificationConcept:
    id: int
    facet: str
    pref_label: str
    status: str


class ClassificationReads(Protocol):
    def active_concepts(self) -> dict[str, list[ClassificationConcept]]: ...

    def classification_parents(self, concept_ids: set[int]) -> dict[int, set[int]]: ...

    def has_human_facet(self, item_id: int, facet: str) -> bool: ...


class ClassificationOperations(ClassificationReads, Protocol):
    def start_classification_pass(
        self,
        *,
        report_metadata: dict[str, dict | None],
        tau_class: float,
        classifier_path: str | None,
    ) -> str: ...

    def complete_classification_pass(self) -> None: ...

    def classification_alarms(self, threshold: float) -> list[dict]: ...

    def fail_classification_pass(self, error_message: str) -> None: ...

    def pending_classification_ids(self) -> list[int]: ...

    def batched_classification(self) -> AbstractContextManager[None]: ...

    def classification_row_attempt(self) -> AbstractContextManager[None]: ...

    def classification_item(self, item_id: int) -> ClassificationItem: ...

    def apply_classification(
        self, item: ClassificationItem, result: ClassificationResult, *, drop: bool
    ) -> tuple[str | None, bool]: ...

    def commit_classification_batch(
        self, decisions: list[FacetDecision], *, cursor: int | None
    ) -> None: ...

    def rollback_classification_batch(self) -> None: ...


def _text_of(item: ClassificationItem) -> str:
    return f"{item.title or ''}\n{item.content or ''}".strip()


def _parents(session: Session, facet: str, concepts: list[SkosConcept]) -> dict[int, set[int]]:
    from rumen.storage import SqlAlchemyClassificationOperations

    return SqlAlchemyClassificationOperations(session).classification_parents(
        {concept.id for concept in concepts}
    )


def _closure(
    target_ids: set[int], parents: dict[int, set[int]], valid_ids: set[int]
) -> set[int] | None:
    """Return complete active parent closure; cycles or absent paths are invalid."""
    result: set[int] = set()
    visiting: set[int] = set()

    def visit(concept_id: int) -> bool:
        if concept_id not in valid_ids or concept_id in visiting:
            return False
        if concept_id in result:
            return True
        visiting.add(concept_id)
        if not all(visit(parent) for parent in parents.get(concept_id, set())):
            return False
        visiting.remove(concept_id)
        result.add(concept_id)
        return True

    return result if all(visit(target) for target in target_ids) else None


def _topic_root(concept_confidences: dict[int, float], parents: dict[int, set[int]]) -> int | None:
    """Select a closure root by confidence, then stable numeric id."""
    roots = [concept_id for concept_id in concept_confidences if not parents.get(concept_id)]
    if not roots:
        return None
    return min(roots, key=lambda concept_id: (-concept_confidences[concept_id], concept_id))


def _topic_scalar(
    assignments: list[FacetAssignment],
    concepts: Mapping[int, ClassificationConcept | SkosConcept],
    parents: dict[int, set[int]],
) -> tuple[str | None, float | None, str | None]:
    topic = next((assignment for assignment in assignments if assignment.facet == "topic"), None)
    if topic is None:
        return None, None, None
    root = _topic_root(topic.concept_confidences, parents)
    if root is None:
        return None, None, None
    return concepts[root].pref_label, topic.concept_confidences[root], topic.method


def classify_item(
    session: Session | ClassificationReads,
    item: FeedItem | ClassificationItem,
    *,
    reports: dict[str, FacetFitReport] | None = None,
    llm_command: LlmCommand | None = None,
    tau_class: float = DEFAULT_TAU_CLASS,
) -> ClassificationResult:
    """Evaluate each active facet independently. This function does not mutate the item."""
    if isinstance(session, Session):
        from rumen.storage import SqlAlchemyClassificationOperations, project_item

        session = SqlAlchemyClassificationOperations(session)
        by_facet = session.active_concepts()
        item = project_item(item)
    else:
        by_facet = session.active_concepts()
    reports = reports or {}
    tier0_input = Tier0Input(item.source, item.url, item.stable_id_kind, item.content)
    symbolic = classify_tier0(tier0_input)
    expected_tier0_facets = tier0_expected_facets(tier0_input)
    accepted: list[FacetAssignment] = []
    decisions: list[FacetDecision] = []
    all_concepts = {concept.id: concept for concepts in by_facet.values() for concept in concepts}
    topic_parents: dict[int, set[int]] = {}
    for facet in sorted(set(by_facet) | set(reports) | set(symbolic)):
        concepts = by_facet.get(facet, [])
        if not concepts or session.has_human_facet(item.id, facet):
            continue
        concept_by_label = {concept.pref_label.lower(): concept for concept in concepts}
        parents = session.classification_parents({concept.id for concept in concepts})
        if facet == "topic":
            topic_parents = parents
        targets = symbolic.get(facet, ())
        resolved = [
            concept_by_label[target.lower()]
            for target in targets
            if target.lower() in concept_by_label
        ]
        if targets and len(resolved) == len(targets):
            closure = _closure(
                {concept.id for concept in resolved}, parents, {concept.id for concept in concepts}
            )
            if closure is not None:
                accepted.append(
                    FacetAssignment(facet, {concept_id: 1.0 for concept_id in closure}, "rule")
                )
                decisions.append(FacetDecision(facet, tier0_resolved=True))
                continue
        report = reports.get(facet)
        scores_map = (
            report.classifier.raw_scores(_text_of(item))
            if report is not None and report.tier1_eligible and report.classifier is not None
            else None
        )
        hmc = (
            report.classifier.assign_scores(scores_map, path_consistency_floor=tau_class)
            if scores_map is not None
            else {}
        )
        scores = tuple(scores_map.values()) if scores_map is not None else ()
        if hmc:
            closure = _closure(set(hmc), parents, {concept.id for concept in concepts})
            if closure is not None and closure.issubset(hmc):
                accepted.append(FacetAssignment(facet, hmc, "hmc"))
                decisions.append(FacetDecision(facet, tier1_scores=scores, tier1_accepted=True))
                continue
        if llm_command is None:
            decisions.append(FacetDecision(facet, tier1_scores=scores, unclassified=True))
            continue
        expected_tier2 = facet not in expected_tier0_facets
        budget_was_unavailable = isinstance(llm_command, BudgetedLlmCommand) and not (
            llm_command.tier2_available(expected=expected_tier2)
        )
        if budget_was_unavailable:
            decisions.append(
                FacetDecision(
                    facet,
                    tier1_scores=scores,
                    tier2_budget_refused=True,
                    unclassified=True,
                )
            )
            continue
        judged = classify_tier2(
            item.title or "",
            item.content,
            facet=facet,
            concepts=concepts,
            llm_command=(
                llm_command.for_tier2(expected=expected_tier2)
                if isinstance(llm_command, BudgetedLlmCommand)
                else llm_command
            ),
        )
        if judged:
            closure = _closure(set(judged), parents, {concept.id for concept in concepts})
            if closure is not None:
                confidence = min(judged.values())
                accepted.append(
                    FacetAssignment(
                        facet,
                        {concept_id: judged.get(concept_id, confidence) for concept_id in closure},
                        "llm",
                    )
                )
                decisions.append(
                    FacetDecision(
                        facet,
                        tier1_scores=scores,
                        tier2_attempted=True,
                        tier2_resolved=True,
                    )
                )
                continue
        decisions.append(
            FacetDecision(
                facet,
                tier1_scores=scores,
                tier2_attempted=True,
                tier2_budget_refused=budget_was_unavailable,
                unclassified=True,
            )
        )
    category, confidence, method = _topic_scalar(accepted, all_concepts, topic_parents)
    return ClassificationResult(accepted, decisions, category, confidence, method)


def _replace_facet(session: Session, item: FeedItem, assignment: FacetAssignment) -> None:
    from rumen.storage import replace_facet

    replace_facet(session, item, assignment)


def classify_pending(
    session: Session,
    *,
    reports: dict[str, FacetFitReport] | None = None,
    llm_command: LlmCommand | None = None,
    tau_class: float = DEFAULT_TAU_CLASS,
    out_of_scope: frozenset[str] = frozenset(),
    commit_batch_size: int = 500,
    classify_write_max_attempts: int = 3,
    classify_write_retry_backoff_seconds: float = 1.0,
    metric_snapshot: ClassifierMetricSnapshot | None = None,
) -> dict[str, int]:
    """Classify eligible rows, atomically persisting each row within D-14 commit batches."""
    from rumen.storage import SqlAlchemyClassificationOperations

    operations = SqlAlchemyClassificationOperations(session, metric_snapshot)
    return classify_pending_items(
        operations,
        reports=reports,
        llm_command=llm_command,
        tau_class=tau_class,
        out_of_scope=out_of_scope,
        commit_batch_size=commit_batch_size,
        classify_write_max_attempts=classify_write_max_attempts,
        classify_write_retry_backoff_seconds=classify_write_retry_backoff_seconds,
    )


def classify_pending_items(
    operations: ClassificationOperations,
    *,
    reports: dict[str, FacetFitReport] | None = None,
    llm_command: LlmCommand | None = None,
    tau_class: float = DEFAULT_TAU_CLASS,
    out_of_scope: frozenset[str] = frozenset(),
    commit_batch_size: int = 500,
    classify_write_max_attempts: int = 3,
    classify_write_retry_backoff_seconds: float = 1.0,
) -> dict[str, int]:
    item_ids = operations.pending_classification_ids()
    counts = {"rule": 0, "embedding": 0, "llm": 0, "unclassified": 0, "dropped": 0}
    since_commit = 0
    batch_decisions: list[FacetDecision] = []
    batch_cursor = None
    with operations.batched_classification():
        for item_id in item_ids:
            for attempt_index in range(classify_write_max_attempts):
                try:
                    with operations.classification_row_attempt():
                        item = operations.classification_item(item_id)
                        result = classify_item(
                            operations,
                            item,
                            reports=reports,
                            llm_command=llm_command,
                            tau_class=tau_class,
                        )
                        method, dropped = operations.apply_classification(
                            item, result, drop=result.category in out_of_scope
                        )
                    break
                except Exception as exc:
                    attempts = attempt_index + 1
                    if attempts == classify_write_max_attempts:
                        operations.rollback_classification_batch()
                        raise ClassificationError(
                            "classification batch rolled back after write failure "
                            f"after {attempts} attempts"
                        ) from exc
                    backoff_seconds = classify_write_retry_backoff_seconds * (2**attempt_index)
                    logger.warning(
                        "classification write failed for item %s on attempt %s/%s; retrying in %s seconds: %s",
                        item_id,
                        attempts,
                        classify_write_max_attempts,
                        backoff_seconds,
                        exc,
                    )
                    time.sleep(backoff_seconds)
            if method is not None:
                counts["embedding" if method == "hmc" else method] += 1
            if dropped:
                counts["dropped"] += 1
            since_commit += 1
            batch_decisions.extend(result.decisions)
            batch_cursor = item_id
            if since_commit >= commit_batch_size:
                operations.commit_classification_batch(batch_decisions, cursor=batch_cursor)
                since_commit = 0
                batch_decisions = []
        if since_commit:
            operations.commit_classification_batch(batch_decisions, cursor=batch_cursor)
        elif not item_ids:
            operations.commit_classification_batch([], cursor=None)
    return counts
