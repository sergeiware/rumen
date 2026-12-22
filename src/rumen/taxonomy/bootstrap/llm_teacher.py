"""LLM-teacher candidate labels for the topic facet (T-16).

The teacher is deliberately a caller-supplied :class:`~rumen.llm.LlmCommand`.
It never opens a hosted API connection itself, and an unavailable configured command leaves
that item unlabeled for a later labeling pass.
"""

from __future__ import annotations

import json
import logging
import subprocess
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from rumen.classifier.cascade import ClassificationConcept, ClassificationItem
from rumen.llm import LlmCommand, LlmUnavailable, parse_json_response
from rumen.models import FeedItem, ItemConcept, TopicEntity
from rumen.taxonomy.legacy_crosswalk import TOPIC_CONCEPTS, TopicConcept

logger = logging.getLogger(__name__)

LLM_TEACHER_METHOD = "bootstrap:llm-teacher"

_PROMPT_TEMPLATE = """You are a careful taxonomy teacher. Assign this item exactly one topic
concept from the supplied list. Respond with ONLY a JSON object:
{{"concept_id": <integer>, "confidence": <0.0-1.0>}}.

Topic concepts: {concepts}
Item source: {source}
Item title: {title}
Item content: {content}
"""


def build_prompt(
    item: FeedItem | TopicEntity | ClassificationItem,
    concepts: Sequence[TopicConcept | ClassificationConcept],
) -> str:
    """Build the constrained topic-teacher prompt for one persisted item."""
    if isinstance(item, (FeedItem, ClassificationItem)):
        source = item.source
        title = item.title
        content = item.content or ""
    else:
        source = "topic-entity"
        title = item.canonical_title
        content = ""
    concept_list = [{"id": concept.id, "label": concept.pref_label} for concept in concepts]
    return _PROMPT_TEMPLATE.format(
        concepts=json.dumps(concept_list), source=source, title=title, content=content[:2000]
    )


def item_target(item: FeedItem | TopicEntity | ClassificationItem) -> tuple[str, int]:
    """Return the polymorphic ``item_concepts`` target for a persisted model instance."""
    if item.id is None:
        raise ValueError("bootstrap labels require a persisted item")
    if isinstance(item, (FeedItem, ClassificationItem)):
        return "feed_items", item.id
    if isinstance(item, TopicEntity):
        return "topic_entities", item.id
    raise TypeError(f"unsupported bootstrap item type: {type(item)!r}")


def write_bootstrap_label(
    session: Session,
    item: FeedItem | TopicEntity,
    *,
    concept_id: int,
    facet: str,
    confidence: float,
    method: str,
) -> ItemConcept | None:
    from rumen.storage import SqlAlchemyCurationStore

    item_table, item_id = item_target(item)
    return SqlAlchemyCurationStore(session).legacy_write_bootstrap_label(
        item_table,
        item_id,
        concept_id=concept_id,
        facet=facet,
        confidence=confidence,
        method=method,
    )


def _write_bootstrap_label(
    session: Session,
    item_table: str,
    item_id: int,
    *,
    concept_id: int,
    facet: str,
    confidence: float,
    method: str,
) -> ItemConcept | None:
    human_assignment = session.scalar(
        select(ItemConcept.id)
        .where(
            ItemConcept.item_table == item_table,
            ItemConcept.item_id == item_id,
            ItemConcept.facet == facet,
            ItemConcept.method.startswith("human:"),
        )
        .limit(1)
    )
    if human_assignment is not None:
        logger.info("Keeping human-reviewed facet for %s/%s", item_table, item_id)
        return None
    existing = session.scalar(
        select(ItemConcept).where(
            ItemConcept.item_table == item_table,
            ItemConcept.item_id == item_id,
            ItemConcept.concept_id == concept_id,
        )
    )
    if existing is not None:
        if not existing.method.startswith("bootstrap:"):
            logger.info(
                "Keeping non-bootstrap label for %s/%s concept %s", item_table, item_id, concept_id
            )
            return None
        existing.facet = facet
        existing.confidence = confidence
        existing.method = method
        session.flush()
        return existing

    assignment = ItemConcept(
        item_table=item_table,
        item_id=item_id,
        concept_id=concept_id,
        facet=facet,
        confidence=confidence,
        method=method,
    )
    session.add(assignment)
    session.flush()
    return assignment


def classify_with_teacher(
    session: Session,
    item: FeedItem | TopicEntity,
    llm_command: LlmCommand,
    *,
    concepts: Sequence[TopicConcept] = TOPIC_CONCEPTS,
    facet: str = "topic",
) -> ItemConcept | None:
    """Ask the configured LLM teacher and persist its provenance-tagged candidate label."""
    try:
        raw = llm_command.run(build_prompt(item, concepts))
    except (subprocess.SubprocessError, OSError, LlmUnavailable) as exc:
        logger.warning("LLM teacher unavailable (%s) — skipping bootstrap item", exc)
        return None
    try:
        parsed = parse_json_response(raw)
        concept_id = int(parsed["concept_id"])
    except (KeyError, TypeError, ValueError) as exc:
        logger.warning(
            "LLM teacher returned an invalid candidate (%s) — skipping bootstrap item", exc
        )
        return None
    if concept_id not in {concept.id for concept in concepts}:
        logger.warning("LLM teacher selected concept %s outside the topic list", concept_id)
        return None
    try:
        confidence = float(parsed.get("confidence", 0.5))
    except (AttributeError, TypeError, ValueError):
        confidence = 0.5
    return write_bootstrap_label(
        session,
        item,
        concept_id=concept_id,
        facet=facet,
        confidence=max(0.0, min(1.0, confidence)),
        method=LLM_TEACHER_METHOD,
    )


def run_teacher_pass(
    session: Session,
    items: Iterable[FeedItem | TopicEntity],
    llm_command: LlmCommand | None,
    *,
    concepts: Sequence[TopicConcept] = TOPIC_CONCEPTS,
    facet: str = "topic",
) -> list[ItemConcept]:
    """Classify every item possible; an unavailable command skips rather than aborts the pass."""
    if llm_command is None:
        return []
    assignments: list[ItemConcept] = []
    for item in items:
        assignment = classify_with_teacher(
            session, item, llm_command, concepts=concepts, facet=facet
        )
        if assignment is not None:
            assignments.append(assignment)
    return assignments


def write_teacher_labels(
    items: Iterable[FeedItem | ClassificationItem],
    llm_command: LlmCommand,
    out_path: str | Path,
    *,
    concepts: Sequence[TopicConcept | ClassificationConcept] = TOPIC_CONCEPTS,
    facet: str = "topic",
    workers: int = 4,
) -> int:
    """Append one JSONL teacher label per item to ``out_path``; return the number written.

    ``item_concepts`` is unique on item and concept, so a teacher label that agrees with an
    existing label cannot be stored there. The file is resumable: items already in it are skipped,
    and an unavailable or invalid teacher response leaves that item for a later run.
    """
    path = Path(out_path)
    done: set[tuple[str, int]] = set()
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                done.add((row["item_table"], int(row["item_id"])))
    valid_ids = {concept.id for concept in concepts}
    pending = [
        (item_target(item), build_prompt(item, concepts))
        for item in items
        if item_target(item) not in done
    ]

    def ask(entry: tuple[tuple[str, int], str]) -> dict | None:
        (item_table, item_id), prompt = entry
        try:
            parsed = parse_json_response(llm_command.run(prompt))
            concept_id = int(parsed["concept_id"])
            confidence = max(0.0, min(1.0, float(parsed.get("confidence", 0.5))))
        except (
            subprocess.SubprocessError,
            OSError,
            LlmUnavailable,
            KeyError,
            TypeError,
            ValueError,
        ):
            return None
        if concept_id not in valid_ids:
            return None
        return {
            "item_table": item_table,
            "item_id": item_id,
            "facet": facet,
            "concept_id": concept_id,
            "confidence": confidence,
            "method": LLM_TEACHER_METHOD,
        }

    written = 0
    with ThreadPoolExecutor(workers) as pool, path.open("a") as out:
        for row in pool.map(ask, pending):
            if row is not None:
                out.write(json.dumps(row) + "\n")
                out.flush()
                written += 1
    return written
