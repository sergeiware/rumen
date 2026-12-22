"""Held-out human gold-set evaluation for per-facet HMC classifiers (T-17)."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from sqlalchemy.orm import Session

from rumen.classifier.tier1_embedding import FacetHMCClassifier
from rumen.storage import SqlAlchemyCurationStore

if TYPE_CHECKING:
    from rumen.storage import CurationStore

HUMAN_GOLD_METHOD_PREFIX = "human:"
PROVISIONAL_GOLD_METHOD_PREFIX = "gold:"


@dataclass(frozen=True)
class GoldExample:
    """An explicitly human-labeled, held-out item and its facet concepts."""

    text: str
    concept_ids: frozenset[int]
    item_key: tuple[str, int] | None = None


@dataclass(frozen=True)
class GoldEvaluation:
    facet: str
    precision: float | None
    recall: float | None
    true_positives: int
    false_positives: int
    false_negatives: int
    evaluated_count: int
    evaluated: bool


def evaluate_gold_set(
    classifier: FacetHMCClassifier,
    gold_examples: list[GoldExample],
    *,
    path_consistency_floor: float,
) -> GoldEvaluation:
    """Measure HMC assignments only against held-out human labels, never bootstrap rows."""
    if not gold_examples:
        return GoldEvaluation(classifier.facet, None, None, 0, 0, 0, 0, False)
    true_positives = false_positives = false_negatives = 0
    for example in gold_examples:
        predicted = set(
            classifier.assign(example.text, path_consistency_floor=path_consistency_floor)
        )
        true_positives += len(predicted & example.concept_ids)
        false_positives += len(predicted - example.concept_ids)
        false_negatives += len(example.concept_ids - predicted)
    precision = (
        true_positives / (true_positives + false_positives)
        if (true_positives + false_positives)
        else 0.0
    )
    recall = (
        true_positives / (true_positives + false_negatives)
        if (true_positives + false_negatives)
        else 0.0
    )
    return GoldEvaluation(
        classifier.facet,
        precision,
        recall,
        true_positives,
        false_positives,
        false_negatives,
        len(gold_examples),
        True,
    )


def load_human_gold_examples(session: Session, *, facet: str) -> list[GoldExample]:
    return SqlAlchemyCurationStore(session).training_human_gold(facet)


def load_provisional_gold_examples(
    session: Session, path: str | Path, *, facet: str
) -> list[GoldExample]:
    return provisional_gold_from_store(SqlAlchemyCurationStore(session), path, facet=facet)


def provisional_gold_from_store(
    store: CurationStore, path: str | Path, *, facet: str
) -> list[GoldExample]:
    """Load ``gold:`` JSONL rows (``item_table``, ``item_id``, ``facet``, ``concept_id``, ``method``).

    ``item_concepts`` allows one row per item and concept, so a provisional label that agrees with
    an existing label cannot live there; this file keeps provisional gold out of production labels.
    """
    grouped: dict[tuple[str, int], set[int]] = defaultdict(set)
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["facet"] != facet:
            continue
        if not str(row["method"]).startswith(PROVISIONAL_GOLD_METHOD_PREFIX):
            raise ValueError(f"provisional gold row has non-gold method {row['method']!r}")
        grouped[(row["item_table"], int(row["item_id"]))].add(int(row["concept_id"]))
    texts = store.training_item_texts(list(grouped))
    return [
        GoldExample(texts[key], frozenset(concept_ids), key)
        for key, concept_ids in grouped.items()
        if key in texts
    ]


def load_gold_examples(
    session: Session, *, facet: str, provisional_path: str | Path | None = None
) -> list[GoldExample]:
    return gold_examples_from_store(
        SqlAlchemyCurationStore(session), facet=facet, provisional_path=provisional_path
    )


def gold_examples_from_store(
    store: CurationStore, *, facet: str, provisional_path: str | Path | None = None
) -> list[GoldExample]:
    """Human gold rows, plus provisional rows for items no human has labelled (human wins)."""
    examples = store.training_human_gold(facet)
    if provisional_path is None:
        return examples
    human_keys = {example.item_key for example in examples}
    return examples + [
        example
        for example in provisional_gold_from_store(store, provisional_path, facet=facet)
        if example.item_key not in human_keys
    ]
