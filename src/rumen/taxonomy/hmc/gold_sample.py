"""Draw a stratified sample of items for provisional gold-set adjudication."""

from __future__ import annotations

import random
from typing import TYPE_CHECKING, TypedDict

from sqlalchemy.orm import Session

from rumen.storage import SqlAlchemyCurationStore

if TYPE_CHECKING:
    from rumen.storage import CurationStore


class AdjudicationConcept(TypedDict):
    id: int
    label: str


class AdjudicationItem(TypedDict):
    item_table: str
    item_id: int
    source: str
    title: str
    content: str


class AdjudicationSample(TypedDict):
    concepts: list[AdjudicationConcept]
    items: list[AdjudicationItem]


_CONTENT_CHARS = 1500


def sample_for_adjudication(
    session: Session,
    *,
    facet: str,
    count: int,
    seed: int = 0,
    exclude_items: frozenset[tuple[str, int]] = frozenset(),
) -> AdjudicationSample:
    return sample_adjudication_from_store(
        SqlAlchemyCurationStore(session),
        facet=facet,
        count=count,
        seed=seed,
        exclude_items=exclude_items,
    )


def sample_adjudication_from_store(
    store: CurationStore,
    *,
    facet: str,
    count: int,
    seed: int = 0,
    exclude_items: frozenset[tuple[str, int]] = frozenset(),
) -> AdjudicationSample:
    """Return ``count`` feed items spread evenly over the facet's current labels.

    Items a human already labelled, and ``exclude_items``, are skipped.
    """
    by_concept = store.adjudication_seed_groups(facet, exclude_items=exclude_items)
    rng = random.Random(seed)
    pools = {
        concept_id: rng.sample(ids, len(ids)) for concept_id, ids in sorted(by_concept.items())
    }
    chosen: list[int] = []
    while len(chosen) < count and any(pools.values()):
        for pool in pools.values():
            if pool and len(chosen) < count:
                chosen.append(pool.pop())
    concepts: list[AdjudicationConcept] = [
        {"id": concept.id, "label": concept.pref_label}
        for concept in store.offline_facet_concepts(facet)
    ]
    items: list[AdjudicationItem] = [
        {
            "item_table": "feed_items",
            "item_id": item.id,
            "source": item.source,
            "title": item.title or "",
            "content": (item.content or "")[:_CONTENT_CHARS],
        }
        for item in store.offline_feed_items(chosen)
        if item is not None
    ]
    return {"concepts": concepts, "items": items}
