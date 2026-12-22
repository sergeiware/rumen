"""Embedding-second pass — cluster the no-ID / paraphrase residue (design Stage 4 / D-8).

Runs only after identity grouping. Compares entity **centroids** in-process (numpy cosine,
no pgvector/sqlite-vec). Two thresholds: ``tau_high`` auto-merges; the ``tau_low..tau_high``
band routes to the non-blocking ``merge_candidates`` review queue (both items stay live).
**Identity vetoes cosine** — two entities with different stable IDs never auto-merge.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
from sqlalchemy.orm import Session

from rumen.embeddings import decode_embedding
from rumen.grouping.operations import GroupingOperations, ResidueDecision, ResidueEntity

DEFAULT_TAU_HIGH = 0.92
DEFAULT_TAU_LOW = 0.80


def _identity_veto(a: ResidueEntity, b: ResidueEntity) -> bool:
    """True if the two entities carry *different* stable IDs (a merge is forbidden)."""
    return bool(a.stable_id_value and b.stable_id_value and a.stable_id_value != b.stable_id_value)


def _candidate_pairs(
    embedded: list[tuple[ResidueEntity, np.ndarray]], tau_low: float
) -> list[tuple[float, int, int]]:
    """Return ``(sim, a_id, b_id)`` for every entity pair with cosine ≥ ``tau_low``, highest
    first, identity-vetoed pairs removed.

    Computed with one vectorized cosine over the centroid matrix rather than a Python
    double-loop over all O(n²) pairs — the loop materialized and sorted millions of
    near-zero sims to act on a handful; this materializes only the above-threshold pairs.
    The cosine values are identical (dot / product-of-norms, float32), and a zero-norm
    centroid yields sim 0 (< any positive ``tau_low``), matching ``cosine_similarity``.
    """
    n = len(embedded)
    if n < 2:
        return []
    matrix = np.vstack([v for _, v in embedded]).astype(np.float32)
    norms = np.linalg.norm(matrix, axis=1)
    safe = np.where(norms == 0.0, 1.0, norms)
    normed = matrix / safe[:, None]
    sims = normed @ normed.T
    iu, ju = np.triu_indices(n, k=1)
    selected = sims[iu, ju] >= tau_low
    pairs: list[tuple[float, int, int]] = []
    for i, j in zip(iu[selected].tolist(), ju[selected].tolist()):
        a, b = embedded[i][0], embedded[j][0]
        if _identity_veto(a, b):
            continue
        pairs.append((float(sims[i, j]), a.id, b.id))
    pairs.sort(reverse=True)
    return pairs


def cluster_residue(
    session: Session | GroupingOperations,
    *,
    tau_high: float = DEFAULT_TAU_HIGH,
    tau_low: float = DEFAULT_TAU_LOW,
    commit_batch_size: int = 500,
    residue_window_days: int = 30,
    now: datetime | None = None,
) -> dict[str, int]:
    """Auto-merge ≥ tau_high; queue the tau_low..tau_high band. Returns pass counts.

    Commits every ``commit_batch_size`` decisions (merges + queued candidates) so a large
    residue pass is incrementally durable (design D-14); every write is a committed
    ``merge_log``/``merge_candidates`` row, so an interrupted pass keeps its progress.
    """
    if isinstance(session, Session):
        from rumen.storage import SqlAlchemyCurationStore

        with SqlAlchemyCurationStore(session).grouping() as grouping_store:
            return cluster_residue(
                grouping_store,
                tau_high=tau_high,
                tau_low=tau_low,
                commit_batch_size=commit_batch_size,
                residue_window_days=residue_window_days,
                now=now,
            )
    if residue_window_days < 1:
        raise ValueError("residue_window_days must be positive")
    cutoff = (now or datetime.now(UTC)) - timedelta(days=residue_window_days)
    embedded = [
        (entity, vector)
        for entity in session.residue_group_entities(cutoff)
        if (vector := decode_embedding(entity.embedding)) is not None
    ]
    decisions = [
        ResidueDecision(
            sim, a_id, b_id, True if sim >= tau_high else False if sim >= tau_low else None
        )
        for sim, a_id, b_id in _candidate_pairs(embedded, tau_low)
    ]
    counts = {"embedding_merges": 0, "candidates": 0}
    offset: int | None = 0
    while offset is not None:
        offset, absorbed, queued = session.apply_residue_batch(decisions, offset, commit_batch_size)
        counts["embedding_merges"] += absorbed
        counts["candidates"] += queued
    return counts
