"""Cross-source reference grouping — identity-first, embedding-second (design D-8 / T-07).

Two ordered passes: (1) canonicalize each pointer's URL + extract a work-level stable ID
(alias-resolved) and merge deterministically on shared identity; (2) embed the no-ID
residue and cluster in-process (cosine), fenced by identity veto + a review band. Every
merge is a reversible ``merge_log`` row; the review queue is non-blocking.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import TypeVar

from sqlalchemy.orm import Session

from rumen.embeddings import EmbeddingProvider, encode_embedding, get_default_provider
from rumen.grouping.canonicalize import canonicalize_url
from rumen.grouping.embedding_residue import (
    DEFAULT_TAU_HIGH,
    DEFAULT_TAU_LOW,
    cluster_residue,
)
from rumen.grouping.merge import recompute_entity as recompute_entity
from rumen.grouping.merge import unmerge_item
from rumen.grouping.operations import GroupingOperations, PreparedGroupItem
from rumen.grouping.release_streams import is_release_source, release_stable_id
from rumen.grouping.stable_id import apply_alias, extract_stable_id, stable_id_from_content

__all__ = ["group_pending", "unmerge_item"]

_IdentityKey = tuple[str, object]
_Match = TypeVar("_Match")


def _identity_key(
    kind: str | None, value: str | None, canonical_url: str | None
) -> _IdentityKey | None:
    """The index key an entity is currently reachable by (mirrors match precedence)."""
    if value:
        return "stable", (kind, value)
    if canonical_url:
        return "url", canonical_url
    return None


def _select_identity_match(
    index: Mapping[_IdentityKey, _Match],
    kind: str | None,
    value: str | None,
    canonical_url: str | None,
) -> tuple[_Match | None, str, float]:
    if value:
        match = index.get(("stable", (kind, value)))
        if match is not None:
            return match, "stable_id", 1.0
    if canonical_url:
        match = index.get(("url", canonical_url))
        if match is not None or not value:
            return match, "canonical_url", 0.9
    return (None, "stable_id", 1.0) if value else (None, "seed", 1.0)


def group_pending(
    session: Session | GroupingOperations,
    *,
    provider: EmbeddingProvider | None = None,
    embed: bool = True,
    tau_high: float = DEFAULT_TAU_HIGH,
    tau_low: float = DEFAULT_TAU_LOW,
    resolve_redirect: Callable[[str], str] | None = None,
    residue_window_days: int = 30,
    now: datetime | None = None,
    commit_batch_size: int = 500,
) -> dict[str, int]:
    """Group ungrouped ``feed_items`` into ``topic_entities``. Returns pass counts.

    Batched for remote-Postgres scale: the alias table and the existing identity index are
    loaded once, all embeddings are computed in a single provider call, and identity
    matching runs against in-memory dicts — so the whole identity pass costs a handful of
    round-trips instead of one-or-more per pointer.

    Incrementally durable (design D-14): the identity pass and the residue pass each commit
    every ``commit_batch_size`` entities, so an interrupted run keeps completed batches and a
    re-run resumes on the still-ungrouped items (``topic_entity_id IS NULL``). ``expire_on_commit``
    is disabled for the duration so the in-memory identity index survives those commits.
    """
    if isinstance(session, Session):
        from rumen.storage import SqlAlchemyCurationStore

        with SqlAlchemyCurationStore(session).grouping() as grouping_store:
            return group_pending(
                grouping_store,
                provider=provider,
                embed=embed,
                tau_high=tau_high,
                tau_low=tau_low,
                resolve_redirect=resolve_redirect,
                residue_window_days=residue_window_days,
                now=now,
                commit_batch_size=commit_batch_size,
            )

    provider = provider or get_default_provider()
    counts = {"entities_created": 0, "identity_merges": 0}
    split, resolved = session.separate_release_streams(now or datetime.now(UTC))
    if split:
        counts["release_items_split"] = split
    if resolved:
        counts["release_candidates_resolved"] = resolved
    items = session.pending_group_items()
    if not items:
        return counts

    alias_map = session.grouping_aliases()
    prepared = []
    texts, positions = [], []
    for pos, item in enumerate(items):
        url = canonicalize_url(item.url, resolve_redirect=resolve_redirect)
        if is_release_source(item.source):
            kind, value = release_stable_id(item.source, item.source_id)
        else:
            kind, value = extract_stable_id(item.url)
            if not value:
                kind, value = stable_id_from_content(item.content, item.link_metadata)
            kind, value = apply_alias(alias_map, kind, value)
        prepared.append(PreparedGroupItem(item.id, url, kind, value))
        if embed:
            text = f"{item.title or ''}\n{item.content or ''}".strip()
            if text:
                texts.append(text)
                positions.append(pos)

    if texts:
        for pos, vector in zip(positions, provider.embed(texts)):
            prepared[pos].embedding = encode_embedding(vector)
    session.prepare_group_items(prepared)

    pending_ids = []
    for i, item in enumerate(items, start=1):
        pending_ids.append(item.id)
        if i % commit_batch_size == 0:
            created, merged = session.attach_identity_batch(pending_ids)
            counts["entities_created"] += created
            counts["identity_merges"] += merged
            pending_ids.clear()
    created, merged = session.attach_identity_batch(pending_ids)
    counts["entities_created"] += created
    counts["identity_merges"] += merged

    if embed:
        counts.update(
            cluster_residue(
                session,
                tau_high=tau_high,
                tau_low=tau_low,
                commit_batch_size=commit_batch_size,
                residue_window_days=residue_window_days,
                now=now,
            )
        )
    return counts
