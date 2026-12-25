"""Keyword filter stage (design Stage 3 / T-06).

Applies the ``feed_keywords`` inclusion + suppression lists:

- **Keyword-scored sources** (GitHub/HF/Reddit/HN — anything not in ``bypass_sources``)
  drop when they match **zero** inclusion keywords.
- **Bookmarks and personal Likes bypass** the inclusion drop but are still annotated
  with any inclusion keywords they match.
- A **suppress** match drops an item of **any** source, even if it also matched an
  inclusion keyword.

Every drop is logged to ``dropped_items`` (``keyword_miss`` / ``suppressed``) and marked
``dropped`` on the ``feed_items`` row; nothing is silently lost. Matched inclusion keywords
are stored on active items for the "why was this included?" transparency.

``open_when_empty`` (default **True**): with an empty inclusion list, keyword-scored
items are **kept** (an unconfigured keyword list should not silently drop the whole
corpus). Set it ``False`` to require an explicit match (empty list → drop all
keyword-scored items). Suppression always applies regardless.
"""

from __future__ import annotations

from typing import Protocol

from sqlalchemy.orm import Session

from rumen.adapters.bookmarks import BOOKMARKS_SOURCE, is_bookmarks_source
from rumen.adapters.x_sources import LIKES_SOURCE, is_likes_source
from rumen.models import FeedKeyword

_BYPASS_SOURCES = frozenset({BOOKMARKS_SOURCE, LIKES_SOURCE})


def bypasses_inclusion(source: str, bypass_sources: frozenset[str]) -> bool:
    return (
        source in bypass_sources
        or (BOOKMARKS_SOURCE in bypass_sources and is_bookmarks_source(source))
        or (LIKES_SOURCE in bypass_sources and is_likes_source(source))
    )


def list_keywords(session: Session) -> list[FeedKeyword]:
    from rumen.storage import _list_keywords

    return _list_keywords(session)


def save_keyword(
    session: Session, keyword: str, keyword_type: str, *, keyword_id: int | None = None
) -> FeedKeyword:
    from rumen.storage import _save_keyword

    return _save_keyword(session, keyword, keyword_type, keyword_id=keyword_id)


def remove_keyword(session: Session, keyword_id: int) -> None:
    from rumen.storage import _remove_keyword

    return _remove_keyword(session, keyword_id)


def _matches(text: str, keywords: list[str]) -> list[str]:
    lowered = text.lower()
    return [kw for kw in keywords if kw.lower() in lowered]


def apply_keyword_filter(
    session: Session,
    *,
    open_when_empty: bool = True,
    bypass_sources: frozenset[str] = _BYPASS_SOURCES,
    commit_batch_size: int = 500,
) -> dict[str, int]:
    """Apply inclusion/suppression to all ``feed_items``. Returns stage counts.

    Commits every ``commit_batch_size`` items (design D-14) so progress is durable across
    interruption.
    """
    from rumen.storage import SqlAlchemyCurationStore

    with SqlAlchemyCurationStore(session).keyword_filter() as operations:
        return filter_keywords(
            operations,
            open_when_empty=open_when_empty,
            bypass_sources=bypass_sources,
            commit_batch_size=commit_batch_size,
        )


class KeywordFilterOperations(Protocol):
    def apply_keyword_batch(
        self,
        *,
        open_when_empty: bool,
        bypass_sources: frozenset[str],
        commit_batch_size: int,
    ) -> tuple[dict[str, int], bool]: ...


def filter_keywords(
    operations: KeywordFilterOperations,
    *,
    open_when_empty: bool = True,
    bypass_sources: frozenset[str] = _BYPASS_SOURCES,
    commit_batch_size: int = 500,
) -> dict[str, int]:
    counts = {"kept": 0, "dropped_keyword_miss": 0, "dropped_suppressed": 0}
    done = False
    while not done:
        batch_counts, done = operations.apply_keyword_batch(
            open_when_empty=open_when_empty,
            bypass_sources=bypass_sources,
            commit_batch_size=commit_batch_size,
        )
        for key, value in batch_counts.items():
            counts[key] += value
    return counts


def evaluate_keyword_rules(
    text: str,
    inclusion: list[str],
    suppress: list[str],
    *,
    require_match: bool,
) -> tuple[list[str], str | None]:
    matched_inclusion = _matches(text, inclusion)
    if _matches(text, suppress):
        return matched_inclusion, "suppressed"
    if require_match and not matched_inclusion:
        return matched_inclusion, "keyword_miss"
    return matched_inclusion, None
