"""Release-stream items are one entity per release, never one per product.

``github_releases:<owner>/<repo>`` and ``npm_registry:<package>`` items are version points of a
product. Their URL-derived repo identity (``github_repo``) and their near-identical embeddings
used to collapse every release of a product into one entity (Gemini CLI: 4579 merges). A release
now carries its own ``release`` stable id, so identity merges only re-ingests of the same release
and the embedding pass (which only sees entities without a stable id) never touches it. The
product key stays derivable from the item's ``source``.
"""

from __future__ import annotations

RELEASE_SOURCES = ("github_releases", "npm_registry")
RELEASE_KIND = "release"


def is_release_source(source: str) -> bool:
    return source.split(":", 1)[0] in RELEASE_SOURCES


def release_stable_id(source: str, source_id: str) -> tuple[str, str]:
    return RELEASE_KIND, f"{source}@{source_id}"


STALE_PAIR_DAYS = 7
