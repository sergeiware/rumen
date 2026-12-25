"""Names of the sources that hold posts saved on X, whoever collects them."""

from __future__ import annotations

LIKES_PREFIX = "likes:"
LIKES_SOURCE = f"{LIKES_PREFIX}personal"


def is_likes_source(source: str) -> bool:
    return source.startswith(LIKES_PREFIX)
