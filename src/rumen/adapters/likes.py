"""Read a bounded slice of X Likes, ordered by when a tweet was liked."""

from __future__ import annotations

import re
from collections.abc import Callable
from contextlib import AbstractContextManager
from datetime import UTC, datetime

from rumen.adapters.base import FetchResult, RawItem

LIKES_SOURCE = "likes:personal"
X_HANDLE = re.compile(r"[A-Za-z0-9_]{1,15}")
FetchPage = Callable[[str | None], object]


class LikesAdapter:
    def __init__(
        self,
        open_pages: Callable[[], AbstractContextManager[FetchPage]],
        *,
        max_pages: int,
        max_items: int,
    ) -> None:
        self._open_pages = open_pages
        self.max_pages = max_pages
        self.max_items = max_items

    def source_name(self) -> str:
        return LIKES_SOURCE

    def fetch_new(self, since: datetime | None) -> list[RawItem]:
        return self.fetch_new_with_state(since, None).items

    def fetch_new_with_state(self, since: datetime | None, state: dict | None) -> FetchResult:
        previous = state or {}
        anchor = previous.get("anchor") if since is not None else None
        pending = previous.get("pending", {})
        cursor = pending.get("cursor")
        after = pending.get("after")
        head = pending.get("head")
        synced_at = pending.get("synced_at") or datetime.now(UTC).isoformat()
        seen_cursors = {cursor}
        items: dict[str, RawItem] = {}
        with self._open_pages() as fetch_page:
            for _ in range(self.max_pages):
                payload = fetch_page(cursor)
                page = _parse_page(payload)
                if page is None:
                    return FetchResult([], previous, {"reason": "malformed_or_empty_page"})
                tweets, next_cursor = page
                if after is not None:
                    ids = [tweet.source_id for tweet in tweets]
                    if after not in ids:
                        return FetchResult([], {"anchor": anchor}, {"reason": "page_shifted"})
                    tweets = tweets[ids.index(after) + 1 :]
                    after = None
                for tweet in tweets:
                    if tweet.source_id == anchor:
                        return _completed(items, head, synced_at, since, previous)
                    if tweet.source_id in items:
                        continue
                    if len(items) == self.max_items:
                        return _bounded(items, anchor, head, synced_at, cursor, after)
                    head = head or tweet.source_id
                    items[tweet.source_id] = tweet
                    after = tweet.source_id
                if next_cursor is None:
                    return _completed(items, head, synced_at, since, previous)
                if next_cursor in seen_cursors:
                    return FetchResult([], previous, {"reason": "repeated_cursor"})
                seen_cursors.add(next_cursor)
                cursor, after = next_cursor, None
                if len(items) == self.max_items:
                    break
        return _bounded(items, anchor, head, synced_at, cursor, after)


def _completed(items, head, synced_at, since, previous) -> FetchResult:
    if head is None:
        return FetchResult([], previous, {}, high_water_mark=since)
    checkpoint = datetime.fromisoformat(synced_at)
    return FetchResult(
        list(items.values()),
        {"anchor": head},
        {},
        high_water_mark=max(checkpoint, since) if since is not None else checkpoint,
    )


def _bounded(items, anchor, head, synced_at, cursor, after) -> FetchResult:
    """Save the resume position with the items so a failed write replays the same slice."""
    pending = {"head": head, "synced_at": synced_at, "cursor": cursor, "after": after}
    return FetchResult(
        list(items.values()),
        {"anchor": anchor, "pending": pending},
        {"reason": "bounded"},
        preserve_high_water_mark=True,
    )


def _parse_page(payload: object) -> tuple[list[RawItem], str | None] | None:
    if not isinstance(payload, dict) or payload.get("errors"):
        return None
    try:
        timeline = payload["data"]["user_result_by_rest_id"]["result"][
            "favorites_by_time_timeline_v2"
        ]["timeline"]
        tweets = []
        cursor = None
        for instruction in timeline["instructions"]:
            if instruction["__typename"] != "TimelineAddEntries":
                continue
            for entry in instruction["entries"]:
                entry_id = entry["entry_id"]
                if entry_id.startswith("tweet-"):
                    tweets.append(_parse_tweet(entry, entry_id.removeprefix("tweet-")))
                elif entry_id.startswith("cursor-bottom-"):
                    cursor = entry["content"]["value"]
                    if not isinstance(cursor, str) or not 0 < len(cursor) <= 4096:
                        return None
        if tweets:
            return tweets, cursor
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError, OSError):
        return None
    return None


def _parse_tweet(entry: dict, tweet_id: str) -> RawItem:
    result = entry["content"]["content"]["tweet_results"]["result"]
    if result.get("__typename") == "TweetWithVisibilityResults":
        result = result["tweet"]
    details = result["details"]
    author = result["core"]["user_results"]["result"]["core"]["screen_name"]
    text = details["full_text"]
    created_ms = details["created_at_ms"]
    if isinstance(created_ms, bool) or not isinstance(created_ms, int):
        raise ValueError("invalid Likes tweet")
    published_at = datetime.fromtimestamp(created_ms / 1000, UTC)
    if (
        not re.fullmatch(r"[0-9]+", tweet_id)
        or not X_HANDLE.fullmatch(author)
        or not isinstance(text, str)
    ):
        raise ValueError("invalid Likes tweet")
    return RawItem(
        source=LIKES_SOURCE,
        source_id=tweet_id,
        url=f"https://x.com/{author}/status/{tweet_id}",
        title=text,
        published_at=published_at,
        content=text,
        author=author,
    )
