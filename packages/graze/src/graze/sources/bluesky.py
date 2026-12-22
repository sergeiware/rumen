"""Keyless Bluesky public API adapter using httpx (optional atproto compatible)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from graze.sources.base import (
    HttpFetcher,
    HttpxFetcher,
    ProfileSummary,
    SourceItem,
    extract_employer_cues,
    extract_github_repos,
    extract_urls,
)

BSKY_PUBLIC_API = "https://public.api.bsky.app/xrpc"


def _parse_iso_ts(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            return dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC)
    except ValueError:
        return None


def _at_uri_to_web_url(uri: str, handle: str) -> str:
    parts = uri.split("/")
    rkey = parts[-1] if parts else ""
    if handle and rkey:
        return f"https://bsky.app/profile/{handle}/post/{rkey}"
    return uri


def _extract_post_links(post: dict[str, Any], text: str) -> list[str]:
    seen: set[str] = set()
    links: list[str] = []

    def _add(candidate: Any) -> None:
        if isinstance(candidate, str) and candidate.startswith(("http://", "https://")):
            if candidate not in seen:
                seen.add(candidate)
                links.append(candidate)

    embed = post.get("embed") if isinstance(post.get("embed"), dict) else {}
    external = embed.get("external") if isinstance(embed.get("external"), dict) else {}
    _add(external.get("uri"))

    record = post.get("record") if isinstance(post.get("record"), dict) else {}
    for facet in record.get("facets") or []:
        if not isinstance(facet, dict):
            continue
        for feature in facet.get("features") or []:
            if isinstance(feature, dict) and feature.get("uri"):
                _add(feature.get("uri"))

    for found in extract_urls(text):
        _add(found)
    return links


def _post_dict_to_item(
    post: dict[str, Any],
    *,
    parent_id: str | None = None,
) -> SourceItem | None:
    uri = str(post.get("uri") or "").strip()
    if not uri:
        return None
    author = post.get("author") if isinstance(post.get("author"), dict) else {}
    handle = str(author.get("handle") or "").strip()
    display_name = str(author.get("displayName") or handle).strip()
    record = post.get("record") if isinstance(post.get("record"), dict) else {}
    text = str(record.get("text") or "").strip()

    links = _extract_post_links(post, text)
    likes = int(post.get("likeCount") or 0)
    reposts = int(post.get("repostCount") or 0)
    replies = int(post.get("replyCount") or 0)
    score = round(min(1.0, (likes + reposts * 2 + replies * 1.5) / 200.0), 4)

    reply_ref = record.get("reply") if isinstance(record.get("reply"), dict) else {}
    parent_ref = reply_ref.get("parent") if isinstance(reply_ref.get("parent"), dict) else {}
    resolved_parent = str(parent_ref.get("uri") or parent_id or "").strip() or None
    item_type = "reply" if resolved_parent else "post"

    return SourceItem(
        source="bluesky",
        external_id=uri,
        url=_at_uri_to_web_url(uri, handle),
        title=text[:100],
        text=text,
        author=display_name,
        author_handle=handle,
        published_at=_parse_iso_ts(record.get("createdAt") or post.get("indexedAt")),
        score=score,
        links=links,
        parent_id=resolved_parent,
        item_type=item_type,
        metadata={
            "cid": str(post.get("cid") or ""),
            "like_count": likes,
            "repost_count": reposts,
            "reply_count": replies,
            "github_repos": extract_github_repos(links),
        },
    )


class BlueskyAdapter:
    source_name = "bluesky"

    def __init__(
        self,
        *,
        fetcher: HttpFetcher | None = None,
        default_actors: list[str] | None = None,
    ) -> None:
        self._fetcher = fetcher or HttpxFetcher()
        self._default_actors = list(default_actors or [])

    def parse_posts_payload(self, payload: dict[str, Any]) -> list[SourceItem]:
        items: list[SourceItem] = []
        seen: set[str] = set()

        posts = payload.get("posts")
        if isinstance(posts, list):
            for post in posts:
                if isinstance(post, dict):
                    item = _post_dict_to_item(post)
                    if item and item.external_id not in seen:
                        seen.add(item.external_id)
                        items.append(item)

        feed = payload.get("feed")
        if isinstance(feed, list):
            for entry in feed:
                if isinstance(entry, dict) and isinstance(entry.get("post"), dict):
                    item = _post_dict_to_item(entry["post"])
                    if item and item.external_id not in seen:
                        seen.add(item.external_id)
                        items.append(item)

        thread = payload.get("thread")
        if isinstance(thread, dict):
            self._collect_thread(thread, items, seen, parent_id=None)

        return items

    def _collect_thread(
        self,
        node: dict[str, Any],
        items: list[SourceItem],
        seen: set[str],
        *,
        parent_id: str | None,
    ) -> None:
        post = node.get("post")
        current_id = parent_id
        if isinstance(post, dict):
            item = _post_dict_to_item(post, parent_id=parent_id)
            if item and item.external_id not in seen:
                seen.add(item.external_id)
                items.append(item)
                current_id = item.external_id
        for reply in node.get("replies") or []:
            if isinstance(reply, dict):
                self._collect_thread(reply, items, seen, parent_id=current_id)

    async def fetch_feed(
        self,
        *,
        limit: int = 50,
        cursor: str | None = None,
        **kwargs: Any,
    ) -> list[SourceItem]:
        if not self._default_actors:
            return await self.search("open source", limit=limit)
        collected: list[SourceItem] = []
        seen: set[str] = set()
        for actor in self._default_actors:
            payload = await self._fetcher.get_json(
                f"{BSKY_PUBLIC_API}/app.bsky.feed.getAuthorFeed",
                params={"actor": actor, "limit": limit},
            )
            for item in self.parse_posts_payload(payload if isinstance(payload, dict) else {}):
                if item.external_id not in seen:
                    seen.add(item.external_id)
                    collected.append(item)
                    if len(collected) >= limit:
                        return collected
        return collected

    async def search(
        self,
        query: str,
        *,
        limit: int = 50,
        **kwargs: Any,
    ) -> list[SourceItem]:
        payload = await self._fetcher.get_json(
            f"{BSKY_PUBLIC_API}/app.bsky.feed.searchPosts",
            params={"q": query, "limit": limit},
        )
        return self.parse_posts_payload(payload if isinstance(payload, dict) else {})[:limit]

    async def fetch_thread(
        self,
        item_id: str,
        *,
        limit: int = 50,
        **kwargs: Any,
    ) -> list[SourceItem]:
        payload = await self._fetcher.get_json(
            f"{BSKY_PUBLIC_API}/app.bsky.feed.getPostThread",
            params={"uri": item_id, "depth": 3},
        )
        return self.parse_posts_payload(payload if isinstance(payload, dict) else {})[:limit]

    async def fetch_profile(
        self,
        handle: str,
        *,
        limit: int = 20,
        **kwargs: Any,
    ) -> ProfileSummary:
        clean = handle.lstrip("@").strip()
        profile_payload = await self._fetcher.get_json(
            f"{BSKY_PUBLIC_API}/app.bsky.actor.getProfile",
            params={"actor": clean},
        )
        feed_payload = await self._fetcher.get_json(
            f"{BSKY_PUBLIC_API}/app.bsky.feed.getAuthorFeed",
            params={"actor": clean, "limit": limit},
        )
        bio = (
            str(profile_payload.get("description") or "").strip()
            if isinstance(profile_payload, dict)
            else ""
        )
        display_name = (
            str(profile_payload.get("displayName") or clean).strip()
            if isinstance(profile_payload, dict)
            else clean
        )
        return ProfileSummary(
            source=self.source_name,
            handle=clean,
            display_name=display_name,
            user_id=str(profile_payload.get("did") or "")
            if isinstance(profile_payload, dict)
            else "",
            bio=bio,
            employer_cues=extract_employer_cues(bio),
            url=f"https://bsky.app/profile/{clean}",
            followers_count=int(profile_payload.get("followersCount") or 0)
            if isinstance(profile_payload, dict)
            else 0,
            following_count=int(profile_payload.get("followsCount") or 0)
            if isinstance(profile_payload, dict)
            else 0,
            recent_items=self.parse_posts_payload(
                feed_payload if isinstance(feed_payload, dict) else {}
            )[:limit],
        )
