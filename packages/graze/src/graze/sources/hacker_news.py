"""Keyless Hacker News adapter using Algolia Search API and Firebase API."""

from __future__ import annotations

import re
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

HN_ALGOLIA_SEARCH_URL = "https://hn.algolia.com/api/v1/search_by_date"
HN_FIREBASE_BASE = "https://hacker-news.firebaseio.com/v0"
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _strip_html(raw: str) -> str:
    return re.sub(r"\s+", " ", _HTML_TAG_RE.sub(" ", raw or "")).strip()


def _parse_unix_ts(raw: Any) -> datetime | None:
    if isinstance(raw, (int, float)):
        return datetime.fromtimestamp(raw, tz=UTC)
    if isinstance(raw, str) and raw.strip():
        try:
            return datetime.fromisoformat(raw.replace("Z", "+00:00")).astimezone(UTC)
        except ValueError:
            return None
    return None


class HackerNewsAdapter:
    source_name = "hacker_news"

    def __init__(self, *, fetcher: HttpFetcher | None = None) -> None:
        self._fetcher = fetcher or HttpxFetcher()

    def parse_algolia_response(self, payload: dict[str, Any]) -> list[SourceItem]:
        hits = payload.get("hits")
        if not isinstance(hits, list):
            return []
        items: list[SourceItem] = []
        for hit in hits:
            if not isinstance(hit, dict):
                continue
            object_id = str(hit.get("objectID") or hit.get("story_id") or "").strip()
            if not object_id:
                continue
            title = str(hit.get("title") or hit.get("story_title") or "").strip()
            story_text = _strip_html(str(hit.get("story_text") or hit.get("comment_text") or ""))
            hn_url = f"https://news.ycombinator.com/item?id={object_id}"
            target_url = str(hit.get("url") or hit.get("story_url") or hn_url).strip()
            author = str(hit.get("author") or "").strip()
            points = int(hit.get("points") or 0)
            num_comments = int(hit.get("num_comments") or 0)
            links = extract_urls(story_text)
            if target_url and target_url != hn_url and target_url not in links:
                links.insert(0, target_url)
            if hn_url not in links:
                links.append(hn_url)

            tags = [str(tag) for tag in hit.get("_tags", []) if isinstance(tag, str)]
            item_type = "reply" if "comment" in tags else "post"
            parent_raw = hit.get("parent_id")
            parent_id = str(parent_raw) if parent_raw is not None else None
            score = round(min(1.0, (points + num_comments * 0.5) / 300.0), 4)

            items.append(
                SourceItem(
                    source=self.source_name,
                    external_id=object_id,
                    url=target_url,
                    title=title or story_text[:100],
                    text=story_text or title,
                    author=author,
                    author_handle=author,
                    published_at=_parse_unix_ts(hit.get("created_at_i") or hit.get("created_at")),
                    score=score,
                    links=links,
                    parent_id=parent_id,
                    item_type=item_type,
                    metadata={
                        "points": points,
                        "num_comments": num_comments,
                        "hn_url": hn_url,
                        "github_repos": extract_github_repos(links),
                    },
                )
            )
        return items

    def parse_firebase_item(
        self,
        payload: dict[str, Any] | None,
        *,
        parent_id: str | None = None,
    ) -> SourceItem | None:
        if not isinstance(payload, dict) or payload.get("deleted") or payload.get("dead"):
            return None
        raw_id = payload.get("id")
        if raw_id is None:
            return None
        external_id = str(raw_id)
        kind = str(payload.get("type") or "story")
        title = str(payload.get("title") or "").strip()
        text = _strip_html(str(payload.get("text") or ""))
        hn_url = f"https://news.ycombinator.com/item?id={external_id}"
        target_url = str(payload.get("url") or hn_url).strip()
        author = str(payload.get("by") or "").strip()
        points = int(payload.get("score") or 0)
        descendants = int(payload.get("descendants") or 0)
        links = extract_urls(text)
        if target_url and target_url != hn_url and target_url not in links:
            links.insert(0, target_url)
        if hn_url not in links:
            links.append(hn_url)

        resolved_parent = str(payload["parent"]) if payload.get("parent") is not None else parent_id
        item_type = "reply" if kind == "comment" else "post"
        score = round(min(1.0, (points + descendants * 0.5) / 300.0), 4)

        return SourceItem(
            source=self.source_name,
            external_id=external_id,
            url=target_url,
            title=title or text[:100],
            text=text or title,
            author=author,
            author_handle=author,
            published_at=_parse_unix_ts(payload.get("time")),
            score=score,
            links=links,
            parent_id=resolved_parent,
            item_type=item_type,
            metadata={
                "points": points,
                "num_comments": descendants,
                "hn_url": hn_url,
                "kids": list(payload.get("kids") or []),
                "github_repos": extract_github_repos(links),
            },
        )

    async def fetch_feed(
        self,
        *,
        limit: int = 50,
        cursor: str | None = None,
        **kwargs: Any,
    ) -> list[SourceItem]:
        story_ids = await self._fetcher.get_json(f"{HN_FIREBASE_BASE}/topstories.json")
        if not isinstance(story_ids, list):
            return []
        items: list[SourceItem] = []
        for story_id in story_ids[:limit]:
            payload = await self._fetcher.get_json(f"{HN_FIREBASE_BASE}/item/{story_id}.json")
            item = self.parse_firebase_item(payload)
            if item is not None:
                items.append(item)
        return items

    async def search(
        self,
        query: str,
        *,
        limit: int = 50,
        tags: str = "story",
        **kwargs: Any,
    ) -> list[SourceItem]:
        payload = await self._fetcher.get_json(
            HN_ALGOLIA_SEARCH_URL,
            params={"query": query, "tags": tags, "hitsPerPage": limit},
        )
        return self.parse_algolia_response(payload if isinstance(payload, dict) else {})[:limit]

    async def fetch_thread(
        self,
        item_id: str,
        *,
        limit: int = 50,
        **kwargs: Any,
    ) -> list[SourceItem]:
        root_payload = await self._fetcher.get_json(f"{HN_FIREBASE_BASE}/item/{item_id}.json")
        root = self.parse_firebase_item(root_payload)
        if root is None:
            return []
        items = [root]
        kids = root.metadata.get("kids", [])
        for kid_id in kids[: max(0, limit - 1)]:
            kid_payload = await self._fetcher.get_json(f"{HN_FIREBASE_BASE}/item/{kid_id}.json")
            kid = self.parse_firebase_item(kid_payload, parent_id=root.external_id)
            if kid is not None:
                items.append(kid)
        return items

    async def fetch_profile(
        self,
        handle: str,
        *,
        limit: int = 20,
        **kwargs: Any,
    ) -> ProfileSummary:
        payload = await self._fetcher.get_json(f"{HN_FIREBASE_BASE}/user/{handle}.json")
        if not isinstance(payload, dict):
            return ProfileSummary(
                source=self.source_name,
                handle=handle,
                display_name=handle,
                url=f"https://news.ycombinator.com/user?id={handle}",
            )
        bio = _strip_html(str(payload.get("about") or ""))
        submitted = payload.get("submitted") if isinstance(payload.get("submitted"), list) else []
        recent_items: list[SourceItem] = []
        for sub_id in submitted[:limit]:
            item_payload = await self._fetcher.get_json(f"{HN_FIREBASE_BASE}/item/{sub_id}.json")
            item = self.parse_firebase_item(item_payload)
            if item is not None:
                recent_items.append(item)
        return ProfileSummary(
            source=self.source_name,
            handle=handle,
            display_name=handle,
            user_id=str(payload.get("id") or handle),
            bio=bio,
            employer_cues=extract_employer_cues(bio),
            url=f"https://news.ycombinator.com/user?id={handle}",
            recent_items=recent_items,
            metadata={"karma": int(payload.get("karma") or 0)},
        )
