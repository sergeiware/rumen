"""Reddit SourceAdapter supporting CDP, JSON, and RSS with graceful degradation."""

from __future__ import annotations

import hashlib
import re
from calendar import timegm
from datetime import UTC, datetime
from typing import Any
from urllib.parse import quote_plus

import feedparser

from graze.sources.base import (
    HttpFetcher,
    HttpxFetcher,
    ProfileSummary,
    SourceItem,
    extract_github_repos,
    extract_urls,
)

_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _strip_html(raw: str) -> str:
    return re.sub(r"\s+", " ", _HTML_TAG_RE.sub(" ", raw or "")).strip()


def _parse_created_utc(raw: Any) -> datetime | None:
    if isinstance(raw, (int, float)):
        return datetime.fromtimestamp(raw, tz=UTC)
    return None


class RedditAdapter:
    source_name = "reddit"

    def __init__(
        self,
        *,
        subreddits: list[str] | None = None,
        fetcher: HttpFetcher | None = None,
        driver: Any | None = None,
    ) -> None:
        self._subreddits = list(subreddits or ["MachineLearning"])
        self._fetcher = fetcher or HttpxFetcher()
        self._driver = driver

    def parse_listing_json(
        self,
        payload: dict[str, Any] | list[Any],
        *,
        default_parent_id: str | None = None,
    ) -> list[SourceItem]:
        if isinstance(payload, list):
            collected: list[SourceItem] = []
            for entry in payload:
                if isinstance(entry, dict):
                    collected.extend(
                        self.parse_listing_json(entry, default_parent_id=default_parent_id)
                    )
            return collected

        data = payload.get("data") if isinstance(payload, dict) else None
        children = data.get("children") if isinstance(data, dict) else None
        if not isinstance(children, list):
            return []

        items: list[SourceItem] = []
        for child in children:
            if not isinstance(child, dict):
                continue
            kind = str(child.get("kind") or "")
            body = child.get("data")
            if not isinstance(body, dict):
                continue
            ext_id = str(body.get("id") or "").strip()
            if not ext_id:
                continue

            subreddit = str(body.get("subreddit") or "").strip()
            author = str(body.get("author") or "").strip()
            permalink = str(body.get("permalink") or "").strip()
            reddit_url = (
                f"https://www.reddit.com{permalink}"
                if permalink.startswith("/")
                else str(body.get("url") or f"https://www.reddit.com/comments/{ext_id}")
            )
            title = str(body.get("title") or "").strip()
            text = str(body.get("selftext") or body.get("body") or "").strip()
            outbound_url = str(body.get("url") or reddit_url).strip()

            links = extract_urls(text)
            if outbound_url and outbound_url != reddit_url and outbound_url not in links:
                links.insert(0, outbound_url)
            if reddit_url not in links:
                links.append(reddit_url)

            ups = int(body.get("ups") or body.get("score") or 0)
            num_comments = int(body.get("num_comments") or 0)
            score = round(min(1.0, (max(0, ups) + num_comments * 0.5) / 500.0), 4)
            item_type = "reply" if kind == "t1" else "post"
            parent_raw = body.get("parent_id")
            parent_id = (
                str(parent_raw).split("_")[-1]
                if isinstance(parent_raw, str) and parent_raw
                else default_parent_id
            )

            items.append(
                SourceItem(
                    source=self.source_name,
                    external_id=ext_id,
                    url=outbound_url,
                    title=title or text[:100],
                    text=text or title,
                    author=author,
                    author_handle=author,
                    published_at=_parse_created_utc(body.get("created_utc")),
                    score=score,
                    topics=[subreddit] if subreddit else [],
                    links=links,
                    parent_id=parent_id if item_type == "reply" else None,
                    item_type=item_type,
                    metadata={
                        "subreddit": subreddit,
                        "ups": ups,
                        "num_comments": num_comments,
                        "reddit_url": reddit_url,
                        "github_repos": extract_github_repos(links),
                    },
                )
            )
        return items

    def parse_rss_xml(self, xml_text: str) -> list[SourceItem]:
        parsed = feedparser.parse(xml_text)
        items: list[SourceItem] = []
        for entry in parsed.entries:
            link = str(entry.get("link") or "").strip()
            title = str(entry.get("title") or "").strip()
            if not link and not title:
                continue
            raw_id = str(entry.get("id") or link or title)
            external_id = hashlib.sha256(raw_id.encode("utf-8")).hexdigest()[:16]
            summary_raw = str(entry.get("summary") or "")
            summary = _strip_html(summary_raw)
            author = str(entry.get("author") or "").lstrip("/u/").strip()
            published_parsed = entry.get("published_parsed") or entry.get("updated_parsed")
            published_at = (
                datetime.fromtimestamp(timegm(published_parsed), tz=UTC)
                if published_parsed is not None
                else None
            )
            links = extract_urls(summary_raw)
            if link and link not in links:
                links.insert(0, link)
            items.append(
                SourceItem(
                    source=self.source_name,
                    external_id=external_id,
                    url=link,
                    title=title,
                    text=summary or title,
                    author=author,
                    author_handle=author,
                    published_at=published_at,
                    score=0.4,
                    links=links,
                    item_type="post",
                    metadata={"github_repos": extract_github_repos(links)},
                )
            )
        return items

    async def _fetch_with_fallback(self, json_url: str, rss_url: str) -> list[SourceItem]:
        if self._driver is not None and hasattr(self._driver, "capture_json"):
            try:
                captured = await self._driver.capture_json(json_url)
                if captured:
                    return self.parse_listing_json(captured)
            except Exception:
                pass
        try:
            payload = await self._fetcher.get_json(json_url)
            parsed = self.parse_listing_json(payload)
            if parsed:
                return parsed
        except Exception:
            pass
        try:
            xml_text = await self._fetcher.get_text(rss_url)
            return self.parse_rss_xml(xml_text)
        except Exception:
            return []

    async def fetch_feed(
        self,
        *,
        limit: int = 50,
        cursor: str | None = None,
        **kwargs: Any,
    ) -> list[SourceItem]:
        collected: list[SourceItem] = []
        seen: set[str] = set()
        for sub in self._subreddits:
            items = await self._fetch_with_fallback(
                f"https://www.reddit.com/r/{sub}/hot.json?limit={limit}",
                f"https://www.reddit.com/r/{sub}/hot/.rss",
            )
            for item in items:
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
        encoded = quote_plus(query)
        items = await self._fetch_with_fallback(
            f"https://www.reddit.com/search.json?q={encoded}&sort=new&limit={limit}",
            f"https://www.reddit.com/search.rss?q={encoded}&sort=new",
        )
        return items[:limit]

    async def fetch_thread(
        self,
        item_id: str,
        *,
        limit: int = 50,
        **kwargs: Any,
    ) -> list[SourceItem]:
        items = await self._fetch_with_fallback(
            f"https://www.reddit.com/comments/{item_id}.json?limit={limit}",
            f"https://www.reddit.com/comments/{item_id}/.rss",
        )
        return items[:limit]

    async def fetch_profile(
        self,
        handle: str,
        *,
        limit: int = 20,
        **kwargs: Any,
    ) -> ProfileSummary:
        clean = handle.lstrip("u/").strip()
        recent = await self._fetch_with_fallback(
            f"https://www.reddit.com/user/{clean}/submitted.json?limit={limit}",
            f"https://www.reddit.com/user/{clean}/.rss",
        )
        return ProfileSummary(
            source=self.source_name,
            handle=clean,
            display_name=clean,
            url=f"https://www.reddit.com/user/{clean}",
            recent_items=recent[:limit],
        )
