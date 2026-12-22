"""Generic RSS and Atom SourceAdapter powered by feedparser."""

from __future__ import annotations

import hashlib
import re
from calendar import timegm
from datetime import UTC, datetime
from typing import Any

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


def _entry_published_at(entry: Any) -> datetime | None:
    parsed = entry.get("published_parsed") or entry.get("updated_parsed")
    if parsed is None:
        return None
    try:
        return datetime.fromtimestamp(timegm(parsed), tz=UTC)
    except (TypeError, ValueError, OverflowError):
        return None


class RssAdapter:
    source_name = "rss"

    def __init__(
        self,
        feed_urls: list[str] | None = None,
        *,
        fetcher: HttpFetcher | None = None,
    ) -> None:
        self._feed_urls = list(feed_urls or [])
        self._fetcher = fetcher or HttpxFetcher()

    def parse_feed_xml(self, xml_text: str, *, feed_url: str = "") -> list[SourceItem]:
        parsed = feedparser.parse(xml_text)
        feed_title = str(parsed.feed.get("title") or "").strip() if hasattr(parsed, "feed") else ""
        items: list[SourceItem] = []
        seen: set[str] = set()
        for entry in parsed.entries:
            link = str(entry.get("link") or "").strip()
            title = str(entry.get("title") or "").strip()
            if not link and not title:
                continue
            raw_id = str(entry.get("id") or entry.get("guid") or link or title)
            external_id = hashlib.sha256(raw_id.encode("utf-8")).hexdigest()[:16]
            if external_id in seen:
                continue
            seen.add(external_id)

            content_list = entry.get("content") or []
            raw_body = ""
            if isinstance(content_list, list) and content_list:
                first = content_list[0]
                if isinstance(first, dict):
                    raw_body = str(first.get("value") or "")
            if not raw_body:
                raw_body = str(entry.get("summary") or entry.get("description") or "")
            text = _strip_html(raw_body)
            author = str(entry.get("author") or feed_title).strip()
            tags = [
                str(tag.get("term")).strip()
                for tag in (entry.get("tags") or [])
                if isinstance(tag, dict) and tag.get("term")
            ]
            links = extract_urls(raw_body)
            if link and link not in links:
                links.insert(0, link)

            items.append(
                SourceItem(
                    source=self.source_name,
                    external_id=external_id,
                    url=link,
                    title=title or text[:100],
                    text=text or title,
                    author=author,
                    author_handle=author.lower().replace(" ", "_") if author else "",
                    published_at=_entry_published_at(entry),
                    score=0.5,
                    topics=tags,
                    links=links,
                    item_type="article",
                    metadata={
                        "feed_url": feed_url,
                        "feed_title": feed_title,
                        "github_repos": extract_github_repos(links),
                    },
                )
            )
        return items

    async def fetch_feed(
        self,
        *,
        limit: int = 50,
        cursor: str | None = None,
        **kwargs: Any,
    ) -> list[SourceItem]:
        collected: list[SourceItem] = []
        seen: set[str] = set()
        for url in self._feed_urls:
            xml_text = await self._fetcher.get_text(url)
            for item in self.parse_feed_xml(xml_text, feed_url=url):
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
        terms = [tok.lower() for tok in query.split() if tok.strip()]
        if not terms:
            return []
        items = await self.fetch_feed(limit=limit * 3)
        matched: list[SourceItem] = []
        for item in items:
            haystack = f"{item.title} {item.text} {' '.join(item.topics)}".lower()
            if all(term in haystack for term in terms):
                matched.append(item)
                if len(matched) >= limit:
                    break
        return matched

    async def fetch_thread(
        self,
        item_id: str,
        *,
        limit: int = 50,
        **kwargs: Any,
    ) -> list[SourceItem]:
        return []

    async def fetch_profile(
        self,
        handle: str,
        *,
        limit: int = 20,
        **kwargs: Any,
    ) -> ProfileSummary:
        return ProfileSummary(source=self.source_name, handle=handle, display_name=handle)
