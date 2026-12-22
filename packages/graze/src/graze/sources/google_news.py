"""Keyless Google News RSS adapter with query slicing via feedparser."""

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

GOOGLE_NEWS_RSS_URL = "https://news.google.com/rss/search"
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def slice_query(query: str, *, max_terms: int = 6, max_chars: int = 120) -> list[str]:
    tokens = [tok for tok in re.split(r"\s+", (query or "").strip()) if tok]
    if not tokens:
        return []
    slices: list[str] = []
    current: list[str] = []
    current_len = 0
    for token in tokens:
        added_len = len(token) + (1 if current else 0)
        if current and (len(current) >= max_terms or current_len + added_len > max_chars):
            slices.append(" ".join(current))
            current = [token]
            current_len = len(token)
        else:
            current.append(token)
            current_len += added_len
    if current:
        slices.append(" ".join(current))
    return slices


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


class GoogleNewsAdapter:
    source_name = "google_news"

    def __init__(
        self,
        *,
        fetcher: HttpFetcher | None = None,
        language: str = "en-US",
        country: str = "US",
        default_queries: list[str] | None = None,
    ) -> None:
        self._fetcher = fetcher or HttpxFetcher()
        self._language = language
        self._country = country
        self._default_queries = list(default_queries or [])

    def build_search_url(self, query: str) -> str:
        ceid = f"{self._country}:{self._language.split('-')[0]}"
        return (
            f"{GOOGLE_NEWS_RSS_URL}?q={quote_plus(query)}"
            f"&hl={quote_plus(self._language)}&gl={quote_plus(self._country)}"
            f"&ceid={quote_plus(ceid)}"
        )

    def parse_feed_xml(self, xml_text: str, *, query: str = "") -> list[SourceItem]:
        parsed = feedparser.parse(xml_text)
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

            summary_raw = str(entry.get("summary") or "")
            summary = _strip_html(summary_raw)
            source_obj = entry.get("source")
            publisher = ""
            if isinstance(source_obj, dict):
                publisher = str(source_obj.get("title") or "").strip()
            elif hasattr(source_obj, "title"):
                publisher = str(source_obj.title or "").strip()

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
                    author=publisher,
                    author_handle=publisher.lower().replace(" ", "_") if publisher else "",
                    published_at=_entry_published_at(entry),
                    score=0.5,
                    topics=[query] if query else [],
                    links=links,
                    item_type="article",
                    metadata={
                        "publisher": publisher,
                        "query": query,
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
        queries = self._default_queries or ["technology"]
        collected: list[SourceItem] = []
        seen: set[str] = set()
        for query in queries:
            for item in await self.search(query, limit=limit):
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
        slices = slice_query(query)
        collected: list[SourceItem] = []
        seen: set[str] = set()
        for sub_query in slices:
            xml_text = await self._fetcher.get_text(self.build_search_url(sub_query))
            for item in self.parse_feed_xml(xml_text, query=sub_query):
                if item.external_id not in seen:
                    seen.add(item.external_id)
                    collected.append(item)
                    if len(collected) >= limit:
                        return collected
        return collected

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
