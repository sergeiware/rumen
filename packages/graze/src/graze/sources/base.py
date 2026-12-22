"""Shared data types and protocols for graze source adapters."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol
from urllib.parse import urlparse

import httpx

_URL_RE = re.compile(r"https?://[^\s<>\"'\]\)]+")
_GITHUB_REPO_RE = re.compile(
    r"^https?://(?:www\.)?github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)(?:/.*)?$"
)
_EMPLOYER_PATTERNS = (
    re.compile(r"(?:^|\b)(?:at|@)\s*([A-Z][A-Za-z0-9_.-]{1,30})"),
    re.compile(
        r"\b(?:building|founder|ceo|cto|engineer|researcher)\s+(?:at|@|of)\s+([A-Z][A-Za-z0-9_.-]{1,30})",
        re.IGNORECASE,
    ),
)


def extract_urls(text: str) -> list[str]:
    seen: set[str] = set()
    urls: list[str] = []
    for raw in _URL_RE.findall(text or ""):
        cleaned = raw.rstrip(".,;:!?")
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            urls.append(cleaned)
    return urls


def extract_github_repos(urls: list[str]) -> list[str]:
    repos: list[str] = []
    seen: set[str] = set()
    reserved = {"topics", "search", "explore", "settings", "orgs", "marketplace", "features"}
    for url in urls:
        match = _GITHUB_REPO_RE.match(url.strip())
        if not match:
            continue
        owner, repo = match.group(1), match.group(2)
        if owner.lower() in reserved:
            continue
        repo_clean = repo.removesuffix(".git")
        slug = f"{owner}/{repo_clean}"
        if slug not in seen:
            seen.add(slug)
            repos.append(slug)
    return repos


def extract_employer_cues(bio: str) -> list[str]:
    if not bio:
        return []
    cues: list[str] = []
    seen: set[str] = set()
    for pattern in _EMPLOYER_PATTERNS:
        for match in pattern.findall(bio):
            candidate = match.strip().rstrip(".,;:!?")
            if candidate and candidate.lower() not in seen:
                seen.add(candidate.lower())
                cues.append(candidate)
    return cues


def normalize_url_domain(url: str) -> str:
    try:
        return (urlparse(url).netloc or "").lower().removeprefix("www.")
    except Exception:
        return ""


@dataclass
class SourceItem:
    source: str
    external_id: str
    url: str
    title: str = ""
    text: str = ""
    author: str = ""
    author_handle: str = ""
    published_at: datetime | None = None
    score: float = 0.0
    topics: list[str] = field(default_factory=list)
    links: list[str] = field(default_factory=list)
    parent_id: str | None = None
    item_type: str = "post"
    profile_id: str = ""
    pattern: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def item_id(self) -> str:
        return f"{self.source}:{self.external_id}"

    @property
    def summary(self) -> str:
        return self.text or self.title

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "external_id": self.external_id,
            "url": self.url,
            "title": self.title,
            "text": self.text,
            "author": self.author,
            "author_handle": self.author_handle,
            "published_at": self.published_at.isoformat() if self.published_at else None,
            "score": self.score,
            "topics": list(self.topics),
            "links": list(self.links),
            "parent_id": self.parent_id,
            "item_type": self.item_type,
            "profile_id": self.profile_id,
            "pattern": self.pattern,
            "metadata": dict(self.metadata),
        }


@dataclass
class ProfileSummary:
    source: str
    handle: str
    display_name: str = ""
    user_id: str = ""
    bio: str = ""
    employer_cues: list[str] = field(default_factory=list)
    url: str = ""
    followers_count: int = 0
    following_count: int = 0
    following_handles: list[str] = field(default_factory=list)
    recent_items: list[SourceItem] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class HttpFetcher(Protocol):
    async def get_text(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> str: ...

    async def get_json(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> Any: ...


class HttpxFetcher:
    def __init__(
        self,
        *,
        timeout: float = 20.0,
        user_agent: str = "graze/0.1 (+https://github.com/open-source/graze)",
    ) -> None:
        self._timeout = timeout
        self._headers = {"User-Agent": user_agent}

    async def get_text(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> str:
        merged_headers = {**self._headers, **(headers or {})}
        async with httpx.AsyncClient(timeout=self._timeout, follow_redirects=True) as client:
            response = await client.get(url, params=params, headers=merged_headers)
            response.raise_for_status()
            return response.text

    async def get_json(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> Any:
        merged_headers = {**self._headers, **(headers or {})}
        async with httpx.AsyncClient(timeout=self._timeout, follow_redirects=True) as client:
            response = await client.get(url, params=params, headers=merged_headers)
            response.raise_for_status()
            return response.json()


class SourceAdapter(Protocol):
    source_name: str

    async def fetch_feed(
        self,
        *,
        limit: int = 50,
        cursor: str | None = None,
        **kwargs: Any,
    ) -> list[SourceItem]: ...

    async def search(
        self,
        query: str,
        *,
        limit: int = 50,
        **kwargs: Any,
    ) -> list[SourceItem]: ...

    async def fetch_thread(
        self,
        item_id: str,
        *,
        limit: int = 50,
        **kwargs: Any,
    ) -> list[SourceItem]: ...

    async def fetch_profile(
        self,
        handle: str,
        *,
        limit: int = 20,
        **kwargs: Any,
    ) -> ProfileSummary: ...


def utc_now() -> datetime:
    return datetime.now(UTC)
