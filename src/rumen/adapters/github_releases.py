"""GitHub Releases adapter — polls a repo's ``releases.atom`` feed (design Stage 1 / T-03)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from xml.etree import ElementTree

from rumen.adapters.http_retry import read_public_text

_ATOM = "{http://www.w3.org/2005/Atom}"

Fetcher = Callable[[str], str]


def _http_get(url: str) -> str:
    return read_public_text(url)


class GitHubReleasesAdapter:
    """One adapter instance per tracked repo (``owner/repo``)."""

    def __init__(self, repo: str, *, fetcher: Fetcher | None = None) -> None:
        self.repo = repo
        self._fetcher = fetcher or _http_get

    def source_name(self) -> str:
        return f"github_releases:{self.repo}"

    def feed_url(self) -> str:
        return f"https://github.com/{self.repo}/releases.atom"

    def fetch_new(self, since: datetime | None):
        from rumen.adapters.base import RawItem

        root = ElementTree.fromstring(self._fetcher(self.feed_url()))
        items: list[RawItem] = []
        for entry in root.findall(f"{_ATOM}entry"):
            updated_text = entry.findtext(f"{_ATOM}updated")
            if not updated_text:
                continue
            published_at = datetime.fromisoformat(updated_text)
            if since is not None and published_at <= since:
                continue
            tag = (entry.findtext(f"{_ATOM}title") or "").strip()
            link_el = entry.find(f"{_ATOM}link")
            url = link_el.get("href") if link_el is not None else self.feed_url()
            content = entry.findtext(f"{_ATOM}content")
            author = None
            author_el = entry.find(f"{_ATOM}author")
            if author_el is not None:
                author = author_el.findtext(f"{_ATOM}name")
            items.append(
                RawItem(
                    source=self.source_name(),
                    source_id=tag,
                    url=url,
                    title=f"{self.repo} {tag}".strip(),
                    published_at=published_at,
                    content=content,
                    author=author,
                )
            )
        return items
