"""Topic providers and dynamic topic discovery for graze."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx

from graze.patterns.base import TopicProvider, TopicSeed
from graze.sources.base import SourceItem, extract_github_repos, extract_urls

_HEADING_RE = re.compile(r"^\s{0,3}#{1,4}\s+(.+?)\s*$", re.MULTILINE)
_BOLD_RE = re.compile(r"\*\*([A-Za-z0-9][A-Za-z0-9 _./-]{2,48})\*\*")
_HASHTAG_RE = re.compile(r"(?:^|\s)#([A-Za-z][A-Za-z0-9_-]{1,35})")
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{2,28}")

_STOPWORDS = frozenset(
    {
        "about",
        "after",
        "also",
        "and",
        "are",
        "been",
        "before",
        "being",
        "between",
        "both",
        "but",
        "can",
        "could",
        "did",
        "does",
        "doing",
        "done",
        "each",
        "for",
        "from",
        "get",
        "got",
        "had",
        "has",
        "have",
        "here",
        "how",
        "http",
        "https",
        "into",
        "its",
        "just",
        "like",
        "make",
        "many",
        "more",
        "most",
        "much",
        "need",
        "new",
        "not",
        "now",
        "one",
        "only",
        "other",
        "our",
        "out",
        "over",
        "really",
        "said",
        "same",
        "see",
        "should",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "time",
        "too",
        "two",
        "use",
        "used",
        "using",
        "very",
        "want",
        "was",
        "way",
        "well",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "why",
        "will",
        "with",
        "would",
        "www",
        "you",
        "your",
    }
)


def _normalize_term(term: str) -> str:
    return re.sub(r"\s+", " ", term.strip())


def _extract_ngrams(text: str) -> list[str]:
    tokens = [
        tok.lower()
        for tok in _WORD_RE.findall(text or "")
        if tok.lower() not in _STOPWORDS and not tok.isdigit()
    ]
    terms: list[str] = list(tokens)
    for idx in range(len(tokens) - 1):
        terms.append(f"{tokens[idx]} {tokens[idx + 1]}")
    return terms


class StaticTopicProvider:
    provider_name = "static"

    def __init__(self, topics: Sequence[str], *, weight: float = 1.0) -> None:
        self._topics = [t.strip() for t in topics if t and t.strip()]
        self._weight = weight

    async def get_topics(self, *, limit: int = 20) -> list[TopicSeed]:
        seen: set[str] = set()
        seeds: list[TopicSeed] = []
        for term in self._topics:
            key = term.lower()
            if key in seen:
                continue
            seen.add(key)
            seeds.append(TopicSeed(term=term, source=self.provider_name, weight=self._weight))
            if len(seeds) >= limit:
                break
        return seeds


class RumenGraphTopicProvider:
    provider_name = "rumen_graph"

    def __init__(
        self,
        socket_path: str | Path = "",
        *,
        entity_ids: Sequence[str] = (),
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = 5.0,
    ) -> None:
        self._socket_path = str(socket_path or "").strip()
        self._entity_ids = [str(eid).strip() for eid in entity_ids if str(eid).strip()]
        self._transport = transport
        self._timeout = timeout

    def _build_client(self) -> httpx.AsyncClient | None:
        if self._transport is not None:
            return httpx.AsyncClient(
                transport=self._transport,
                base_url="http://rumen.local",
                timeout=self._timeout,
            )
        if not self._socket_path:
            return None
        sock = Path(self._socket_path).expanduser()
        if not sock.exists():
            return None
        return httpx.AsyncClient(
            transport=httpx.AsyncHTTPTransport(uds=str(sock)),
            base_url="http://rumen.local",
            timeout=self._timeout,
        )

    async def _safe_get_json(self, client: httpx.AsyncClient, path: str) -> dict[str, Any] | None:
        try:
            response = await client.get(path)
        except Exception:
            return None
        if response.status_code in {403, 404, 503} or response.status_code >= 400:
            return None
        try:
            data = response.json()
        except ValueError:
            return None
        return data if isinstance(data, dict) else None

    async def get_topics(self, *, limit: int = 20) -> list[TopicSeed]:
        client = self._build_client()
        if client is None:
            return []

        counts: Counter[str] = Counter()
        discovered_entity_ids: list[str] = list(self._entity_ids)
        seen_entity_ids: set[str] = set(discovered_entity_ids)

        async with client:
            items_payload = await self._safe_get_json(client, "/v1/items?limit=25")
            if items_payload:
                for item in items_payload.get("items") or []:
                    if not isinstance(item, dict):
                        continue
                    for tag in item.get("tags") or item.get("topics") or item.get("keywords") or []:
                        if isinstance(tag, str) and tag.strip():
                            counts[_normalize_term(tag)] += 2
                    for entity in item.get("entities") or []:
                        if isinstance(entity, dict):
                            name = str(entity.get("name") or entity.get("label") or "").strip()
                            if name:
                                counts[_normalize_term(name)] += 2
                            eid = str(entity.get("id") or "").strip()
                            if eid and eid not in seen_entity_ids:
                                seen_entity_ids.add(eid)
                                discovered_entity_ids.append(eid)

            for eid in discovered_entity_ids[:8]:
                neighbours_payload = await self._safe_get_json(
                    client, f"/v1/entities/{eid}/neighbours"
                )
                if not neighbours_payload:
                    continue
                neighbours = (
                    neighbours_payload.get("neighbours")
                    or neighbours_payload.get("neighbors")
                    or neighbours_payload.get("entities")
                    or []
                )
                for neighbour in neighbours:
                    if isinstance(neighbour, dict):
                        label = str(
                            neighbour.get("name")
                            or neighbour.get("label")
                            or neighbour.get("term")
                            or ""
                        ).strip()
                        if label:
                            counts[_normalize_term(label)] += 3
                    elif isinstance(neighbour, str) and neighbour.strip():
                        counts[_normalize_term(neighbour)] += 3

        seeds: list[TopicSeed] = []
        for term, score in counts.most_common(limit):
            seeds.append(
                TopicSeed(
                    term=term,
                    source=self.provider_name,
                    weight=round(min(2.0, 0.5 + score * 0.2), 3),
                )
            )
        return seeds


class MemoryTopicProvider:
    provider_name = "memory"

    def __init__(self, paths: Sequence[str | Path]) -> None:
        self._paths = [Path(p).expanduser() for p in paths]

    def _iter_files(self) -> list[Path]:
        files: list[Path] = []
        for path in self._paths:
            if not path.exists():
                continue
            if path.is_file():
                files.append(path)
            elif path.is_dir():
                for candidate in sorted(path.rglob("*")):
                    if candidate.is_file() and candidate.suffix.lower() in {".md", ".txt"}:
                        files.append(candidate)
        return files

    async def get_topics(self, *, limit: int = 20) -> list[TopicSeed]:
        counts: Counter[str] = Counter()
        for file_path in self._iter_files():
            try:
                content = file_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for heading in _HEADING_RE.findall(content):
                cleaned = _normalize_term(heading.strip("`*_# "))
                if 2 <= len(cleaned) <= 60:
                    counts[cleaned] += 3
            for bold in _BOLD_RE.findall(content):
                cleaned = _normalize_term(bold)
                if 2 <= len(cleaned) <= 50:
                    counts[cleaned] += 2
            for tag in _HASHTAG_RE.findall(content):
                counts[tag.lower()] += 2

        return [
            TopicSeed(term=term, source=self.provider_name, weight=round(min(2.0, count * 0.25), 3))
            for term, count in counts.most_common(limit)
        ]


class ChatSessionTopicProvider:
    provider_name = "chat_sessions"

    def __init__(self, session_paths: Sequence[str | Path], *, min_count: int = 2) -> None:
        self._paths = [Path(p).expanduser() for p in session_paths]
        self._min_count = max(1, min_count)

    def _iter_files(self) -> list[Path]:
        files: list[Path] = []
        for path in self._paths:
            if not path.exists():
                continue
            if path.is_file():
                files.append(path)
            elif path.is_dir():
                for candidate in sorted(path.rglob("*")):
                    if candidate.is_file() and candidate.suffix.lower() in {
                        ".jsonl",
                        ".json",
                        ".md",
                        ".txt",
                    }:
                        files.append(candidate)
        return files

    def _extract_messages_text(self, path: Path) -> list[str]:
        try:
            raw = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return []
        suffix = path.suffix.lower()
        if suffix == ".jsonl":
            texts: list[str] = []
            for line in raw.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    content = obj.get("content") or obj.get("text") or obj.get("message")
                    if isinstance(content, str):
                        texts.append(content)
                    elif isinstance(content, list):
                        for part in content:
                            if isinstance(part, dict) and isinstance(part.get("text"), str):
                                texts.append(part["text"])
            return texts
        if suffix == ".json":
            try:
                data = json.loads(raw)
            except ValueError:
                return []
            texts = []
            entries = data if isinstance(data, list) else data.get("messages", [])
            if isinstance(entries, list):
                for entry in entries:
                    if isinstance(entry, dict) and isinstance(entry.get("content"), str):
                        texts.append(entry["content"])
            return texts
        return [raw]

    async def get_topics(self, *, limit: int = 20) -> list[TopicSeed]:
        counts: Counter[str] = Counter()
        for file_path in self._iter_files():
            for message in self._extract_messages_text(file_path):
                for tag in _HASHTAG_RE.findall(message):
                    counts[tag.lower()] += 2
                for ngram in _extract_ngrams(message):
                    if " " in ngram:
                        counts[ngram] += 1
        seeds: list[TopicSeed] = []
        for term, count in counts.most_common(limit * 2):
            if count < self._min_count:
                continue
            seeds.append(
                TopicSeed(
                    term=term,
                    source=self.provider_name,
                    weight=round(min(2.0, 0.4 + count * 0.15), 3),
                )
            )
            if len(seeds) >= limit:
                break
        return seeds


class DynamicTopicDiscoverer:
    provider_name = "dynamic_discovery"

    def __init__(self, *, min_frequency: int = 2) -> None:
        self._min_frequency = max(1, min_frequency)

    def discover(self, items: Sequence[SourceItem], *, limit: int = 12) -> list[TopicSeed]:
        counts: Counter[str] = Counter()
        kinds: dict[str, str] = {}
        for item in items:
            combined_text = f"{item.title} {item.text}"
            for tag in item.topics:
                clean = _normalize_term(tag).lower()
                if clean:
                    counts[clean] += 2
                    kinds.setdefault(clean, "hashtag")
            for tag in _HASHTAG_RE.findall(combined_text):
                clean = tag.lower()
                counts[clean] += 2
                kinds.setdefault(clean, "hashtag")
            urls = list(item.links) + extract_urls(combined_text)
            for repo in extract_github_repos(urls):
                counts[repo] += 3
                kinds[repo] = "github_repo"
            seen_in_item: set[str] = set()
            for ngram in _extract_ngrams(combined_text):
                if " " in ngram and ngram not in seen_in_item:
                    seen_in_item.add(ngram)
                    counts[ngram] += 1
                    kinds.setdefault(ngram, "ngram")

        seeds: list[TopicSeed] = []
        for term, freq in counts.most_common(limit * 3):
            if freq < self._min_frequency and kinds.get(term) == "ngram":
                continue
            seeds.append(
                TopicSeed(
                    term=term,
                    source=self.provider_name,
                    weight=round(min(2.0, 0.4 + freq * 0.2), 3),
                    metadata={"kind": kinds.get(term, "term"), "frequency": freq},
                )
            )
            if len(seeds) >= limit:
                break
        return seeds


class CompositeTopicProvider:
    provider_name = "composite"

    def __init__(self, providers: Sequence[TopicProvider]) -> None:
        self._providers = list(providers)

    async def get_topics(self, *, limit: int = 20) -> list[TopicSeed]:
        merged: dict[str, TopicSeed] = {}
        for provider in self._providers:
            try:
                seeds = await provider.get_topics(limit=limit)
            except Exception:
                continue
            for seed in seeds:
                key = seed.term.lower().strip()
                if not key:
                    continue
                if key in merged:
                    existing = merged[key]
                    merged[key] = TopicSeed(
                        term=existing.term,
                        source=existing.source,
                        weight=round(existing.weight + seed.weight, 3),
                        metadata={**existing.metadata, **seed.metadata},
                    )
                else:
                    merged[key] = seed
        ranked = sorted(merged.values(), key=lambda s: s.weight, reverse=True)
        return ranked[:limit]
