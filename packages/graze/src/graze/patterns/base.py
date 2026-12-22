"""Protocols and shared result types for graze exploration patterns and topic providers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from graze.sources.base import ProfileSummary, SourceAdapter, SourceItem


@dataclass(frozen=True)
class TopicSeed:
    term: str
    source: str
    weight: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)


class TopicProvider(Protocol):
    provider_name: str

    async def get_topics(self, *, limit: int = 20) -> list[TopicSeed]: ...


@dataclass
class PatternResult:
    pattern_name: str
    items: list[SourceItem] = field(default_factory=list)
    discovered_topics: list[TopicSeed] = field(default_factory=list)
    profiles: list[ProfileSummary] = field(default_factory=list)
    leads_followed: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)


class ExplorationPattern(Protocol):
    pattern_name: str

    async def run(
        self,
        adapter: SourceAdapter,
        *,
        topics: Sequence[TopicSeed] = (),
        seed_items: Sequence[SourceItem] = (),
        max_items: int = 50,
        max_depth: int = 1,
    ) -> PatternResult: ...
