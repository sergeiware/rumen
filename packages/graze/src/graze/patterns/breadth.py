"""Breadth exploration pattern: feeds, trending sweeps, and topic searches."""

from __future__ import annotations

from collections.abc import Sequence

from graze.patterns.base import PatternResult, TopicSeed
from graze.patterns.topics import DynamicTopicDiscoverer
from graze.sources.base import SourceAdapter, SourceItem


class BreadthPattern:
    pattern_name = "breadth"

    def __init__(
        self,
        *,
        trending_queries: Sequence[str] = (),
        include_feed: bool = True,
        discover_topics: bool = True,
    ) -> None:
        self._trending_queries = [q.strip() for q in trending_queries if q and q.strip()]
        self._include_feed = include_feed
        self._discover_topics = discover_topics
        self._discoverer = DynamicTopicDiscoverer()

    async def run(
        self,
        adapter: SourceAdapter,
        *,
        topics: Sequence[TopicSeed] = (),
        seed_items: Sequence[SourceItem] = (),
        max_items: int = 50,
        max_depth: int = 1,
    ) -> PatternResult:
        collected: list[SourceItem] = []
        seen_ids: set[str] = set()
        queries_run: list[str] = []

        def _append_items(batch: Sequence[SourceItem]) -> bool:
            for item in batch:
                key = item.item_id
                if key in seen_ids:
                    continue
                seen_ids.add(key)
                if not item.pattern:
                    item.pattern = self.pattern_name
                collected.append(item)
                if len(collected) >= max_items:
                    return True
            return False

        if self._include_feed and len(collected) < max_items:
            feed_batch = await adapter.fetch_feed(limit=max_items)
            _append_items(feed_batch)

        all_queries: list[str] = list(self._trending_queries)
        for seed in topics:
            term = seed.term.strip()
            if term and term not in all_queries:
                all_queries.append(term)

        per_query_limit = max(5, max_items // max(1, len(all_queries)))
        for query in all_queries:
            if len(collected) >= max_items:
                break
            queries_run.append(query)
            batch = await adapter.search(query, limit=per_query_limit)
            if _append_items(batch):
                break

        discovered = (
            self._discoverer.discover(collected) if self._discover_topics and collected else []
        )

        return PatternResult(
            pattern_name=self.pattern_name,
            items=collected,
            discovered_topics=discovered,
            stats={
                "source": adapter.source_name,
                "queries_run": len(queries_run),
                "items_collected": len(collected),
                "discovered_topics": len(discovered),
            },
        )
