"""Depth exploration pattern: thread/comment mining and linked repo/article leads."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

from graze.patterns.base import PatternResult, TopicSeed
from graze.sources.base import (
    SourceAdapter,
    SourceItem,
    extract_github_repos,
    extract_urls,
    normalize_url_domain,
)


class DepthPattern:
    pattern_name = "depth"

    def __init__(
        self,
        *,
        min_score: float = 0.5,
        max_threads: int = 10,
    ) -> None:
        self._min_score = min_score
        self._max_threads = max(1, max_threads)

    async def run(
        self,
        adapter: SourceAdapter,
        *,
        topics: Sequence[TopicSeed] = (),
        seed_items: Sequence[SourceItem] = (),
        max_items: int = 50,
        max_depth: int = 2,
    ) -> PatternResult:
        candidates = sorted(
            [item for item in seed_items if item.score >= self._min_score],
            key=lambda item: item.score,
            reverse=True,
        )[: self._max_threads]

        collected: list[SourceItem] = []
        seen_ids: set[str] = {item.item_id for item in seed_items}
        leads_followed: list[str] = []
        seen_leads: set[str] = set()
        threads_opened = 0

        def _extract_leads_from_item(parent: SourceItem) -> None:
            urls = list(parent.links)
            for found in extract_urls(parent.text):
                if found not in urls:
                    urls.append(found)
            github_repos = extract_github_repos(urls)
            github_set = {f"https://github.com/{slug}" for slug in github_repos}

            for slug in github_repos:
                repo_url = f"https://github.com/{slug}"
                if repo_url in seen_leads or len(collected) >= max_items:
                    continue
                seen_leads.add(repo_url)
                leads_followed.append(repo_url)
                lead_id = hashlib.sha256(repo_url.encode("utf-8")).hexdigest()[:16]
                lead_item = SourceItem(
                    source="github",
                    external_id=lead_id,
                    url=repo_url,
                    title=slug,
                    text=f"Linked GitHub repository {slug} discovered from {parent.item_id}",
                    author=slug.split("/")[0],
                    author_handle=slug.split("/")[0],
                    score=parent.score,
                    topics=list(parent.topics),
                    links=[repo_url],
                    parent_id=parent.external_id,
                    item_type="lead_repo",
                    profile_id=parent.profile_id,
                    pattern=self.pattern_name,
                    metadata={
                        "lead_kind": "github_repo",
                        "repo_slug": slug,
                        "lead_source_item_id": parent.item_id,
                    },
                )
                if lead_item.item_id not in seen_ids:
                    seen_ids.add(lead_item.item_id)
                    collected.append(lead_item)

            for url in urls:
                if url in seen_leads or url in github_set or len(collected) >= max_items:
                    continue
                domain = normalize_url_domain(url)
                if domain in {"x.com", "twitter.com", "t.co", "news.ycombinator.com", "reddit.com"}:
                    continue
                seen_leads.add(url)
                leads_followed.append(url)
                lead_id = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
                lead_item = SourceItem(
                    source="web",
                    external_id=lead_id,
                    url=url,
                    title=f"Linked article ({domain})" if domain else url,
                    text=f"Linked web article discovered from {parent.item_id}",
                    score=round(parent.score * 0.9, 4),
                    topics=list(parent.topics),
                    links=[url],
                    parent_id=parent.external_id,
                    item_type="lead_article",
                    profile_id=parent.profile_id,
                    pattern=self.pattern_name,
                    metadata={
                        "lead_kind": "article",
                        "domain": domain,
                        "lead_source_item_id": parent.item_id,
                    },
                )
                if lead_item.item_id not in seen_ids:
                    seen_ids.add(lead_item.item_id)
                    collected.append(lead_item)

        for candidate in candidates:
            if len(collected) >= max_items:
                break
            _extract_leads_from_item(candidate)
            if max_depth <= 0 or len(collected) >= max_items:
                continue
            threads_opened += 1
            thread_items = await adapter.fetch_thread(
                candidate.external_id, limit=max(5, max_items - len(collected))
            )
            for reply in thread_items:
                if reply.item_id not in seen_ids:
                    seen_ids.add(reply.item_id)
                    if not reply.parent_id and reply.external_id != candidate.external_id:
                        reply.parent_id = candidate.external_id
                    if not reply.pattern:
                        reply.pattern = self.pattern_name
                    collected.append(reply)
                if max_depth >= 2:
                    _extract_leads_from_item(reply)
                if len(collected) >= max_items:
                    break

        return PatternResult(
            pattern_name=self.pattern_name,
            items=collected[:max_items],
            leads_followed=leads_followed,
            stats={
                "source": adapter.source_name,
                "threads_opened": threads_opened,
                "leads_followed": len(leads_followed),
                "items_collected": len(collected[:max_items]),
            },
        )
