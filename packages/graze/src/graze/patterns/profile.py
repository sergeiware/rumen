"""Profile exploration pattern: mine high-signal authors, following lists, and employer cues."""

from __future__ import annotations

from collections.abc import Sequence

from graze.patterns.base import PatternResult, TopicSeed
from graze.sources.base import ProfileSummary, SourceAdapter, SourceItem


class ProfilePattern:
    pattern_name = "profile"

    def __init__(
        self,
        *,
        min_author_score: float = 0.5,
        max_profiles: int = 8,
        seed_handles: Sequence[str] = (),
    ) -> None:
        self._min_author_score = min_author_score
        self._max_profiles = max(1, max_profiles)
        self._seed_handles = [h.lstrip("@").strip() for h in seed_handles if h and h.strip()]

    async def run(
        self,
        adapter: SourceAdapter,
        *,
        topics: Sequence[TopicSeed] = (),
        seed_items: Sequence[SourceItem] = (),
        max_items: int = 40,
        max_depth: int = 1,
    ) -> PatternResult:
        ranked_handles: list[str] = list(self._seed_handles)
        seen_handles: set[str] = {h.lower() for h in ranked_handles}

        high_signal = sorted(
            [item for item in seed_items if item.score >= self._min_author_score],
            key=lambda item: item.score,
            reverse=True,
        )
        for item in high_signal:
            handle = (item.author_handle or item.author).lstrip("@").strip()
            if handle and handle.lower() not in seen_handles:
                seen_handles.add(handle.lower())
                ranked_handles.append(handle)

        profiles: list[ProfileSummary] = []
        collected: list[SourceItem] = []
        seen_ids: set[str] = {item.item_id for item in seed_items}
        discovered_accounts: list[str] = []
        employer_cues: list[str] = []

        per_profile_limit = max(
            3, max_items // max(1, min(len(ranked_handles), self._max_profiles))
        )
        for handle in ranked_handles[: self._max_profiles]:
            if len(collected) >= max_items:
                break
            profile = await adapter.fetch_profile(handle, limit=per_profile_limit)
            profiles.append(profile)
            for cue in profile.employer_cues:
                if cue not in employer_cues:
                    employer_cues.append(cue)
            for followed in profile.following_handles:
                clean = followed.lstrip("@").strip()
                if clean and clean.lower() not in seen_handles:
                    discovered_accounts.append(clean)
            for item in profile.recent_items:
                if item.item_id in seen_ids:
                    continue
                seen_ids.add(item.item_id)
                if not item.pattern:
                    item.pattern = self.pattern_name
                collected.append(item)
                if len(collected) >= max_items:
                    break

        return PatternResult(
            pattern_name=self.pattern_name,
            items=collected[:max_items],
            profiles=profiles,
            leads_followed=discovered_accounts,
            stats={
                "source": adapter.source_name,
                "profiles_inspected": len(profiles),
                "discovered_accounts": len(discovered_accounts),
                "employer_cues": employer_cues,
                "items_collected": len(collected[:max_items]),
            },
        )
