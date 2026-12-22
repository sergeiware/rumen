"""User-authorized, budget-gated X/Twitter follow and bookmark action executor."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from graze.actions.base import (
    ActionOutcome,
    ActionRequest,
    ActionStoreProtocol,
    InMemoryActionStore,
)

ActionCallback = Callable[[ActionRequest], Awaitable[None]]


class TwitterActionExecutor:
    action_type = "twitter"

    def __init__(
        self,
        *,
        store: ActionStoreProtocol | None = None,
        dry_run: bool = True,
        allow_follow: bool = False,
        allow_bookmark: bool = False,
        daily_follow_budget: int = 15,
        daily_bookmark_budget: int = 40,
        min_score_to_follow: float = 0.0,
        min_score_to_bookmark: float = 0.0,
        perform_follow: ActionCallback | None = None,
        perform_bookmark: ActionCallback | None = None,
        driver: Any | None = None,
    ) -> None:
        self._store = store if store is not None else InMemoryActionStore()
        self._dry_run = dry_run
        self._allow_follow = allow_follow
        self._allow_bookmark = allow_bookmark
        self._daily_follow_budget = max(0, daily_follow_budget)
        self._daily_bookmark_budget = max(0, daily_bookmark_budget)
        self._min_score_to_follow = min_score_to_follow
        self._min_score_to_bookmark = min_score_to_bookmark
        self._perform_follow = perform_follow
        self._perform_bookmark = perform_bookmark
        self._driver = driver

    def _is_enabled(self, action_type: str) -> bool:
        if action_type == "follow":
            return self._allow_follow
        if action_type == "bookmark":
            return self._allow_bookmark
        return False

    def _budget_for(self, action_type: str) -> int:
        if action_type == "follow":
            return self._daily_follow_budget
        if action_type == "bookmark":
            return self._daily_bookmark_budget
        return 0

    def _min_score_for(self, action_type: str) -> float:
        if action_type == "follow":
            return self._min_score_to_follow
        if action_type == "bookmark":
            return self._min_score_to_bookmark
        return 0.0

    async def execute(self, request: ActionRequest) -> ActionOutcome:
        action_type = request.action_type
        if action_type not in {"follow", "bookmark"}:
            outcome = ActionOutcome(
                action_type=action_type,
                target_id=request.target_id,
                status="failed",
                dry_run=self._dry_run,
                reason=f"unsupported action type: {action_type}",
                profile_id=request.profile_id,
            )
            self._store.record_action(outcome)
            return outcome

        if not self._is_enabled(action_type):
            outcome = ActionOutcome(
                action_type=action_type,
                target_id=request.target_id,
                status="skipped_disabled",
                dry_run=self._dry_run,
                reason=f"{action_type} action is disabled by config",
                profile_id=request.profile_id,
            )
            self._store.record_action(outcome)
            return outcome

        min_score = self._min_score_for(action_type)
        if request.score < min_score:
            outcome = ActionOutcome(
                action_type=action_type,
                target_id=request.target_id,
                status="skipped_threshold",
                dry_run=self._dry_run,
                reason=f"score {request.score:.3f} below threshold {min_score:.3f}",
                profile_id=request.profile_id,
            )
            self._store.record_action(outcome)
            return outcome

        if self._store.has_action(action_type, request.target_id, request.profile_id):
            outcome = ActionOutcome(
                action_type=action_type,
                target_id=request.target_id,
                status="skipped_duplicate",
                dry_run=self._dry_run,
                reason="target already recorded",
                profile_id=request.profile_id,
            )
            self._store.record_action(outcome)
            return outcome

        since = datetime.now(UTC) - timedelta(hours=24)
        used = self._store.count_actions_since(action_type, since, request.profile_id)
        budget = self._budget_for(action_type)
        if used >= budget:
            outcome = ActionOutcome(
                action_type=action_type,
                target_id=request.target_id,
                status="skipped_budget",
                dry_run=self._dry_run,
                reason=f"rolling 24h budget exhausted ({used}/{budget})",
                profile_id=request.profile_id,
            )
            self._store.record_action(outcome)
            return outcome

        if self._dry_run:
            outcome = ActionOutcome(
                action_type=action_type,
                target_id=request.target_id,
                status="dry_run",
                dry_run=True,
                reason="planned action recorded in dry-run mode",
                profile_id=request.profile_id,
                metadata=dict(request.metadata),
            )
            self._store.record_action(outcome)
            return outcome

        try:
            await self._dispatch_live(request)
        except Exception as exc:
            outcome = ActionOutcome(
                action_type=action_type,
                target_id=request.target_id,
                status="failed",
                dry_run=False,
                reason=str(exc),
                profile_id=request.profile_id,
            )
            self._store.record_action(outcome)
            return outcome

        outcome = ActionOutcome(
            action_type=action_type,
            target_id=request.target_id,
            status="executed",
            dry_run=False,
            reason="ok",
            profile_id=request.profile_id,
            metadata=dict(request.metadata),
        )
        self._store.record_action(outcome)
        return outcome

    async def _dispatch_live(self, request: ActionRequest) -> None:
        if request.action_type == "follow":
            if self._perform_follow is not None:
                await self._perform_follow(request)
                return
            if self._driver is not None and hasattr(self._driver, "follow_account"):
                await self._driver.follow_account(request.target_id)
                return
            raise RuntimeError("no live follow handler configured")

        if request.action_type == "bookmark":
            if self._perform_bookmark is not None:
                await self._perform_bookmark(request)
                return
            if self._driver is not None and hasattr(self._driver, "bookmark_tweet"):
                await self._driver.bookmark_tweet(request.target_id)
                return
            raise RuntimeError("no live bookmark handler configured")

    async def follow(
        self,
        handle: str,
        *,
        profile_id: str = "",
        score: float = 1.0,
    ) -> ActionOutcome:
        clean = handle.lstrip("@").strip()
        return await self.execute(
            ActionRequest(
                action_type="follow",
                target_id=clean,
                target_url=f"https://x.com/{clean}",
                profile_id=profile_id,
                score=score,
            )
        )

    async def bookmark(
        self,
        tweet_id: str,
        *,
        url: str = "",
        title: str = "",
        profile_id: str = "",
        score: float = 1.0,
    ) -> ActionOutcome:
        return await self.execute(
            ActionRequest(
                action_type="bookmark",
                target_id=str(tweet_id).strip(),
                target_url=url or f"https://x.com/i/status/{tweet_id}",
                title=title,
                profile_id=profile_id,
                score=score,
            )
        )
