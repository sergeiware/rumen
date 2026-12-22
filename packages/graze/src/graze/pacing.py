"""Human-like pacing, rolling 24h budgets, and fail-closed circuit breaker."""

from __future__ import annotations

import asyncio
import math
import random
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone
from typing import Literal

from graze.config import PacingConfig
from graze.models import ChallengeSignal, CircuitState, utc_now
from graze.store import GrazeStore

HARD_STOP_ERROR_CODES: frozenset[int] = frozenset({326, 226})
HARD_STOP_URL_MARKERS: tuple[str, ...] = (
    "/account/access",
    "/i/flow/consent",
    "/cdn-cgi/challenge-platform",
)
HARD_STOP_BODY_MARKERS: tuple[str, ...] = (
    "arkose",
    "funcaptcha",
    "cloudflare",
    "cf-challenge",
    "turnstile",
    "verify you are human",
)


class CircuitOpenError(RuntimeError):
    """Raised when a profile's circuit breaker is OPEN and must halt immediately."""


class BudgetExhaustedError(RuntimeError):
    """Raised when a profile has exhausted its rolling 24-hour budget."""


class CircuitBreaker:
    """Fail-closed per-profile circuit breaker that never bypasses CAPTCHAs or locks."""

    def __init__(
        self,
        *,
        store: GrazeStore | None = None,
        soft_throttle_remaining_ratio: float = 0.15,
        default_throttle_seconds: float = 60.0,
        throttle_jitter_range_s: tuple[float, float] = (5.0, 15.0),
        rng: random.Random | None = None,
    ) -> None:
        self._store = store
        self._soft_throttle_remaining_ratio = soft_throttle_remaining_ratio
        self._default_throttle_seconds = default_throttle_seconds
        self._throttle_jitter_range_s = throttle_jitter_range_s
        self._rng = rng or random.Random()
        self._states: dict[str, CircuitState] = {}

    def get_state(self, profile_id: str) -> CircuitState:
        """Return the current CircuitState for a profile, loading from store if available."""
        if profile_id in self._states:
            return self._states[profile_id]
        if self._store is not None:
            stored = self._store.get_circuit_state(profile_id)
            if stored is not None:
                self._states[profile_id] = stored
                return stored
        fresh = CircuitState(profile_id=profile_id)
        self._states[profile_id] = fresh
        return fresh

    def _save_state(self, state: CircuitState) -> CircuitState:
        self._states[state.profile_id] = state
        if self._store is not None:
            self._store.save_circuit_state(state)
        return state

    def evaluate_signal(
        self,
        signal: ChallengeSignal,
        *,
        now: datetime | None = None,
    ) -> CircuitState:
        """Inspect an HTTP/page signal and transition the profile state fail-closed."""
        current = now or utc_now()
        profile_id = signal.profile_id or "default"
        prior = self.get_state(profile_id)

        hard_reason = self._detect_hard_stop(signal)
        if hard_reason:
            opened = CircuitState(
                profile_id=profile_id,
                state="OPEN",
                reason=hard_reason,
                opened_at=current,
                resume_after=None,
                consecutive_failures=prior.consecutive_failures + 1,
                updated_at=current,
            )
            return self._save_state(opened)

        if prior.state == "OPEN":
            return prior

        throttle_result = self._detect_soft_throttle(signal, current)
        if throttle_result is not None:
            reason, resume_after = throttle_result
            throttled = CircuitState(
                profile_id=profile_id,
                state="THROTTLED",
                reason=reason,
                opened_at=prior.opened_at,
                resume_after=resume_after,
                consecutive_failures=prior.consecutive_failures + 1,
                updated_at=current,
            )
            return self._save_state(throttled)

        if prior.state == "THROTTLED" and prior.resume_after and current < prior.resume_after:
            return prior

        closed = CircuitState(
            profile_id=profile_id,
            state="CLOSED",
            reason="",
            opened_at=None,
            resume_after=None,
            consecutive_failures=0,
            updated_at=current,
        )
        return self._save_state(closed)

    def can_proceed(
        self,
        profile_id: str,
        *,
        now: datetime | None = None,
    ) -> tuple[bool, str]:
        """Check whether a profile is allowed to perform an action right now."""
        current = now or utc_now()
        state = self.get_state(profile_id)
        if state.state == "OPEN":
            return False, state.reason or "circuit_open"
        if state.state == "THROTTLED":
            if state.resume_after is not None and current < state.resume_after:
                return False, state.reason or "rate_limit_throttled"
            self._save_state(
                CircuitState(
                    profile_id=profile_id,
                    state="CLOSED",
                    reason="",
                    opened_at=None,
                    resume_after=None,
                    consecutive_failures=0,
                    updated_at=current,
                )
            )
        return True, ""

    def reset(self, profile_id: str, *, now: datetime | None = None) -> CircuitState:
        """Explicitly reset a profile circuit breaker back to CLOSED after operator remediation."""
        current = now or utc_now()
        return self._save_state(
            CircuitState(
                profile_id=profile_id,
                state="CLOSED",
                reason="",
                opened_at=None,
                resume_after=None,
                consecutive_failures=0,
                updated_at=current,
            )
        )

    @staticmethod
    def _detect_hard_stop(signal: ChallengeSignal) -> str:
        url_lower = signal.url.lower()
        body_lower = signal.body_snippet.lower()
        if signal.status_code == 401:
            return "http_401_expired_auth"
        matched_codes = sorted(HARD_STOP_ERROR_CODES.intersection(signal.error_codes))
        if matched_codes:
            return f"platform_error_codes_{'_'.join(str(code) for code in matched_codes)}"
        for marker in HARD_STOP_URL_MARKERS:
            if marker in url_lower:
                return f"challenge_url:{marker}"
        for marker in HARD_STOP_BODY_MARKERS:
            if marker in url_lower or marker in body_lower:
                return f"challenge_interstitial:{marker}"
        return ""

    def _detect_soft_throttle(
        self,
        signal: ChallengeSignal,
        now: datetime,
    ) -> tuple[str, datetime] | None:
        headers = {k.lower(): v for k, v in signal.headers.items()}
        jitter_s = self._rng.uniform(*self._throttle_jitter_range_s)

        if signal.status_code == 429:
            resume_after = self._compute_resume_after(headers, now, jitter_s)
            return "http_429_rate_limited", resume_after

        remaining_raw = headers.get("x-rate-limit-remaining")
        if remaining_raw is None:
            return None
        try:
            remaining = int(remaining_raw)
        except ValueError:
            return None

        limit_raw = headers.get("x-rate-limit-limit")
        if limit_raw is not None:
            try:
                limit = int(limit_raw)
            except ValueError:
                limit = 0
        else:
            limit = 0

        should_throttle = False
        if limit > 0:
            should_throttle = (remaining / limit) <= self._soft_throttle_remaining_ratio
        else:
            should_throttle = remaining <= 1

        if not should_throttle:
            return None

        resume_after = self._compute_resume_after(headers, now, jitter_s)
        return f"rate_limit_remaining_low:{remaining}", resume_after

    def _compute_resume_after(
        self,
        headers: dict[str, str],
        now: datetime,
        jitter_s: float,
    ) -> datetime:
        reset_raw = headers.get("x-rate-limit-reset")
        if reset_raw is not None:
            try:
                reset_ts = float(reset_raw)
                reset_dt = datetime.fromtimestamp(reset_ts, tz=timezone.utc)
                if reset_dt > now:
                    return reset_dt + timedelta(seconds=jitter_s)
            except (ValueError, OSError):
                pass
        retry_after_raw = headers.get("retry-after")
        if retry_after_raw is not None:
            try:
                retry_seconds = max(0.0, float(retry_after_raw))
                return now + timedelta(seconds=retry_seconds + jitter_s)
            except ValueError:
                pass
        return now + timedelta(seconds=self._default_throttle_seconds + jitter_s)


class PacingController:
    """Applies log-normal jitter, periodic reading pauses, and rolling 24h budgets."""

    def __init__(
        self,
        config: PacingConfig,
        *,
        store: GrazeStore | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        rng: random.Random | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._config = config
        self._store = store
        self._rng = rng or random.Random()
        self._sleep_fn = sleep_fn
        self._circuit_breaker = circuit_breaker or CircuitBreaker(
            store=store,
            soft_throttle_remaining_ratio=config.soft_throttle_remaining_ratio,
            rng=self._rng,
        )
        self._action_counter = 0
        self._in_memory_usage: dict[tuple[str, str], list[tuple[datetime, int]]] = {}

    @property
    def circuit_breaker(self) -> CircuitBreaker:
        """Return the underlying fail-closed CircuitBreaker."""
        return self._circuit_breaker

    def next_delay(self, kind: Literal["read", "write"] = "read") -> float:
        """Compute the next randomized delay including periodic reading pauses."""
        mean_s = (
            self._config.read_delay_mean_s if kind == "read" else self._config.write_delay_mean_s
        )
        sigma = self._config.read_delay_sigma if kind == "read" else self._config.write_delay_sigma
        if mean_s <= 0.0:
            base_delay = 0.0
        elif sigma <= 0.0:
            base_delay = mean_s
        else:
            mu = math.log(mean_s) - 0.5 * (sigma**2)
            base_delay = self._rng.lognormvariate(mu, sigma)

        self._action_counter += 1
        pause = 0.0
        if (
            self._config.pause_every_n > 0
            and self._action_counter % self._config.pause_every_n == 0
        ):
            pause = self._rng.uniform(*self._config.pause_range_s)
        return base_delay + pause

    def budget_limit(self, bucket: Literal["read", "follow", "bookmark"]) -> int:
        """Return the configured 24-hour budget cap for a bucket."""
        if bucket == "read":
            return self._config.daily_read_budget
        if bucket == "follow":
            return self._config.daily_follow_budget
        return self._config.daily_bookmark_budget

    def used_budget_24h(
        self,
        profile_id: str,
        bucket: Literal["read", "follow", "bookmark"],
        *,
        now: datetime | None = None,
    ) -> int:
        """Return rolling 24-hour usage for a profile and bucket."""
        current = now or utc_now()
        if self._store is not None:
            return self._store.get_budget_usage_24h(profile_id, bucket, now=current)
        cutoff = current - timedelta(hours=24)
        entries = self._in_memory_usage.get((profile_id, bucket), [])
        return sum(amount for ts, amount in entries if ts >= cutoff)

    def remaining_budget(
        self,
        profile_id: str,
        bucket: Literal["read", "follow", "bookmark"],
        *,
        now: datetime | None = None,
    ) -> int:
        """Return remaining 24-hour capacity for a profile and bucket."""
        used = self.used_budget_24h(profile_id, bucket, now=now)
        return max(0, self.budget_limit(bucket) - used)

    def consume_budget(
        self,
        profile_id: str,
        bucket: Literal["read", "follow", "bookmark"],
        *,
        amount: int = 1,
        now: datetime | None = None,
    ) -> bool:
        """Atomically check and consume rolling 24-hour budget if available."""
        current = now or utc_now()
        if self.remaining_budget(profile_id, bucket, now=current) < amount:
            return False
        if self._store is not None:
            self._store.record_budget_usage(profile_id, bucket, amount, recorded_at=current)
        else:
            self._in_memory_usage.setdefault((profile_id, bucket), []).append((current, amount))
        return True

    async def wait_before_action(
        self,
        profile_id: str,
        bucket: Literal["read", "follow", "bookmark"] = "read",
        *,
        now: datetime | None = None,
    ) -> float:
        """Enforce circuit breaker, rolling budget, throttle backoff, and pacing delay."""
        current = now or utc_now()
        state = self._circuit_breaker.get_state(profile_id)
        if state.state == "OPEN":
            raise CircuitOpenError(f"Profile {profile_id} circuit is OPEN: {state.reason}")

        total_wait = 0.0
        if state.state == "THROTTLED" and state.resume_after is not None:
            remaining_wait = (state.resume_after - current).total_seconds()
            if remaining_wait > 0.0:
                await self._sleep_fn(remaining_wait)
                total_wait += remaining_wait
            current = max(current, state.resume_after)
            self._circuit_breaker.can_proceed(profile_id, now=current)

        if not self.consume_budget(profile_id, bucket, amount=1, now=current):
            raise BudgetExhaustedError(
                f"Profile {profile_id} exhausted 24h {bucket} budget ({self.budget_limit(bucket)})"
            )

        delay_kind: Literal["read", "write"] = "read" if bucket == "read" else "write"
        delay_s = self.next_delay(delay_kind)
        if delay_s > 0.0:
            await self._sleep_fn(delay_s)
            total_wait += delay_s
        return total_wait
