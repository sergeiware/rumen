"""Hard-cap and rolling-novelty convergence controller."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from graze.config import ConvergenceConfig


@dataclass(frozen=True)
class ConvergenceDecision:
    """Snapshot of whether an exploration pattern should stop and why."""

    should_stop: bool
    reason: str = ""
    rolling_novelty_rate: float = 1.0
    consecutive_seen: int = 0
    total_items: int = 0
    steps: int = 0
    elapsed_seconds: float = 0.0


class ConvergenceController:
    """Evaluates hard caps and soft novelty/watermark signals to stop exploration cleanly."""

    def __init__(
        self,
        config: ConvergenceConfig,
        *,
        max_duration_seconds: float,
        max_items: int,
        max_steps: int | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config
        self._max_duration_seconds = max_duration_seconds
        self._max_items = max_items
        self._max_steps = max_steps
        self._clock = clock
        self._started_at = clock()
        self._total_items = 0
        self._total_new = 0
        self._steps = 0
        self._consecutive_seen = 0
        self._batch_novelty: deque[float] = deque(maxlen=config.novelty_window)

    @property
    def rolling_novelty_rate(self) -> float:
        """Return the mean novelty rate across the active rolling window."""
        if not self._batch_novelty:
            return 1.0
        return sum(self._batch_novelty) / len(self._batch_novelty)

    def check(self, *, current_depth: int = 0) -> ConvergenceDecision:
        """Evaluate current hard-cap and soft-convergence state without advancing counters."""
        elapsed = max(0.0, self._clock() - self._started_at)
        novelty = self.rolling_novelty_rate

        reason = ""
        if elapsed >= self._max_duration_seconds:
            reason = "max_duration_reached"
        elif self._total_items >= self._max_items:
            reason = "max_items_reached"
        elif self._max_steps is not None and self._steps >= self._max_steps:
            reason = "max_steps_reached"
        elif current_depth > self._config.max_depth:
            reason = "max_depth_reached"
        elif self._consecutive_seen >= self._config.max_consecutive_seen:
            reason = "max_consecutive_seen_reached"
        elif (
            len(self._batch_novelty) >= self._config.novelty_window
            and novelty < self._config.min_novelty_rate
        ):
            reason = "novelty_rate_below_threshold"

        return ConvergenceDecision(
            should_stop=bool(reason),
            reason=reason,
            rolling_novelty_rate=novelty,
            consecutive_seen=self._consecutive_seen,
            total_items=self._total_items,
            steps=self._steps,
            elapsed_seconds=elapsed,
        )

    def record_batch(
        self,
        batch_total: int,
        batch_new: int,
        *,
        current_depth: int = 0,
    ) -> ConvergenceDecision:
        """Record a fetched batch of items and return the updated convergence decision."""
        if batch_total < 0 or batch_new < 0 or batch_new > batch_total:
            raise ValueError("batch_new must satisfy 0 <= batch_new <= batch_total")

        self._steps += 1
        self._total_items += batch_total
        self._total_new += batch_new

        if batch_total > 0:
            if batch_new == 0:
                self._consecutive_seen += batch_total
            else:
                self._consecutive_seen = 0
            self._batch_novelty.append(batch_new / batch_total)

        return self.check(current_depth=current_depth)

    def record_item(self, *, is_new: bool, current_depth: int = 0) -> ConvergenceDecision:
        """Record a single item observation without changing the batch step count."""
        self._total_items += 1
        if is_new:
            self._total_new += 1
            self._consecutive_seen = 0
        else:
            self._consecutive_seen += 1
        return self.check(current_depth=current_depth)
