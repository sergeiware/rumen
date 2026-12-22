"""Bounded retry for public source reads.

One transient 5xx, rate limit or dropped connection used to fail a whole scheduled run
for the source that hit it. Every HTTP adapter that reads a public source goes through
``read_public_text`` so a short blip is absorbed here and a real, persistent failure
still surfaces as the adapter's own error after a bounded number of attempts.
"""

from __future__ import annotations

import time
import urllib.error
import urllib.request
from collections.abc import Callable

from rumen.net_safety import UnsafeTarget, open_public_request

RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})
DEFAULT_ATTEMPTS = 3
DEFAULT_BASE_DELAY = 2.0
DEFAULT_MAX_DELAY = 30.0


def _delay(exc: BaseException, attempt: int, base_delay: float, max_delay: float) -> float:
    if isinstance(exc, urllib.error.HTTPError):
        retry_after = exc.headers.get("Retry-After") if exc.headers else None
        if retry_after:
            try:
                return max(0.0, min(max_delay, float(retry_after)))
            except ValueError:
                pass
    return min(max_delay, base_delay * (2 ** (attempt - 1)))


def read_public_text(
    request: str | urllib.request.Request,
    *,
    timeout: float = 30,
    attempts: int = DEFAULT_ATTEMPTS,
    base_delay: float = DEFAULT_BASE_DELAY,
    max_delay: float = DEFAULT_MAX_DELAY,
    opener=open_public_request,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """Read a public URL as text, retrying transient failures a bounded number of times.

    Retried: HTTP 429/5xx (honouring a capped ``Retry-After``) and network errors.
    Raised at once: other HTTP errors and ``UnsafeTarget``.
    """
    for attempt in range(1, attempts + 1):
        try:
            with opener(request, timeout=timeout) as response:
                return response.read().decode("utf-8")
        except UnsafeTarget:
            raise
        except urllib.error.HTTPError as exc:
            if exc.code not in RETRYABLE_STATUSES or attempt == attempts:
                raise
            sleep(_delay(exc, attempt, base_delay, max_delay))
        except OSError as exc:
            if attempt == attempts:
                raise
            sleep(_delay(exc, attempt, base_delay, max_delay))
    raise AssertionError("unreachable: attempts must be at least 1")
