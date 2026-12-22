"""Bounded retry for public source reads."""

from __future__ import annotations

import io
import urllib.error
from contextlib import contextmanager

import pytest

from rumen.adapters import github_releases, github_stars, hacker_news, hf_daily_papers, npm_registry
from rumen.adapters.http_retry import read_public_text


class _Response:
    def __init__(self, body: str) -> None:
        self._body = body.encode("utf-8")

    def read(self) -> bytes:
        return self._body


def _http_error(code: int, retry_after: str | None = None) -> urllib.error.HTTPError:
    headers = {"Retry-After": retry_after} if retry_after else {}
    return urllib.error.HTTPError("https://example.test", code, "x", headers, io.BytesIO(b""))  # type: ignore[arg-type]


def _scripted_opener(outcomes: list[object]):
    calls: list[object] = []

    @contextmanager
    def opener(request, *, timeout):
        calls.append(request)
        outcome = outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        yield _Response(outcome)

    return opener, calls


def test_given_a_transient_5xx_when_the_next_attempt_succeeds_then_the_body_is_returned() -> None:
    opener, calls = _scripted_opener([_http_error(503), "ok"])
    sleeps: list[float] = []

    body = read_public_text("https://example.test", opener=opener, sleep=sleeps.append)

    assert body == "ok"
    assert len(calls) == 2
    assert len(sleeps) == 1


def test_given_a_connection_reset_when_the_next_attempt_succeeds_then_the_body_is_returned() -> (
    None
):
    opener, calls = _scripted_opener([ConnectionResetError("reset"), TimeoutError("slow"), "ok"])

    body = read_public_text("https://example.test", opener=opener, sleep=lambda _s: None)

    assert body == "ok"
    assert len(calls) == 3


def test_given_a_rate_limit_with_retry_after_when_retrying_then_the_header_sets_the_delay() -> None:
    opener, _ = _scripted_opener([_http_error(429, "7"), "ok"])
    sleeps: list[float] = []

    read_public_text("https://example.test", opener=opener, sleep=sleeps.append)

    assert sleeps == [7.0]


def test_given_an_enormous_retry_after_when_retrying_then_the_delay_is_capped() -> None:
    opener, _ = _scripted_opener([_http_error(429, "86400"), "ok"])
    sleeps: list[float] = []

    read_public_text("https://example.test", opener=opener, sleep=sleeps.append, max_delay=30.0)

    assert sleeps == [30.0]


@pytest.mark.parametrize("code", [400, 401, 403, 404])
def test_given_a_client_error_when_reading_then_it_raises_at_once_without_retrying(
    code: int,
) -> None:
    opener, calls = _scripted_opener([_http_error(code), "never"])

    with pytest.raises(urllib.error.HTTPError) as caught:
        read_public_text("https://example.test", opener=opener, sleep=lambda _s: None)

    assert caught.value.code == code
    assert len(calls) == 1


def test_given_persistent_failure_when_attempts_run_out_then_the_last_error_is_raised() -> None:
    opener, calls = _scripted_opener([_http_error(502), _http_error(502), _http_error(503)])

    with pytest.raises(urllib.error.HTTPError) as caught:
        read_public_text("https://example.test", attempts=3, opener=opener, sleep=lambda _s: None)

    assert caught.value.code == 503
    assert len(calls) == 3


def test_given_an_unsafe_target_when_reading_then_it_is_not_retried() -> None:
    from rumen.net_safety import UnsafeTarget

    opener, calls = _scripted_opener([UnsafeTarget("private address"), "never"])

    with pytest.raises(UnsafeTarget):
        read_public_text("https://example.test", opener=opener, sleep=lambda _s: None)

    assert len(calls) == 1


@pytest.mark.parametrize(
    "module", [github_releases, github_stars, hacker_news, hf_daily_papers, npm_registry]
)
def test_given_a_source_adapter_when_it_builds_its_default_fetcher_then_it_reads_through_the_retry(
    module, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[object] = []
    monkeypatch.setattr(
        module, "read_public_text", lambda request, **_kw: seen.append(request) or "body"
    )

    assert module._http_get("https://example.test/x") == "body"
    assert seen == ["https://example.test/x"]
