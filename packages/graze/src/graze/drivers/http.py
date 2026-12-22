"""Async httpx driver with sensitive header stripping and timeout bounds."""

from __future__ import annotations

from typing import Any

import httpx

from graze.redaction import Redactor


class HttpDriver:
    """Bounded async HTTP driver for RSS, JSON APIs, and public web sources."""

    def __init__(
        self,
        *,
        timeout_s: float = 20.0,
        user_agent: str = "graze/0.1.0",
        redactor: Redactor | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if timeout_s <= 0.0:
            raise ValueError("timeout_s must be positive")
        self._timeout_s = timeout_s
        self._user_agent = user_agent
        self._redactor = redactor or Redactor()
        self._external_client = client
        self._client: httpx.AsyncClient | None = client
        self._captured: list[dict[str, Any]] = []

    async def __aenter__(self) -> HttpDriver:
        await self.open()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    async def open(self) -> None:
        """Initialize the underlying httpx.AsyncClient if not externally supplied."""
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self._timeout_s),
                headers={"User-Agent": self._user_agent},
                follow_redirects=True,
            )

    async def close(self) -> None:
        """Close the managed httpx.AsyncClient."""
        if self._client is not None and self._external_client is None:
            await self._client.aclose()
            self._client = None

    def _require_client(self) -> httpx.AsyncClient:
        if self._client is None:
            raise RuntimeError("HttpDriver is not open; call open() or use 'async with'")
        return self._client

    async def get(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        """Execute a bounded GET request after stripping sensitive request headers."""
        client = self._require_client()
        safe_request_headers = self._redactor.strip_headers(headers or {})
        response = await client.get(
            url,
            headers=safe_request_headers,
            timeout=self._timeout_s,
        )
        safe_response_headers = self._redactor.strip_headers(dict(response.headers))
        self._captured.append(
            {
                "url": self._redactor.redact_text(str(response.url)),
                "status": response.status_code,
                "headers": safe_response_headers,
            }
        )
        return response

    async def get_text(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
    ) -> str:
        """Fetch a URL and return its decoded response text."""
        response = await self.get(url, headers=headers)
        response.raise_for_status()
        return response.text

    async def fetch_json(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
    ) -> Any:
        """Fetch and decode a JSON response."""
        response = await self.get(url, headers=headers)
        response.raise_for_status()
        return response.json()

    async def navigate(self, url: str) -> None:
        """Fetch a URL to satisfy the Driver protocol."""
        await self.get(url)

    async def capture_screenshot(self) -> bytes:
        """HTTP driver does not render viewports; returns empty bytes."""
        return b""

    async def get_axtree(self) -> list[dict[str, Any]]:
        """HTTP driver has no DOM accessibility tree; returns an empty list."""
        return []

    async def query_selector(self, selector: str) -> dict[str, Any] | None:
        """HTTP driver does not query live DOM nodes; returns None."""
        return None

    async def scroll(self, delta_y: int, *, x: float = 500.0, y: float = 400.0) -> None:
        """No-op for non-browser HTTP driver."""

    async def click(self, x: float, y: float) -> None:
        """No-op for non-browser HTTP driver."""

    def drain_captured_responses(self) -> list[dict[str, Any]]:
        """Return and clear recorded HTTP response metadata with stripped headers."""
        items = list(self._captured)
        self._captured.clear()
        return items
