"""Driver protocol shared by CDP and HTTP backends."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Driver(Protocol):
    """Protocol implemented by browser and HTTP exploration drivers."""

    async def open(self) -> None:
        """Initialize the driver session and acquire any profile resources."""

    async def close(self) -> None:
        """Tear down the driver session and release all held resources."""

    async def navigate(self, url: str) -> None:
        """Navigate the active driver target to a URL."""

    async def fetch_json(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
    ) -> Any:
        """Fetch and decode a JSON resource."""

    async def capture_screenshot(self) -> bytes:
        """Capture a PNG screenshot of the current viewport."""

    async def get_axtree(self) -> list[dict[str, Any]]:
        """Return the current Accessibility tree nodes."""

    async def query_selector(self, selector: str) -> dict[str, Any] | None:
        """Resolve a CSS selector without using Runtime.evaluate."""

    async def scroll(self, delta_y: int, *, x: float = 500.0, y: float = 400.0) -> None:
        """Dispatch a scroll gesture at viewport coordinates."""

    async def click(self, x: float, y: float) -> None:
        """Dispatch a pointer click at viewport coordinates."""

    def drain_captured_responses(self) -> list[dict[str, Any]]:
        """Return and clear passively captured structured network responses."""
