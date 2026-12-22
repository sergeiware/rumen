"""Raw CDP background-tab driver with flock isolation and passive GraphQL capture."""

from __future__ import annotations

import asyncio
import base64
import fcntl
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import httpx

from graze.redaction import Redactor

FORBIDDEN_CDP_METHODS: frozenset[str] = frozenset(
    {
        "Runtime.enable",
        "Console.enable",
        "Page.bringToFront",
    }
)


class ForbiddenCdpMethodError(RuntimeError):
    """Raised when code attempts to invoke a forbidden CDP method."""


class ProfileLockError(RuntimeError):
    """Raised when another graze driver already holds the lock for a Chrome profile."""


EventCallback = Callable[[str, dict[str, Any]], None]


@runtime_checkable
class CdpTransport(Protocol):
    """Minimal async JSON-RPC transport protocol for Chrome DevTools Protocol."""

    async def connect(self) -> None:
        """Establish the underlying CDP transport connection."""

    async def send(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Send a CDP command and await its result payload."""

    def on_event(self, callback: EventCallback) -> None:
        """Register a synchronous callback invoked on incoming CDP events."""

    async def close(self) -> None:
        """Close the underlying CDP transport connection."""


class WebSocketCdpTransport:
    """Lazy-imported websockets CDP transport connecting to Chrome's browser endpoint."""

    def __init__(
        self, *, host: str = "127.0.0.1", port: int = 9222, timeout_s: float = 20.0
    ) -> None:
        self._host = host
        self._port = port
        self._timeout_s = timeout_s
        self._ws: Any = None
        self._next_id = 0
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._callbacks: list[EventCallback] = []
        self._reader_task: asyncio.Task[None] | None = None

    def on_event(self, callback: EventCallback) -> None:
        """Register an event listener for CDP push notifications."""
        self._callbacks.append(callback)

    async def connect(self) -> None:
        """Resolve the browser websocket URL via /json/version and connect."""
        import websockets

        version_url = f"http://{self._host}:{self._port}/json/version"
        async with httpx.AsyncClient(timeout=self._timeout_s) as client:
            resp = await client.get(version_url)
            resp.raise_for_status()
            ws_url = resp.json()["webSocketDebuggerUrl"]

        self._ws = await websockets.connect(ws_url, max_size=32 * 1024 * 1024)
        self._reader_task = asyncio.create_task(self._read_loop())

    async def _read_loop(self) -> None:
        try:
            async for raw_message in self._ws:
                payload = json.loads(raw_message)
                msg_id = payload.get("id")
                if msg_id is not None:
                    future = self._pending.pop(int(msg_id), None)
                    if future is not None and not future.done():
                        if "error" in payload:
                            future.set_exception(RuntimeError(str(payload["error"])))
                        else:
                            future.set_result(payload.get("result", {}))
                elif "method" in payload:
                    method = str(payload["method"])
                    params = payload.get("params", {})
                    for callback in list(self._callbacks):
                        callback(method, params)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            for future in list(self._pending.values()):
                if not future.done():
                    future.set_exception(exc)
            self._pending.clear()

    async def send(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Send one CDP command frame and await its matching response."""
        if self._ws is None:
            raise RuntimeError("CDP transport is not connected")
        self._next_id += 1
        cmd_id = self._next_id
        frame: dict[str, Any] = {"id": cmd_id, "method": method}
        if params is not None:
            frame["params"] = params
        if session_id is not None:
            frame["sessionId"] = session_id

        loop = asyncio.get_running_loop()
        future: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending[cmd_id] = future
        await self._ws.send(json.dumps(frame))
        return await asyncio.wait_for(future, timeout=self._timeout_s)

    async def close(self) -> None:
        """Cancel the reader loop and close the websocket connection."""
        if self._reader_task is not None:
            self._reader_task.cancel()
            try:
                await self._reader_task
            except asyncio.CancelledError:
                pass
            self._reader_task = None
        if self._ws is not None:
            await self._ws.close()
            self._ws = None


class CdpDriver:
    """Background-tab CDP driver enforcing flock isolation and zero focus theft."""

    def __init__(
        self,
        *,
        user_data_dir: str | Path,
        cdp_port: int = 9222,
        host: str = "127.0.0.1",
        transport: CdpTransport | None = None,
        redactor: Redactor | None = None,
        graphql_url_patterns: tuple[str, ...] = ("*graphql*",),
    ) -> None:
        self._user_data_dir = Path(os.path.expandvars(str(user_data_dir))).expanduser()
        self._cdp_port = cdp_port
        self._host = host
        self._transport: CdpTransport = transport or WebSocketCdpTransport(
            host=host,
            port=cdp_port,
        )
        self._redactor = redactor or Redactor()
        self._graphql_url_patterns = graphql_url_patterns
        self._lock_fd: int | None = None
        self._target_id: str | None = None
        self._session_id: str | None = None
        self._fetch_enabled = False
        self._captured: list[dict[str, Any]] = []
        self._connected = False

    @property
    def target_id(self) -> str | None:
        """Return the active background tab target ID if open."""
        return self._target_id

    @property
    def session_id(self) -> str | None:
        """Return the attached CDP session ID if open."""
        return self._session_id

    async def __aenter__(self) -> CdpDriver:
        await self.open()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    def _acquire_profile_lock(self) -> None:
        self._user_data_dir.mkdir(parents=True, exist_ok=True)
        lock_path = self._user_data_dir / ".graze.lock"
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(fd)
            raise ProfileLockError(
                f"Chrome profile {self._user_data_dir} is already locked by another driver"
            ) from exc
        self._lock_fd = fd

    def _release_profile_lock(self) -> None:
        if self._lock_fd is not None:
            fd = self._lock_fd
            self._lock_fd = None
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    async def send(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        use_session: bool = True,
    ) -> dict[str, Any]:
        """Invoke a CDP method after enforcing the forbidden-method guard."""
        if method in FORBIDDEN_CDP_METHODS:
            raise ForbiddenCdpMethodError(f"CDP method '{method}' is forbidden by graze policy")
        session_id = self._session_id if use_session else None
        return await self._transport.send(method, params or {}, session_id=session_id)

    async def open(self) -> None:
        """Acquire flock, open a background tab, enable focus emulation and passive capture."""
        self._acquire_profile_lock()
        try:
            self._transport.on_event(self._handle_cdp_event)
            await self._transport.connect()
            self._connected = True

            created = await self.send(
                "Target.createTarget",
                {"url": "about:blank", "background": True},
                use_session=False,
            )
            self._target_id = str(created["targetId"])

            attached = await self.send(
                "Target.attachToTarget",
                {"targetId": self._target_id, "flatten": True},
                use_session=False,
            )
            self._session_id = str(attached["sessionId"])

            await self.send("Emulation.setFocusEmulationEnabled", {"enabled": True})
            await self.send("Page.enable")
            await self.send("DOM.enable")
            await self.send("Accessibility.enable")
            await self.send("Network.enable")
            await self.send(
                "Fetch.enable",
                {
                    "patterns": [
                        {"urlPattern": pattern, "requestStage": "Response"}
                        for pattern in self._graphql_url_patterns
                    ]
                },
            )
            self._fetch_enabled = True
        except Exception:
            await self.close()
            raise

    async def close(self) -> None:
        """Disable Fetch, close the background target, close transport, and release flock."""
        try:
            if self._connected and self._fetch_enabled and self._session_id is not None:
                try:
                    await self.send("Fetch.disable")
                except Exception:
                    pass
                finally:
                    self._fetch_enabled = False
        finally:
            try:
                if self._connected and self._target_id is not None:
                    target_id = self._target_id
                    self._target_id = None
                    try:
                        await self.send(
                            "Target.closeTarget",
                            {"targetId": target_id},
                            use_session=False,
                        )
                    except Exception:
                        pass
            finally:
                try:
                    if self._connected:
                        self._connected = False
                        await self._transport.close()
                finally:
                    self._session_id = None
                    self._release_profile_lock()

    async def navigate(self, url: str) -> None:
        """Navigate the background tab to the requested URL."""
        await self.send("Page.navigate", {"url": url})

    async def fetch_json(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
    ) -> Any:
        """Navigate to a URL and return the first passively captured JSON payload if present."""
        await self.navigate(url)
        captured = self.drain_captured_responses()
        for entry in captured:
            if entry.get("body") is not None:
                return entry["body"]
        return {}

    async def capture_screenshot(self) -> bytes:
        """Capture a PNG screenshot of the background tab viewport."""
        result = await self.send("Page.captureScreenshot", {"format": "png"})
        raw_b64 = str(result.get("data", ""))
        return base64.b64decode(raw_b64) if raw_b64 else b""

    async def get_axtree(self) -> list[dict[str, Any]]:
        """Retrieve the current Accessibility tree nodes from the background tab."""
        result = await self.send("Accessibility.getFullAXTree")
        nodes = result.get("nodes", [])
        return list(nodes) if isinstance(nodes, list) else []

    async def query_selector(self, selector: str) -> dict[str, Any] | None:
        """Locate a DOM node via DOM.querySelector without Runtime.evaluate."""
        doc = await self.send("DOM.getDocument", {"depth": 1})
        root = doc.get("root", {})
        root_node_id = root.get("nodeId")
        if not root_node_id:
            return None
        match = await self.send(
            "DOM.querySelector",
            {"nodeId": root_node_id, "selector": selector},
        )
        node_id = match.get("nodeId", 0)
        if not node_id:
            return None
        return {"nodeId": node_id, "selector": selector}

    async def scroll(self, delta_y: int, *, x: float = 500.0, y: float = 400.0) -> None:
        """Dispatch a synthetic mouseWheel input event for human-like scrolling."""
        await self.send(
            "Input.dispatchMouseEvent",
            {
                "type": "mouseWheel",
                "x": x,
                "y": y,
                "deltaX": 0,
                "deltaY": delta_y,
            },
        )

    async def click(self, x: float, y: float) -> None:
        """Dispatch mouseMoved, mousePressed, and mouseReleased input events."""
        await self.send("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y})
        await self.send(
            "Input.dispatchMouseEvent",
            {
                "type": "mousePressed",
                "x": x,
                "y": y,
                "button": "left",
                "clickCount": 1,
            },
        )
        await self.send(
            "Input.dispatchMouseEvent",
            {
                "type": "mouseReleased",
                "x": x,
                "y": y,
                "button": "left",
                "clickCount": 1,
            },
        )

    def drain_captured_responses(self) -> list[dict[str, Any]]:
        """Return and clear passively captured GraphQL responses with stripped headers."""
        items = list(self._captured)
        self._captured.clear()
        return items

    def _handle_cdp_event(self, method: str, params: dict[str, Any]) -> None:
        if method == "Network.responseReceived":
            response = params.get("response", {})
            url = str(response.get("url", ""))
            if "graphql" not in url.lower():
                return
            raw_headers = response.get("headers", {})
            safe_headers = (
                self._redactor.strip_headers(raw_headers) if isinstance(raw_headers, dict) else {}
            )
            body = params.get("body")
            safe_body = self._redactor.redact_value(body) if body is not None else None
            self._captured.append(
                {
                    "url": self._redactor.redact_text(url),
                    "status": response.get("status"),
                    "headers": safe_headers,
                    "body": safe_body,
                }
            )
        elif method == "Fetch.requestPaused":
            request = params.get("request", {})
            url = str(request.get("url", ""))
            raw_headers = _flatten_fetch_headers(params.get("responseHeaders", []))
            safe_headers = self._redactor.strip_headers(raw_headers)
            body = params.get("body")
            safe_body = self._redactor.redact_value(body) if body is not None else None
            self._captured.append(
                {
                    "url": self._redactor.redact_text(url),
                    "status": params.get("responseStatusCode"),
                    "headers": safe_headers,
                    "body": safe_body,
                }
            )


def _flatten_fetch_headers(raw_headers: Any) -> dict[str, str]:
    if isinstance(raw_headers, dict):
        return {str(k): str(v) for k, v in raw_headers.items()}
    if isinstance(raw_headers, list):
        flattened: dict[str, str] = {}
        for item in raw_headers:
            if isinstance(item, dict) and "name" in item:
                flattened[str(item["name"])] = str(item.get("value", ""))
        return flattened
    return {}
