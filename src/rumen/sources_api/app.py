from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from socket import socket
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError
from mcp.server.streamable_http_manager import StreamableHTTPASGIApp
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import CallToolResult, TextContent
from pydantic import StrictInt
from sqlalchemy import text
from sqlalchemy.engine import Engine
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.routing import Match, Route

from rumen.capture.models import CaptureError, CaptureRequest
from rumen.capture.service import CaptureService
from rumen.sources_api.contract import ApiError
from rumen.sources_api.identities import IdentityFileError, load_identities
from rumen.sources_api.matcher import Matcher
from rumen.sources_api.reads import ScanStats, SourcesReader
from rumen.sources_api.settings import Settings, allowed_logins, capture_allowed_logins

logger = logging.getLogger("rumen.sources_api")
access_logger = logging.getLogger("rumen.sources_api.access")

STATUS = {
    "bad_request": 400,
    "forbidden": 403,
    "not_found": 404,
    "insufficient_metadata": 422,
    "internal": 500,
    "unavailable": 503,
}
SUPPRESSED = "log record suppressed by identity filter"
HEALTH_PATH = "/healthz"
MCP_PATH = "/mcp"
CAPTURE_PATH = "/v1/captures"
LOCAL_PEER_SOCKET = "rumen.local_peer_socket"
TOOL_NAMES = ("search_items", "get_item", "list_sources", "get_digest")


def error_body(code: str) -> bytes:
    return json.dumps({"error": code}, separators=(",", ":")).encode()


def _error_response(code: str, status: int | None = None) -> JSONResponse:
    return JSONResponse({"error": code}, status_code=status or STATUS[code])


def _matcher() -> Matcher:
    try:
        return load_identities().matcher()
    except IdentityFileError:
        raise ApiError("unavailable") from None


async def _send_json(send, status: int, body: bytes) -> None:
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


class IdentityLogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            matcher = load_identities().matcher()
        except IdentityFileError:
            matcher = None
        try:
            parts = [record.getMessage()]
            if record.exc_info:
                parts.append(logging.Formatter().formatException(record.exc_info))
            parts.extend(part for part in (record.exc_text, record.stack_info) if part)
            leaked = matcher is None or matcher.hit("\n".join(parts))
        except Exception:
            leaked = True
        if leaked:
            record.msg = SUPPRESSED
            record.args = None
            record.exc_info = None
            record.exc_text = None
            record.stack_info = None
        return True


def _route_template(scope: dict, routes: list | None = None) -> str:
    if scope.get("path") == MCP_PATH:
        return MCP_PATH
    path = getattr(scope.get("route"), "path", None)
    if isinstance(path, str):
        return path
    for route in routes or []:
        if route.matches(scope)[0] == Match.FULL:
            return route.path
    return "unmatched"


class AccessGuard:
    def __init__(
        self,
        app,
        settings: Settings,
        *,
        admit_all: bool = False,
        local_admission: Callable[[socket], bool] | None = None,
    ) -> None:
        self.app = app
        self.settings = settings
        self.admit_all = admit_all
        self.local_admission = local_admission
        self._header = settings.identity_header.casefold().encode("latin-1")

    def _login(self, scope: dict) -> str | None:
        for name, value in scope.get("headers", []):
            if name.lower() == self._header:
                return value.decode("latin-1").strip().casefold()
        return None

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        if not self._admitted(scope):
            await _send_json(send, 403, error_body("forbidden"))
            return
        if scope.get("path") != HEALTH_PATH:
            try:
                load_identities()
            except IdentityFileError:
                await _send_json(send, 503, error_body("unavailable"))
                return
        await self.app(scope, receive, send)

    def _admitted(self, scope: dict) -> bool:
        path = scope.get("path")
        if path == CAPTURE_PATH:
            login = self._login(scope)
            return bool(login and login in capture_allowed_logins(self.settings))
        if LOCAL_PEER_SOCKET in scope:
            return self.local_admission is not None and self.local_admission(
                scope[LOCAL_PEER_SOCKET]
            )
        if self.admit_all or path == HEALTH_PATH:
            return True
        login = self._login(scope)
        return bool(login and login in allowed_logins(self.settings))


class EgressFilter:
    def __init__(self, app, settings: Settings, routes: list | None = None) -> None:
        self.app = app
        self.settings = settings
        self.routes = routes
        self.blocks = 0

    def _verdict(self, scope: dict, start: dict, body: bytes) -> str | None:
        try:
            matcher = load_identities().matcher()
        except IdentityFileError:
            if scope.get("path") == HEALTH_PATH or body in {error_body(code) for code in STATUS}:
                return None
            return "unavailable"
        for name, value in start.get("headers", []):
            if matcher.hit(name.decode("latin-1")) or matcher.hit(value.decode("latin-1")):
                return "internal"
        try:
            decoded = body.decode("utf-8")
        except UnicodeDecodeError:
            return "internal"
        if matcher.hit(decoded):
            return "internal"
        content_type = dict(start.get("headers", [])).get(b"content-type", b"")
        if body and b"json" in content_type.lower():
            try:
                parsed = json.loads(decoded)
            except ValueError:
                return "internal"
            if matcher.hit_value(parsed):
                return "internal"
        return None

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = time.monotonic()
        state: dict[str, Any] = {"start": None, "chunks": [], "size": 0, "overflow": False}
        limit = self.settings.egress_body_max_bytes

        async def capture(message: dict) -> None:
            if message["type"] == "http.response.start":
                state["start"] = message
            elif message["type"] == "http.response.body":
                chunk = message.get("body", b"")
                state["size"] += len(chunk)
                if state["size"] > limit:
                    state["overflow"] = True
                    state["chunks"] = []
                elif not state["overflow"]:
                    state["chunks"].append(chunk)

        failed = False
        try:
            await self.app(scope, receive, capture)
        except Exception:
            failed = True
            logger.exception("unhandled_error route=%s", _route_template(scope, self.routes))
        route = _route_template(scope, self.routes)
        start = state["start"]
        body = b"".join(state["chunks"])
        if failed or start is None or state["overflow"]:
            verdict = "internal"
        else:
            verdict = self._verdict(scope, start, body)
        if verdict is None:
            status = start["status"]
            await send(start)
            await send({"type": "http.response.body", "body": body})
        else:
            status = STATUS[verdict]
            if verdict == "internal":
                self.blocks += 1
                logger.warning("egress_block route=%s", route)
            await _send_json(send, status, error_body(verdict))
        access_logger.info(
            "access method=%s route=%s status=%d duration_ms=%.1f",
            scope.get("method", ""),
            route,
            status,
            (time.monotonic() - started) * 1000,
        )


def _tool_result(produce: Callable[[], dict]) -> CallToolResult:
    try:
        payload = produce()
    except ApiError as exc:
        return _tool_error(exc.code)
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(payload))],
        structured_content=payload,
    )


def _tool_error(code: str) -> CallToolResult:
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps({"error": code}))],
        structured_content={"error": code},
        is_error=True,
    )


class _ScrubbedMCPServer(MCPServer):
    async def call_tool(self, name, arguments, context=None):
        try:
            return await super().call_tool(name, arguments, context)
        except Exception as exc:
            expected = isinstance(exc, ToolError) and not isinstance(exc, UnexpectedToolError)
            return _tool_error("bad_request" if expected else "internal")


def _mcp_server(reader: SourcesReader) -> _ScrubbedMCPServer:
    server = _ScrubbedMCPServer(name="rumen-sources", log_level="WARNING")

    def search_items(
        q: str | None = None,
        source: str | None = None,
        since: str | None = None,
        until: str | None = None,
        limit: StrictInt | None = None,
        cursor: str | None = None,
        sort: str | None = None,
    ) -> CallToolResult:
        return _tool_result(
            lambda: reader.search_items(
                _matcher(),
                q=q,
                source=source,
                since=since,
                until=until,
                limit=limit,
                cursor=cursor,
                sort=sort,
            )
        )

    def get_item(id: int) -> CallToolResult:
        return _tool_result(lambda: reader.get_item(_matcher(), id))

    def list_sources() -> CallToolResult:
        return _tool_result(lambda: reader.list_sources(_matcher()))

    def get_digest(id: int | None = None) -> CallToolResult:
        return _tool_result(lambda: reader.get_digest(_matcher(), id))

    descriptions = {
        "search_items": "Search saved items, newest first. Filters: q (text), source "
        "(label), since and until (ISO-8601), limit (at most the page limit), cursor.",
        "get_item": "Fetch one saved item by id.",
        "list_sources": "List the source catalogue with item counts and the last run.",
        "get_digest": "Read the latest digest, or one digest by id.",
    }
    for function in (search_items, get_item, list_sources, get_digest):
        server.add_tool(
            function,
            name=function.__name__,
            description=descriptions[function.__name__],
            structured_output=False,
        )
    return server


def create_api(
    engine: Engine,
    settings: Settings,
    stats: ScanStats | None = None,
    *,
    capture_service: CaptureService | None = None,
) -> FastAPI:
    reader = SourcesReader(engine, settings, stats)
    mcp_server = _mcp_server(reader)
    mcp_server.streamable_http_app(
        json_response=True,
        stateless_http=True,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )
    manager = mcp_server.session_manager

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        async with manager.run():
            yield

    api = FastAPI(
        title="rumen sources API",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )

    @api.exception_handler(ApiError)
    async def _api_error(_request: Request, exc: ApiError) -> JSONResponse:
        return JSONResponse(exc.payload(), status_code=STATUS[exc.code])

    @api.exception_handler(RequestValidationError)
    async def _validation_error(_request: Request, _exc: RequestValidationError) -> JSONResponse:
        return _error_response("bad_request")

    @api.exception_handler(StarletteHTTPException)
    async def _http_error(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        if exc.status_code == 404:
            return _error_response("not_found")
        if 400 <= exc.status_code < 500:
            return _error_response("bad_request", exc.status_code)
        return _error_response("internal")

    @api.exception_handler(Exception)
    async def _unexpected(_request: Request, _exc: Exception) -> JSONResponse:
        return _error_response("internal")

    @api.get(HEALTH_PATH)
    def healthz() -> JSONResponse:
        checks = {"protected_identities": "ok", "database": "ok"}
        try:
            load_identities()
        except IdentityFileError:
            checks["protected_identities"] = "fail"
        try:
            with engine.connect() as connection:
                connection.execute(text("SELECT 1"))
        except Exception:
            checks["database"] = "fail"
        healthy = all(value == "ok" for value in checks.values())
        return JSONResponse(
            {"status": "ok" if healthy else "degraded", "checks": checks},
            status_code=200 if healthy else 503,
        )

    @api.get("/v1/items")
    def search_items(
        q: str | None = None,
        source: str | None = None,
        since: str | None = None,
        until: str | None = None,
        limit: str | None = None,
        cursor: str | None = None,
        sort: str | None = None,
    ) -> dict:
        return reader.search_items(
            _matcher(),
            q=q,
            source=source,
            since=since,
            until=until,
            limit=limit,
            cursor=cursor,
            sort=sort,
        )

    @api.get("/v1/items/{item_id}")
    def get_item(item_id: str) -> dict:
        return reader.get_item(_matcher(), item_id)

    @api.get("/v1/items/{item_id}/citation")
    def cite_item(item_id: str, format: str = "text") -> dict:
        return reader.cite_item(_matcher(), item_id, format)

    @api.get("/v1/entities/{entity_id}")
    def get_entity(entity_id: str) -> dict:
        return reader.get_entity(_matcher(), entity_id)

    @api.get("/v1/entities/{entity_id}/neighbours")
    def get_entity_neighbours(entity_id: str, limit: str | None = None) -> dict:
        return reader.get_entity_neighbours(_matcher(), entity_id, limit=limit)

    @api.get("/v1/sources")
    def list_sources() -> dict:
        return reader.list_sources(_matcher())

    @api.get("/v1/digests/latest")
    def get_latest_digest() -> dict:
        return reader.get_digest(_matcher())

    @api.get("/v1/digests/{digest_id}")
    def get_digest(digest_id: str) -> dict:
        return reader.get_digest(_matcher(), digest_id)

    if capture_service is not None:

        @api.post(CAPTURE_PATH)
        async def create_capture(request: Request) -> JSONResponse:
            try:
                body = await request.json()
            except Exception:
                return _error_response("bad_request")
            try:
                capture_req = CaptureRequest.from_dict(body)
                response = capture_service.capture(capture_req)
            except CaptureError as exc:
                code = exc.code if exc.code in STATUS else "bad_request"
                return _error_response(code)
            return JSONResponse(response.to_dict(), status_code=200)

    api.router.routes.append(Route(MCP_PATH, endpoint=StreamableHTTPASGIApp(manager)))
    api.state.mcp_server = mcp_server
    return api


class SourcesApp(EgressFilter):
    def __init__(
        self,
        engine: Engine,
        settings: Settings,
        *,
        stats: ScanStats | None = None,
        admit_all: bool = False,
        local_admission: Callable[[socket], bool] | None = None,
        capture_service: CaptureService | None = None,
    ) -> None:
        self.api = create_api(engine, settings, stats, capture_service=capture_service)
        super().__init__(
            AccessGuard(self.api, settings, admit_all=admit_all, local_admission=local_admission),
            settings,
            self.api.routes,
        )
