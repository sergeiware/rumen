from __future__ import annotations

import logging
import time
from collections import Counter
from collections.abc import Callable
from contextlib import asynccontextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from mcp.server.auth.routes import build_metadata, create_protected_resource_routes
from mcp.server.auth.settings import RevocationOptions
from mcp.server.streamable_http_manager import StreamableHTTPASGIApp
from mcp.server.transport_security import RequestBodyLimitMiddleware, TransportSecuritySettings
from pydantic import AnyHttpUrl
from sqlalchemy import create_engine
from starlette.applications import Starlette
from starlette.datastructures import Headers, MutableHeaders
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from rumen.models import FeedItem, FeedRun, GraphObservation, TopicEntity
from rumen.remote_mcp.google import GOOGLE_ORIGIN, GoogleIdentity
from rumen.remote_mcp.oauth import LOGIN_PATH, SCOPE, OAuth, OwnerIdentity, PasswordIdentity
from rumen.remote_mcp.oauth import settings_context as oauth_settings
from rumen.remote_mcp.public_pages import PUBLIC_PAGES
from rumen.remote_mcp.settings import audit, https_url, load_settings
from rumen.sources_api.client import (
    get_local_citation,
    get_local_entity,
    get_local_entity_neighbours,
    list_local_sources,
    search_local_items,
)
from rumen.sources_api.contract import ApiError
from rumen.sources_api.matcher import Matcher
from rumen.sources_api.reads import SourcesReader
from rumen.sources_api.settings import Settings as ReaderSettings
from rumen.sources_api.stdio_search import build_search_server

MCP_PATH = "/mcp"
HEALTH_PATH = "/healthz"
METADATA_PATH = "/.well-known/oauth-protected-resource"
BODY_MAX = 16 * 1024
logger = logging.getLogger(__name__)


class QueryLimits:
    def __init__(self) -> None:
        self.minute = -1
        self.total = 0
        self.tokens: Counter[str] = Counter()

    def accept(self, now: float, token: str, token_limit: int, global_limit: int) -> bool:
        minute = int(now // 60)
        if minute != self.minute:
            self.minute = minute
            self.total = 0
            self.tokens.clear()
        if self.total >= global_limit or self.tokens[token] >= token_limit:
            return False
        self.total += 1
        self.tokens[token] += 1
        return True


class FrontDoor:
    def __init__(self, router, oauth: OAuth, origin: str, bearer: ContextVar[str]) -> None:
        self.router = router
        self.app = RequestBodyLimitMiddleware(router, BODY_MAX)
        self.oauth = oauth
        self.origin = origin
        self.host = urlsplit(origin).netloc
        self.bearer = bearer

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or (
            scope["path"] == HEALTH_PATH and scope["method"] in {"GET", "HEAD"}
        ):
            await self.app(scope, receive, send)
            return

        started = False

        async def safe_send(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
                headers = MutableHeaders(scope=message)
                headers["Cache-Control"] = "no-store"
                targets = {
                    f"{u.scheme}://{u.netloc}"
                    for u in map(urlsplit, settings.redirect_uris if settings else [])
                }
                if any(urlsplit(t).hostname.endswith(".googleusercontent.com") for t in targets):
                    targets.add("https://*.google.com")
                if settings and settings.login == "google":
                    targets.add(GOOGLE_ORIGIN)
                form_action = " ".join(["'self'", *sorted(targets)])
                headers["Content-Security-Policy"] = (
                    f"default-src 'none'; style-src 'unsafe-inline'; form-action {form_action}; "
                    "frame-ancestors 'none'; base-uri 'none'"
                )
                headers["Referrer-Policy"] = "same-origin"
                headers["X-Content-Type-Options"] = "nosniff"
            await send(message)

        settings = load_settings()
        self.oauth.configure(settings)
        if settings is None:
            await JSONResponse({"error": "unavailable"}, 503)(scope, receive, safe_send)
            return

        headers = Headers(scope=scope)
        if headers.getlist("host") != [self.host]:
            await JSONResponse({"error": "invalid_host"}, 421)(scope, receive, safe_send)
            return
        if headers.getlist("origin") not in ([], [self.origin]):
            await JSONResponse({"error": "invalid_origin"}, 403)(scope, receive, safe_send)
            return
        config_context = oauth_settings.set(settings)
        bearer_context = None
        try:
            if (
                settings.login == "google"
                and scope["path"] == settings.google_redirect_path
                and scope["method"] == "GET"
            ):
                response = await self.oauth.google_callback(Request(scope, receive))
                await response(scope, receive, safe_send)
                return
            if scope["path"] == MCP_PATH:
                credentials = headers.getlist("authorization")
                scheme, _, token = (
                    credentials[0].partition(" ") if len(credentials) == 1 else ("", "", "")
                )
                if scheme.lower() != "bearer" or await self.oauth.load_access_token(token) is None:
                    challenge = (
                        f'Bearer resource_metadata="{self.origin}{METADATA_PATH}{MCP_PATH}", '
                        f'scope="{SCOPE}"'
                    )
                    if credentials:
                        challenge += ', error="invalid_token"'
                    response = JSONResponse(
                        {"error": "unauthorized"}, 401, headers={"WWW-Authenticate": challenge}
                    )
                    await response(scope, receive, safe_send)
                    return
                bearer_context = self.bearer.set(token)
            await self.app(scope, receive, safe_send)
        except Exception:
            logger.error("Remote MCP request failed")
            if not started:
                await JSONResponse({"error": "internal"}, 500)(scope, receive, safe_send)
        finally:
            if bearer_context is not None:
                self.bearer.reset(bearer_context)
            oauth_settings.reset(config_context)


def create_app(
    public_origin: str,
    *,
    clock: Callable[[], float] = time.time,
    identity: OwnerIdentity | None = None,
    google_transport: httpx.AsyncBaseTransport | None = None,
) -> FrontDoor:
    try:
        authority = AnyHttpUrl(public_origin)
        origin = str(authority).rstrip("/")
        if not https_url(public_origin) or urlsplit(origin).path or urlsplit(origin).query:
            raise ValueError
    except ValueError:
        raise ValueError("expected an HTTPS public origin with no path") from None
    resource = origin + MCP_PATH
    oauth = OAuth(
        origin,
        resource,
        clock,
        identity or PasswordIdentity(clock),
        GoogleIdentity(clock, google_transport),
    )
    limits = QueryLimits()
    bearer = ContextVar[str]("remote_mcp_bearer")
    matcher = Matcher()
    engine = create_engine("sqlite://")
    reader = SourcesReader(
        engine,
        ReaderSettings(
            serving_hosts=(),
            identity_header="",
            allowed_logins_file=Path(),
            short_link_hosts=(),
            neutral_x_label="curated",
            page_limit_max=100,
            excerpt_chars=400,
            egress_body_max_bytes=65536,
        ),
    )

    async def admit_search(arguments: dict) -> None:
        settings = oauth_settings.get()
        token = bearer.get()
        if await oauth.load_access_token(token) is None:
            raise ApiError("forbidden")
        now = clock()
        allowed = limits.accept(
            now, token, settings.per_token_per_minute, settings.global_per_minute
        )
        query = arguments.get("q")
        try:
            audit(settings, now, query if isinstance(query, str) else "", allowed=allowed)
        except (ValueError, OSError):
            logger.error("Remote MCP audit append failed")
            raise ApiError("unavailable") from None
        if not allowed:
            raise ApiError("rate_limited")

    async def search(**filters) -> dict:
        settings = oauth_settings.get()
        if settings.corpus == "synthetic":
            return reader.search_items(matcher, **filters)
        return await search_local_items(Path(settings.sources_socket), **filters)

    async def list_sources() -> dict:
        settings = oauth_settings.get()
        if settings.corpus == "synthetic":
            return reader.list_sources(matcher)
        return await list_local_sources(Path(settings.sources_socket))

    async def get_entity(topic_entity_id: int) -> dict:
        settings = oauth_settings.get()
        if settings.corpus == "synthetic":
            return reader.get_entity(matcher, topic_entity_id)
        return await get_local_entity(Path(settings.sources_socket), topic_entity_id)

    async def get_entity_neighbours(topic_entity_id: int, limit: int | None = None) -> dict:
        settings = oauth_settings.get()
        if settings.corpus == "synthetic":
            return reader.get_entity_neighbours(matcher, topic_entity_id, limit=limit)
        return await get_local_entity_neighbours(
            Path(settings.sources_socket), topic_entity_id, limit=limit
        )

    async def cite_item(item_id: int, format: str = "text") -> dict:
        settings = oauth_settings.get()
        if settings.corpus == "synthetic":
            return reader.cite_item(matcher, item_id, format)
        return await get_local_citation(Path(settings.sources_socket), item_id, format)

    server = build_search_server(
        search,
        before_search=admit_search,
        cite_item_dispatch=cite_item,
        list_sources_dispatch=list_sources,
        get_entity_dispatch=get_entity,
        get_entity_neighbours_dispatch=get_entity_neighbours,
    )
    server.streamable_http_app(
        json_response=True,
        stateless_http=True,
        max_request_body_size=BODY_MAX,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )
    manager = server.session_manager

    @asynccontextmanager
    async def lifespan(_app):
        try:
            with engine.begin() as connection:
                TopicEntity.__table__.create(connection)
                FeedItem.__table__.create(connection)
                FeedRun.__table__.create(connection)
                GraphObservation.__table__.create(connection)
                connection.execute(
                    TopicEntity.__table__.insert().values(
                        id=1,
                        canonical_title="Sunbird calibration notebook",
                        canonical_url="https://example.org/sunbird-calibration",
                        earliest_seen=datetime(2026, 1, 1, tzinfo=UTC),
                        source_count=1,
                    )
                )
                connection.execute(
                    FeedItem.__table__.insert().values(
                        source="synthetic",
                        source_id="sunbird",
                        url="https://example.org/sunbird-calibration",
                        title="Sunbird calibration notebook",
                        published_at=datetime(2026, 1, 1, tzinfo=UTC),
                        topic_entity_id=1,
                    )
                )
            async with manager.run():
                yield
        finally:
            engine.dispose()

    metadata = build_metadata(authority, None, oauth.options, RevocationOptions())
    oauth_metadata = metadata.model_dump(mode="json", exclude_none=True)
    oauth_metadata.update(
        issuer=str(authority),
        authorization_endpoint=origin + "/oauth/authorize",
        token_endpoint=origin + "/oauth/token",
        registration_endpoint=origin + "/oauth/register",
        token_endpoint_auth_methods_supported=["none", "client_secret_post", "client_secret_basic"],
        resource_parameter_supported=True,
    )

    async def authorization_metadata(_request):
        return JSONResponse(oauth_metadata)

    async def health(_request):
        return JSONResponse({"status": "ok"})

    routes = [
        Route(HEALTH_PATH, health),
        *PUBLIC_PAGES,
        Route(MCP_PATH, StreamableHTTPASGIApp(manager)),
        Route("/.well-known/oauth-authorization-server", authorization_metadata),
        Route("/oauth/authorize", oauth.authorization_route),
        Route(LOGIN_PATH + "{handle}", oauth.login_route, methods=["GET", "POST"]),
        Route("/oauth/register", oauth.registration.handle, methods=["POST"]),
        Route("/oauth/token", oauth.token_route, methods=["POST"]),
        *create_protected_resource_routes(AnyHttpUrl(resource), [authority], [SCOPE], "Rumen"),
    ]
    router = Starlette(routes=routes, lifespan=lifespan).router
    router.redirect_slashes = False
    return FrontDoor(router, oauth, origin, bearer)
