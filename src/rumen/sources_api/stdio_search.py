"""Read-only stdio MCP server exposing one ``search`` action.

Each MCP-capable client registers this one command. It reuses the Sources API client
and the CLI's configured search endpoint. Failures return only a fixed code.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import StrictInt

from rumen.sources_api.client import cite_item as fetch_citation
from rumen.sources_api.client import get_entity as fetch_entity
from rumen.sources_api.client import get_entity_neighbours as fetch_entity_neighbours
from rumen.sources_api.client import list_sources as fetch_sources
from rumen.sources_api.client import search_items
from rumen.sources_api.contract import ApiError
from rumen.sources_api.settings import SettingsError, load_settings, search_endpoint, settings_path
from rumen.sources_api.version import get_server_info

Endpoint = tuple[str | None, Path | None]


def default_endpoint(settings_arg: str | None) -> Endpoint:
    try:
        return search_endpoint(load_settings(settings_path(settings_arg)))
    except SettingsError:
        raise ApiError("unavailable") from None


def _result(payload: dict, *, error: bool = False) -> CallToolResult:
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(payload))],
        structured_content=payload,
        is_error=error,
    )


class _Server(MCPServer):
    def __init__(self, before_search: Callable[[dict], Awaitable[None]] | None) -> None:
        super().__init__(name="Rumen", log_level="WARNING")
        self._before_search = before_search

    async def call_tool(self, name, arguments, context=None):
        try:
            if name == "search" and self._before_search is not None:
                await self._before_search(arguments)
            return await super().call_tool(name, arguments, context)
        except ApiError as exc:
            return _result(exc.payload(), error=True)
        except Exception as exc:
            expected = isinstance(exc, ToolError) and not isinstance(exc, UnexpectedToolError)
            return _result({"error": "bad_request" if expected else "unavailable"}, error=True)


def build_server(endpoint: Endpoint | None = None, settings_arg: str | None = None) -> MCPServer:
    async def dispatch(**filters) -> dict:
        base_url, local_socket = endpoint or default_endpoint(settings_arg)
        return search_items(base_url=base_url, socket_path=local_socket, **filters)

    async def dispatch_sources() -> dict:
        base_url, local_socket = endpoint or default_endpoint(settings_arg)
        return fetch_sources(base_url=base_url, socket_path=local_socket)

    async def dispatch_entity(topic_entity_id: int) -> dict:
        base_url, local_socket = endpoint or default_endpoint(settings_arg)
        return fetch_entity(topic_entity_id, base_url=base_url, socket_path=local_socket)

    async def dispatch_neighbours(topic_entity_id: int, limit: int | None = None) -> dict:
        base_url, local_socket = endpoint or default_endpoint(settings_arg)
        return fetch_entity_neighbours(
            topic_entity_id, limit=limit, base_url=base_url, socket_path=local_socket
        )

    async def dispatch_citation(item_id: int, format: str = "text") -> dict:
        base_url, local_socket = endpoint or default_endpoint(settings_arg)
        return fetch_citation(item_id, format=format, base_url=base_url, socket_path=local_socket)

    return build_search_server(
        dispatch,
        cite_item_dispatch=dispatch_citation,
        list_sources_dispatch=dispatch_sources,
        get_entity_dispatch=dispatch_entity,
        get_entity_neighbours_dispatch=dispatch_neighbours,
    )


def build_search_server(
    dispatch: Callable[..., Awaitable[dict]],
    *,
    before_search: Callable[[dict], Awaitable[None]] | None = None,
    info_provider: Callable[[], dict[str, str]] | None = None,
    list_sources_dispatch: Callable[[], Awaitable[dict]] | None = None,
    get_entity_dispatch: Callable[[int], Awaitable[dict]] | None = None,
    get_entity_neighbours_dispatch: Callable[..., Awaitable[dict]] | None = None,
    cite_item_dispatch: Callable[..., Awaitable[dict]] | None = None,
) -> MCPServer:
    server = _Server(before_search)
    _info = info_provider or get_server_info

    async def search(
        q: str | None = None,
        source: str | None = None,
        since: str | None = None,
        until: str | None = None,
        limit: StrictInt | None = None,
        cursor: str | None = None,
        sort: str | None = None,
    ) -> CallToolResult:
        try:
            page = await dispatch(
                q=q,
                source=source,
                since=since,
                until=until,
                limit=limit,
                cursor=cursor,
                sort=sort,
            )
        except ApiError as exc:
            return _result(exc.payload(), error=True)
        return _result(page)

    async def list_sources() -> CallToolResult:
        if list_sources_dispatch is None:
            return _result({"error": "unavailable"}, error=True)
        try:
            payload = await list_sources_dispatch()
        except ApiError as exc:
            return _result(exc.payload(), error=True)
        return _result(payload)

    async def get_entity(topic_entity_id: StrictInt) -> CallToolResult:
        if get_entity_dispatch is None:
            return _result({"error": "unavailable"}, error=True)
        try:
            payload = await get_entity_dispatch(topic_entity_id)
        except ApiError as exc:
            return _result(exc.payload(), error=True)
        return _result(payload)

    async def get_entity_neighbours(
        topic_entity_id: StrictInt,
        limit: StrictInt | None = None,
    ) -> CallToolResult:
        if get_entity_neighbours_dispatch is None:
            return _result({"error": "unavailable"}, error=True)
        try:
            payload = await get_entity_neighbours_dispatch(topic_entity_id, limit=limit)
        except ApiError as exc:
            return _result(exc.payload(), error=True)
        return _result(payload)

    async def cite_item(item_id: StrictInt, format: str = "text") -> CallToolResult:
        if cite_item_dispatch is None:
            return _result({"error": "unavailable"}, error=True)
        try:
            payload = await cite_item_dispatch(item_id, format=format)
        except ApiError as exc:
            return _result(exc.payload(), error=True)
        return _result(payload)

    async def server_info() -> CallToolResult:
        return _result(_info())

    server.add_tool(
        search,
        name="search",
        annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False),
        description="Search saved knowledge items. Optional filters: q (text), source (exact "
        "label, prefix like github_releases:* or reddit:*, or alias like twitter for x:saved; "
        "common labels: x:saved, github_releases:*, reddit:*, rss:*, hacker_news, "
        "hf_daily_papers — call list_sources to inspect all), since and until (ISO-8601), "
        "limit, cursor (next_cursor of a prior page), sort ('newest' default or 'relevance' "
        "BM25 ranking for q).",
    )
    server.add_tool(
        list_sources,
        name="list_sources",
        annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False),
        description="List distinct active source labels with item counts and latest run metadata.",
    )
    server.add_tool(
        get_entity,
        name="get_entity",
        annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False),
        description="Inspect one canonical topic entity by topic_entity_id, including its "
        "scrubbed constituent items (up to 20) and active graph observations.",
    )
    server.add_tool(
        get_entity_neighbours,
        name="get_entity_neighbours",
        annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False),
        description="Traverse 1-hop neighbour topic entities sharing active graph observations "
        "with topic_entity_id, ranked by shared-observation count (default limit 10, max 25).",
    )
    server.add_tool(
        cite_item,
        name="cite_item",
        annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False),
        description="Format a citation for one saved item by item_id. format is 'text' "
        "(default) or 'bibtex'. Returns the citation plus title, authors, year, doi_url, "
        "citation_key (surname + year + first title word) and venue (journal or conference, null when unknown). An item "
        "missing required fields returns error insufficient_metadata naming them in 'missing'.",
    )
    server.add_tool(
        server_info,
        name="server_info",
        annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False),
        description="Return the Rumen plugin SemVer (plugin_version) and runtime main git "
        "short SHA (git_commit, or 'unavailable' when no git checkout is present).",
    )
    return server


def serve(args) -> int:
    endpoint: Endpoint | None = None
    if args.socket is not None:
        endpoint = (None, Path(args.socket))
    elif args.base_url is not None:
        endpoint = (args.base_url, None)
    build_server(endpoint, args.settings).run("stdio")
    return 0
