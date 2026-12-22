"""Lightweight stdio JSON-RPC 2.0 MCP server for graze."""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Any, TextIO

from graze.cli import _load_effective_config
from graze.config import GrazeConfig
from graze.engine import CrawlEngine

PROTOCOL_VERSION = "2024-11-05"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "graze_status",
        "description": "Return latest graze run summary, stored item counts by source, and circuit states.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "graze_search",
        "description": "Search locally persisted graze discoveries by text query and optional source.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "source": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "graze_explore",
        "description": "Run a bounded dry-run exploration for one or more topics across public sources.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "topics": {"type": "array", "items": {"type": "string"}},
                "sources": {"type": "array", "items": {"type": "string"}},
                "max_items": {"type": "integer", "minimum": 1, "maximum": 100},
            },
            "required": ["topics"],
            "additionalProperties": False,
        },
    },
    {
        "name": "graze_digest",
        "description": "Compile email and Substack draft digests from recent graze discoveries.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 200},
            },
            "additionalProperties": False,
        },
    },
]


class GrazeMcpServer:
    """Handles MCP initialize, tools/list, and tools/call requests against a CrawlEngine."""

    def __init__(self, engine: CrawlEngine) -> None:
        self._engine = engine

    async def handle_request(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """Process one JSON-RPC 2.0 request and return a response dict (or None for notifications)."""
        method = str(request.get("method") or "")
        req_id = request.get("id")
        params = request.get("params") or {}

        if method == "notifications/initialized" or req_id is None:
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "graze-mcp", "version": "0.1.0"},
                },
            }

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": TOOLS},
            }

        if method == "tools/call":
            name = str(params.get("name") or "")
            arguments = params.get("arguments") or {}
            try:
                result_payload = await self._call_tool(name, arguments)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(result_payload, indent=2, default=str),
                            }
                        ],
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": f"error: {exc}"}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    async def _call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "graze_status":
            return self._engine.status()

        if name == "graze_search":
            query = str(arguments.get("query") or "").strip().lower()
            source = arguments.get("source")
            limit = int(arguments.get("limit") or 20)
            items = self._engine.store.list_items(source=source, limit=500)
            matches = [
                item.model_dump(mode="json")
                for item in items
                if query in f"{item.title} {item.body} {' '.join(item.topics)}".lower()
            ][:limit]
            return {"query": query, "count": len(matches), "items": matches}

        if name == "graze_explore":
            topics = [str(t) for t in (arguments.get("topics") or []) if str(t).strip()]
            sources = arguments.get("sources")
            max_items = int(arguments.get("max_items") or 20)
            run = await self._engine.run(
                dry_run=True,
                sources=sources,
                topics=topics,
                max_items=max_items,
            )
            return run.model_dump(mode="json")

        if name == "graze_digest":
            limit = int(arguments.get("limit") or 50)
            return await self._engine.compile_digests(limit=limit)

        raise ValueError(f"Unknown tool: {name}")

    async def serve_streams(self, stdin: TextIO, stdout: TextIO) -> int:
        """Serve newline-delimited JSON-RPC 2.0 messages until EOF."""
        handled = 0
        for raw_line in stdin:
            line = raw_line.strip()
            if not line:
                continue
            request = json.loads(line)
            response = await self.handle_request(request)
            handled += 1
            if response is not None:
                stdout.write(json.dumps(response, separators=(",", ":")) + "\n")
                stdout.flush()
        return handled


def main(config_path: str | None = None) -> int:
    """Stdio MCP server entrypoint."""
    config: GrazeConfig = _load_effective_config(config_path)
    with CrawlEngine(config) as engine:
        server = GrazeMcpServer(engine)
        asyncio.run(server.serve_streams(sys.stdin, sys.stdout))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
