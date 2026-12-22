"""Dedicated local MCP tool wrapper for capture, separate from the read-only remote MCP."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent, ToolAnnotations

from rumen.capture.models import CaptureError, CaptureRequest
from rumen.capture.service import CaptureService


def _tool_result(payload: dict[str, Any], *, error: bool = False) -> CallToolResult:
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(payload, sort_keys=True))],
        structured_content=payload,
        is_error=error,
    )


def build_capture_mcp_server(
    service: CaptureService,
    *,
    now: datetime | None = None,
) -> MCPServer:
    """Build a dedicated local MCP server exposing the ``capture_item`` tool."""
    server = MCPServer(name="rumen-capture", log_level="WARNING")

    def capture_item(
        title: str,
        url: str | None = None,
        notes: str = "",
        mode: str = "new_task",
        target_task_id: str | None = None,
        action_kind: str = "research",
        create_child: bool = False,
        labels: list[str] | None = None,
        issue_type: str = "task",
        idempotency_key: str | None = None,
        source_hint: str | None = None,
    ) -> CallToolResult:
        try:
            request = CaptureRequest.from_dict(
                {
                    "title": title,
                    "url": url,
                    "notes": notes,
                    "mode": mode,
                    "target_task_id": target_task_id,
                    "action_kind": action_kind,
                    "create_child": create_child,
                    "labels": labels or [],
                    "issue_type": issue_type,
                    "idempotency_key": idempotency_key,
                    "source_hint": source_hint,
                }
            )
            response = service.capture(request, now=now)
            return _tool_result(response.to_dict())
        except CaptureError as exc:
            return _tool_result({"error": exc.code, "message": exc.message}, error=True)

    server.add_tool(
        capture_item,
        name="capture_item",
        description=(
            "Capture a link or note into knowledge curation and either file/deduplicate a task "
            "or attach an action item to an existing task."
        ),
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
        structured_output=False,
    )
    return server
