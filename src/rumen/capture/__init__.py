"""Capture core library and thin REST, CLI, MCP, and skill wrappers."""

from rumen.capture.cli import build_capture_parser, request_from_namespace, run_capture_cli
from rumen.capture.models import (
    CAPTURE_SCHEMA,
    ActionKind,
    CaptureError,
    CaptureMode,
    CaptureRequest,
    CaptureResponse,
    CaptureValidationError,
    TaskStoreUnavailableError,
)
from rumen.capture.service import (
    CAPTURE_SOURCE_NAME,
    BdTaskStoreAdapter,
    BeadsCurateAdapter,
    CaptureRecord,
    CaptureService,
    CurationPort,
    TaskStorePort,
)
from rumen.capture.skill_cli import run_capture_skill


def __getattr__(name: str):
    if name == "build_capture_mcp_server":
        from rumen.capture.mcp_tool import build_capture_mcp_server

        return build_capture_mcp_server
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CAPTURE_SCHEMA",
    "CAPTURE_SOURCE_NAME",
    "ActionKind",
    "BdTaskStoreAdapter",
    "BeadsCurateAdapter",
    "CaptureError",
    "CaptureMode",
    "CaptureRecord",
    "CaptureRequest",
    "CaptureResponse",
    "CaptureService",
    "CaptureValidationError",
    "CurationPort",
    "TaskStorePort",
    "TaskStoreUnavailableError",
    "build_capture_mcp_server",
    "build_capture_parser",
    "request_from_namespace",
    "run_capture_cli",
    "run_capture_skill",
]
