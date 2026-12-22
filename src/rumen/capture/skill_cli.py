"""Shared skill CLI library wrapping the core capture service."""

from __future__ import annotations

import io
import json
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from rumen.capture.cli import run_capture_cli
from rumen.capture.models import CaptureError, CaptureRequest
from rumen.capture.service import CaptureService


def run_capture_skill(
    request_or_argv: CaptureRequest | dict[str, Any] | Sequence[str],
    *,
    service: CaptureService,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Execute a capture from a skill surface and return the canonical response dict."""
    if isinstance(request_or_argv, CaptureRequest):
        return service.capture(request_or_argv, now=now).to_dict()
    if isinstance(request_or_argv, dict):
        request = CaptureRequest.from_dict(request_or_argv)
        return service.capture(request, now=now).to_dict()
    stdout = io.StringIO()
    stderr = io.StringIO()
    exit_code = run_capture_cli(
        request_or_argv,
        service=service,
        stdout=stdout,
        stderr=stderr,
        now=now,
    )
    if exit_code != 0:
        err_text = stderr.getvalue().strip()
        try:
            err_payload = json.loads(err_text)
        except ValueError:
            raise CaptureError("bad_request", err_text or "capture skill failed") from None
        raise CaptureError(
            str(err_payload.get("error", "bad_request")),
            str(err_payload.get("message", "capture skill failed")),
        )
    return json.loads(stdout.getvalue())
