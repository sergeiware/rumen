"""Thin CLI wrapper over the core capture service."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import datetime
from typing import TextIO

from rumen.capture.models import CaptureError, CaptureRequest
from rumen.capture.service import CaptureService


def build_capture_parser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    target = parser or argparse.ArgumentParser(
        prog="rumen capture",
        description="Capture a link or note into knowledge curation and the task store.",
    )
    target.add_argument("--title", required=True, help="Capture title")
    target.add_argument("--url", default=None, help="Source URL to capture")
    target.add_argument("--notes", default="", help="Optional notes or context")
    target.add_argument(
        "--mode",
        choices=("new_task", "relate"),
        default="new_task",
        help="Capture mode: new_task or relate",
    )
    target.add_argument(
        "--target-task-id",
        default=None,
        help="Existing task id when --mode relate is used",
    )
    target.add_argument(
        "--action-kind",
        choices=("research", "follow_up"),
        default="research",
        help="Action item kind for relate mode",
    )
    target.add_argument(
        "--create-child",
        action="store_true",
        help="Also create a child task under --target-task-id in relate mode",
    )
    target.add_argument(
        "--label",
        action="append",
        dest="labels",
        default=[],
        help="Label to apply (repeatable)",
    )
    target.add_argument("--type", dest="issue_type", default="task", help="Task type")
    target.add_argument("--idempotency-key", default=None, help="Idempotency key")
    target.add_argument("--source-hint", default=None, help="Optional originating surface hint")
    return target


def request_from_namespace(args: argparse.Namespace) -> CaptureRequest:
    return CaptureRequest.from_dict(
        {
            "title": args.title,
            "url": args.url,
            "notes": args.notes,
            "mode": args.mode,
            "target_task_id": args.target_task_id,
            "action_kind": args.action_kind,
            "create_child": bool(args.create_child),
            "labels": list(args.labels or ()),
            "issue_type": args.issue_type,
            "idempotency_key": args.idempotency_key,
            "source_hint": args.source_hint,
        }
    )


def run_capture_cli(
    argv: Sequence[str],
    *,
    service: CaptureService,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    now: datetime | None = None,
) -> int:
    out = stdout or sys.stdout
    err = stderr or sys.stderr
    parser = build_capture_parser()
    try:
        args = parser.parse_args(list(argv))
        request = request_from_namespace(args)
        response = service.capture(request, now=now)
    except CaptureError as exc:
        err.write(json.dumps({"error": exc.code, "message": exc.message}) + "\n")
        return 2
    out.write(json.dumps(response.to_dict(), sort_keys=True) + "\n")
    return 0
