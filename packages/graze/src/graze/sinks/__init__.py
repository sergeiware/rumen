"""Sink protocols and digest compilers for graze."""

from __future__ import annotations

from graze.sinks.base import Sink
from graze.sinks.email_digest import (
    EmailDigestCompiler,
    RenderedEmailDigest,
    ResendTransport,
    SmtpTransport,
)
from graze.sinks.substack_digest import SubstackDraft, SubstackDraftCompiler

__all__ = [
    "EmailDigestCompiler",
    "RenderedEmailDigest",
    "ResendTransport",
    "Sink",
    "SmtpTransport",
    "SubstackDraft",
    "SubstackDraftCompiler",
]
