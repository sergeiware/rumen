"""Render an existing digest and hand its durable edition to the configured delivery adapter."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from html import escape
from importlib import import_module
from typing import TYPE_CHECKING, Protocol
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from rumen.config import DigestEmailConfig
    from rumen.storage import CurationStore, StoredDigest


@dataclass(frozen=True, slots=True)
class RenderedDigest:
    subject: str
    html: str
    text: str


class DigestTransport(Protocol):
    def send(self, digest: RenderedDigest, idempotency_key: str) -> str: ...


class DigestEditionStore(Protocol):
    def record_attempt(self, edition_id: str) -> None: ...

    def record_failure(self, edition_id: str, error: str) -> None: ...

    def record_sent(self, edition_id: str, provider_message_id: str) -> None: ...


class DigestDelivery(Protocol):
    def __call__(
        self,
        edition_id: str,
        digest: RenderedDigest,
        idempotency_key: str,
        *,
        store: DigestEditionStore,
    ) -> None: ...


class DigestAlreadySent(Exception):
    """Another delivery recorded success before this attempt started."""


class TransientDigestDeliveryError(Exception):
    """An adapter reports that the same request may succeed on retry."""


_INLINE = re.compile(
    r"\[(?P<label>[^\[\]\n]+)\]\((?P<url>(?:[^\s()]|\([^\s()]*\))+)\)"
    r"|\*\*(?P<strong>[^*]+)\*\*|`(?P<code>[^`]+)`"
)


def _safe_link(url: str) -> bool:
    try:
        parts = urlsplit(url)
        return parts.scheme in {"http", "https"} and bool(parts.hostname)
    except ValueError:
        return False


def _render_line(line: str) -> tuple[str, str]:
    html_parts = []
    plain_parts = []
    start = 0
    for token in _INLINE.finditer(line):
        html_parts.append(escape(line[start : token.start()]))
        plain_parts.append(line[start : token.start()])
        if (url := token["url"]) is not None:
            label = token["label"]
            if _safe_link(url):
                html_parts.append(f'<a href="{escape(url)}">{escape(label)}</a>')
                plain_parts.append(f"{label} ({url})")
            else:
                html_parts.append(escape(label))
                plain_parts.append(label)
        else:
            tag = token.lastgroup
            value = token[tag]
            html_parts.append(f"<{tag}>{escape(value)}</{tag}>")
            plain_parts.append(value)
        start = token.end()
    html_parts.append(escape(line[start:]))
    plain_parts.append(line[start:])
    return "".join(html_parts), "".join(plain_parts)


def render_digest(digest: StoredDigest) -> RenderedDigest:
    start = digest.period_start.astimezone(UTC).date()
    end = digest.period_end.astimezone(UTC).date()
    subject = f"Rumen digest · {start} to {end}"
    html_lines = [
        "<!doctype html>",
        '<html lang="en">',
        '<head><meta charset="utf-8"></head>',
        "<body>",
    ]
    plain_lines = []
    for line in digest.content_markdown.splitlines():
        heading = re.match(r"^(#{1,6})\s+(.*)$", line)
        if heading:
            level = len(heading[1])
            html, plain = _render_line(heading[2])
            html_lines.append(f"<h{level}>{html}</h{level}>")
        else:
            html, plain = _render_line(line)
            if line:
                html_lines.append(f"<p>{html}</p>")
        plain_lines.append(plain)
    html_lines.extend(["</body>", "</html>"])
    return RenderedDigest(subject, "\n".join(html_lines), "\n".join(plain_lines))


def _load_delivery(config: DigestEmailConfig) -> DigestDelivery:
    module, _, attribute = config.transport.rpartition(".")
    factory = getattr(import_module(module), attribute)
    return factory(recipient=config.recipient, sender=config.sender)


def send_digest(
    store: CurationStore, config: DigestEmailConfig, period_start: datetime, period_end: datetime
) -> tuple[int, str]:
    """Deliver a committed edition. Re-run digest-send for the same period after interruption.

    The saved payload and provider key survive a crash after provider acceptance.
    """
    edition = store.find_digest_edition(period_start, period_end)
    if edition is None:
        digest = store.find_digest(period_start, period_end)
        if digest is None:
            return 1, "No stored digest for this period."
        rendered = render_digest(digest)
        encoded = json.dumps(
            [rendered.subject, rendered.html, rendered.text], ensure_ascii=False
        ).encode()
        content_sha256 = sha256(encoded).hexdigest()
        period = f"{period_start.isoformat()}/{period_end.isoformat()}"
        key = sha256(f"{period}{content_sha256}".encode()).hexdigest()
        edition = store.create_digest_edition(
            period_start, period_end, rendered, content_sha256=content_sha256, idempotency_key=key
        )
    if edition.status == "sent":
        return 0, "Digest already sent."

    key = edition.idempotency_key
    try:
        delivery = _load_delivery(config)
        delivery(key, edition.digest, key, store=store)
    except DigestAlreadySent:
        return 0, "Digest already sent."
    except Exception as error:
        store.record_failure(key, "delivery failed")
        if isinstance(error, (TransientDigestDeliveryError, ConnectionError, TimeoutError)):
            return 75, "Digest delivery failed (transient)."
        return 1, "Digest delivery failed."
    return 0, "Digest sent."
