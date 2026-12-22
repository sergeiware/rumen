"""Self-contained Markdown/HTML email digest compiler and SMTP/Resend transports."""

from __future__ import annotations

import hashlib
import html
import smtplib
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Protocol

import httpx


@dataclass(frozen=True)
class RenderedEmailDigest:
    subject: str
    markdown: str
    html_body: str
    item_count: int
    idempotency_key: str
    generated_at: datetime


class EmailTransport(Protocol):
    def send(
        self,
        *,
        sender: str,
        recipients: Sequence[str],
        digest: RenderedEmailDigest,
    ) -> dict[str, Any]: ...


def _attr(item: Any, name: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(name, default)
    return getattr(item, name, default)


class EmailDigestCompiler:
    name = "email_digest"

    def __init__(
        self, output_dir: Path | None = None, *, title: str = "graze Daily Digest"
    ) -> None:
        self._output_dir = output_dir
        self._title = title

    def compile(
        self,
        items: Sequence[Any],
        *,
        generated_at: datetime | None = None,
    ) -> RenderedEmailDigest:
        now = generated_at or datetime.now(UTC)
        date_label = now.strftime("%Y-%m-%d")
        subject = f"{self._title} — {date_label} ({len(items)} items)"

        grouped: dict[str, list[Any]] = defaultdict(list)
        for item in items:
            topics = _attr(item, "topics") or []
            bucket = topics[0] if topics else (_attr(item, "source") or "general")
            grouped[str(bucket)].append(item)

        md_lines = [f"# {self._title} ({date_label})", ""]
        html_parts = [
            f"<h1>{html.escape(self._title)} ({html.escape(date_label)})</h1>",
        ]

        if not items:
            md_lines.append("_No new items discovered in this window._")
            html_parts.append("<p><em>No new items discovered in this window.</em></p>")
        else:
            for bucket in sorted(grouped):
                bucket_items = sorted(
                    grouped[bucket],
                    key=lambda x: float(_attr(x, "score", 0.0) or 0.0),
                    reverse=True,
                )
                md_lines.append(f"## {bucket}")
                md_lines.append("")
                html_parts.append(f"<h2>{html.escape(bucket)}</h2><ul>")
                for item in bucket_items:
                    title = str(_attr(item, "title") or _attr(item, "url") or "Untitled").strip()
                    url = str(_attr(item, "url") or "").strip()
                    source = str(_attr(item, "source") or "unknown")
                    excerpt = str(_attr(item, "body") or _attr(item, "content") or "").strip()[:240]
                    if url:
                        md_lines.append(f"- **[{title}]({url})** (`{source}`)")
                        link_html = (
                            f'<a href="{html.escape(url, quote=True)}">{html.escape(title)}</a>'
                        )
                    else:
                        md_lines.append(f"- **{title}** (`{source}`)")
                        link_html = html.escape(title)
                    if excerpt:
                        md_lines.append(f"  - {excerpt}")
                        html_parts.append(
                            f"<li><strong>{link_html}</strong> (<code>{html.escape(source)}</code>)"
                            f"<br>{html.escape(excerpt)}</li>"
                        )
                    else:
                        html_parts.append(
                            f"<li><strong>{link_html}</strong> (<code>{html.escape(source)}</code>)</li>"
                        )
                md_lines.append("")
                html_parts.append("</ul>")

        markdown = "\n".join(md_lines).rstrip() + "\n"
        html_body = "\n".join(html_parts) + "\n"
        key = hashlib.sha256(f"{date_label}:{markdown}".encode()).hexdigest()
        return RenderedEmailDigest(
            subject=subject,
            markdown=markdown,
            html_body=html_body,
            item_count=len(items),
            idempotency_key=key,
            generated_at=now,
        )

    def write(self, items: Sequence[Any]) -> dict[str, Any]:
        digest = self.compile(items)
        paths: dict[str, str] = {}
        if self._output_dir is not None:
            self._output_dir.mkdir(parents=True, exist_ok=True)
            stamp = digest.generated_at.strftime("%Y-%m-%d")
            md_path = self._output_dir / f"graze-digest-{stamp}.md"
            html_path = self._output_dir / f"graze-digest-{stamp}.html"
            md_path.write_text(digest.markdown, encoding="utf-8")
            html_path.write_text(digest.html_body, encoding="utf-8")
            paths = {"markdown_path": str(md_path), "html_path": str(html_path)}
        return {
            "subject": digest.subject,
            "item_count": digest.item_count,
            "idempotency_key": digest.idempotency_key,
            **paths,
        }


class SmtpTransport:
    def __init__(
        self,
        *,
        host: str,
        port: int = 587,
        username: str | None = None,
        password: str | None = None,
        use_tls: bool = True,
    ) -> None:
        self._host = host
        self._port = port
        self._username = username
        self._password = password
        self._use_tls = use_tls

    def send(
        self,
        *,
        sender: str,
        recipients: Sequence[str],
        digest: RenderedEmailDigest,
    ) -> dict[str, Any]:
        message = EmailMessage()
        message["Subject"] = digest.subject
        message["From"] = sender
        message["To"] = ", ".join(recipients)
        message["X-Graze-Idempotency-Key"] = digest.idempotency_key
        message.set_content(digest.markdown)
        message.add_alternative(digest.html_body, subtype="html")
        with smtplib.SMTP(self._host, self._port, timeout=20) as client:
            if self._use_tls:
                client.starttls()
            if self._username and self._password:
                client.login(self._username, self._password)
            client.send_message(message)
        return {"transport": "smtp", "idempotency_key": digest.idempotency_key, "sent": True}


class ResendTransport:
    def __init__(self, *, api_key: str, endpoint: str = "https://api.resend.com/emails") -> None:
        self._api_key = api_key
        self._endpoint = endpoint

    def send(
        self,
        *,
        sender: str,
        recipients: Sequence[str],
        digest: RenderedEmailDigest,
    ) -> dict[str, Any]:
        response = httpx.post(
            self._endpoint,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Idempotency-Key": digest.idempotency_key,
            },
            json={
                "from": sender,
                "to": list(recipients),
                "subject": digest.subject,
                "text": digest.markdown,
                "html": digest.html_body,
            },
            timeout=20.0,
        )
        response.raise_for_status()
        return {"transport": "resend", "idempotency_key": digest.idempotency_key, "sent": True}
