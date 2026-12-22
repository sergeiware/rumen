"""Substack-ready HTML and Markdown draft compiler (draft-only by default, never auto-publishes)."""

from __future__ import annotations

import html
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SubstackDraft:
    title: str
    subtitle: str
    markdown: str
    html_body: str
    item_count: int
    generated_at: datetime


def _attr(item: Any, name: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(name, default)
    return getattr(item, name, default)


class SubstackDraftCompiler:
    name = "substack_draft"

    def __init__(self, output_dir: Path, *, publication_title: str = "Daily Signal Digest") -> None:
        self._output_dir = output_dir
        self._publication_title = publication_title

    def compile(
        self,
        items: Sequence[Any],
        *,
        generated_at: datetime | None = None,
    ) -> SubstackDraft:
        now = generated_at or datetime.now(UTC)
        date_label = now.strftime("%Y-%m-%d")
        title = f"{self._publication_title} — {date_label}"
        subtitle = f"{len(items)} curated discoveries across social and web feeds"

        grouped: dict[str, list[Any]] = defaultdict(list)
        for item in items:
            topics = _attr(item, "topics") or []
            section = topics[0] if topics else (_attr(item, "source") or "Highlights")
            grouped[str(section)].append(item)

        md_lines = [f"# {title}", "", f"*{subtitle}*", ""]
        html_parts = [
            f"<h1>{html.escape(title)}</h1>",
            f"<p><em>{html.escape(subtitle)}</em></p>",
        ]

        for section in sorted(grouped):
            md_lines.append(f"## {section}")
            md_lines.append("")
            html_parts.append(f"<h2>{html.escape(section)}</h2>")
            for item in sorted(
                grouped[section],
                key=lambda x: float(_attr(x, "score", 0.0) or 0.0),
                reverse=True,
            ):
                item_title = str(_attr(item, "title") or _attr(item, "url") or "Untitled").strip()
                url = str(_attr(item, "url") or "").strip()
                body = str(_attr(item, "body") or _attr(item, "content") or "").strip()[:400]
                links = _attr(item, "lead_urls") or _attr(item, "links") or []
                if url:
                    md_lines.append(f"### [{item_title}]({url})")
                    html_parts.append(
                        f'<h3><a href="{html.escape(url, quote=True)}">{html.escape(item_title)}</a></h3>'
                    )
                else:
                    md_lines.append(f"### {item_title}")
                    html_parts.append(f"<h3>{html.escape(item_title)}</h3>")
                if body:
                    md_lines.append("")
                    md_lines.append(body)
                    html_parts.append(f"<p>{html.escape(body)}</p>")
                if links:
                    md_lines.append("")
                    md_lines.append("Linked resources:")
                    html_parts.append("<ul>")
                    for link in links[:5]:
                        md_lines.append(f"- {link}")
                        html_parts.append(
                            f'<li><a href="{html.escape(str(link), quote=True)}">'
                            f"{html.escape(str(link))}</a></li>"
                        )
                    html_parts.append("</ul>")
                md_lines.append("")

        return SubstackDraft(
            title=title,
            subtitle=subtitle,
            markdown="\n".join(md_lines).rstrip() + "\n",
            html_body="\n".join(html_parts) + "\n",
            item_count=len(items),
            generated_at=now,
        )

    def write(self, items: Sequence[Any]) -> dict[str, Any]:
        draft = self.compile(items)
        self._output_dir.mkdir(parents=True, exist_ok=True)
        stamp = draft.generated_at.strftime("%Y-%m-%d")
        md_path = self._output_dir / f"substack-draft-{stamp}.md"
        html_path = self._output_dir / f"substack-draft-{stamp}.html"
        md_path.write_text(draft.markdown, encoding="utf-8")
        html_path.write_text(draft.html_body, encoding="utf-8")
        return {
            "title": draft.title,
            "item_count": draft.item_count,
            "markdown_path": str(md_path),
            "html_path": str(html_path),
            "published": False,
        }
