"""Bulk relevance scoring and scrubbed 0700 Tier-3 drift diagnostic capture."""

from __future__ import annotations

import asyncio
import json
import os
import re
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field

from graze.config import TriageConfig
from graze.models import DiscoveredItem, TriageEvent, new_id, utc_now
from graze.redaction import Redactor
from graze.store import GrazeStore

_WORD_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_\-]{2,}")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "have",
        "will",
        "your",
        "about",
        "into",
        "more",
        "just",
        "what",
        "when",
        "where",
        "which",
        "their",
        "there",
        "been",
        "were",
        "they",
        "them",
        "than",
        "then",
        "some",
        "very",
        "also",
        "https",
        "http",
        "www",
        "com",
    }
)


class TriageScore(BaseModel):
    """Relevance score and topic annotations for a discovered item."""

    score: float = Field(ge=0.0, le=1.0)
    matched_topics: list[str] = Field(default_factory=list)
    discovered_topics: list[str] = Field(default_factory=list)
    rationale: str = ""
    provider: str = "heuristic"


CodexRunner = Callable[[str], Awaitable[str]]
FrontierHook = Callable[[TriageEvent], Awaitable[None]]


class TriageAgent:
    """Provides local/Codex bulk scoring and scrubbed Tier-3 drift diagnostic capture."""

    def __init__(
        self,
        config: TriageConfig,
        *,
        redactor: Redactor | None = None,
        diagnostics_dir: str | Path = "~/.local/state/graze/diagnostics",
        store: GrazeStore | None = None,
        http_client: httpx.AsyncClient | None = None,
        codex_runner: CodexRunner | None = None,
        frontier_hook: FrontierHook | None = None,
    ) -> None:
        self._config = config
        self._redactor = redactor or Redactor()
        self._diagnostics_dir = Path(os.path.expandvars(str(diagnostics_dir))).expanduser()
        self._store = store
        self._http_client = http_client
        self._codex_runner = codex_runner
        self._frontier_hook = frontier_hook

    async def score_item(
        self,
        item: DiscoveredItem,
        seed_topics: Sequence[str] = (),
    ) -> TriageScore:
        """Score an item using the configured bulk provider with heuristic fallback."""
        provider = self._config.bulk_provider
        if provider == "ollama":
            try:
                return await self._score_with_ollama(item, seed_topics)
            except (httpx.HTTPError, ValueError, KeyError, json.JSONDecodeError):
                return self._score_heuristic(item, seed_topics)
        if provider == "codex":
            try:
                return await self._score_with_codex(item, seed_topics)
            except (OSError, RuntimeError, ValueError, KeyError, json.JSONDecodeError):
                return self._score_heuristic(item, seed_topics)
        return self._score_heuristic(item, seed_topics)

    def _score_heuristic(
        self,
        item: DiscoveredItem,
        seed_topics: Sequence[str],
    ) -> TriageScore:
        haystack = f"{item.title} {item.body} {' '.join(item.topics)}".lower()
        matched: list[str] = []
        for topic in seed_topics:
            cleaned = topic.strip()
            if not cleaned:
                continue
            lowered = cleaned.lower()
            if lowered in haystack:
                matched.append(cleaned)
                continue
            tokens = [tok for tok in _WORD_RE.findall(lowered) if tok not in _STOPWORDS]
            if tokens and all(tok in haystack for tok in tokens):
                matched.append(cleaned)

        base_score = 0.25
        if matched:
            base_score += min(0.50, 0.25 * len(matched))
        if item.lead_urls:
            base_score += 0.15
        if any("github.com" in link.lower() for link in item.lead_urls):
            base_score += 0.10
        if len(item.body) >= 120:
            base_score += 0.05

        discovered = self._extract_candidate_topics(item, matched)
        clamped = round(max(0.0, min(1.0, base_score)), 4)
        return TriageScore(
            score=clamped,
            matched_topics=matched,
            discovered_topics=discovered,
            rationale="heuristic topic and lead signal match",
            provider="heuristic",
        )

    def _build_scoring_prompt(
        self,
        item: DiscoveredItem,
        seed_topics: Sequence[str],
    ) -> str:
        safe_title = self._redactor.redact_text(item.title)
        safe_body = self._redactor.redact_text(item.body)[:1200]
        safe_urls = [self._redactor.redact_text(url) for url in item.lead_urls[:5]]
        payload = {
            "seed_topics": list(seed_topics),
            "item": {
                "source": item.source,
                "title": safe_title,
                "body": safe_body,
                "lead_urls": safe_urls,
            },
        }
        return (
            "Score this item's relevance to seed_topics as JSON with keys: "
            "score (0.0-1.0), matched_topics (list[str]), discovered_topics (list[str]), "
            f"rationale (str). Input: {json.dumps(payload, ensure_ascii=False)}"
        )

    async def _score_with_ollama(
        self,
        item: DiscoveredItem,
        seed_topics: Sequence[str],
    ) -> TriageScore:
        prompt = self._build_scoring_prompt(item, seed_topics)
        url = f"{self._config.ollama_base_url.rstrip('/')}/api/generate"
        body = {
            "model": self._config.ollama_model,
            "prompt": prompt,
            "format": "json",
            "stream": False,
        }
        if self._http_client is not None:
            response = await self._http_client.post(url, json=body, timeout=20.0)
        else:
            async with httpx.AsyncClient(timeout=20.0) as client:
                response = await client.post(url, json=body)
        response.raise_for_status()
        data = response.json()
        raw_text = data.get("response", "")
        parsed = json.loads(raw_text) if isinstance(raw_text, str) else raw_text
        return _parse_triage_score(parsed, provider="ollama")

    async def _score_with_codex(
        self,
        item: DiscoveredItem,
        seed_topics: Sequence[str],
    ) -> TriageScore:
        prompt = self._build_scoring_prompt(item, seed_topics)
        if self._codex_runner is not None:
            raw_output = await self._codex_runner(prompt)
        else:
            raw_output = await _run_codex_cli(prompt)
        parsed = json.loads(raw_output)
        return _parse_triage_score(parsed, provider="codex")

    async def capture_drift_diagnostics(
        self,
        *,
        source: str,
        intent: str,
        reason: str,
        run_id: str = "",
        screenshot_bytes: bytes | None = None,
        axtree: list[dict[str, Any]] | None = None,
        page_url: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> TriageEvent:
        """Write scrubbed screenshot, AXTree, and report artifacts into a 0700 directory."""
        event_id = new_id()
        safe_slug = re.sub(r"[^a-zA-Z0-9_\-]+", "_", f"{source}_{intent}_{event_id[:8]}").strip("_")
        diag_dir = self._redactor.create_diagnostic_dir(self._diagnostics_dir, subdir=safe_slug)

        screenshot_path = ""
        if screenshot_bytes:
            shot_file = diag_dir / "screenshot.png"
            shot_file.write_bytes(screenshot_bytes)
            os.chmod(shot_file, 0o600)
            screenshot_path = str(shot_file)

        axtree_path = ""
        if axtree is not None:
            scrubbed_tree = self._redactor.redact_value(axtree)
            tree_file = diag_dir / "axtree.json"
            tree_file.write_text(
                json.dumps(scrubbed_tree, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.chmod(tree_file, 0o600)
            axtree_path = str(tree_file)

        safe_reason = self._redactor.redact_text(reason)
        safe_url = self._redactor.redact_text(page_url)
        safe_meta = self._redactor.redact_value(metadata or {})

        report = {
            "event_id": event_id,
            "run_id": run_id,
            "source": source,
            "intent": intent,
            "reason": safe_reason,
            "page_url": safe_url,
            "screenshot_path": screenshot_path,
            "axtree_path": axtree_path,
            "created_at": utc_now().isoformat(),
            "metadata": safe_meta,
        }
        report_file = diag_dir / "report.json"
        report_file.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.chmod(report_file, 0o600)

        event = TriageEvent(
            event_id=event_id,
            run_id=run_id,
            source=source,
            intent=intent,
            severity="error",
            kind="ui_drift",
            summary=safe_reason,
            diagnostic_dir=str(diag_dir),
            screenshot_path=screenshot_path,
            axtree_path=axtree_path,
            metadata={"page_url": safe_url, **safe_meta},
        )
        if self._store is not None:
            self._store.record_triage_event(event)
        if self._config.frontier_triage_enabled and self._frontier_hook is not None:
            await self._frontier_hook(event)
        return event

    @staticmethod
    def _extract_candidate_topics(
        item: DiscoveredItem,
        already_matched: Sequence[str],
    ) -> list[str]:
        matched_lower = {topic.lower() for topic in already_matched}
        counts: dict[str, int] = {}
        for token in _WORD_RE.findall(f"{item.title} {item.body}"):
            lowered = token.lower()
            if lowered in _STOPWORDS or lowered in matched_lower or lowered.isdigit():
                continue
            counts[lowered] = counts.get(lowered, 0) + 1
        ranked = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
        return [word for word, _ in ranked[:5]]


def _parse_triage_score(parsed: dict[str, Any], *, provider: str) -> TriageScore:
    raw_score = float(parsed.get("score", 0.0))
    clamped = max(0.0, min(1.0, raw_score))
    return TriageScore(
        score=clamped,
        matched_topics=[str(topic) for topic in parsed.get("matched_topics", [])],
        discovered_topics=[str(topic) for topic in parsed.get("discovered_topics", [])],
        rationale=str(parsed.get("rationale", "")),
        provider=provider,
    )


async def _run_codex_cli(prompt: str) -> str:
    proc = await asyncio.create_subprocess_exec(
        "codex",
        "exec",
        prompt,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=45.0)
    if proc.returncode != 0:
        raise RuntimeError(f"codex exec failed with status {proc.returncode}: {stderr.decode()}")
    return stdout.decode("utf-8").strip()
