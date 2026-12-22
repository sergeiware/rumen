"""End-to-end tests for CrawlEngine, graze CLI, and graze-mcp stdio server."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from typing import Any

import pytest

from graze.cli import main as cli_main
from graze.config import (
    GrazeConfig,
    PatternConfig,
    ProfileConfig,
    RunConfig,
    SinksConfig,
    TopicsConfig,
)
from graze.engine import EXIT_OK, EXIT_TRANSIENT, CrawlEngine
from graze.mcp_server import GrazeMcpServer
from graze.models import ChallengeSignal
from graze.sources.base import ProfileSummary, SourceItem


class FakeSourceAdapter:
    """Deterministic in-memory SourceAdapter for end-to-end engine testing."""

    source_name = "fake_web"

    def __init__(self, items: list[SourceItem]) -> None:
        self._items = items

    async def fetch_feed(
        self,
        *,
        limit: int = 50,
        cursor: str | None = None,
        **kwargs: Any,
    ) -> list[SourceItem]:
        return self._items[:limit]

    async def search(
        self,
        query: str,
        *,
        limit: int = 50,
        **kwargs: Any,
    ) -> list[SourceItem]:
        q = query.lower()
        matched = [
            item
            for item in self._items
            if q in item.title.lower()
            or q in item.text.lower()
            or q in " ".join(item.topics).lower()
        ]
        return matched[:limit]

    async def fetch_thread(
        self,
        item_id: str,
        *,
        limit: int = 50,
        **kwargs: Any,
    ) -> list[SourceItem]:
        return []

    async def fetch_profile(
        self,
        handle: str,
        *,
        limit: int = 20,
        **kwargs: Any,
    ) -> ProfileSummary:
        return ProfileSummary(source=self.source_name, handle=handle)


def _sample_items() -> list[SourceItem]:
    return [
        SourceItem(
            source="fake_web",
            external_id="item-1",
            url="https://example.com/agent-memory",
            title="Agent Memory Architectures in 2026",
            text="Practical notes on graph memory and https://github.com/acme/mem-graph",
            author="Alice Builder",
            author_handle="alice",
            topics=["agent memory", "ai"],
            links=["https://github.com/acme/mem-graph"],
        ),
        SourceItem(
            source="fake_web",
            external_id="item-2",
            url="https://example.com/cdp-guide",
            title="Background CDP Automation Patterns",
            text="Using Target.createTarget with background=True for headless scraping.",
            author="Bob Dev",
            author_handle="bob",
            topics=["cdp"],
            links=["https://example.com/cdp-spec"],
        ),
    ]


def test_crawl_engine_end_to_end_run_and_digests(tmp_path: Path) -> None:
    async def _run() -> None:
        config = GrazeConfig(
            run=RunConfig(
                db_path=str(tmp_path / "graze.db"),
                diagnostics_dir=str(tmp_path / "diag"),
                dry_run=False,
                max_total_items=20,
            ),
            patterns=[
                PatternConfig(
                    name="fake_breadth",
                    kind="breadth",
                    source="fake_web",
                    max_items=10,
                )
            ],
            topics=TopicsConfig(static_topics=["agent memory", "cdp"]),
            sinks=SinksConfig(
                email_digest_dir=str(tmp_path / "email"),
                substack_draft_dir=str(tmp_path / "substack"),
            ),
        )
        config.actions.chrome_export_path = str(tmp_path / "exports" / "bookmarks.html")

        with CrawlEngine(
            config, adapters={"fake_web": FakeSourceAdapter(_sample_items())}
        ) as engine:
            run = await engine.run()
            assert run.status == "completed"
            assert run.items_discovered >= 2
            assert run.items_new == 2

            stored = engine.store.list_items()
            assert len(stored) == 2
            assert any("agent memory" in item.topics for item in stored)

            digests = await engine.compile_digests(run=run)
            assert digests["item_count"] == 2
            assert Path(digests["email"]["html_path"]).exists()
            assert Path(digests["substack"]["markdown_path"]).exists()
            assert digests["chrome_bookmarks"]["status"] == "exported"

            status = engine.status()
            assert status["items_total"] == 2
            assert status["items_by_source"]["fake_web"] == 2

            code, report = engine.doctor()
            assert code == EXIT_OK
            assert report["ok"] is True

    asyncio.run(_run())


def test_crawl_engine_doctor_reports_open_circuit(tmp_path: Path) -> None:
    config = GrazeConfig(
        run=RunConfig(db_path=str(tmp_path / "graze.db"), diagnostics_dir=str(tmp_path / "diag")),
        profiles=[
            ProfileConfig(
                id="account_a",
                source="twitter",
                user_data_dir=str(tmp_path / "prof"),
                enabled=True,
            )
        ],
    )

    with CrawlEngine(config, adapters={}) as engine:
        engine.pacing.circuit_breaker.evaluate_signal(
            ChallengeSignal(
                profile_id="account_a",
                url="https://x.com/account/access",
                status_code=200,
            )
        )
        code, report = engine.doctor()
        assert code == EXIT_TRANSIENT
        assert report["ok"] is False
        assert report["circuits"]["open"]


def test_cli_doctor_status_and_plugin_build(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path = tmp_path / "graze.toml"
    cfg_path.write_text(
        f"""
[run]
db_path = "{tmp_path / "graze.db"}"
diagnostics_dir = "{tmp_path / "diag"}"
dry_run = true
""".strip()
        + "\n",
        encoding="utf-8",
    )

    assert cli_main(["doctor", "--config", str(cfg_path), "--json"]) == EXIT_OK
    doctor_out = json.loads(capsys.readouterr().out)
    assert doctor_out["ok"] is True

    assert cli_main(["status", "--config", str(cfg_path), "--json"]) == EXIT_OK
    status_out = json.loads(capsys.readouterr().out)
    assert status_out["items_total"] == 0

    out_dir = tmp_path / "dist"
    assert cli_main(["plugin", "build", "--out", str(out_dir), "--json"]) == EXIT_OK
    built = json.loads(capsys.readouterr().out)
    assert set(built.keys()) == {"claude-code", "codex", "gemini"}
    for path_str in built.values():
        assert Path(path_str).exists()


def test_mcp_server_initialize_list_and_call(tmp_path: Path) -> None:
    async def _run() -> None:
        config = GrazeConfig(
            run=RunConfig(
                db_path=str(tmp_path / "graze.db"), diagnostics_dir=str(tmp_path / "diag")
            ),
            patterns=[
                PatternConfig(name="fake_b", kind="breadth", source="fake_web", max_items=10)
            ],
            topics=TopicsConfig(static_topics=["agent memory"]),
            sinks=SinksConfig(
                email_digest_dir=str(tmp_path / "email"),
                substack_draft_dir=str(tmp_path / "substack"),
            ),
        )
        config.actions.chrome_export_path = str(tmp_path / "exports" / "bookmarks.html")

        with CrawlEngine(
            config, adapters={"fake_web": FakeSourceAdapter(_sample_items())}
        ) as engine:
            await engine.run()
            server = GrazeMcpServer(engine)
            requests = [
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "graze_search", "arguments": {"query": "memory"}},
                },
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {"name": "graze_status", "arguments": {}},
                },
            ]
            stdin = io.StringIO("\n".join(json.dumps(r) for r in requests) + "\n")
            stdout = io.StringIO()
            handled = await server.serve_streams(stdin, stdout)
            assert handled == 4

            responses = [
                json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()
            ]
            assert len(responses) == 4
            assert responses[0]["result"]["serverInfo"]["name"] == "graze-mcp"
            tool_names = {t["name"] for t in responses[1]["result"]["tools"]}
            assert {"graze_status", "graze_search", "graze_explore", "graze_digest"} <= tool_names
            search_payload = json.loads(responses[2]["result"]["content"][0]["text"])
            assert search_payload["count"] == 1
            assert search_payload["items"][0]["source_id"] == "item-1"
            status_payload = json.loads(responses[3]["result"]["content"][0]["text"])
            assert status_payload["items_total"] == 2

    asyncio.run(_run())


class FailingSourceAdapter:
    """Adapter that simulates an HTTP 403/500 failure for isolation testing."""

    source_name = "broken_web"

    async def fetch_feed(
        self, *, limit: int = 50, cursor: str | None = None, **kwargs: Any
    ) -> list[SourceItem]:
        raise RuntimeError("403 Forbidden")

    async def search(self, query: str, *, limit: int = 50, **kwargs: Any) -> list[SourceItem]:
        raise RuntimeError("403 Forbidden")

    async def fetch_thread(
        self, item_id: str, *, limit: int = 50, **kwargs: Any
    ) -> list[SourceItem]:
        return []

    async def fetch_profile(self, handle: str, *, limit: int = 20, **kwargs: Any) -> ProfileSummary:
        return ProfileSummary(source=self.source_name, handle=handle)


def test_crawl_engine_isolates_failing_source_from_healthy_source(tmp_path: Path) -> None:
    async def _run() -> None:
        config = GrazeConfig(
            run=RunConfig(
                db_path=str(tmp_path / "graze.db"),
                diagnostics_dir=str(tmp_path / "diag"),
                dry_run=True,
                max_total_items=20,
            ),
            patterns=[
                PatternConfig(name="broken_p", kind="breadth", source="broken_web", max_items=5),
                PatternConfig(name="healthy_p", kind="breadth", source="fake_web", max_items=5),
            ],
            topics=TopicsConfig(static_topics=["agent memory"]),
        )
        with CrawlEngine(
            config,
            adapters={
                "broken_web": FailingSourceAdapter(),
                "fake_web": FakeSourceAdapter(_sample_items()),
            },
        ) as engine:
            run = await engine.run()
            assert run.status == "completed"
            assert run.items_new == 2
            assert "broken_p" in run.metadata["source_errors"]

    asyncio.run(_run())
