from __future__ import annotations

import asyncio
import json
import stat
from pathlib import Path
from typing import Any

from graze.config import (
    GrazeConfig,
    PacingConfig,
    PatternConfig,
    PrivacyConfig,
    ProfileConfig,
    RunConfig,
    TopicsConfig,
)
from graze.engine import CrawlEngine
from graze.pacing import PacingController
from graze.redaction import Redactor
from graze.sources.base import ProfileSummary, SourceItem
from graze.sources.twitter import TwitterAdapter


class CountingAdapter:
    def __init__(self, source_name: str = "hacker_news") -> None:
        self.source_name = source_name
        self.calls: list[str] = []

    async def fetch_feed(
        self, *, limit: int = 50, cursor: str | None = None, **kwargs: Any
    ) -> list[SourceItem]:
        self.calls.append("fetch_feed")
        return [
            SourceItem(
                source=self.source_name,
                external_id="feed-1",
                url="https://example.com/feed-1",
                title="Feed item",
                text="AI agent orchestration",
            )
        ]

    async def search(self, query: str, *, limit: int = 50, **kwargs: Any) -> list[SourceItem]:
        self.calls.append(f"search:{query}")
        return [
            SourceItem(
                source=self.source_name,
                external_id=f"search-{query}",
                url=f"https://example.com/{query}",
                title=f"Search {query}",
                text=f"Details about {query}",
            )
        ]

    async def fetch_thread(
        self, item_id: str, *, limit: int = 50, **kwargs: Any
    ) -> list[SourceItem]:
        self.calls.append(f"fetch_thread:{item_id}")
        return []

    async def fetch_profile(self, handle: str, *, limit: int = 20, **kwargs: Any) -> ProfileSummary:
        self.calls.append(f"fetch_profile:{handle}")
        return ProfileSummary(source=self.source_name, handle=handle)


class SimulatedDriftedDriver:
    def __init__(
        self, *, axtree: list[dict[str, Any]], screenshot: bytes = b"\x89PNG\r\n\x1a\nfakepng"
    ) -> None:
        self._axtree = axtree
        self._screenshot = screenshot
        self.capture_calls: int = 0

    async def capture_graphql(
        self, url: str, *, operations: tuple[str, ...] = ()
    ) -> list[dict[str, Any]]:
        self.capture_calls += 1
        return []

    async def query_selector(self, selector: str) -> dict[str, Any] | None:
        return None

    async def get_axtree(self) -> list[dict[str, Any]]:
        return list(self._axtree)

    async def capture_screenshot(self) -> bytes:
        return self._screenshot


class SimulatedHealthyTwitterDriver:
    def __init__(self) -> None:
        self.capture_calls: int = 0

    async def capture_graphql(
        self, url: str, *, operations: tuple[str, ...] = ()
    ) -> list[dict[str, Any]]:
        self.capture_calls += 1
        return [
            {
                "_operation": "HomeTimeline",
                "data": {
                    "tweet_results": {
                        "result": {
                            "rest_id": "9001",
                            "core": {
                                "user_results": {
                                    "result": {
                                        "rest_id": "u1",
                                        "legacy": {
                                            "screen_name": "public_builder",
                                            "name": "Public Builder",
                                        },
                                    }
                                }
                            },
                            "legacy": {
                                "id_str": "9001",
                                "full_text": "Open-source agent tooling benchmark",
                                "favorite_count": 42,
                            },
                        }
                    }
                },
            }
        ]

    async def query_selector(self, selector: str) -> dict[str, Any] | None:
        return {"selector": selector}

    async def get_axtree(self) -> list[dict[str, Any]]:
        return [{"nodeId": "1", "role": {"value": "article"}, "name": {"value": "tweet"}}]


async def _noop_sleep(_seconds: float) -> None:
    return None


def _base_config(
    tmp_path: Path,
    *,
    daily_read_budget: int,
    patterns: list[PatternConfig],
    identities_file: str = "",
) -> GrazeConfig:
    return GrazeConfig(
        run=RunConfig(
            db_path=str(tmp_path / "graze.db"),
            diagnostics_dir=str(tmp_path / "diagnostics"),
            dry_run=True,
            max_total_items=20,
        ),
        pacing=PacingConfig(
            read_delay_mean_s=0.0,
            read_delay_sigma=0.0,
            write_delay_mean_s=0.0,
            write_delay_sigma=0.0,
            pause_every_n=0,
            daily_read_budget=daily_read_budget,
        ),
        profiles=[
            ProfileConfig(
                id="acct_a",
                source="twitter",
                user_data_dir=str(tmp_path / "chrome-a"),
                enabled=True,
            )
        ],
        patterns=patterns,
        topics=TopicsConfig(static_topics=["agents", "rust"], discover_new_topics=False),
        privacy=PrivacyConfig(protected_identities_file=identities_file),
    )


def test_given_zero_read_budget_when_engine_runs_then_no_adapter_read_occurs(
    tmp_path: Path,
) -> None:
    adapter = CountingAdapter("hacker_news")
    cfg = _base_config(
        tmp_path,
        daily_read_budget=0,
        patterns=[
            PatternConfig(name="hn_breadth", kind="breadth", source="hacker_news", max_items=10)
        ],
    )
    with CrawlEngine(cfg, adapters={"hacker_news": adapter}) as engine:
        engine._pacing = PacingController(cfg.pacing, store=engine.store, sleep_fn=_noop_sleep)
        run = asyncio.run(engine.run(sources=["hacker_news"]))
        assert adapter.calls == []
        assert run.status == "halted"
        assert run.stop_reason.startswith("budget_exhausted:")
        assert engine.store.list_items() == []


def test_given_budget_exhausted_mid_pattern_when_engine_runs_then_stops_before_second_read(
    tmp_path: Path,
) -> None:
    adapter = CountingAdapter("hacker_news")
    cfg = _base_config(
        tmp_path,
        daily_read_budget=1,
        patterns=[
            PatternConfig(name="hn_breadth", kind="breadth", source="hacker_news", max_items=10)
        ],
    )
    with CrawlEngine(cfg, adapters={"hacker_news": adapter}) as engine:
        engine._pacing = PacingController(cfg.pacing, store=engine.store, sleep_fn=_noop_sleep)
        run = asyncio.run(engine.run(sources=["hacker_news"]))
        assert adapter.calls == ["fetch_feed"]
        assert run.status == "halted"
        assert run.stop_reason.startswith("budget_exhausted:")
        assert engine.pacing.used_budget_24h("public:hacker_news", "read") == 1


def test_given_interface_drift_on_simulated_driver_when_engine_runs_then_stops_with_scrubbed_diagnostics(
    tmp_path: Path,
) -> None:
    identities = tmp_path / "protected.txt"
    identities.write_text("secret_private_handle\nprotected-session-marker\n", encoding="utf-8")
    identities.chmod(0o600)

    drifted_driver = SimulatedDriftedDriver(
        axtree=[
            {
                "nodeId": "10",
                "role": {"value": "banner"},
                "name": {"value": "Account @secret_private_handle marker=protected-session-marker"},
            }
        ]
    )
    twitter_adapter = TwitterAdapter(driver=drifted_driver, profile_id="acct_a")
    second_adapter = CountingAdapter("hacker_news")

    cfg = _base_config(
        tmp_path,
        daily_read_budget=20,
        patterns=[
            PatternConfig(name="x_breadth", kind="breadth", source="twitter", max_items=10),
            PatternConfig(
                name="hn_after_drift", kind="breadth", source="hacker_news", max_items=10
            ),
        ],
        identities_file=str(identities),
    )

    with CrawlEngine(
        cfg,
        adapters={"twitter": twitter_adapter, "hacker_news": second_adapter},
        redactor=Redactor(identities_file=identities),
    ) as engine:
        engine._pacing = PacingController(cfg.pacing, store=engine.store, sleep_fn=_noop_sleep)
        run = asyncio.run(engine.run())

        assert run.status == "halted"
        assert run.stop_reason.startswith("interface_drift:")
        assert second_adapter.calls == []
        assert "secret_private_handle" not in run.stop_reason
        assert "protected-session-marker" not in run.stop_reason

        diag_dir_str = run.metadata.get("diagnostic_dir", "")
        assert diag_dir_str
        diag_dir = Path(diag_dir_str)
        assert diag_dir.is_dir()
        assert stat.S_IMODE(diag_dir.stat().st_mode) == 0o700

        axtree_file = diag_dir / "axtree.json"
        report_file = diag_dir / "report.json"
        shot_file = diag_dir / "screenshot.png"
        assert axtree_file.is_file()
        assert report_file.is_file()
        assert shot_file.is_file()

        axtree_text = axtree_file.read_text(encoding="utf-8")
        report_text = report_file.read_text(encoding="utf-8")
        assert "secret_private_handle" not in axtree_text
        assert "protected-session-marker" not in axtree_text
        assert "secret_private_handle" not in report_text
        assert "protected-session-marker" not in report_text
        report_data = json.loads(report_text)
        assert report_data["source"] == "twitter"
        assert report_data["intent"] == "tweet_article"


def test_given_healthy_simulated_driver_and_budget_when_engine_runs_then_persists_items_and_consumes_budget(
    tmp_path: Path,
) -> None:
    driver = SimulatedHealthyTwitterDriver()
    twitter_adapter = TwitterAdapter(driver=driver, profile_id="acct_a")
    cfg = _base_config(
        tmp_path,
        daily_read_budget=10,
        patterns=[PatternConfig(name="x_breadth", kind="breadth", source="twitter", max_items=5)],
    )
    cfg.topics.static_topics = []

    with CrawlEngine(cfg, adapters={"twitter": twitter_adapter}) as engine:
        engine._pacing = PacingController(cfg.pacing, store=engine.store, sleep_fn=_noop_sleep)
        run = asyncio.run(engine.run(sources=["twitter"]))

        assert run.status == "completed"
        assert len(engine.store.list_items()) == 1
        assert engine.pacing.used_budget_24h("acct_a", "read") == 1
