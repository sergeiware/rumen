"""Tests for the graze core engine modules."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import random
import stat
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from graze import (
    ActionRecord,
    BudgetExhaustedError,
    ChallengeSignal,
    ChromeBookmarkJob,
    CircuitBreaker,
    CircuitOpenError,
    ConvergenceController,
    DiscoveredItem,
    ExplorationRun,
    GrazeStore,
    PacingController,
    RedactingLogFilter,
    Redactor,
    TriageAgent,
    UIMap,
    UIMapEntry,
    __version__,
    load_config,
    load_config_from_dict,
)
from graze.config import ConvergenceConfig, PacingConfig, TriageConfig
from graze.drivers import (
    CdpDriver,
    Driver,
    EventCallback,
    ForbiddenCdpMethodError,
    HttpDriver,
    ProfileLockError,
)


class FakeCdpTransport:
    """In-memory CDP transport recording all sent commands and emitting synthetic events."""

    def __init__(self, *, fail_on_method: str | None = None) -> None:
        self.connected = False
        self.closed = False
        self.calls: list[tuple[str, dict[str, Any], str | None]] = []
        self._callbacks: list[EventCallback] = []
        self._fail_on_method = fail_on_method
        self.query_matches: dict[str, int] = {}
        self.ax_nodes: list[dict[str, Any]] = []
        self.screenshot_payload = b"\x89PNG\r\n\x1a\nfake"

    async def connect(self) -> None:
        self.connected = True

    def on_event(self, callback: EventCallback) -> None:
        self._callbacks.append(callback)

    def emit(self, method: str, params: dict[str, Any]) -> None:
        for callback in list(self._callbacks):
            callback(method, params)

    async def send(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        payload = dict(params or {})
        self.calls.append((method, payload, session_id))
        if self._fail_on_method == method:
            raise RuntimeError(f"Injected failure on {method}")
        if method == "Target.createTarget":
            return {"targetId": "target-bg-1"}
        if method == "Target.attachToTarget":
            return {"sessionId": "session-1"}
        if method == "Page.captureScreenshot":
            return {"data": base64.b64encode(self.screenshot_payload).decode("ascii")}
        if method == "Accessibility.getFullAXTree":
            return {"nodes": self.ax_nodes}
        if method == "DOM.getDocument":
            return {"root": {"nodeId": 1}}
        if method == "DOM.querySelector":
            selector = str(payload.get("selector", ""))
            return {"nodeId": self.query_matches.get(selector, 0)}
        return {}

    async def close(self) -> None:
        self.closed = True


def test_template_config_when_loaded_then_matches_schema_defaults() -> None:
    template_path = Path(__file__).resolve().parents[1] / "config" / "graze.template.toml"
    cfg = load_config(template_path)

    assert __version__ == "0.1.0"
    assert cfg.run.dry_run is True
    assert cfg.run.max_duration_seconds == 1800
    assert cfg.pacing.daily_read_budget == 250
    assert cfg.pacing.soft_throttle_remaining_ratio == pytest.approx(0.15)
    assert cfg.convergence.novelty_window == 2
    assert len(cfg.profiles) == 1
    assert cfg.profiles[0].id == "account_a"
    assert cfg.actions.allow_follow is False
    assert cfg.actions.allow_bookmark is False
    assert cfg.actions.allow_chrome_bookmark is True
    assert cfg.triage.bulk_provider == "heuristic"
    assert cfg.topics.session_paths == []
    assert cfg.privacy.protected_identities_file == ""


def test_custom_toml_config_when_privacy_sessions_and_codex_set_then_loads_and_validates(
    tmp_path: Path,
) -> None:
    cfg_file = tmp_path / "custom.toml"
    cfg_file.write_text(
        """
[topics]
static_topics = ["systems"]
session_paths = ["/tmp/sessions"]

[triage]
bulk_provider = "codex"

[privacy]
protected_identities_file = "/tmp/identities.json"
""".strip(),
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    assert cfg.topics.session_paths == ["/tmp/sessions"]
    assert cfg.triage.bulk_provider == "codex"
    assert cfg.privacy.protected_identities_file == "/tmp/identities.json"

    with pytest.raises(ValidationError):
        load_config_from_dict({"triage": {"bulk_provider": "unsupported"}})

    with pytest.raises(ValidationError):
        load_config_from_dict({"pacing": {"pause_range_s": [50.0, 10.0]}})


def test_redactor_when_0600_identities_loaded_then_scrubs_text_dicts_headers_and_logs(
    tmp_path: Path,
) -> None:
    identities_path = tmp_path / "identities.json"
    identities_path.write_text(
        json.dumps({"handles": ["@example_private_user"], "ids": ["user_998877"]}),
        encoding="utf-8",
    )
    os.chmod(identities_path, 0o600)

    redactor = Redactor(identities_file=identities_path)
    assert redactor.identity_count >= 3

    raw = (
        "Author @example_private_user (example_private_user / user_998877) "
        "sent Bearer secret_jwt_value and auth_token=abc123; ct0=xyz789"
    )
    scrubbed = redactor.redact_text(raw)
    assert "example_private_user" not in scrubbed
    assert "user_998877" not in scrubbed
    assert "secret_jwt_value" not in scrubbed
    assert "abc123" not in scrubbed
    assert "xyz789" not in scrubbed

    headers = {
        "Cookie": "auth_token=secret",
        "Set-Cookie": "ct0=secret",
        "Authorization": "Bearer topsecret",
        "X-CSRF-Token": "csrf123",
        "Content-Type": "application/json",
        "X-Custom": "owner=@example_private_user",
    }
    clean_headers = redactor.strip_headers(headers)
    assert "Cookie" not in clean_headers
    assert "Set-Cookie" not in clean_headers
    assert "Authorization" not in clean_headers
    assert "X-CSRF-Token" not in clean_headers
    assert clean_headers["Content-Type"] == "application/json"
    assert "example_private_user" not in clean_headers["X-Custom"]

    nested = redactor.redact_value(
        {
            "cookie": "raw_cookie",
            "nested": [{"author": "@example_private_user", "note": "id=user_998877"}],
        }
    )
    assert nested["cookie"] == "[REDACTED]"
    assert "example_private_user" not in nested["nested"][0]["author"]
    assert "user_998877" not in nested["nested"][0]["note"]

    record = logging.LogRecord(
        name="graze.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Loaded profile for %s",
        args=("@example_private_user",),
        exc_info=None,
    )
    log_filter = RedactingLogFilter(redactor)
    assert log_filter.filter(record) is True
    assert "example_private_user" not in record.getMessage()

    diag_dir = redactor.create_diagnostic_dir(tmp_path / "diag", subdir="run_1")
    assert stat.S_IMODE(diag_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE((tmp_path / "diag").stat().st_mode) == 0o700


def test_redactor_when_identities_file_too_permissive_then_raises_permission_error(
    tmp_path: Path,
) -> None:
    identities_path = tmp_path / "loose_identities.txt"
    identities_path.write_text("@example_private_user\n", encoding="utf-8")
    os.chmod(identities_path, 0o644)

    with pytest.raises(PermissionError):
        Redactor(identities_file=identities_path)


def test_graze_store_when_items_budgets_and_chrome_queue_used_then_idempotent_and_accurate(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "graze.db"
    with GrazeStore(db_path) as store:
        expected_tables = {
            "items",
            "runs",
            "actions",
            "chrome_bookmark_queue",
            "budgets",
            "circuit_state",
            "triage_events",
        }
        assert expected_tables.issubset(store.table_names())

        item1 = DiscoveredItem(
            source="twitter",
            source_id="1001",
            url="https://example.com/status/1001",
            title="Async Python Agents",
            body="Building reliable tools",
            score=0.6,
            topics=["agents"],
            lead_urls=["https://github.com/example/repo"],
        )
        stored1, is_new1 = store.upsert_item(item1)
        assert is_new1 is True
        assert stored1.score == pytest.approx(0.6)

        item1_dup = item1.model_copy(
            update={"score": 0.9, "topics": ["systems"], "lead_urls": ["https://example.org/a"]}
        )
        stored2, is_new2 = store.upsert_item(item1_dup)
        assert is_new2 is False
        assert stored2.score == pytest.approx(0.9)
        assert set(stored2.topics) == {"agents", "systems"}
        assert len(store.list_items(source="twitter")) == 1

        now = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
        store.record_budget_usage("account_a", "read", 5, recorded_at=now - timedelta(hours=25))
        store.record_budget_usage("account_a", "read", 3, recorded_at=now - timedelta(hours=2))
        store.record_budget_usage("account_a", "read", 2, recorded_at=now)
        assert store.get_budget_usage_24h("account_a", "read", now=now) == 5

        run = ExplorationRun(dry_run=False, items_discovered=10, items_new=4, status="completed")
        store.save_run(run)
        loaded_run = store.get_run(run.run_id)
        assert loaded_run is not None
        assert loaded_run.items_new == 4

        action = ActionRecord(
            run_id=run.run_id,
            profile_id="account_a",
            source="twitter",
            action_type="bookmark",
            target_id="1001",
            status="executed",
            dry_run=False,
        )
        store.record_action(action)
        assert store.has_executed_action("account_a", "twitter", "bookmark", "1001") is True
        assert store.has_executed_action("account_a", "twitter", "follow", "1001") is False

        job = ChromeBookmarkJob(
            url="https://github.com/example/repo",
            title="Example Repo",
            source="twitter",
            source_id="1001",
        )
        queued, created = store.enqueue_chrome_bookmark(job)
        assert created is True
        queued_again, created_again = store.enqueue_chrome_bookmark(job)
        assert created_again is False
        assert queued_again.job_id == queued.job_id

        pulled = store.pull_bookmark_queue(limit=10)
        assert len(pulled) == 1
        assert pulled[0].status == "pulled"
        assert store.pull_bookmark_queue(limit=10) == []

        assert store.ack_chrome_bookmark(queued.job_id, ok=True) is True
        assert store.ack_chrome_bookmark(queued.job_id, ok=True) is True
        acked = store.list_bookmark_queue(status="acked")
        assert len(acked) == 1
        assert acked[0].acked_at is not None


def test_circuit_breaker_when_hard_challenge_or_soft_throttle_seen_then_behaves_fail_closed(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
    reset_epoch = int((now + timedelta(seconds=30)).timestamp())

    with GrazeStore(tmp_path / "cb.db") as store:
        breaker = CircuitBreaker(
            store=store,
            soft_throttle_remaining_ratio=0.15,
            throttle_jitter_range_s=(5.0, 5.0),
            rng=random.Random(42),
        )

        throttled = breaker.evaluate_signal(
            ChallengeSignal(
                profile_id="account_a",
                status_code=200,
                headers={
                    "x-rate-limit-remaining": "10",
                    "x-rate-limit-limit": "100",
                    "x-rate-limit-reset": str(reset_epoch),
                },
            ),
            now=now,
        )
        assert throttled.state == "THROTTLED"
        allowed_now, _ = breaker.can_proceed("account_a", now=now + timedelta(seconds=10))
        assert allowed_now is False
        allowed_later, _ = breaker.can_proceed("account_a", now=now + timedelta(seconds=40))
        assert allowed_later is True

        throttled_429 = breaker.evaluate_signal(
            ChallengeSignal(
                profile_id="account_a",
                status_code=429,
                headers={"retry-after": "20"},
            ),
            now=now,
        )
        assert throttled_429.state == "THROTTLED"
        assert throttled_429.resume_after == now + timedelta(seconds=25)

        hard_signals = [
            ChallengeSignal(
                profile_id="p_access", url="https://x.com/account/access", status_code=200
            ),
            ChallengeSignal(
                profile_id="p_arkose",
                url="https://x.com/home",
                body_snippet="Please solve Arkose FunCaptcha challenge",
            ),
            ChallengeSignal(
                profile_id="p_cf",
                url="https://x.com/home",
                body_snippet="Cloudflare turnstile verify you are human",
            ),
            ChallengeSignal(profile_id="p_326", error_codes=[326]),
            ChallengeSignal(profile_id="p_226", error_codes=[226]),
            ChallengeSignal(profile_id="p_401", status_code=401),
        ]
        for sig in hard_signals:
            state = breaker.evaluate_signal(sig, now=now)
            assert state.state == "OPEN"
            can_go, reason = breaker.can_proceed(sig.profile_id, now=now + timedelta(days=2))
            assert can_go is False
            assert reason


def test_pacing_controller_when_budget_or_open_circuit_hit_then_enforces_limits(
    tmp_path: Path,
) -> None:
    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    config = PacingConfig(
        read_delay_mean_s=2.0,
        read_delay_sigma=0.25,
        pause_every_n=2,
        pause_range_s=(10.0, 10.0),
        daily_read_budget=2,
    )
    with GrazeStore(tmp_path / "pacing.db") as store:
        controller = PacingController(
            config,
            store=store,
            rng=random.Random(7),
            sleep_fn=fake_sleep,
        )

        wait1 = asyncio.run(controller.wait_before_action("account_a", "read"))
        wait2 = asyncio.run(controller.wait_before_action("account_a", "read"))
        assert wait1 > 0.0
        assert wait2 >= 10.0
        assert len(slept) == 2

        with pytest.raises(BudgetExhaustedError):
            asyncio.run(controller.wait_before_action("account_a", "read"))

        controller.circuit_breaker.evaluate_signal(
            ChallengeSignal(profile_id="account_b", error_codes=[326])
        )
        with pytest.raises(CircuitOpenError):
            asyncio.run(controller.wait_before_action("account_b", "read"))


def test_ui_map_when_resolving_across_three_tiers_then_heals_persists_and_triages(
    tmp_path: Path,
) -> None:
    map_path = tmp_path / "ui_map.json"
    ui_map = UIMap(
        entries={
            "bookmark_button": UIMapEntry(
                intent="bookmark_button",
                primary_selector='button[data-testid="bookmark"]',
                fallback_selectors=['button[aria-label="Bookmark"]'],
                aria_role="button",
                aria_name="Bookmark",
            )
        },
        path=map_path,
    )
    ui_map.save()

    async def tier1_query(selector: str) -> dict[str, Any] | None:
        if selector == 'button[aria-label="Bookmark"]':
            return {"nodeId": 10, "selector": selector}
        return None

    async def empty_axtree() -> list[dict[str, Any]]:
        return []

    tier1 = asyncio.run(
        ui_map.resolve(
            "bookmark_button",
            query_selector=tier1_query,
            get_axtree=empty_axtree,
        )
    )
    assert tier1.tier == 1
    assert tier1.found is True
    assert tier1.healed is False

    async def miss_query(selector: str) -> dict[str, Any] | None:
        return None

    async def drifted_axtree() -> list[dict[str, Any]]:
        return [
            {"nodeId": "1", "ignored": True, "role": {"value": "button"}, "name": {"value": "X"}},
            {
                "nodeId": "2",
                "ignored": False,
                "role": {"value": "button"},
                "name": {"value": "Bookmark Post"},
                "attributes": {"data-testid": "bookmark-v2"},
            },
        ]

    tier2 = asyncio.run(
        ui_map.resolve(
            "bookmark_button",
            query_selector=miss_query,
            get_axtree=drifted_axtree,
        )
    )
    assert tier2.tier == 2
    assert tier2.found is True
    assert tier2.healed is True
    assert tier2.selector == '[data-testid="bookmark-v2"]'

    reloaded = UIMap.load(map_path)
    healed_entry = reloaded.get("bookmark_button")
    assert healed_entry is not None
    assert healed_entry.primary_selector == '[data-testid="bookmark-v2"]'
    assert healed_entry.version == 2
    assert healed_entry.last_healed_at is not None

    redactor = Redactor(identities=["@secret_handle"])
    triage = TriageAgent(
        TriageConfig(bulk_provider="heuristic"),
        redactor=redactor,
        diagnostics_dir=tmp_path / "diagnostics",
    )

    async def triage_capture(
        intent: str,
        reason: str,
        pruned_tree: list[dict[str, Any]],
    ) -> Any:
        return await triage.capture_drift_diagnostics(
            source="twitter",
            intent=intent,
            reason=f"{reason} for @secret_handle",
            screenshot_bytes=b"\x89PNG\r\n\x1a\nshot",
            axtree=pruned_tree,
            page_url="https://x.com/@secret_handle",
        )

    tier3 = asyncio.run(
        reloaded.resolve(
            "bookmark_button",
            query_selector=miss_query,
            get_axtree=empty_axtree,
            triage_capture=triage_capture,
        )
    )
    assert tier3.tier == 3
    assert tier3.found is False
    assert tier3.triage_event is not None
    diag_path = Path(tier3.triage_event.diagnostic_dir)
    assert stat.S_IMODE(diag_path.stat().st_mode) == 0o700
    report_text = (diag_path / "report.json").read_text(encoding="utf-8")
    assert "secret_handle" not in report_text
    assert Path(tier3.triage_event.screenshot_path).exists()


def test_convergence_controller_when_caps_or_novelty_triggered_then_stops_cleanly() -> None:
    now_box = [0.0]
    cfg = ConvergenceConfig(
        min_novelty_rate=0.20,
        novelty_window=2,
        max_consecutive_seen=4,
        max_depth=2,
    )
    controller = ConvergenceController(
        cfg,
        max_duration_seconds=100.0,
        max_items=50,
        max_steps=10,
        clock=lambda: now_box[0],
    )

    dec1 = controller.record_batch(10, 5)
    assert dec1.should_stop is False
    dec2 = controller.record_batch(10, 1)
    assert dec2.should_stop is False
    dec3 = controller.record_batch(10, 1)
    assert dec3.should_stop is True
    assert dec3.reason == "novelty_rate_below_threshold"

    seen_ctrl = ConvergenceController(
        cfg,
        max_duration_seconds=100.0,
        max_items=50,
        clock=lambda: now_box[0],
    )
    seen_ctrl.record_batch(4, 0)
    assert seen_ctrl.check().should_stop is True
    assert seen_ctrl.check().reason == "max_consecutive_seen_reached"

    now_box[0] = 120.0
    assert seen_ctrl.check().reason == "max_duration_reached"

    now_box[0] = 0.0
    depth_ctrl = ConvergenceController(
        cfg,
        max_duration_seconds=100.0,
        max_items=50,
        clock=lambda: now_box[0],
    )
    assert depth_ctrl.check(current_depth=3).reason == "max_depth_reached"


def test_triage_agent_when_heuristic_ollama_or_codex_configured_then_scores_items(
    tmp_path: Path,
) -> None:
    item = DiscoveredItem(
        source="twitter",
        source_id="42",
        url="https://example.com/42",
        title="Open source AI agents framework",
        body="Exploring distributed systems and agent tooling in Python.",
        lead_urls=["https://github.com/example/agents"],
    )

    heuristic_agent = TriageAgent(
        TriageConfig(bulk_provider="heuristic"),
        diagnostics_dir=tmp_path / "d1",
    )
    h_score = asyncio.run(heuristic_agent.score_item(item, ["AI agents", "distributed systems"]))
    assert h_score.provider == "heuristic"
    assert h_score.score >= 0.75
    assert "AI agents" in h_score.matched_topics

    def ollama_handler(request: httpx.Request) -> httpx.Response:
        payload = {
            "response": json.dumps(
                {
                    "score": 0.91,
                    "matched_topics": ["AI agents"],
                    "discovered_topics": ["tooling"],
                    "rationale": "strong relevance",
                }
            )
        }
        return httpx.Response(200, json=payload)

    async def run_ollama() -> Any:
        async with httpx.AsyncClient(transport=httpx.MockTransport(ollama_handler)) as client:
            agent = TriageAgent(
                TriageConfig(bulk_provider="ollama"),
                diagnostics_dir=tmp_path / "d2",
                http_client=client,
            )
            return await agent.score_item(item, ["AI agents"])

    o_score = asyncio.run(run_ollama())
    assert o_score.provider == "ollama"
    assert o_score.score == pytest.approx(0.91)

    async def fake_codex(prompt: str) -> str:
        assert "AI agents" in prompt
        return json.dumps(
            {
                "score": 0.88,
                "matched_topics": ["AI agents"],
                "discovered_topics": ["python"],
                "rationale": "codex score",
            }
        )

    codex_agent = TriageAgent(
        TriageConfig(bulk_provider="codex"),
        diagnostics_dir=tmp_path / "d3",
        codex_runner=fake_codex,
    )
    c_score = asyncio.run(codex_agent.score_item(item, ["AI agents"]))
    assert c_score.provider == "codex"
    assert c_score.score == pytest.approx(0.88)


def test_cdp_driver_when_opened_then_enforces_background_tab_flock_forbids_and_teardown(
    tmp_path: Path,
) -> None:
    profile_dir = tmp_path / "chrome-profile-a"
    transport = FakeCdpTransport()
    transport.query_matches['article[data-testid="tweet"]'] = 42
    transport.ax_nodes = [{"nodeId": "1", "role": {"value": "article"}, "name": {"value": "Post"}}]
    redactor = Redactor(identities=["@private_acct"])

    async def run_session() -> None:
        driver = CdpDriver(
            user_data_dir=profile_dir,
            transport=transport,
            redactor=redactor,
        )
        assert isinstance(driver, Driver)

        async with driver:
            second = CdpDriver(user_data_dir=profile_dir, transport=FakeCdpTransport())
            with pytest.raises(ProfileLockError):
                await second.open()

            for forbidden in ("Runtime.enable", "Console.enable", "Page.bringToFront"):
                with pytest.raises(ForbiddenCdpMethodError):
                    await driver.send(forbidden)

            transport.emit(
                "Network.responseReceived",
                {
                    "response": {
                        "url": "https://x.com/i/api/graphql/HomeTimeline",
                        "status": 200,
                        "headers": {
                            "Cookie": "auth_token=secret",
                            "Authorization": "Bearer secret",
                            "x-csrf-token": "csrf",
                            "Set-Cookie": "ct0=secret",
                            "content-type": "application/json",
                        },
                    },
                    "body": {"user": "@private_acct", "items": [1, 2]},
                },
            )
            captured = driver.drain_captured_responses()
            assert len(captured) == 1
            assert "Cookie" not in captured[0]["headers"]
            assert "Authorization" not in captured[0]["headers"]
            assert "x-csrf-token" not in captured[0]["headers"]
            assert "Set-Cookie" not in captured[0]["headers"]
            assert "private_acct" not in json.dumps(captured[0]["body"])

            shot = await driver.capture_screenshot()
            assert shot.startswith(b"\x89PNG")
            node = await driver.query_selector('article[data-testid="tweet"]')
            assert node == {"nodeId": 42, "selector": 'article[data-testid="tweet"]'}
            tree = await driver.get_axtree()
            assert len(tree) == 1
            await driver.scroll(600)
            await driver.click(120.0, 240.0)

        reacquire = CdpDriver(user_data_dir=profile_dir, transport=FakeCdpTransport())
        async with reacquire:
            assert reacquire.target_id == "target-bg-1"

    asyncio.run(run_session())

    methods = [call[0] for call in transport.calls]
    assert "Runtime.enable" not in methods
    assert "Console.enable" not in methods
    assert "Page.bringToFront" not in methods
    assert "Target.createTarget" in methods
    create_params = next(params for m, params, _ in transport.calls if m == "Target.createTarget")
    assert create_params["background"] is True
    assert "Emulation.setFocusEmulationEnabled" in methods
    assert "Fetch.disable" in methods
    assert "Target.closeTarget" in methods
    assert transport.closed is True


def test_cdp_driver_when_mid_session_error_occurs_then_closes_target_and_releases_flock(
    tmp_path: Path,
) -> None:
    profile_dir = tmp_path / "chrome-profile-b"
    transport = FakeCdpTransport(fail_on_method="Page.navigate")

    async def run_failing() -> None:
        driver = CdpDriver(user_data_dir=profile_dir, transport=transport)
        with pytest.raises(RuntimeError, match="Page.navigate"):
            async with driver:
                await driver.navigate("https://x.com/home")

        followup = CdpDriver(user_data_dir=profile_dir, transport=FakeCdpTransport())
        async with followup:
            assert followup.target_id == "target-bg-1"

    asyncio.run(run_failing())
    methods = [call[0] for call in transport.calls]
    assert "Fetch.disable" in methods
    assert "Target.closeTarget" in methods
    assert transport.closed is True


def test_http_driver_when_fetching_json_then_strips_sensitive_headers_and_bounds_timeout() -> None:
    seen_headers: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.update(dict(request.headers))
        return httpx.Response(
            200,
            json={"ok": True},
            headers={
                "Set-Cookie": "session=secret",
                "Content-Type": "application/json",
            },
        )

    async def run_http() -> tuple[Any, list[dict[str, Any]]]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            async with HttpDriver(timeout_s=5.0, client=client) as driver:
                data = await driver.fetch_json(
                    "https://example.com/feed.json",
                    headers={
                        "Cookie": "auth=secret",
                        "Authorization": "Bearer secret",
                        "x-csrf-token": "csrf",
                        "Accept": "application/json",
                    },
                )
                return data, driver.drain_captured_responses()

    data, captured = asyncio.run(run_http())
    assert data == {"ok": True}
    assert "cookie" not in seen_headers
    assert "authorization" not in seen_headers
    assert "x-csrf-token" not in seen_headers
    assert "set-cookie" not in {k.lower() for k in captured[0]["headers"]}

    with pytest.raises(ValueError):
        HttpDriver(timeout_s=0.0)
