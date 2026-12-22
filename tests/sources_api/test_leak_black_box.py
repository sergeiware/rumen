from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass

import pytest
from sqlalchemy import create_engine

from tests.sources_api.service_support import (
    OTHER_LOGIN,
    Service,
    ToolCall,
    leak_seed,
    leaked_values,
    mcp_calls,
    raw_mcp,
    start_service,
)

NEVER_USED_ID = 999999


@dataclass
class Exchange:
    template: str
    label: str
    status: int
    headers: str
    body: str


@dataclass
class Transcript:
    service: Service
    rest: list[Exchange]
    tools: list[str]
    calls: list[ToolCall]

    def seeded(self) -> list[str]:
        seed = self.service.seed
        return [*seed.handles, *seed.numeric_ids, *seed.phrases, *seed.urls]

    def find(self, label: str) -> Exchange:
        return next(exchange for exchange in self.rest if exchange.label == label)

    def tool(self, name: str, arguments: dict) -> ToolCall:
        return next(c for c in self.calls if c.name == name and c.arguments == arguments)


def _record(service: Service, rest: list[Exchange], template: str, label: str, response) -> None:
    headers = "\n".join(f"{name}: {value}" for name, value in response.headers.items())
    rest.append(Exchange(template, label, response.status_code, headers, response.text))


@pytest.fixture(scope="module")
def transcript(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Transcript]:
    service = start_service(tmp_path_factory.mktemp("leak"), leak_seed())
    handle = service.seed.handles[0]
    ids = service.ids
    rest: list[Exchange] = []
    try:
        _record(service, rest, "/healthz", "health", service.get("/healthz", login=None))
        for label, params in {
            "all": {"limit": "100"},
            "q_clean": {"q": "Postgres"},
            "q_seeded": {"q": handle},
            "source_neutral": {"source": "x:saved"},
            "source_raw_x": {"source": "likes:personal"},
            "source_seeded": {"source": f"bookmarks:{handle}"},
            "window": {"since": "2026-11-01T00:00:00+00:00", "until": "2026-11-30T00:00:00"},
            "limit_bad": {"limit": "abc"},
            "limit_seeded": {"limit": handle},
            "since_seeded": {"since": handle},
            "cursor_seeded": {"cursor": handle},
        }.items():
            _record(
                service, rest, "/v1/items", f"items_{label}", service.get("/v1/items", **params)
            )
        cursor = None
        for page in range(40):
            params = {"limit": "2", **({"cursor": cursor} if cursor else {})}
            response = service.get("/v1/items", **params)
            _record(service, rest, "/v1/items", f"page_{page}", response)
            cursor = response.json().get("next_cursor")
            if not cursor:
                break
        every_id = [*ids.withheld.values(), *ids.served.values(), *ids.hidden.values()]
        for item_id in [*every_id, NEVER_USED_ID, "abc", handle]:
            _record(
                service,
                rest,
                "/v1/items/{item_id}",
                f"item_{item_id}",
                service.get(f"/v1/items/{item_id}"),
            )
        for item_id in [*every_id, NEVER_USED_ID, "abc", handle]:
            _record(
                service,
                rest,
                "/v1/items/{item_id}/citation",
                f"citation_{item_id}",
                service.get(f"/v1/items/{item_id}/citation"),
            )
        _record(service, rest, "/v1/sources", "sources", service.get("/v1/sources"))
        for entity_id in [1, NEVER_USED_ID, "abc", handle]:
            _record(
                service,
                rest,
                "/v1/entities/{entity_id}",
                f"entity_{entity_id}",
                service.get(f"/v1/entities/{entity_id}"),
            )
            _record(
                service,
                rest,
                "/v1/entities/{entity_id}/neighbours",
                f"entity_neighbours_{entity_id}",
                service.get(f"/v1/entities/{entity_id}/neighbours"),
            )
        _record(
            service, rest, "/v1/digests/latest", "digest_latest", service.get("/v1/digests/latest")
        )
        for digest_id in [ids.digest_old, ids.digest_latest, 99999, handle]:
            _record(
                service,
                rest,
                "/v1/digests/{digest_id}",
                f"digest_{digest_id}",
                service.get(f"/v1/digests/{digest_id}"),
            )
        _record(service, rest, "unmatched", "unknown_route", service.get(f"/v1/{handle}"))
        _record(service, rest, "/v1/items", "wrong_method", service.request("POST", "/v1/items"))
        _record(service, rest, "/v1/items", "unlisted", service.get("/v1/items", login=OTHER_LOGIN))
        _record(service, rest, "/v1/items", "no_login", service.get("/v1/items", login=None))
        for name, arguments in [
            ("search_items", {"q": handle}),
            ("get_item", {"id": ids.withheld["author"]}),
            ("list_sources", {}),
            ("get_digest", {}),
        ]:
            _record(service, rest, "/mcp", f"raw_{name}", raw_mcp(service, name, arguments))
        calls = [
            ("search_items", {}),
            ("search_items", {"limit": 100}),
            ("search_items", {"q": handle}),
            ("search_items", {"since": handle}),
            ("search_items", {"limit": "abc"}),
            ("search_items", {"source": "x:saved"}),
            *[("get_item", {"id": item_id}) for item_id in every_id],
            ("get_item", {"id": NEVER_USED_ID}),
            ("get_item", {"id": handle}),
            ("list_sources", {}),
            ("get_digest", {}),
            ("get_digest", {"id": ids.digest_old}),
            ("get_digest", {"id": 99999}),
            (f"tool_{handle}", {"value": handle}),
        ]
        tools, results, error = mcp_calls(service, calls)
        assert error is None, error
        yield Transcript(service, rest, tools or [], results)
    finally:
        service.stop()


def test_given_seeded_identities_when_every_route_and_tool_is_called_then_no_identifier_leaves_the_process(
    transcript: Transcript,
) -> None:
    values = transcript.seeded()
    leaks = [
        exchange.label
        for exchange in transcript.rest
        if leaked_values(exchange.headers + "\n" + exchange.body, values)
    ]
    leaks += [
        f"mcp:{call.name}"
        for call in transcript.calls
        if leaked_values(call.text, values) or leaked_values(str(call.structured), values)
    ]
    leaks += ["tool_list"] if leaked_values(" ".join(transcript.tools), values) else []
    leaks += ["process_output"] if leaked_values(transcript.service.logs(), values) else []
    assert not leaks, f"seeded identifiers left the process through: {leaks}"


def test_given_seeded_identities_when_every_route_and_tool_is_called_then_clean_control_records_are_served(
    transcript: Transcript,
) -> None:
    ids = transcript.service.ids
    served_ids = set()
    for exchange in transcript.rest:
        if exchange.label.startswith("page_"):
            served_ids |= {item["id"] for item in _json(exchange)["items"]}
    assert served_ids == set(ids.served.values())
    for item_id in ids.served.values():
        assert transcript.find(f"item_{item_id}").status == 200
        assert transcript.tool("get_item", {"id": item_id}).is_error is False
    labels = {row["source"] for row in _json(transcript.find("sources"))["sources"]}
    assert {"rss_atom:news", "github_stars", "x:saved"} <= labels
    titles = [entry["title"] for entry in _json(transcript.find("digest_latest"))["entries"]]
    assert titles == ids.clean_entry_titles
    mcp_items = transcript.tool("search_items", {"limit": 100}).structured["items"]
    assert {item["id"] for item in mcp_items} == set(ids.served.values())


def test_given_seeded_identities_when_every_route_and_tool_is_called_then_every_route_and_tool_is_covered(
    transcript: Transcript, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rumen.sources_api.app import TOOL_NAMES, SourcesApp
    from rumen.sources_api.settings import load_settings

    monkeypatch.setenv("RUMEN_PROTECTED_IDENTITIES", str(transcript.service.identity_path))
    engine = create_engine(transcript.service.env["RUMEN_DB_DSN"])
    app = SourcesApp(engine, load_settings(transcript.service.settings_path))
    routes = {route.path for route in app.api.routes}
    called = {exchange.template for exchange in transcript.rest} - {"unmatched"}
    assert routes == called, f"routes without leak coverage: {sorted(routes - called)}"
    assert set(transcript.tools) == set(TOOL_NAMES)
    assert set(transcript.tools) <= {call.name for call in transcript.calls}
    engine.dispose()


def test_given_withheld_record_when_get_item_is_called_then_it_matches_a_never_used_id(
    transcript: Transcript,
) -> None:
    ids = transcript.service.ids
    missing = transcript.find(f"item_{NEVER_USED_ID}")
    assert missing.status == 404
    assert missing.body == '{"error":"not_found"}'
    for item_id in [*ids.withheld.values(), *ids.hidden.values()]:
        withheld = transcript.find(f"item_{item_id}")
        assert (withheld.status, withheld.body) == (missing.status, missing.body)
        call = transcript.tool("get_item", {"id": item_id})
        assert (call.is_error, call.text) == (True, '{"error": "not_found"}')


def test_given_seeded_values_in_queries_and_arguments_when_called_then_nothing_is_echoed(
    transcript: Transcript,
) -> None:
    handle = transcript.service.seed.handles[0]
    assert _json(transcript.find("items_q_seeded")) == {"items": [], "next_cursor": None}
    for label in ("items_limit_seeded", "items_since_seeded", "items_cursor_seeded"):
        exchange = transcript.find(label)
        assert (exchange.status, exchange.body) == (400, '{"error":"bad_request"}')
    for label in (f"item_{handle}", f"digest_{handle}", "item_abc"):
        assert transcript.find(label).body == '{"error":"bad_request"}'
    assert transcript.find("unknown_route").body == '{"error":"not_found"}'
    assert transcript.tool("search_items", {"q": handle}).structured["items"] == []
    for arguments in ({"since": handle}, {"limit": "abc"}):
        assert transcript.tool("search_items", arguments).text == '{"error": "bad_request"}'
    assert transcript.tool("get_item", {"id": handle}).text == '{"error": "bad_request"}'
    unknown = transcript.tool(f"tool_{handle}", {"value": handle})
    assert (unknown.is_error, unknown.text) == (True, '{"error": "bad_request"}')
    logs = transcript.service.logs()
    assert "access method=GET route=/v1/items status=200" in logs
    assert not leaked_values(logs, transcript.seeded())


def _json(exchange: Exchange) -> dict:
    return json.loads(exchange.body)


def test_given_service_running_when_logs_are_read_then_they_hold_no_query_strings(
    transcript: Transcript,
) -> None:
    logs = transcript.service.logs()
    assert "q=" not in logs and "cursor=" not in logs and "limit=" not in logs
    assert (transcript.service.root / "stderr.log").stat().st_size > 0
