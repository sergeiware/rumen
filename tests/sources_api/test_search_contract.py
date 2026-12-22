from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

import httpx
import pytest

from tests.sources_api.service_support import (
    IDENTITY_HEADER,
    LOGIN,
    leak_seed,
    leaked_values,
    seed_database,
    settings_toml,
)
from tests.sources_api.support import write_identity_file


def test_given_search_filters_when_paging_then_rest_and_mcp_agree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from sqlalchemy import create_engine

    from rumen.sources_api.app import SourcesApp
    from rumen.sources_api.settings import load_settings

    seed = leak_seed()
    identity = write_identity_file(tmp_path / "private" / "ids.toml", seed)
    settings_path = tmp_path / "settings.toml"
    settings_path.write_text(settings_toml(tmp_path, page_limit_max=2))
    settings = load_settings(settings_path)
    settings.allowed_logins_file.write_text(f'logins = ["{LOGIN}"]\n')
    db_path = tmp_path / "sources.sqlite"
    ids = seed_database(db_path, seed)
    monkeypatch.setenv("RUMEN_PROTECTED_IDENTITIES", str(identity))
    engine = create_engine(f"sqlite:///{db_path}")
    app = SourcesApp(engine, settings)
    caplog.set_level(logging.INFO, logger="rumen.sources_api")

    async def exercise() -> None:
        async with (
            app.api.router.lifespan_context(app.api),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://sources.example.org",
                headers={IDENTITY_HEADER: LOGIN, "Accept": "application/json, text/event-stream"},
            ) as http,
        ):

            async def mcp(method: str, params: dict) -> dict:
                response = await http.post(
                    "/mcp", json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
                )
                assert response.status_code == 200
                return response.json()["result"]

            tools = await mcp("tools/list", {})
            assert [tool["name"] for tool in tools["tools"]].count("search_items") == 1
            arguments = {
                "q": "clean",
                "source": "rss_atom:news",
                "since": "2026-11-01",
                "until": "2026-11-02",
                "limit": 100,
            }
            seen = []
            empty_with_cursor = False
            for _ in range(20):
                response = await http.get("/v1/items", params=arguments)
                result = await mcp("tools/call", {"name": "search_items", "arguments": arguments})
                assert response.status_code == 200
                assert not result.get("isError", False)
                page = response.json()
                assert result["structuredContent"] == page
                assert len(page["items"]) <= 2
                seen.extend(item["id"] for item in page["items"])
                cursor = page["next_cursor"]
                if cursor is None:
                    break
                empty_with_cursor |= not page["items"]
                arguments["cursor"] = cursor
            assert seen == [ids.served["clean_metadata"], ids.served["clean_news"]]
            assert empty_with_cursor and cursor is None
            oversized = await http.get("/v1/items", params={"limit": "9" * 5000})
            capped = await http.get("/v1/items", params={"limit": "2"})
            assert oversized.status_code == 200 and oversized.json() == capped.json()

            handle = seed.handles[0]
            response = await http.get("/v1/items", params={"q": handle})
            result = await mcp("tools/call", {"name": "search_items", "arguments": {"q": handle}})
            assert response.json() == result["structuredContent"]
            assert response.json()["items"] == []
            assert leaked_values(json.dumps({"author": handle}), seed.values())
            assert not leaked_values(response.text + str(result["content"]), seed.values())

            response = await http.get("/v1/items", params={"limit": "1.0"})
            result = await mcp("tools/call", {"name": "search_items", "arguments": {"limit": 1.0}})
            assert (response.status_code, response.json()) == (400, {"error": "bad_request"})
            assert (result.get("isError", False), result["structuredContent"]) == (
                True,
                {"error": "bad_request"},
            )
            denied = {IDENTITY_HEADER: "stranger@example.org"}
            for method, path, body in (
                ("GET", "/v1/items", None),
                ("POST", "/mcp", {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}),
            ):
                response = await http.request(method, path, json=body, headers=denied)
                assert (response.status_code, response.json()) == (403, {"error": "forbidden"})

            identity.chmod(0o644)
            for method, path, body in (
                ("GET", "/v1/items", None),
                ("POST", "/mcp", {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}),
            ):
                response = await http.request(method, path, json=body)
                assert (response.status_code, response.json()) == (503, {"error": "unavailable"})

    try:
        asyncio.run(asyncio.wait_for(exercise(), timeout=15))
    finally:
        engine.dispose()
    assert "route=/v1/items status=200" in caplog.text
    assert not leaked_values(
        "\n".join(
            record.getMessage()
            for record in caplog.records
            if record.name.startswith("rumen.sources_api")
        ),
        seed.values(),
    )


def test_given_empty_approved_page_when_client_searches_then_it_preserves_the_cursor(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from rumen.mcp_tools import search_items

    seed = leak_seed()
    caplog.set_level(logging.DEBUG)
    page = {"items": [], "next_cursor": "synthetic-continuation"}

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.params["q"] == seed.handles[0]
        assert request.url.params["cursor"] == "synthetic-previous"
        return httpx.Response(200, json=page)

    monkeypatch.setattr(httpx, "HTTPTransport", lambda **_: httpx.MockTransport(respond))
    assert (
        search_items(
            base_url="https://sources.example.org",
            q=seed.handles[0],
            cursor="synthetic-previous",
        )
        == page
    )
    assert not leaked_values(caplog.text, seed.values())


@pytest.mark.parametrize(
    ("failure", "code"),
    [
        ("malformed", "unavailable"),
        ("timeout", "unavailable"),
        (400, "bad_request"),
        (403, "forbidden"),
        (503, "unavailable"),
    ],
)
def test_given_bad_endpoint_when_client_searches_then_only_fixed_errors_are_exposed(
    failure: str | int, code: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rumen.mcp_tools import search_items
    from rumen.sources_api.contract import ApiError

    seed = leak_seed()

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/sources-api/v1/items"
        assert request.url.params["q"] == seed.handles[0]
        assert request.extensions["timeout"]["read"] > 0
        if failure == "timeout":
            raise httpx.ReadTimeout(seed.handles[0])
        if isinstance(failure, int):
            return httpx.Response(failure, json={"error": seed.handles[0]})
        return httpx.Response(200, json={"items": [{"url": seed.urls[0]}], "next_cursor": None})

    monkeypatch.setattr(httpx, "HTTPTransport", lambda **_: httpx.MockTransport(respond))
    with pytest.raises(ApiError, match=f"^{code}$"):
        search_items(base_url="https://sources.example.org/sources-api", q=seed.handles[0])
