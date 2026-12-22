"""The stdio search action, driven by a real MCP client."""

from __future__ import annotations

import json
import shutil
import socket
import sys
import tempfile
from pathlib import Path

import anyio
import pytest
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from tests.sources_api.service_support import (
    launch_service,
    leak_seed,
    prepare_service,
    serve_command,
    settings_toml,
)


def _call(
    args: list[str],
    env: dict[str, str],
    arguments: dict | None,
    *,
    tool_name: str = "search",
):
    cli = Path(sys.executable).with_name("rumen")
    params = StdioServerParameters(
        command=str(cli),
        args=["sources-api", "search-mcp", *args],
        env={**env, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src")},
    )

    async def run():
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = [tool.name for tool in (await session.list_tools()).tools]
                result = (
                    await session.call_tool(tool_name, arguments) if arguments is not None else None
                )
                return tools, result

    return anyio.run(run)


@pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials")
def test_given_admitted_socket_when_stdio_action_searches_then_it_matches_rest_and_is_the_only_tool(
    tmp_path_factory: pytest.TempPathFactory,
    request: pytest.FixtureRequest,
) -> None:
    root = tmp_path_factory.mktemp("uds")
    runtime = Path(tempfile.mkdtemp(prefix="rs"))
    request.addfinalizer(lambda: shutil.rmtree(runtime, ignore_errors=True))
    sock = runtime / "rumen" / "sources-api.sock"
    service = prepare_service(root, leak_seed(), page_limit_max=1, search_socket=str(sock))
    service.env["XDG_RUNTIME_DIR"] = str(runtime)
    launch_service(service, [*serve_command(service), "--socket"])
    env = {**service.env, "AI_HOST": "example-client-host"}
    try:
        expected = service.get("/v1/items", q="clean", limit=1).json()
        tools, result = _call(
            ["--settings", str(service.settings_path)], env, {"q": "clean", "limit": 1}
        )
        assert tools == [
            "search",
            "list_sources",
            "get_entity",
            "get_entity_neighbours",
            "cite_item",
            "server_info",
        ]
        assert not result.is_error and result.structured_content == expected

        _, listed = _call(
            ["--settings", str(service.settings_path)], env, {}, tool_name="list_sources"
        )
        assert not listed.is_error
        assert listed.structured_content == service.get("/v1/sources").json()

        cursor = expected["next_cursor"]
        _, nxt = _call(["--socket", str(sock)], env, {"q": "clean", "limit": 1, "cursor": cursor})
        assert (
            nxt.structured_content
            == service.get("/v1/items", q="clean", limit=1, cursor=cursor).json()
        )

        unconfigured = root / "unconfigured.toml"
        unconfigured.write_text(settings_toml(root))
        env["AI_HOST"] = "example-serving-host"
        _, unavailable = _call(["--settings", str(unconfigured)], env, {"q": "clean"})
        assert unavailable.is_error and unavailable.structured_content == {"error": "unavailable"}
    finally:
        service.stop()


def test_given_lost_service_when_stdio_action_searches_then_it_reports_only_a_fixed_code(
    tmp_path: Path,
) -> None:
    secret_query = "synthetic-secret-query-value"
    _, result = _call(
        ["--socket", str(tmp_path / "missing.sock")], {"PATH": ""}, {"q": secret_query}
    )
    assert result.is_error
    assert json.loads(result.content[0].text) == {"error": "unavailable"}
    assert secret_query not in json.dumps(result.model_dump())


def test_given_a_non_integer_limit_when_stdio_action_searches_then_it_reports_bad_request(
    tmp_path: Path,
) -> None:
    _, result = _call(["--socket", str(tmp_path / "x.sock")], {"PATH": ""}, {"limit": "many"})
    assert result.is_error and json.loads(result.content[0].text) == {"error": "bad_request"}


def test_given_stdio_mcp_when_server_info_is_called_then_it_returns_semver_and_git_commit(
    tmp_path: Path,
) -> None:
    import re
    import subprocess
    import tomllib

    from rumen.sources_api.version import UNAVAILABLE, get_server_info

    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    expected_version = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]
    expected_sha = subprocess.check_output(
        ["git", "-C", str(pyproject.parent), "rev-parse", "--short", "HEAD"],
        text=True,
    ).strip()

    _, first = _call(["--socket", str(tmp_path / "unused.sock")], {}, {}, tool_name="server_info")
    _, second = _call(["--socket", str(tmp_path / "unused.sock")], {}, {}, tool_name="server_info")
    assert not first.is_error and not second.is_error
    payload = first.structured_content
    assert payload == second.structured_content
    assert payload["plugin_version"] == expected_version
    assert re.fullmatch(r"\d+\.\d+\.\d+", payload["plugin_version"])
    assert payload["git_commit"] == expected_sha

    missing = get_server_info(repo_dir=tmp_path)
    assert missing == {"plugin_version": expected_version, "git_commit": UNAVAILABLE}
