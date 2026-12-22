from __future__ import annotations

import asyncio
import io
import json
import logging
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

from tests.sources_api.service_support import (
    LOGIN,
    OTHER_LOGIN,
    Service,
    leak_seed,
    leaked_values,
    mcp_calls,
    port_open,
    prepare_service,
    raw_mcp,
    run_cli_command,
    serve_command,
    settings_toml,
    start_service,
)
from tests.sources_api.support import write_identity_file

ITEM_FIELDS = {
    "id",
    "source",
    "title",
    "url",
    "author",
    "published_at",
    "category",
    "tags",
    "matched_keywords",
    "excerpt",
    "topic_entity_id",
}
SOURCE_FIELDS = {
    "source",
    "kind",
    "item_count",
    "latest_item_at",
    "last_run_status",
    "last_run_completed_at",
}
ENTRY_FIELDS = {"title", "source", "summary", "action", "sources"}
DIGEST_FIELDS = {"id", "period_start", "period_end", "generated_at", "entries"}
REST_PATHS = (
    "/v1/items",
    "/v1/items/1",
    "/v1/sources",
    "/v1/digests/latest",
    "/v1/digests/1",
)
TOOL_CALLS = (
    ("search_items", {}),
    ("get_item", {"id": 1}),
    ("list_sources", {}),
    ("get_digest", {}),
)


@pytest.fixture(scope="module")
def service(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Service]:
    running = start_service(tmp_path_factory.mktemp("service"), leak_seed())
    yield running
    running.stop()


@pytest.fixture
def own_service(tmp_path: Path) -> Iterator[Service]:
    running = start_service(tmp_path, leak_seed())
    yield running
    running.stop()


def _all_items(service: Service, **params: str) -> list[dict]:
    response = service.get("/v1/items", limit="100", **params)
    assert response.status_code == 200
    return response.json()["items"]


def test_given_seeded_items_when_search_items_runs_then_only_active_clean_items_return_newest_first(
    service: Service,
) -> None:
    items = _all_items(service)

    ids = [item["id"] for item in items]
    assert set(ids) == set(service.ids.served.values())
    stamps = [item["published_at"] for item in items]
    assert stamps == sorted(stamps, reverse=True)
    assert all(set(item) == ITEM_FIELDS for item in items)
    assert not set(ids) & set(service.ids.hidden.values())


def test_given_query_and_filters_when_search_items_runs_then_only_matching_items_return(
    service: Service,
) -> None:
    served = service.ids.served
    assert [item["id"] for item in _all_items(service, q="postgres")] == [served["clean_news"]]
    news = {item["id"] for item in _all_items(service, source="rss_atom:news")}
    assert served["clean_news"] in news and served["clean_github"] not in news
    neutral = {item["id"] for item in _all_items(service, source="x:saved")}
    assert neutral == {served["clean_like"], served["clean_labelled_bookmark"]}
    assert _all_items(service, source="likes:personal") == []
    every = _all_items(service)
    pivot = next(item for item in every if item["id"] == served["clean_github"])
    since = {item["id"] for item in _all_items(service, since=pivot["published_at"])}
    until = {item["id"] for item in _all_items(service, until=pivot["published_at"])}
    assert served["clean_github"] in since and served["clean_github"] in until
    assert since | until == {item["id"] for item in every}
    assert since & until == {served["clean_github"]}


def test_given_x_derived_items_when_served_then_they_carry_the_neutral_label(
    service: Service,
) -> None:
    by_id = {item["id"]: item for item in _all_items(service)}
    for name in ("clean_like", "clean_labelled_bookmark"):
        assert by_id[service.ids.served[name]]["source"] == "x:saved"
    short = by_id[service.ids.served["clean_short_in_text"]]
    assert "t.co" not in short["excerpt"] and short["excerpt"].startswith("read")


def test_given_small_limit_when_paging_then_cursors_walk_every_served_item_once(
    service: Service,
) -> None:
    seen: list[int] = []
    cursor = None
    for _ in range(50):
        params = {"limit": "3", **({"cursor": cursor} if cursor else {})}
        page = service.get("/v1/items", **params).json()
        assert len(page["items"]) <= 3
        assert set(page) == {"items", "next_cursor"}
        seen += [item["id"] for item in page["items"]]
        cursor = page["next_cursor"]
        if cursor is None:
            break
    assert sorted(seen) == sorted(service.ids.served.values())
    assert len(seen) == len(set(seen))


def test_given_limit_above_the_cap_when_search_items_runs_then_the_page_is_capped(
    tmp_path: Path,
) -> None:
    running = start_service(tmp_path, leak_seed(), page_limit_max=2)
    try:
        response = running.get("/v1/items", limit="50")
        assert response.status_code == 200
        assert len(response.json()["items"]) <= 2
        assert response.json()["next_cursor"] is not None
    finally:
        running.stop()


def test_given_withheld_record_when_get_item_runs_then_status_and_bytes_match_an_unused_id(
    service: Service,
) -> None:
    missing = service.get("/v1/items/999999")
    assert (missing.status_code, missing.content) == (404, b'{"error":"not_found"}')
    for item_id in [*service.ids.withheld.values(), *service.ids.hidden.values()]:
        response = service.get(f"/v1/items/{item_id}")
        assert (response.status_code, response.content) == (404, missing.content)
    clean = service.get(f"/v1/items/{service.ids.served['clean_news']}")
    assert clean.status_code == 200 and set(clean.json()) == ITEM_FIELDS


def test_given_sources_when_list_sources_runs_then_rows_are_allowlisted_and_x_is_neutral(
    service: Service,
) -> None:
    response = service.get("/v1/sources")

    assert response.status_code == 200
    rows = response.json()["sources"]
    assert all(set(row) == SOURCE_FIELDS for row in rows)
    labels = [row["source"] for row in rows]
    assert "x:saved" in labels and "rss_atom:news" in labels
    assert not [label for label in labels if label.startswith(("likes", "bookmarks"))]
    neutral = next(row for row in rows if row["source"] == "x:saved")
    assert neutral["kind"] == "x"
    assert neutral["last_run_status"] == "ok"
    served = _all_items(service)
    for row in rows:
        mine = [item for item in served if item["source"] == row["source"]]
        assert row["item_count"] == len(mine), row["source"]
        assert row["latest_item_at"] == max((i["published_at"] for i in mine), default=None)


def test_given_digests_when_get_digest_runs_then_only_structured_clean_entries_return(
    service: Service,
) -> None:
    latest = service.get("/v1/digests/latest").json()

    assert set(latest) == DIGEST_FIELDS
    assert latest["id"] == service.ids.digest_latest
    assert all(set(entry) == ENTRY_FIELDS for entry in latest["entries"])
    assert [entry["title"] for entry in latest["entries"]] == service.ids.clean_entry_titles
    short = latest["entries"][1]
    assert short["sources"] == ["https://example.org/b"]
    old = service.get(f"/v1/digests/{service.ids.digest_old}").json()
    assert [entry["title"] for entry in old["entries"]] == ["Old clean entry"]
    assert service.get("/v1/digests/99999").content == b'{"error":"not_found"}'


@pytest.mark.parametrize(
    ("path", "params"),
    [
        ("/v1/items", {"limit": "{seed}"}),
        ("/v1/items", {"limit": "0"}),
        ("/v1/items", {"since": "{seed}"}),
        ("/v1/items", {"until": "not-a-date"}),
        ("/v1/items", {"cursor": "{seed}"}),
        ("/v1/items", {"q": "x" * 201}),
        ("/v1/items/{seed}", {}),
        ("/v1/digests/{seed}", {}),
    ],
)
def test_given_invalid_parameter_when_called_then_400_bad_request_without_echo(
    service: Service, path: str, params: dict
) -> None:
    handle = service.seed.handles[0]
    response = service.get(
        path.format(seed=handle), **{k: v.format(seed=handle) for k, v in params.items()}
    )

    assert (response.status_code, response.content) == (400, b'{"error":"bad_request"}')
    assert not leaked_values(response.text, [handle])


def test_given_mcp_client_when_tools_are_called_then_results_match_rest(service: Service) -> None:
    tools, calls, error = mcp_calls(
        service,
        [
            ("search_items", {"limit": 100}),
            ("get_item", {"id": service.ids.served["clean_news"]}),
            ("get_item", {"id": service.ids.withheld["author"]}),
            ("list_sources", {}),
            ("get_digest", {}),
            ("search_items", {"limit": "many"}),
        ],
    )

    assert error is None
    assert sorted(tools) == ["get_digest", "get_item", "list_sources", "search_items"]
    search, clean, withheld, sources, digest, bad = calls
    assert search.structured == service.get("/v1/items", limit="100").json()
    assert clean.structured == service.get(f"/v1/items/{service.ids.served['clean_news']}").json()
    assert (withheld.is_error, withheld.structured) == (True, {"error": "not_found"})
    assert sources.structured == service.get("/v1/sources").json()
    assert digest.structured == service.get("/v1/digests/latest").json()
    assert (bad.is_error, bad.structured) == (True, {"error": "bad_request"})


@pytest.mark.parametrize("login", [None, OTHER_LOGIN, "", LOGIN.upper() + "x"])
def test_given_missing_or_unlisted_login_when_any_route_or_tool_is_called_then_403(
    service: Service, login: str | None
) -> None:
    for path in REST_PATHS:
        response = service.get(path, login=login)
        assert (response.status_code, response.content) == (403, b'{"error":"forbidden"}'), path
    for name, arguments in TOOL_CALLS:
        response = raw_mcp(service, name, arguments, login=login)
        assert (response.status_code, response.content) == (403, b'{"error":"forbidden"}'), name
    assert service.get("/healthz", login=login).status_code == 200


def test_given_listed_login_in_other_case_when_called_then_it_is_admitted(
    service: Service,
) -> None:
    assert service.get("/v1/sources", login=LOGIN.upper()).status_code == 200


def test_given_allowlist_file_absent_when_any_route_is_called_then_403(
    own_service: Service,
) -> None:
    logins = own_service.root / "private" / "logins.toml"
    logins.rename(logins.with_suffix(".away"))

    for path in REST_PATHS:
        assert own_service.get(path).status_code == 403
    for name, arguments in TOOL_CALLS:
        assert raw_mcp(own_service, name, arguments).status_code == 403
    assert own_service.get("/healthz").status_code == 200


@pytest.mark.parametrize("host", ["0.0.0.0", "192.0.2.10", "example.org"])
def test_given_non_loopback_host_when_serve_starts_then_it_exits_before_binding(
    tmp_path: Path, host: str
) -> None:
    service = prepare_service(tmp_path, leak_seed())

    result = subprocess.run(
        serve_command(service, host=host),
        env=service.env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert result.returncode != 0
    assert "loopback" in result.stderr
    assert not port_open(service.port)


def _start_failure(service: Service) -> subprocess.CompletedProcess[str]:
    process = subprocess.Popen(
        serve_command(service),
        env=service.env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 120
    opened = False
    while process.poll() is None and time.monotonic() < deadline:
        opened = opened or port_open(service.port)
        time.sleep(0.05)
    if process.poll() is None:
        process.kill()
    stdout, stderr = process.communicate(timeout=30)
    assert not opened and not port_open(service.port)
    return subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr)


def _absent(service: Service) -> None:
    service.identity_path.unlink()


def _wide_mode(service: Service) -> None:
    service.identity_path.chmod(0o644)


def _empty(service: Service) -> None:
    service.identity_path.write_text("")


def _malformed(service: Service) -> None:
    service.identity_path.write_text(
        f'version = 1\n[[identity]\nhandles = ["{service.seed.handles[0]}"'
    )


def _in_git_tree(service: Service) -> None:
    repo = service.root / "repo"
    git_dir = repo / ".git"
    git_dir.mkdir(parents=True)
    (git_dir / "HEAD").write_text("ref: refs/heads/main\n")
    service.env["RUMEN_PROTECTED_IDENTITIES"] = str(
        write_identity_file(repo / "ids.toml", service.seed)
    )


def _under_projects(service: Service) -> None:
    target = service.root / "home" / "projects" / "ids.toml"
    service.env["RUMEN_PROTECTED_IDENTITIES"] = str(write_identity_file(target, service.seed))


@pytest.mark.parametrize(
    ("break_file", "expected"),
    [
        (_absent, "file: absent"),
        (_wide_mode, "file: group or other permission bits are set"),
        (_empty, "file: empty"),
        (_malformed, "file: malformed TOML"),
        (_in_git_tree, "file: inside a git work tree"),
        (_under_projects, "file: under the projects root"),
    ],
    ids=lambda value: getattr(value, "__name__", value),
)
def test_given_bad_identity_file_at_start_when_serve_runs_then_it_exits_3_without_a_socket(
    tmp_path: Path, break_file, expected: str
) -> None:
    service = prepare_service(tmp_path, leak_seed())
    break_file(service)

    result = _start_failure(service)

    assert result.returncode == 3
    assert expected in result.stderr
    assert not leaked_values(result.stdout + result.stderr, service.seed.values())


def test_given_identity_file_removed_while_running_when_called_then_503_until_restored(
    own_service: Service,
) -> None:
    backup = own_service.identity_path.with_suffix(".away")
    own_service.identity_path.rename(backup)

    for path in REST_PATHS:
        response = own_service.get(path)
        assert (response.status_code, response.content) == (503, b'{"error":"unavailable"}')
    for name, arguments in TOOL_CALLS:
        response = raw_mcp(own_service, name, arguments)
        assert (response.status_code, response.content) == (503, b'{"error":"unavailable"}')
    health = own_service.get("/healthz")
    assert health.status_code == 503
    assert health.json() == {
        "status": "degraded",
        "checks": {"protected_identities": "fail", "database": "ok"},
    }

    backup.rename(own_service.identity_path)
    assert own_service.get("/healthz").status_code == 200
    assert own_service.get("/v1/sources").status_code == 200


def _egress_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seed, **settings):
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse, Response

    from rumen.sources_api.app import EgressFilter
    from rumen.sources_api.settings import load_settings

    identity = write_identity_file(tmp_path / "private" / "ids.toml", seed)
    monkeypatch.setenv("RUMEN_PROTECTED_IDENTITIES", str(identity))
    path = tmp_path / "settings.toml"
    path.write_text(settings_toml(tmp_path, **settings))
    inner = FastAPI()

    @inner.get("/v1/echo/{value}")
    def echo(value: str) -> dict:
        return {"value": value}

    @inner.get("/v1/header")
    def header() -> JSONResponse:
        return JSONResponse({"ok": True}, headers={"x-note": seed.handles[0]})

    @inner.get("/v1/broken")
    def broken() -> Response:
        return Response(b"{not json", media_type="application/json")

    @inner.get("/v1/big")
    def big() -> dict:
        return {"blob": "a" * 5000}

    return EgressFilter(inner, load_settings(path))


def _call(app, path: str) -> httpx.Response:
    async def run() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            return await client.get(path)

    return asyncio.run(run())


def test_given_route_returning_an_entry_when_egress_runs_then_500_and_template_only_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    seed = leak_seed()
    app = _egress_app(tmp_path, monkeypatch, seed, egress_body_max_bytes=1000)
    caplog.set_level(logging.INFO, logger="rumen.sources_api")

    for path in (
        f"/v1/echo/{seed.handles[0]}",
        f"/v1/echo/{seed.numeric_ids[0]}",
        "/v1/header",
        "/v1/broken",
        "/v1/big",
    ):
        response = _call(app, path)
        assert (response.status_code, response.content) == (500, b'{"error":"internal"}'), path
    assert _call(app, "/v1/echo/clean").json() == {"value": "clean"}
    blocks = [r.getMessage() for r in caplog.records if r.getMessage().startswith("egress_block")]
    assert blocks == [
        "egress_block route=/v1/echo/{value}",
        "egress_block route=/v1/echo/{value}",
        "egress_block route=/v1/header",
        "egress_block route=/v1/broken",
        "egress_block route=/v1/big",
    ]
    assert app.blocks == 5
    assert not leaked_values(caplog.text, seed.values())


def test_given_seeded_database_when_leak_scan_runs_then_it_prints_counts_only_and_exits_0(
    tmp_path: Path,
) -> None:
    service = prepare_service(tmp_path, leak_seed())

    result = run_cli_command(service, "leak-scan", "--settings", str(service.settings_path))

    assert result.returncode == 0, result.stderr[-2000:]
    lines = result.stdout.splitlines()
    assert [line.split(":")[0] for line in lines] == [
        "records scanned",
        "records served",
        "records withheld",
        "egress blocks",
    ]
    counts = {line.split(":")[0]: int(line.split(":")[1]) for line in lines}
    assert counts["egress blocks"] == 0
    assert counts["records withheld"] > 0 and counts["records served"] > 0
    assert counts["records scanned"] == counts["records served"] + counts["records withheld"]
    assert not leaked_values(result.stdout + result.stderr, service.seed.values())


def test_given_an_egress_block_when_leak_scan_runs_then_it_exits_non_zero(
    tmp_path: Path,
) -> None:
    service = prepare_service(tmp_path, leak_seed(), egress_body_max_bytes=64)

    result = run_cli_command(service, "leak-scan", "--settings", str(service.settings_path))

    assert result.returncode != 0
    blocks = int(result.stdout.rsplit("egress blocks:", 1)[1])
    assert blocks > 0
    assert not leaked_values(result.stdout + result.stderr, service.seed.values())


def test_given_identity_header_setting_when_serving_then_only_that_header_is_honoured(
    tmp_path: Path,
) -> None:
    running = start_service(tmp_path, leak_seed(), identity_header="X-Other-Login")
    try:
        assert running.get("/v1/sources").status_code == 403
        other = httpx.get(running.url + "/v1/sources", headers={"X-Other-Login": LOGIN}, timeout=30)
        assert other.status_code == 200
        assert json.loads(other.text)["sources"]
    finally:
        running.stop()


def test_given_log_records_when_the_identity_filter_runs_then_matching_records_are_suppressed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rumen.sources_api.app import SUPPRESSED, IdentityLogFilter

    seed = leak_seed()
    identity = write_identity_file(tmp_path / "private" / "ids.toml", seed)
    monkeypatch.setenv("RUMEN_PROTECTED_IDENTITIES", str(identity))
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.addFilter(IdentityLogFilter())
    log = logging.getLogger("tests.sources_api.log_filter")
    log.addHandler(handler)
    log.propagate = False
    log.setLevel(logging.INFO)
    try:
        log.info("lookup for %s", seed.handles[0])
        try:
            raise ValueError(seed.urls[0])
        except ValueError:
            log.exception("request failed")
        log.info("clean line")
        identity.unlink()
        log.info("clean line after the file went away")
    finally:
        log.removeHandler(handler)

    assert stream.getvalue().splitlines() == [SUPPRESSED, SUPPRESSED, "clean line", SUPPRESSED]


def test_given_refused_request_when_logged_then_the_access_line_names_the_route_template(
    service: Service,
) -> None:
    assert service.get("/v1/items/123", login=OTHER_LOGIN).status_code == 403

    line = "access method=GET route=/v1/items/{item_id} status=403"
    deadline = time.monotonic() + 10
    while line not in service.logs() and time.monotonic() < deadline:
        time.sleep(0.1)
    assert line in service.logs()
