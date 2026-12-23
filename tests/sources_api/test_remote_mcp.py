from __future__ import annotations

import base64
import hashlib
import json
import stat
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from rumen.remote_mcp.app import create_app

ORIGIN = "https://rumen.example"
RESOURCE = ORIGIN + "/mcp"
CALLBACK = "https://app.example/callback"
PASSWORD = "synthetic-test-password"
VERIFIER = "x" * 43
QUERY = "sunbird calibration"
pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@dataclass
class Clock:
    now: float

    def __call__(self):
        return self.now


@pytest.fixture
async def pilot(tmp_path, monkeypatch):
    config_path = tmp_path / "config.local.json"
    audit_path = tmp_path / "remote-mcp-audit.jsonl"
    socket_path = tmp_path / "sources.sock"
    salt = bytes(16)
    password_digest = hashlib.scrypt(PASSWORD.encode(), salt=salt, n=16384, r=8, p=1, dklen=32)
    config = {
        "enabled": True,
        "login": "password",
        "owner": "fixture-owner",
        "password_hash": f"{salt.hex()}:{password_digest.hex()}",
        "session_signing_key": bytes(range(32)).hex(),
        "redirect_uris": [CALLBACK],
        "audit_path": str(audit_path),
        "sources_socket": str(socket_path),
    }

    def update(**changes):
        config.update(changes)
        config_path.write_text(json.dumps({"remote_mcp": config}), encoding="utf-8")
        config_path.chmod(0o600)

    update()
    monkeypatch.setenv("RUMEN_CONFIG", str(config_path))
    clock = Clock(time.time())
    app = create_app(ORIGIN, clock=clock)
    async with (
        app.router.lifespan_context(app.router),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=ORIGIN) as client,
    ):
        yield client, update, audit_path, socket_path, clock


async def register(client, method="none"):
    response = await client.post(
        "/oauth/register",
        json={
            "redirect_uris": [CALLBACK],
            "token_endpoint_auth_method": method,
            "grant_types": ["authorization_code", "refresh_token"],
            "response_types": ["code"],
        },
    )
    assert response.status_code == 201
    return response.json()


async def authorize(client, client_id, **changes):
    params = {
        "client_id": client_id,
        "redirect_uri": CALLBACK,
        "resource": RESOURCE,
        "scope": "search",
        "response_type": "code",
        "state": "request-state",
        "code_challenge_method": "S256",
        "code_challenge": base64.urlsafe_b64encode(hashlib.sha256(VERIFIER.encode()).digest())
        .decode()
        .rstrip("="),
    }
    params.update(changes)
    return await client.get("/oauth/authorize", params=params, follow_redirects=False)


async def approve(client, login, password=PASSWORD):
    url = login.headers["location"]
    return await client.post(url, data={"password": password}, follow_redirects=False)


async def token(client, client_id, code, **changes):
    data = {
        "client_id": client_id,
        "grant_type": "authorization_code",
        "redirect_uri": CALLBACK,
        "resource": RESOURCE,
        "code_verifier": VERIFIER,
        "code": code,
    }
    data.update(changes)
    return await client.post("/oauth/token", data=data)


async def grant(client):
    client_id = (await register(client))["client_id"]
    result = await approve(client, (await authorize(client, client_id)))
    assert result.status_code == 303
    code = parse_qs(urlsplit(result.headers["location"]).query)["code"][0]
    return (await token(client, client_id, code)).json()["access_token"]


async def rpc(client, token_value, method, params=None, **extra_headers):
    headers = {"Accept": "application/json, text/event-stream", **extra_headers}
    if token_value is not None:
        headers["Authorization"] = f"Bearer {token_value}"
    return await client.post(
        "/mcp",
        headers=headers,
        json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}},
    )


async def search(client, token_value, **headers):
    return await rpc(
        client, token_value, "tools/call", {"name": "search", "arguments": {"q": QUERY}}, **headers
    )


async def test_given_discovery_when_owner_completes_pkce_then_mcp_serves_fixture_and_rotates_refresh(
    pilot,
):
    client, _, _, _, clock = pilot
    challenge = await rpc(client, None, "tools/list")
    assert challenge.status_code == 401
    assert (
        f'resource_metadata="{ORIGIN}/.well-known/oauth-protected-resource/mcp"'
        in (challenge.headers["www-authenticate"])
    )
    protected = (await client.get("/.well-known/oauth-protected-resource/mcp")).json()
    assert protected["resource"] == RESOURCE
    server = (await client.get("/.well-known/oauth-authorization-server")).json()
    assert server["code_challenge_methods_supported"] == ["S256"]
    assert server["token_endpoint"] == ORIGIN + "/oauth/token"
    assert server["registration_endpoint"] == ORIGIN + "/oauth/register"

    client_id = (await register(client))["client_id"]
    login = await authorize(client, client_id)
    assert login.status_code == 302
    assert "Secure" in login.headers["set-cookie"] and "HttpOnly" in login.headers["set-cookie"]
    page = await client.get(login.headers["location"])
    assert page.status_code == 200
    assert page.headers["referrer-policy"] == "same-origin"
    csp = page.headers["content-security-policy"]
    assert f"form-action 'self' {urlsplit(CALLBACK).scheme}://{urlsplit(CALLBACK).netloc};" in csp
    assert 'type="password"' in page.text and "app.example" in page.text

    approved = await approve(client, login)
    callback = urlsplit(approved.headers["location"])
    query = parse_qs(callback.query)
    assert approved.status_code == 303
    assert (callback.hostname, query["state"]) == ("app.example", ["request-state"])
    code = query["code"][0]
    assert (await token(client, client_id, code, code_verifier="y" * 43)).json()[
        "error"
    ] == "invalid_grant"
    assert (await token(client, client_id, code, resource=ORIGIN + "/elsewhere")).status_code == 400
    initial = (await token(client, client_id, code)).json()
    assert initial["scope"] == "search" and initial["expires_in"] == 300
    assert (await token(client, client_id, code)).json()["error"] == "invalid_grant"

    bearer = initial["access_token"]
    initialize = await rpc(
        client,
        bearer,
        "initialize",
        {
            "protocolVersion": "2025-11-25",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "1"},
        },
    )
    assert initialize.json()["result"]["protocolVersion"] == "2025-11-25"
    assert (await search(client, bearer)).json()["result"]["structuredContent"]["items"][0][
        "title"
    ] == ("Sunbird calibration notebook")
    refresh_request = {
        "client_id": client_id,
        "grant_type": "refresh_token",
        "refresh_token": initial["refresh_token"],
        "resource": RESOURCE,
    }
    rotated = (await client.post("/oauth/token", data=refresh_request)).json()
    assert rotated["refresh_token"] != initial["refresh_token"]
    assert (await rpc(client, rotated["access_token"], "tools/list")).status_code == 200
    assert (await client.post("/oauth/token", data=refresh_request)).json()[
        "error"
    ] == "invalid_grant"
    assert (await rpc(client, rotated["access_token"], "tools/list")).status_code == 401
    expiration_test = await grant(client)
    assert (await rpc(client, expiration_test, "tools/list")).status_code == 200
    clock.now += 301
    assert (await rpc(client, expiration_test, "tools/list")).status_code == 401


async def test_given_a_confidential_client_when_using_basic_auth_then_the_pkce_exchange_succeeds(
    pilot,
):
    client, _, _, _, _ = pilot
    registration = await register(client, "client_secret_basic")
    client_id = registration["client_id"]
    result = await approve(client, await authorize(client, client_id))
    code = parse_qs(urlsplit(result.headers["location"]).query)["code"][0]
    response = await client.post(
        "/oauth/token",
        auth=(client_id, registration["client_secret"]),
        data={
            "grant_type": "authorization_code",
            "redirect_uri": CALLBACK,
            "resource": RESOURCE,
            "code_verifier": VERIFIER,
            "code": code,
        },
    )
    assert response.status_code == 200
    assert (await rpc(client, response.json()["access_token"], "tools/list")).status_code == 200


async def test_given_wrong_passwords_when_lockout_starts_then_even_the_right_password_waits(pilot):
    client, _, _, _, clock = pilot
    first = await authorize(client, (await register(client))["client_id"])
    assert (await approve(client, first, "wrong")).status_code == 401
    for _ in range(4):
        assert (await approve(client, first, "wrong")).status_code == 401
    fresh_client = await authorize(client, (await register(client))["client_id"])
    assert (await approve(client, fresh_client)).status_code == 429
    clock.now += 61
    assert (await approve(client, fresh_client)).status_code == 303


async def test_given_wrong_audience_when_authorizing_then_no_login_or_access_token_is_issued(pilot):
    client, _, _, _, _ = pilot
    response = await authorize(
        client, (await register(client))["client_id"], resource=ORIGIN + "/other"
    )
    assert response.status_code == 302
    query = parse_qs(urlsplit(response.headers["location"]).query)
    assert query["error"] == ["invalid_target"]
    assert "code" not in query
    assert (await rpc(client, None, "tools/list")).status_code == 401
    other_origin = "https://other.example"
    other_app = create_app(other_origin)
    async with (
        other_app.router.lifespan_context(other_app.router),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=other_app), base_url=other_origin
        ) as other,
    ):
        response = await rpc(other, await grant(client), "tools/list")
        assert response.status_code == 401
        assert 'error="invalid_token"' in response.headers["www-authenticate"]


async def test_given_an_issued_token_when_file_disables_service_then_only_health_remains_open(
    pilot,
):
    client, update, _, _, _ = pilot
    bearer = await grant(client)
    update(enabled=False)
    assert (await client.get("/healthz")).status_code == 200
    assert (await client.get("/.well-known/oauth-authorization-server")).status_code == 503
    assert (await client.get("/nonexistent")).status_code == 503
    assert (await client.post("/oauth/token")).status_code == 503
    assert (await rpc(client, bearer, "tools/list")).status_code == 503
    update(enabled=True)
    assert (await rpc(client, bearer, "tools/list")).status_code == 401


async def test_given_forged_identity_headers_when_dispatched_then_only_bearer_identity_reaches_audit(
    pilot,
):
    client, _, audit_path, _, _ = pilot
    headers = {
        "X-Example-User-Login": "another-user",
        "Cf-Access-Authenticated-User-Email": "forged",
    }
    assert (await search(client, None, **headers)).status_code == 401
    assert (await search(client, (await grant(client)), **headers)).status_code == 200
    line = json.loads(audit_path.read_text())
    assert line["principal"] == "fixture-owner"
    assert line["corpus"] == "synthetic"
    assert line["query_length"] == len(QUERY) and len(line["query_hash"]) == 64
    assert line["time"].endswith("+00:00")
    assert QUERY not in audit_path.read_text() and "query" not in line
    assert stat.S_IMODE(audit_path.stat().st_mode) == 0o600
    malformed = await rpc(
        client,
        await grant(client),
        "tools/call",
        {"name": "search", "arguments": {"q": QUERY, "limit": "invalid"}},
    )
    assert malformed.json()["result"]["structuredContent"] == {"error": "bad_request"}
    assert len(audit_path.read_text().splitlines()) == 2


async def test_given_an_unwritable_audit_target_when_searching_then_no_backend_result_is_returned(
    pilot,
):
    client, _, audit_path, _, _ = pilot
    target = audit_path.with_name("untouched")
    target.write_text("fixture")
    target.chmod(0o600)
    audit_path.symlink_to(target)
    before = target.stat()
    reply = (await search(client, await grant(client))).json()["result"]
    assert reply["structuredContent"] == {"error": "unavailable"}
    after = target.stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    assert target.read_text() == "fixture"


async def test_given_a_login_in_one_browser_when_posted_without_its_cookie_then_approval_is_refused(
    pilot,
):
    client, _, _, _, _ = pilot
    login = await authorize(client, (await register(client))["client_id"])
    client.cookies.clear()
    assert (await approve(client, login)).status_code == 400


async def test_given_live_rate_limits_when_a_query_is_denied_then_it_is_audited_and_the_window_resets(
    pilot,
):
    client, update, audit_path, _, clock = pilot
    first = await grant(client)
    second = await grant(client)
    update(per_token_per_minute=1, global_per_minute=2)
    assert (await search(client, first)).json()["result"]["isError"] is False
    assert (await search(client, first)).json()["result"]["structuredContent"] == {
        "error": "rate_limited"
    }
    assert (await search(client, second)).json()["result"]["isError"] is False
    assert (await search(client, (await grant(client)))).json()["result"]["structuredContent"] == {
        "error": "rate_limited"
    }
    assert [json.loads(line)["decision"] for line in audit_path.read_text().splitlines()] == [
        "allowed",
        "rate_limited",
        "allowed",
        "rate_limited",
    ]
    clock.now += 61
    assert (await search(client, first)).json()["result"]["isError"] is False


async def test_given_mcp_connection_when_listing_tools_then_it_exposes_only_read_only_stdio_search(
    pilot,
):
    client, _, _, _, _ = pilot
    tools = (await rpc(client, (await grant(client)), "tools/list")).json()["result"]["tools"]
    assert [tool["name"] for tool in tools] == [
        "search",
        "list_sources",
        "get_entity",
        "get_entity_neighbours",
        "cite_item",
        "server_info",
    ]
    assert tools[0]["annotations"]["readOnlyHint"] is True
    assert set(tools[0]["inputSchema"]["properties"]) == {
        "q",
        "source",
        "since",
        "until",
        "limit",
        "cursor",
        "sort",
    }


async def test_given_separate_corpora_when_config_flips_then_real_uses_only_the_admitted_socket(
    pilot, monkeypatch
):
    client, update, audit_path, socket_path, _ = pilot
    bearer = await grant(client)
    assert (await search(client, bearer)).json()["result"]["structuredContent"]["items"][0][
        "source"
    ] == "synthetic"
    transport = httpx.AsyncHTTPTransport

    def uds(*, uds, trust_env):
        assert Path(uds) == socket_path and trust_env is False

        def dispatch(request):
            assert request.url.path == "/v1/items" and request.url.params["q"] == QUERY
            assert "x-example-user-login" not in request.headers
            return httpx.Response(200, json={"items": [], "next_cursor": "real-socket"})

        return httpx.MockTransport(dispatch)

    monkeypatch.setattr(httpx, "AsyncHTTPTransport", uds)
    update(corpus="real", log_query_text=True)
    assert (await search(client, bearer, **{"X-Example-User-Login": "forged"})).json()["result"][
        "structuredContent"
    ] == {"items": [], "next_cursor": "real-socket"}
    events = [json.loads(line) for line in audit_path.read_text().splitlines()]
    assert [event["corpus"] for event in events] == ["synthetic", "real"]
    assert "query" not in events[-1]
    assert events[-1]["query_length"] == len(QUERY)
    monkeypatch.setattr(httpx, "AsyncHTTPTransport", transport)
    update(corpus="synthetic")
    assert (await search(client, bearer)).json()["result"]["structuredContent"]["items"][0][
        "source"
    ] == "synthetic"


async def test_given_a_connected_app_when_the_service_restarts_then_refresh_keeps_it_connected(
    pilot,
):
    client, update, audit_path, _, clock = pilot
    client_id = (await register(client))["client_id"]
    result = await approve(client, await authorize(client, client_id))
    code = parse_qs(urlsplit(result.headers["location"]).query)["code"][0]
    issued = (await token(client, client_id, code)).json()
    state = audit_path.parent / "remote-mcp-state.json"
    assert stat.S_IMODE(state.stat().st_mode) == 0o600

    restarted = create_app(ORIGIN, clock=clock)
    async with (
        restarted.router.lifespan_context(restarted.router),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=restarted), base_url=ORIGIN) as again,
    ):
        assert (await rpc(again, issued["access_token"], "tools/list")).status_code == 401
        refreshed = await again.post(
            "/oauth/token",
            data={
                "client_id": client_id,
                "grant_type": "refresh_token",
                "refresh_token": issued["refresh_token"],
                "resource": RESOURCE,
            },
        )
        assert refreshed.status_code == 200
        assert (await rpc(again, refreshed.json()["access_token"], "tools/list")).status_code == 200

        update(redirect_uris=[CALLBACK, "https://other.example/callback"])
        stale = await again.post(
            "/oauth/token",
            data={
                "client_id": client_id,
                "grant_type": "refresh_token",
                "refresh_token": refreshed.json()["refresh_token"],
                "resource": RESOURCE,
            },
        )
        assert stale.status_code >= 400


async def test_given_a_google_callback_when_a_page_loads_then_form_action_allows_the_google_relay(
    pilot,
):
    client, update, _, _, _ = pilot
    plain = (await client.get("/oauth/login/none")).headers["content-security-policy"]
    update(redirect_uris=["https://oauth-redirect.googleusercontent.com/r/custom-mcp-x"])
    google = (await client.get("/oauth/login/none")).headers["content-security-policy"]
    assert "https://*.google.com" not in plain
    assert (
        "form-action 'self' https://*.google.com https://oauth-redirect.googleusercontent.com;"
        in google
    )


async def test_given_remote_mcp_when_server_info_is_called_then_it_returns_semver_and_git_commit(
    pilot,
):
    from rumen.sources_api.version import PLUGIN_VERSION, get_server_info

    client, _, _, _, _ = pilot
    bearer = await grant(client)
    response = await rpc(client, bearer, "tools/call", {"name": "server_info", "arguments": {}})
    assert response.status_code == 200
    payload = response.json()["result"]["structuredContent"]
    assert payload == get_server_info()
    assert payload["plugin_version"] == PLUGIN_VERSION
    assert payload["git_commit"] and payload["git_commit"] != ""

    listed = await rpc(client, bearer, "tools/call", {"name": "list_sources", "arguments": {}})
    assert listed.status_code == 200
    sources_payload = listed.json()["result"]["structuredContent"]
    assert sources_payload["sources"][0]["source"] == "synthetic"
    assert sources_payload["sources"][0]["item_count"] == 1

    entity_resp = await rpc(
        client, bearer, "tools/call", {"name": "get_entity", "arguments": {"topic_entity_id": 1}}
    )
    assert entity_resp.status_code == 200
    entity_payload = entity_resp.json()["result"]["structuredContent"]
    assert entity_payload["id"] == 1
    assert entity_payload["canonical_title"] == "Sunbird calibration notebook"
    assert len(entity_payload["items"]) == 1

    neighbours_resp = await rpc(
        client,
        bearer,
        "tools/call",
        {"name": "get_entity_neighbours", "arguments": {"topic_entity_id": 1, "limit": 5}},
    )
    assert neighbours_resp.status_code == 200
    assert neighbours_resp.json()["result"]["structuredContent"] == {
        "entity_id": 1,
        "neighbours": [],
    }


GOOGLE_CLIENT = "fixture.apps.googleusercontent.com"
GOOGLE_SUB = "synthetic-google-subject"
GOOGLE_EMAIL = "owner@example.invalid"
GOOGLE_REDIRECT = "/oidc/google-return"
GOOGLE_SECRET_ENV = "RUMEN_TEST_GOOGLE_CLIENT_SECRET"
SYNTHETIC_MARKER = "synthetic-do-not-log"


@pytest.fixture
def google_config(pilot):
    _, update, _, _, _ = pilot
    update(
        login="google",
        password_hash=None,
        google_client_id=GOOGLE_CLIENT,
        google_client_secret_env=GOOGLE_SECRET_ENV,
        google_allowed_sub=GOOGLE_SUB,
        google_allowed_email=GOOGLE_EMAIL,
        google_redirect_path=GOOGLE_REDIRECT,
    )
    return pilot


async def test_given_google_settings_when_login_unspecified_then_google_is_the_only_control(pilot):
    client, _, audit_path, _, _ = pilot
    config_path = audit_path.with_name("config.local.json")
    config = json.loads(config_path.read_text())
    config["remote_mcp"] = {
        **{k: v for k, v in config["remote_mcp"].items() if k not in {"login", "password_hash"}},
        "google_client_id": GOOGLE_CLIENT,
        "google_client_secret_env": GOOGLE_SECRET_ENV,
        "google_allowed_sub": GOOGLE_SUB,
        "google_allowed_email": GOOGLE_EMAIL,
        "google_redirect_path": GOOGLE_REDIRECT,
    }
    config_path.write_text(json.dumps(config))
    start = await authorize(client, (await register(client))["client_id"])
    page = await client.get(start.headers["location"])
    assert page.status_code == 200
    assert page.text.count("<button") == 1 and "Sign in with Google" in page.text
    assert 'type="password"' not in page.text
    assert "https://accounts.google.com" in page.headers["content-security-policy"]


@pytest.mark.parametrize(
    "changes",
    [
        {"google_allowed_sub": None},
        {"google_allowed_email": None},
        {"google_client_secret_env": "literal-secret-value"},
        {"google_redirect_path": "/mcp"},
    ],
)
async def test_given_invalid_google_settings_when_registering_then_service_fails_closed(
    google_config, changes
):
    client, update, _, _, _ = google_config
    update(**changes)
    result = await client.post("/oauth/register", json={"redirect_uris": [CALLBACK]})
    assert result.status_code == 503 and result.json() == {"error": "unavailable"}


@pytest.fixture(scope="module")
def google_signers():
    return [rsa.generate_private_key(public_exponent=65537, key_size=2048) for _ in range(2)]


class FakeGoogle:
    def __init__(self, signers):
        self.keys = signers
        self.grants = {}
        self.tokens = []
        self.exchanges = 0
        self.jwks_fetches = 0

    def callback(self, authorization_url, *, claims=None, omit=(), signer=0, challenge=None):
        target = urlsplit(authorization_url)
        assert (target.scheme, target.netloc, target.path) == (
            "https",
            "accounts.google.com",
            "/o/oauth2/v2/auth",
        )
        query = dict(httpx.QueryParams(target.query))
        assert query["client_id"] == GOOGLE_CLIENT
        assert query["response_type"] == "code"
        assert set(query["scope"].split()) == {"openid", "email"}
        assert query["code_challenge_method"] == "S256" and len(query["code_challenge"]) == 43
        assert query["redirect_uri"] == ORIGIN + GOOGLE_REDIRECT
        code = f"{SYNTHETIC_MARKER}-code-{len(self.grants)}"
        self.grants[code] = (
            challenge or query["code_challenge"],
            {
                "iss": "https://accounts.google.com",
                "aud": GOOGLE_CLIENT,
                "exp": int(time.time()) + 300,
                "nonce": query["nonce"],
                "sub": GOOGLE_SUB,
                "email": GOOGLE_EMAIL,
                "email_verified": True,
                **(claims or {}),
            },
            omit,
            signer,
        )
        return query["redirect_uri"] + "?" + urlencode({"code": code, "state": query["state"]})

    def respond(self, request):
        if request.url == "https://www.googleapis.com/oauth2/v3/certs":
            self.jwks_fetches += 1
            key = jwt.algorithms.RSAAlgorithm.to_jwk(self.keys[0].public_key(), as_dict=True)
            return httpx.Response(
                200,
                json={"keys": [{**key, "kid": "fixture", "alg": "RS256", "use": "sig"}]},
                headers={"Cache-Control": "public, max-age=120"},
            )
        assert request.method == "POST" and request.url == "https://oauth2.googleapis.com/token"
        self.exchanges += 1
        form = dict(httpx.QueryParams(request.content.decode()))
        assert form["grant_type"] == "authorization_code"
        assert form["client_id"] == GOOGLE_CLIENT
        assert form["redirect_uri"] == ORIGIN + GOOGLE_REDIRECT
        assert form["client_secret"] == SYNTHETIC_MARKER
        challenge, claims, omit, signer = self.grants[form["code"]]
        verifier = form["code_verifier"]
        assert 43 <= len(verifier) <= 128
        actual = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode()
        if actual.rstrip("=") != challenge:
            return httpx.Response(400, json={"error_description": SYNTHETIC_MARKER})
        token = jwt.encode(
            {k: v for k, v in claims.items() if k not in omit},
            self.keys[signer],
            algorithm="RS256",
            headers={"kid": "fixture"},
        )
        self.tokens.append(token)
        return httpx.Response(200, json={"id_token": token, "access_token": SYNTHETIC_MARKER})


@pytest.fixture
async def google_pilot(google_config, google_signers, monkeypatch):
    _, update, audit_path, _, clock = google_config
    monkeypatch.setenv(GOOGLE_SECRET_ENV, SYNTHETIC_MARKER)
    google = FakeGoogle(google_signers)
    app = create_app(ORIGIN, clock=clock, google_transport=httpx.MockTransport(google.respond))
    async with (
        app.router.lifespan_context(app.router),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=ORIGIN) as client,
    ):
        yield client, google, audit_path, update, clock


async def google_login(client):
    client_id = (await register(client))["client_id"]
    start = await authorize(client, client_id)
    assert start.status_code == 302
    page = await client.get(start.headers["location"])
    assert page.status_code == 200 and "Sign in with Google" in page.text
    return client_id, start.headers["location"]


async def begin_google(client):
    client_id, login_url = await google_login(client)
    submit = await client.post(login_url)
    assert submit.status_code == 303
    return client_id, submit.headers["location"]


async def test_given_allowlisted_google_account_when_signing_in_then_mcp_pkce_grants_access(
    google_pilot,
):
    client, google, _, _, _ = google_pilot
    client_id, upstream = await begin_google(client)
    callback = await client.get(google.callback(upstream))
    assert callback.status_code == 303
    redirect = urlsplit(callback.headers["location"])
    assert (redirect.scheme, redirect.netloc, redirect.path) == (
        "https",
        "app.example",
        "/callback",
    )
    query = parse_qs(redirect.query)
    assert query["state"] == ["request-state"]
    [code] = query["code"]
    not_s256 = await authorize(client, client_id, code_challenge_method="plain")
    assert not_s256.status_code == 400
    assert (await token(client, client_id, code, code_verifier="z" * 43)).json()[
        "error"
    ] == "invalid_grant"
    response = await token(client, client_id, code)
    assert response.status_code == 200
    assert (await search(client, response.json()["access_token"])).status_code == 200


@pytest.mark.parametrize(
    "claims",
    [{"sub": "other-fixture-subject"}, {"email": "other@example.invalid"}],
    ids=["sub", "email"],
)
async def test_given_other_google_account_when_signing_in_then_refusal_is_hashed_and_redacted(
    google_pilot, caplog, claims
):
    client, google, audit_path, _, _ = google_pilot
    caplog.set_level("DEBUG", logger="rumen.remote_mcp")
    _, upstream = await begin_google(client)
    callback_url = google.callback(upstream, claims=claims)
    result = await client.get(callback_url)
    assert result.status_code == 403 and "This account cannot connect" in result.text
    assert "location" not in result.headers
    audit = audit_path.read_text()
    entry = json.loads(audit)
    assert entry["event"] == "google_login" and entry["decision"] == "account_refused"
    assert len(entry["account_hash"]) == 16
    for private in (
        GOOGLE_SUB,
        GOOGLE_EMAIL,
        *claims.values(),
        SYNTHETIC_MARKER,
        *google.tokens,
        *parse_qs(urlsplit(callback_url).query)["state"],
    ):
        assert private not in result.text + audit + caplog.text


@pytest.mark.parametrize(
    ("claims", "omit", "signer"),
    [
        ({}, (), 1),
        ({"aud": "other-client"}, (), 0),
        ({"aud": [GOOGLE_CLIENT]}, (), 0),
        ({"iss": "https://other.example"}, (), 0),
        ({"exp": 1}, (), 0),
        ({"nonce": "other-nonce"}, (), 0),
        ({}, ("email_verified",), 0),
        ({"email_verified": False}, (), 0),
        ({"email_verified": "true"}, (), 0),
    ],
    ids=[
        "signature",
        "audience",
        "audience-list",
        "issuer",
        "expiry",
        "nonce",
        "missing-verification",
        "false-verification",
        "non-boolean-verification",
    ],
)
async def test_given_invalid_google_id_token_when_callback_runs_then_no_grant_is_issued(
    google_pilot, claims, omit, signer
):
    client, google, audit_path, _, _ = google_pilot
    _, upstream = await begin_google(client)
    result = await client.get(google.callback(upstream, claims=claims, omit=omit, signer=signer))
    assert result.status_code == 403 and "Google sign-in could not be verified" in result.text
    assert "location" not in result.headers
    assert json.loads(audit_path.read_text())["decision"] == "verification_failed"


async def test_given_google_callback_when_state_is_wrong_unbound_or_replayed_then_it_is_refused(
    google_pilot,
):
    client, google, _, _, _ = google_pilot
    _, upstream = await begin_google(client)
    callback = google.callback(upstream)
    state = parse_qs(urlsplit(callback).query)["state"][0]
    for url in (callback.replace(state, "unknown"), callback + "&state=duplicate"):
        assert (await client.get(url)).status_code == 400
    cookies = list(client.cookies.jar)
    client.cookies.clear()
    assert (await client.get(callback)).status_code == 400
    for cookie in cookies:
        client.cookies.jar.set_cookie(cookie)
    assert google.exchanges == 0
    assert (await client.get(callback)).status_code == 303
    assert (await client.get(callback)).status_code == 400
    assert google.exchanges == 1


async def test_given_mismatched_google_pkce_when_exchanging_then_sign_in_fails(
    google_pilot, caplog
):
    client, google, audit_path, _, _ = google_pilot
    _, upstream = await begin_google(client)
    result = await client.get(google.callback(upstream, challenge="z" * 43))
    assert result.status_code == 403 and google.exchanges == 1 and google.jwks_fetches == 0
    assert "location" not in result.headers
    assert SYNTHETIC_MARKER not in result.text + audit_path.read_text() + caplog.text


async def test_given_google_client_secret_is_missing_when_submitting_then_provider_is_not_called(
    google_pilot, monkeypatch
):
    client, google, _, _, _ = google_pilot
    monkeypatch.delenv(GOOGLE_SECRET_ENV)
    _, login = await google_login(client)
    result = await client.post(login)
    assert result.status_code == 503 and "Google sign-in is unavailable" in result.text
    assert "location" not in result.headers and google.exchanges == 0


async def test_given_google_denials_when_lockout_starts_then_an_allowed_account_must_wait(
    google_pilot,
):
    client, google, _, _, clock = google_pilot
    for _ in range(5):
        _, upstream = await begin_google(client)
        refused = await client.get(google.callback(upstream, claims={"sub": "another-subject"}))
        assert refused.status_code == 403
    _, login = await google_login(client)
    locked = await client.post(login)
    assert locked.status_code == 429 and locked.headers["retry-after"] == "60"
    clock.now += 61
    upstream = (await client.post(login)).headers["location"]
    assert (await client.get(google.callback(upstream))).status_code == 303
    assert google.exchanges == 6 and google.jwks_fetches == 1
    clock.now += 60
    _, upstream = await begin_google(client)
    assert (
        await client.get(google.callback(upstream, claims={"iss": "accounts.google.com"}))
    ).status_code == 303
    assert google.jwks_fetches == 2


@pytest.mark.parametrize("change", [{"login": "password"}, {"google_allowed_sub": "new-subject"}])
async def test_given_google_grant_when_login_mode_or_subject_changes_then_token_is_invalidated(
    google_pilot, change
):
    client, google, _, update, _ = google_pilot
    client_id, upstream = await begin_google(client)
    callback = await client.get(google.callback(upstream))
    [code] = parse_qs(urlsplit(callback.headers["location"]).query)["code"]
    grant_response = await token(client, client_id, code)
    assert grant_response.status_code == 200
    access = grant_response.json()["access_token"]
    assert (await search(client, access)).status_code == 200
    salt = bytes(16)
    digest = hashlib.scrypt(PASSWORD.encode(), salt=salt, n=16384, r=8, p=1, dklen=32)
    update(password_hash=f"{salt.hex()}:{digest.hex()}")
    assert (await search(client, access)).status_code == 200
    kept = await token(
        client,
        client_id,
        "",
        grant_type="refresh_token",
        refresh_token=grant_response.json()["refresh_token"],
    )
    assert kept.status_code == 200
    update(**change)
    assert (await search(client, access)).status_code == 401
    renewed = await token(
        client,
        client_id,
        "",
        grant_type="refresh_token",
        refresh_token=kept.json()["refresh_token"],
    )
    assert renewed.status_code in {400, 401}
    assert "access_token" not in renewed.json()


async def test_given_no_login_when_public_pages_are_requested_then_privacy_and_terms_are_served(
    pilot,
):
    client, *_ = pilot
    for path, needle in (("/", "Rumen"), ("/privacy", "single-user"), ("/terms", "as is")):
        response = await client.get(path)
        assert response.status_code == 200
        assert needle in response.text
        assert response.headers["content-type"].startswith("text/html")
    assert (await client.get("/oauth/token")).status_code == 405


async def test_given_no_login_when_icons_are_requested_then_the_mark_is_served_and_linked(pilot):
    client, *_ = pilot
    home = await client.get("/")
    for href in ("/favicon.svg", "/favicon.ico", "/apple-touch-icon.png"):
        assert f'href="{href}"' in home.text
    for path, media in (
        ("/favicon.svg", "image/svg+xml"),
        ("/favicon.ico", "image/x-icon"),
        ("/favicon-16.png", "image/png"),
        ("/favicon-32.png", "image/png"),
        ("/apple-touch-icon.png", "image/png"),
        ("/icon-512.png", "image/png"),
    ):
        response = await client.get(path)
        assert response.status_code == 200
        assert response.headers["content-type"] == media
        assert len(response.content) > 100
