from __future__ import annotations

import json
import os
import shutil
import socket
import ssl
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import httpx
import pytest

from tests.sources_api.service_support import (
    IDENTITY_HEADER,
    LOGIN,
    OTHER_LOGIN,
    launch_service,
    leak_seed,
    prepare_service,
    serve_command,
    settings_toml,
)


def _search(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    cli = Path(sys.executable).with_name("rumen")
    child_env = dict(os.environ if env is None else env)
    for key in ("RUMEN_DB_DSN", "RUMEN_DB_SCHEMA", "RUMEN_PROTECTED_IDENTITIES", "RUMEN_CONFIG"):
        child_env.pop(key, None)
    return subprocess.run(
        [str(cli), "sources-api", "search", *args],
        env=child_env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )


def test_given_search_help_when_invoked_then_it_lists_the_filters_and_transports() -> None:
    result = _search("--help")
    assert result.returncode == 0 and not result.stderr
    for name in ("q", "source", "since", "until", "limit", "cursor", "socket", "base-url"):
        assert f"--{name}" in result.stdout


@pytest.mark.parametrize(
    "args",
    [
        ("--limit",),
        ("--socket", "relative.sock"),
        ("--socket", "/unused.sock", "--base-url", "https://sources.example.org"),
        ("--unknown", "synthetic-invalid-value"),
        ("--base-url", "http://sources.example.org/synthetic-invalid-value"),
    ],
)
def test_given_bad_arguments_when_cli_searches_then_it_reports_only_fixed_usage(
    args: tuple[str, ...],
) -> None:
    result = _search(*args)
    assert (result.returncode, result.stdout, result.stderr) == (
        2,
        "",
        "error: invalid search arguments. Run rumen sources-api search --help.\n",
    )


def test_given_absent_socket_when_cli_searches_then_it_reports_unavailable(tmp_path: Path) -> None:
    result = _search("--socket", str(tmp_path / "missing.sock"))
    assert (result.returncode, result.stdout, result.stderr) == (
        1,
        "",
        "error: Sources API unavailable. Check the configured socket or HTTPS endpoint.\n",
    )


@pytest.mark.parametrize("socket_state", ["file", "missing", "unset"])
def test_given_approved_empty_page_when_searching_then_cli_prints_one_page(
    socket_state: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    from rumen.cli import main

    sock = tmp_path / "named.sock"
    local = socket_state == "file"
    if local:
        sock.touch()
    socket_setting = {"search_socket": str(sock)} if socket_state != "unset" else {}
    settings = tmp_path / "settings.toml"
    settings.write_text(
        settings_toml(tmp_path, search_base_url="https://sources.example.org", **socket_setting)
    )
    monkeypatch.setenv("RUMEN_SOURCES_API_SETTINGS", str(settings))
    monkeypatch.setenv("AI_HOST", "example-client-host" if local else "example-serving-host")
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    page = {"items": [], "next_cursor": "synthetic-continuation"}

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.scheme == ("http" if local else "https")
        assert dict(request.url.params) == {"q": "clean", "cursor": "synthetic-previous"}
        return httpx.Response(200, json=page)

    def transport(**options: object) -> httpx.MockTransport:
        assert options.get("uds") == (str(sock) if local else None)
        return httpx.MockTransport(respond)

    monkeypatch.setattr(httpx, "HTTPTransport", transport)
    assert main(["sources-api", "search", "--q", "clean", "--cursor", "synthetic-previous"]) == 0
    out, err = capsys.readouterr()
    assert not err and len(out.splitlines()) == 1 and json.loads(out) == page


def test_given_no_configured_endpoint_when_cli_searches_then_it_does_not_open_a_transport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    from rumen.cli import main

    settings = tmp_path / "settings.toml"
    settings.write_text(settings_toml(tmp_path))
    legacy_socket = tmp_path / "rumen" / "sources-api.sock"
    legacy_socket.parent.mkdir()
    legacy_socket.touch()
    monkeypatch.setenv("AI_HOST", "example-serving-host")
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))

    def unexpected_transport(**options: object) -> None:
        pytest.fail("search opened a transport without a configured endpoint")

    monkeypatch.setattr(httpx, "HTTPTransport", unexpected_transport)
    assert main(["sources-api", "search", "--settings", str(settings)]) == 1
    assert capsys.readouterr() == (
        "",
        "error: Sources API unavailable. Check the configured socket or HTTPS endpoint.\n",
    )


@pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials")
def test_given_managed_local_endpoint_when_cli_searches_then_it_prints_the_rest_page(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    import tempfile

    root = tmp_path_factory.mktemp("uds")
    with tempfile.TemporaryDirectory(prefix="rumen-uds-", dir="/tmp") as raw_socket_dir:
        socket_dir = Path(raw_socket_dir)
        socket_dir.chmod(0o700)
        sock = socket_dir / "s.sock"
        service = prepare_service(root, leak_seed(), page_limit_max=1, search_socket=str(sock))
        env = {
            **service.env,
            "AI_HOST": "example-client-host",
            "RUMEN_SOURCES_API_SETTINGS": str(service.settings_path),
        }
        launch_service(service, [*serve_command(service), "--socket", str(sock)])
        try:
            expected = service.get("/v1/items", q="clean", limit=1).json()
            assert expected["items"] and expected["next_cursor"]
            first = _search("--q", "clean", "--limit", "1", env=env)
            assert first.returncode == 0 and not first.stderr
            assert len(first.stdout.splitlines()) == 1 and json.loads(first.stdout) == expected

            cursor = expected["next_cursor"]
            continued = _search("--q", "clean", "--limit", "1", "--cursor", cursor, env=env)
            assert continued.returncode == 0 and not continued.stderr
            assert (
                json.loads(continued.stdout)
                == service.get("/v1/items", q="clean", limit=1, cursor=cursor).json()
            )

            empty = _search("--q", "missing-fixture-item", env=env)
            assert (empty.returncode, empty.stderr, json.loads(empty.stdout)) == (
                0,
                "",
                {"items": [], "next_cursor": None},
            )
            rejected = _search("--limit", service.seed.handles[0], env=env)
            assert (rejected.returncode, rejected.stdout, rejected.stderr) == (
                2,
                "",
                "error: invalid search arguments. Run rumen sources-api search --help.\n",
            )
        finally:
            service.stop()


def test_given_managed_https_endpoint_when_cli_searches_then_tls_and_admission_are_enforced(
    tmp_path: Path,
) -> None:
    openssl = shutil.which("openssl")
    if openssl is None:
        pytest.skip("openssl required to generate a disposable TLS certificate")
    cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
    subprocess.run(
        [
            openssl,
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-days",
            "1",
            "-subj",
            "/CN=synthetic",
            "-addext",
            "subjectAltName=IP:127.0.0.1",
            "-out",
            str(cert),
            "-keyout",
            str(key),
        ],
        check=True,
        capture_output=True,
        timeout=10,
    )
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(cert, key)
    service = prepare_service(tmp_path, leak_seed(), page_limit_max=1)

    class SyntheticIngress(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            _, prefix, subpath = self.path.split("/", 2)
            login = LOGIN if prefix == "sources-api" else OTHER_LOGIN
            response = httpx.get(
                f"{service.url}/{subpath}", headers={IDENTITY_HEADER: login}, timeout=5
            )
            self.send_response(response.status_code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(response.content)

        def log_message(self, *args: object) -> None:
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), SyntheticIngress) as ingress:
        ingress.socket = tls.wrap_socket(ingress.socket, server_side=True)
        endpoint = f"https://127.0.0.1:{ingress.server_port}"
        with service.settings_path.open("a") as settings:
            settings.write(f"search_base_url = {json.dumps(endpoint + '/sources-api/')}\n")
        launch_service(service, serve_command(service))
        thread = Thread(target=ingress.serve_forever, daemon=True, kwargs={"poll_interval": 0.05})
        thread.start()
        try:
            env = {
                **service.env,
                "AI_HOST": "example-remote-host",
                "RUMEN_SOURCES_API_SETTINGS": str(service.settings_path),
            }
            env.pop("SSL_CERT_FILE", None)
            untrusted = _search("--q", "clean", env=env)
            assert untrusted.returncode == 1 and not untrusted.stdout
            assert untrusted.stderr == (
                "error: Sources API unavailable. Check the configured socket or HTTPS endpoint.\n"
            )
            env["SSL_CERT_FILE"] = str(cert)
            page = service.get("/v1/items", q="clean", limit=1).json()
            cursor = page["next_cursor"]
            assert page["items"] and cursor
            continued = _search("--q", "clean", "--limit", "1", "--cursor", cursor, env=env)
            assert continued.returncode == 0 and not continued.stderr
            assert len(continued.stdout.splitlines()) == 1
            assert (
                json.loads(continued.stdout)
                == service.get("/v1/items", q="clean", limit=1, cursor=cursor).json()
            )
            denied = _search("--base-url", endpoint + "/denied", "--q", "clean", env=env)
            assert (denied.returncode, denied.stdout, denied.stderr) == (
                1,
                "",
                "error: Sources API access refused. Use an admitted host or service account.\n",
            )
        finally:
            ingress.shutdown()
            thread.join(timeout=5)
            service.stop()


@pytest.mark.parametrize(
    ("failure", "diagnostic"),
    [
        (403, "Sources API access refused. Use an admitted host or service account."),
        ("timeout", "Sources API unavailable. Check the configured socket or HTTPS endpoint."),
        ("malformed", "Sources API unavailable. Check the configured socket or HTTPS endpoint."),
    ],
)
def test_given_https_failure_when_cli_searches_then_stdout_is_empty(
    failure: str | int,
    diagnostic: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    from rumen.cli import main

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.scheme == "https"
        if failure == "timeout":
            raise httpx.ReadTimeout("synthetic-detail")
        if failure == "malformed":
            return httpx.Response(200, json={"unexpected": "synthetic-detail"})
        return httpx.Response(failure, json={"error": "synthetic-detail"})

    monkeypatch.setattr(httpx, "HTTPTransport", lambda **_: httpx.MockTransport(respond))
    assert main(["sources-api", "search", "--base-url", "https://sources.example.org"]) == 1
    assert capsys.readouterr() == ("", f"error: {diagnostic}\n")
