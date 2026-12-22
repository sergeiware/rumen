from __future__ import annotations

import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import quote

import httpx
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from rumen.db.migrate import upgrade_to_head
from rumen.models import Digest, FeedItem, FeedRun
from tests.sources_api.support import SCRUBBED_ENV, Seed, synthetic_handle, write_identity_file

IDENTITY_HEADER = "X-Example-User-Login"
LOGIN = "tester@example.org"
OTHER_LOGIN = "stranger@example.org"
NEUTRAL_LABEL = "x:saved"
SHORT_HOSTS = ["t.co", "bit.ly"]
BASE_TIME = datetime(2026, 11, 1, tzinfo=UTC)


def leak_seed() -> Seed:
    return Seed(
        handles=[synthetic_handle()],
        phrases=[f"Example Display {os.urandom(3).hex()}", f"bio phrase {os.urandom(3).hex()}"],
    )


def settings_toml(root: Path, **overrides: object) -> str:
    values: dict[str, object] = {
        "serving_hosts": ["example-serving-host"],
        "identity_header": IDENTITY_HEADER,
        "allowed_logins_file": str(root / "private" / "logins.toml"),
        "short_link_hosts": SHORT_HOSTS,
        "neutral_x_label": NEUTRAL_LABEL,
        "page_limit_max": 100,
        "excerpt_chars": 2000,
        "egress_body_max_bytes": 2097152,
    }
    values.update(overrides)
    return "".join(f"{key} = {json.dumps(value)}\n" for key, value in values.items())


def fullwidth(text: str) -> str:
    return "".join(chr(ord(c) + 0xFEE0) if "!" <= c <= "~" else c for c in text)


def variants(value: str) -> set[str]:
    bare = value.split("://", 1)[-1]
    return {
        value,
        bare,
        value.upper(),
        "@" + value,
        quote("@" + value, safe=""),
        quote(value, safe=""),
        fullwidth(value),
        "\u200b".join(value),
        value.replace("_", "%5F"),
        value.replace("_", "&#95;"),
    }


def _strings(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for key, item in value.items() for s in (*_strings(key), *_strings(item))]
    if isinstance(value, list):
        return [s for item in value for s in _strings(item)]
    if value is None or isinstance(value, bool):
        return []
    return [str(value)]


def leaked_values(text: str, values: list[str]) -> list[int]:
    haystack = text
    try:
        haystack += "\n" + "\n".join(_strings(json.loads(text)))
    except ValueError:
        pass
    folded = " ".join(haystack.casefold().split())
    return [
        index
        for index, value in enumerate(values)
        if any(" ".join(variant.casefold().split()) in folded for variant in variants(value))
    ]


@dataclass
class SeededIds:
    withheld: dict[str, int] = field(default_factory=dict)
    served: dict[str, int] = field(default_factory=dict)
    hidden: dict[str, int] = field(default_factory=dict)
    digest_old: int = 0
    digest_latest: int = 0
    clean_entry_titles: list[str] = field(default_factory=list)


def seed_database(path: Path, seed: Seed) -> SeededIds:
    handle = seed.handles[0]
    numeric_id = seed.numeric_ids[0]
    display = seed.phrases[0]
    bio = seed.phrases[1] if len(seed.phrases) > 1 else seed.phrases[0]
    linked = seed.urls[0]
    engine = create_engine(f"sqlite:///{path}")
    upgrade_to_head(engine)
    ids = SeededIds()
    withheld = {
        "author": dict(source="likes:personal", author=handle),
        "url_x": dict(source="bookmarks", url=f"https://x.com/{handle}/status/102"),
        "url_twitter_case": dict(url=f"https://twitter.com/{handle.upper()}"),
        "url_mobile": dict(url=f"https://mobile.twitter.com/{handle}/status/3"),
        "url_percent": dict(url=f"https://example.org/u/%40{handle}"),
        "retweet": dict(title=f"RT @{handle}: hello there"),
        "percent_text": dict(content=f"see %40{handle} now"),
        "intent": dict(content=f"https://twitter.com/intent/user?screen_name={handle}"),
        "numeric_url": dict(url=f"https://x.com/i/user/{numeric_id}"),
        "display_name": dict(title=f"Thread by {display}"),
        "bio": dict(content=f"their bio says {bio} and more"),
        "quoted": dict(content=f'quoting "{display}" here'),
        "linked_account": dict(content=f"also at {linked}"),
        "short_url": dict(url="https://t.co/abc123"),
        "encoded_short": dict(content="go https%3A%2F%2Ft.co%2Fxyz9 now"),
        "fullwidth": dict(title=f"by {fullwidth(handle)}"),
        "zero_width": dict(title="by " + "\u200b".join(handle)),
        "digest_like_tag": dict(tags=[f"@{handle}"]),
    }
    served = {
        "clean_news": dict(source="rss_atom:news", title="Postgres index tips"),
        "clean_github": dict(source="github_stars", title="A parser library"),
        "clean_like": dict(source="likes:personal", title="A saved thread on caching"),
        "clean_labelled_bookmark": dict(
            source=f"bookmarks:{handle}", title="Notes on vector search"
        ),
        "clean_metadata": dict(
            title="Release notes",
            canonical_url=f"https://x.com/{handle}/status/9",
            link_metadata={"expanded_url": f"https://twitter.com/{handle}", "id": numeric_id},
        ),
        "clean_short_in_text": dict(
            title="Short link inside", content="read https://t.co/zz9 later"
        ),
    }
    hidden = {
        "inactive": dict(title="Dropped clean item", status="dropped"),
        "deleted": dict(title="Deleted clean item", source_deleted_at=BASE_TIME),
    }
    with Session(engine) as session:
        offset = 0
        for group, target in ((withheld, ids.withheld), (served, ids.served), (hidden, ids.hidden)):
            for name, values in group.items():
                offset += 1
                row = FeedItem(
                    source=values.pop("source", "rss_atom:news"),
                    source_id=f"{name}-{offset}",
                    url=values.pop("url", f"https://example.org/post/{offset}"),
                    title=values.pop("title", f"Clean title {offset}"),
                    content=values.pop("content", f"Clean body {offset}"),
                    author=values.pop("author", "someone"),
                    published_at=BASE_TIME + timedelta(hours=offset),
                    status=values.pop("status", "active"),
                    tags=values.pop("tags", ["databases"]),
                    matched_keywords=["index"],
                    category="engineering",
                    **values,
                )
                session.add(row)
                session.flush()
                target[name] = row.id
        session.add_all(
            [
                FeedRun(
                    source="rss_atom:news",
                    started_at=BASE_TIME,
                    completed_at=BASE_TIME + timedelta(minutes=1),
                    status="ok",
                ),
                FeedRun(
                    source=f"bookmarks:{handle}",
                    started_at=BASE_TIME,
                    completed_at=BASE_TIME + timedelta(minutes=2),
                    status="error",
                    error_message=f"failed for @{handle}",
                    high_water_mark=numeric_id,
                    source_state={"user": handle},
                    diagnostics={"profile": f"https://x.com/{handle}"},
                ),
                FeedRun(
                    source="likes:personal",
                    started_at=BASE_TIME,
                    completed_at=BASE_TIME + timedelta(minutes=3),
                    status="ok",
                ),
            ]
        )
        clean_entry = {
            "title": "Clean digest entry",
            "source": "https://example.org/a",
            "summary": "A clean summary",
            "action": "Read it",
            "sources": ["https://example.org/a"],
        }
        old = Digest(
            period_start=BASE_TIME - timedelta(days=14),
            period_end=BASE_TIME - timedelta(days=7),
            content_json={"active_tool_updates": [dict(clean_entry, title="Old clean entry")]},
            content_markdown="old",
            generated_at=BASE_TIME - timedelta(days=7),
        )
        latest = Digest(
            period_start=BASE_TIME - timedelta(days=7),
            period_end=BASE_TIME,
            content_json={
                "active_tool_updates": [
                    clean_entry,
                    dict(clean_entry, title="Mentions name", summary=f"by {display} today"),
                ],
                "immediate_techniques": [
                    dict(clean_entry, title="Profile link", source=f"https://x.com/{handle}"),
                    dict(clean_entry, title="Short source", source="https://t.co/q1"),
                ],
                "horizon_developments": [
                    dict(
                        clean_entry,
                        title="Clean with short sources",
                        sources=["https://t.co/q2", "https://example.org/b"],
                    )
                ],
                "noise_suppressed": {"count": 1, "examples": [handle]},
            },
            content_markdown=f"mentions @{handle}",
            generated_at=BASE_TIME,
        )
        session.add_all([old, latest])
        session.commit()
        ids.digest_old = old.id
        ids.digest_latest = latest.id
        ids.clean_entry_titles = ["Clean digest entry", "Clean with short sources"]
    engine.dispose()
    return ids


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def port_open(port: int) -> bool:
    with socket.socket() as probe:
        probe.settimeout(0.5)
        return probe.connect_ex(("127.0.0.1", port)) == 0


@dataclass
class Service:
    root: Path
    seed: Seed
    ids: SeededIds
    port: int
    process: subprocess.Popen | None
    identity_path: Path
    settings_path: Path
    env: dict[str, str]

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def get(self, path: str, *, login: str | None = LOGIN, **params: object) -> httpx.Response:
        headers = {IDENTITY_HEADER: login} if login else {}
        return httpx.get(self.url + path, params=params or None, headers=headers, timeout=30)

    def request(self, method: str, path: str, *, login: str | None = LOGIN) -> httpx.Response:
        headers = {IDENTITY_HEADER: login} if login else {}
        return httpx.request(method, self.url + path, headers=headers, timeout=30)

    def logs(self) -> str:
        return (self.root / "stdout.log").read_text() + (self.root / "stderr.log").read_text()

    def stop(self) -> None:
        if self.process is not None and self.process.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(self.process.pid, signal.SIGTERM)
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait(timeout=15)


def prepare_service(root: Path, seed: Seed, **settings: object) -> Service:
    (root / "home").mkdir(parents=True, exist_ok=True)
    (root / "db").mkdir(exist_ok=True)
    identity_path = write_identity_file(root / "private" / "ids.toml", seed)
    (root / "private" / "logins.toml").write_text(f'logins = ["{LOGIN}"]\n')
    settings_path = root / "settings.toml"
    settings_path.write_text(settings_toml(root, **settings))
    db_path = root / "db" / "curation.db"
    ids = seed_database(db_path, seed)
    env = {key: value for key, value in os.environ.items() if key not in SCRUBBED_ENV}
    env.update(
        HOME=str(root / "home"),
        RUMEN_DB_DSN=f"sqlite:///{db_path}",
        RUMEN_PROTECTED_IDENTITIES=str(identity_path),
        PYTHONUNBUFFERED="1",
    )
    env.pop("RUMEN_DB_SCHEMA", None)
    return Service(root, seed, ids, free_port(), None, identity_path, settings_path, env)


def serve_command(service: Service, host: str = "127.0.0.1") -> list[str]:
    return [
        sys.executable,
        "-m",
        "rumen.cli",
        "sources-api",
        "serve",
        "--host",
        host,
        "--port",
        str(service.port),
        "--settings",
        str(service.settings_path),
    ]


def start_service(root: Path, seed: Seed, **settings: object) -> Service:
    service = prepare_service(root, seed, **settings)
    return launch_service(service, serve_command(service))


def launch_service(service: Service, command: list[str]) -> Service:
    with (
        (service.root / "stdout.log").open("w") as stdout,
        (service.root / "stderr.log").open("w") as stderr,
    ):
        service.process = subprocess.Popen(
            command, env=service.env, stdout=stdout, stderr=stderr, start_new_session=True
        )
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        if service.process.poll() is not None:
            raise RuntimeError(f"sources-api serve exited {service.process.returncode}")
        try:
            if httpx.get(service.url + "/healthz", timeout=2).status_code == 200:
                return service
        except httpx.HTTPError:
            pass
        time.sleep(0.2)
    service.stop()
    raise RuntimeError("sources-api serve did not become healthy")


def run_cli_command(service: Service, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "rumen.cli", "sources-api", *args],
        env=service.env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


@dataclass
class ToolCall:
    name: str
    arguments: dict
    is_error: bool
    text: str
    structured: dict | None


def mcp_calls(
    service: Service, calls: list[tuple[str, dict]], *, login: str | None = LOGIN
) -> tuple[list[str] | None, list[ToolCall], str | None]:
    import httpx2
    from mcp.client import Client
    from mcp.client.streamable_http import streamable_http_client

    async def run() -> tuple[list[str], list[ToolCall]]:
        headers = {IDENTITY_HEADER: login} if login else {}
        async with httpx2.AsyncClient(headers=headers, timeout=30) as http:
            async with Client(
                streamable_http_client(service.url + "/mcp", http_client=http)
            ) as client:
                tools = [tool.name for tool in (await client.list_tools()).tools]
                results = []
                for name, arguments in calls:
                    result = await client.call_tool(name, arguments)
                    text = "".join(getattr(block, "text", "") for block in result.content)
                    results.append(
                        ToolCall(name, arguments, result.is_error, text, result.structured_content)
                    )
                return tools, results

    try:
        tools, results = asyncio.run(run())
    except Exception as exc:
        return None, [], f"{type(exc).__name__}"
    return tools, results, None


def raw_mcp(service: Service, name: str, arguments: dict, *, login: str | None = LOGIN):
    headers = {
        "accept": "application/json, text/event-stream",
        "content-type": "application/json",
    }
    if login:
        headers[IDENTITY_HEADER] = login
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    }
    return httpx.post(service.url + "/mcp", headers=headers, json=body, timeout=30)
