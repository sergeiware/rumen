from __future__ import annotations

import json
import os
import secrets
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRUBBED_ENV = ("RUMEN_PROTECTED_IDENTITIES", "RUMEN_CONFIG", "RUMEN_SOURCES_API_SETTINGS")


def synthetic_handle() -> str:
    return "anonex_" + secrets.token_hex(4)


def synthetic_numeric_id() -> str:
    return "1" + "".join(secrets.choice("0123456789") for _ in range(18))


@dataclass
class Seed:
    handles: list[str] = field(default_factory=lambda: [synthetic_handle()])
    numeric_ids: list[str] = field(default_factory=lambda: [synthetic_numeric_id()])
    phrases: list[str] = field(default_factory=lambda: [f"Example Display {secrets.token_hex(3)}"])
    urls: list[str] = field(
        default_factory=lambda: [f"https://example.org/linked_{secrets.token_hex(3)}"]
    )

    def values(self) -> list[str]:
        return [*self.handles, *self.numeric_ids, *self.phrases, *self.urls]


def identity_toml(
    *,
    handles: Iterable[str],
    numeric_ids: Iterable[str] = (),
    phrases: Iterable[str] = (),
    urls: Iterable[str] = (),
    version: int = 1,
) -> str:
    def array(values: Iterable[str]) -> str:
        return "[" + ", ".join(json.dumps(value) for value in values) + "]"

    return (
        f"version = {version}\n\n[[identity]]\n"
        f"handles = {array(handles)}\n"
        f"numeric_ids = {array(numeric_ids)}\n"
        f"phrases = {array(phrases)}\n"
        f"urls = {array(urls)}\n"
    )


def write_identity_file(path: Path, seed: Seed, *, mode: int = 0o600) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        identity_toml(
            handles=seed.handles,
            numeric_ids=seed.numeric_ids,
            phrases=seed.phrases,
            urls=seed.urls,
        )
    )
    path.chmod(mode)
    return path


def write_pipeline_config(path: Path, sources: list[dict]) -> Path:
    path.write_text(json.dumps({"classifier_escalation_alarm_threshold": 0.5, "sources": sources}))
    return path


def cli_env(home: Path, **overrides: str) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if key not in SCRUBBED_ENV}
    env["HOME"] = str(home)
    env.update(overrides)
    return env


def run_cli(args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "rumen.cli", "sources-api", *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def assert_no_seed(text: str, values: Iterable[str]) -> None:
    folded = text.casefold()
    leaked = [index for index, value in enumerate(values) if value.casefold() in folded]
    assert not leaked, f"seeded value positions {leaked} appeared in output"
