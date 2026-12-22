from __future__ import annotations

import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from tests.sources_api.support import (
    REPO_ROOT,
    SCRUBBED_ENV,
    Seed,
    assert_no_seed,
    write_identity_file,
)

SERVING_HOST = "example-serving-host"


def _serving_hosts() -> list[str]:
    path = Path(
        os.environ.get("RUMEN_SOURCES_API_SETTINGS") or REPO_ROOT / "config" / "sources_api.toml"
    )
    if not path.is_file():
        return []
    return list(tomllib.loads(path.read_text()).get("serving_hosts", []))


def _require_serving_host() -> None:
    host = os.environ.get("AI_HOST") or "<unset>"
    if host not in _serving_hosts():
        pytest.skip(f"AI_HOST={host} is not a sources-api serving host")


def _tracked_paths(root: Path) -> list[str]:
    listed = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z"], capture_output=True, check=True
    ).stdout
    return [path for path in listed.decode().split("\0") if path]


def test_given_serving_host_when_suite_runs_then_real_identity_file_is_valid() -> None:
    _require_serving_host()
    result = subprocess.run(
        [sys.executable, "-m", "rumen.cli", "sources-api", "identities", "check"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if result.returncode != 0:
        pytest.fail(
            f"identities check exited {result.returncode} for the real protected-identity file",
            pytrace=False,
        )


def test_given_serving_host_when_suite_runs_then_no_tracked_file_holds_an_entry() -> None:
    _require_serving_host()
    from rumen.sources_api.identities import IdentityFileError, load_identities

    try:
        matcher = load_identities().matcher()
    except IdentityFileError:
        pytest.fail("the real protected-identity file is missing or invalid", pytrace=False)
    root = Path(
        subprocess.run(
            ["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True
        ).stdout.strip()
    )
    hits = []
    for path in _tracked_paths(root):
        file = root / path
        if not file.is_file():
            continue
        if matcher.hit(path) or matcher.hit(file.read_bytes().decode("utf-8", "replace")):
            hits.append("<path withheld>" if matcher.hit(path) else path)
    if hits:
        pytest.fail(
            f"{len(hits)} tracked files hold a protected entry: {', '.join(sorted(hits))}",
            pytrace=False,
        )


def _run_guard(
    test_name: str, cwd: Path, tmp_path: Path, **env: str
) -> subprocess.CompletedProcess[str]:
    settings = tmp_path / "guard-settings.toml"
    settings.write_text(f'serving_hosts = ["{SERVING_HOST}"]\n')
    child_env = {key: value for key, value in os.environ.items() if key not in SCRUBBED_ENV}
    child_env["RUMEN_SOURCES_API_SETTINGS"] = str(settings)
    child_env.update(env)
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            f"{Path(__file__).resolve()}::{test_name}",
            "-p",
            "no:cacheprovider",
            "-n",
            "0",
            "-rs",
            "-q",
        ],
        cwd=cwd,
        env=child_env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


VALID_GUARD = "test_given_serving_host_when_suite_runs_then_real_identity_file_is_valid"
REPOSITORY_GUARD = "test_given_serving_host_when_suite_runs_then_no_tracked_file_holds_an_entry"


def test_given_serving_host_and_missing_file_when_guard_runs_then_it_fails_without_content(
    tmp_path: Path,
) -> None:
    result = _run_guard(
        VALID_GUARD,
        REPO_ROOT,
        tmp_path,
        AI_HOST=SERVING_HOST,
        RUMEN_PROTECTED_IDENTITIES=str(tmp_path / "missing.toml"),
    )

    assert result.returncode == 1, result.stdout[-2000:]
    assert "1 failed" in result.stdout


def test_given_serving_host_and_invalid_file_when_guard_runs_then_it_fails_without_content(
    tmp_path: Path, seed: Seed
) -> None:
    path = write_identity_file(tmp_path / "ids.toml", seed, mode=0o644)

    result = _run_guard(
        VALID_GUARD,
        REPO_ROOT,
        tmp_path,
        AI_HOST=SERVING_HOST,
        RUMEN_PROTECTED_IDENTITIES=str(path),
    )

    assert result.returncode == 1, result.stdout[-2000:]
    assert "1 failed" in result.stdout
    assert_no_seed(result.stdout + result.stderr, seed.values())


def test_given_serving_host_and_valid_file_when_guard_runs_then_it_passes(
    tmp_path: Path, seed: Seed
) -> None:
    path = write_identity_file(tmp_path / "ids.toml", seed)

    result = _run_guard(
        VALID_GUARD,
        REPO_ROOT,
        tmp_path,
        AI_HOST=SERVING_HOST,
        RUMEN_PROTECTED_IDENTITIES=str(path),
    )

    assert result.returncode == 0, result.stdout[-2000:]
    assert "1 passed" in result.stdout


def test_given_non_serving_host_when_guard_runs_then_it_skips_naming_the_host(
    tmp_path: Path,
) -> None:
    result = _run_guard(VALID_GUARD, REPO_ROOT, tmp_path, AI_HOST="example-client-host")

    assert result.returncode == 0, result.stdout[-2000:]
    assert "1 skipped" in result.stdout
    assert "AI_HOST=example-client-host is not a sources-api serving host" in result.stdout


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=True)


def test_given_tracked_file_with_entry_when_repository_guard_runs_then_it_names_paths_only(
    tmp_path: Path, seed: Seed
) -> None:
    repo = tmp_path / "repo"
    (repo / "notes").mkdir(parents=True)
    _git(repo, "init", "-q")
    (repo / "notes" / "leak.txt").write_text(f"liked by @{seed.handles[0]}\n")
    (repo / "notes" / "other.md").write_text(f"see {seed.urls[0]}\n")
    (repo / "notes" / "clean.txt").write_text("nothing here\n")
    (repo / "untracked.txt").write_text(f"{seed.phrases[0]}\n")
    _git(repo, "add", "notes")
    path = write_identity_file(tmp_path / "private" / "ids.toml", seed)

    result = _run_guard(
        REPOSITORY_GUARD,
        repo,
        tmp_path,
        AI_HOST=SERVING_HOST,
        RUMEN_PROTECTED_IDENTITIES=str(path),
    )

    assert result.returncode == 1, result.stdout[-2000:]
    assert "2 tracked files hold a protected entry: notes/leak.txt, notes/other.md" in (
        result.stdout
    )
    assert "clean.txt" not in result.stdout and "untracked.txt" not in result.stdout
    assert_no_seed(result.stdout + result.stderr, seed.values())


def test_given_clean_tracked_files_when_repository_guard_runs_then_it_passes(
    tmp_path: Path, seed: Seed
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "clean.txt").write_text("nothing here\n")
    _git(repo, "add", "clean.txt")
    path = write_identity_file(tmp_path / "private" / "ids.toml", seed)

    result = _run_guard(
        REPOSITORY_GUARD,
        repo,
        tmp_path,
        AI_HOST=SERVING_HOST,
        RUMEN_PROTECTED_IDENTITIES=str(path),
    )

    assert result.returncode == 0, result.stdout[-2000:]
