"""Runtime SemVer and git commit telemetry for the Rumen plugin."""

from __future__ import annotations

import functools
import importlib.metadata
import re
import subprocess
from pathlib import Path

try:
    PLUGIN_VERSION = importlib.metadata.version("rumen")
except importlib.metadata.PackageNotFoundError:
    PLUGIN_VERSION = "0.1.0"
UNAVAILABLE = "unavailable"
_SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")
_DEFAULT_REPO_DIR = Path(__file__).resolve().parents[3]


def resolve_git_commit(repo_dir: Path | None = None) -> str:
    """Return the short git HEAD SHA for ``repo_dir``, or ``'unavailable'``.

    Always queries git directly (never a cached stale value on disk) and falls back
    explicitly to ``'unavailable'`` when git or a checkout is absent.
    """
    target = _DEFAULT_REPO_DIR if repo_dir is None else repo_dir
    if not target.exists():
        return UNAVAILABLE
    try:
        completed = subprocess.run(
            ["git", "-C", str(target), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return UNAVAILABLE
    if completed.returncode != 0:
        return UNAVAILABLE
    sha = completed.stdout.strip().lower()
    return sha if _SHA_RE.fullmatch(sha) else UNAVAILABLE


@functools.lru_cache(maxsize=1)
def _default_git_commit() -> str:
    return resolve_git_commit(_DEFAULT_REPO_DIR)


def get_server_info(repo_dir: Path | None = None) -> dict[str, str]:
    """Return read-only plugin version and git commit telemetry."""
    commit = _default_git_commit() if repo_dir is None else resolve_git_commit(repo_dir)
    return {
        "plugin_version": PLUGIN_VERSION,
        "git_commit": commit,
    }
