"""Resolve credentials for authenticated GitHub sources."""

import os
import subprocess


def resolve_github_token(token_env: str, *, error_type: type[RuntimeError]) -> str:
    """Use the configured environment value or the scheduled user's GitHub CLI login."""
    token = os.environ.get(token_env, "").strip()
    if token:
        return token

    try:
        token = subprocess.run(
            ["gh", "auth", "token", "--hostname", "github.com"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            encoding="ascii",
            timeout=5,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError, UnicodeError):
        token = ""
    if token:
        return token
    raise error_type(
        f"GitHub token environment variable {token_env!r} is unset and "
        "no GitHub credential is available from gh auth token"
    )
