from __future__ import annotations

import hashlib
import hmac
import json
import os
import stat
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

AUDIT_NAME = "remote-mcp-audit.jsonl"
_FILE_LIMIT = 1024 * 1024


def https_url(value: str) -> bool:
    parsed = urlsplit(value)
    return (
        parsed.scheme == "https"
        and bool(parsed.hostname)
        and parsed.username is None
        and parsed.password is None
        and "#" not in value
        and not any(char.isspace() or char == "\\" for char in value)
    )


@contextmanager
def _private_file(path: Path, flags: int):
    fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) != 0o600
            or info.st_nlink != 1
        ):
            raise ValueError("expected an owner-only regular file")
        yield fd
    finally:
        os.close(fd)


class Settings(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    enabled: bool = False
    corpus: Literal["synthetic", "real"] = "synthetic"
    owner: str = Field(min_length=1, max_length=256)
    login: Literal["google", "password"] = "google"
    password_hash: str | None = Field(
        default=None, pattern=r"^[a-fA-F0-9]{32}:[a-fA-F0-9]{64}$", repr=False
    )
    google_client_id: str | None = Field(default=None, min_length=1, max_length=256)
    google_client_secret_env: str | None = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    google_allowed_sub: str | None = Field(default=None, min_length=1, max_length=255, repr=False)
    google_allowed_email: str | None = Field(
        default=None, max_length=320, pattern=r"^[^@\s]+@[^@\s]+$", repr=False
    )
    google_redirect_path: str = Field(
        default="/oauth/google/callback",
        max_length=256,
        pattern=r"^/[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*$",
    )
    session_signing_key: str = Field(pattern=r"^[a-fA-F0-9]{64}$", repr=False)
    redirect_uris: list[str] = Field(min_length=1, max_length=16)
    sources_socket: str | None = None
    audit_path: str
    log_query_text: bool = False
    per_token_per_minute: int = Field(default=30, ge=1)
    global_per_minute: int = Field(default=60, ge=1)

    @field_validator("redirect_uris")
    @classmethod
    def _redirects(cls, values: list[str]) -> list[str]:
        if not all(len(value) <= 2048 and https_url(value) for value in values):
            raise ValueError("expected absolute HTTPS callback URLs")
        return values

    @model_validator(mode="after")
    def _login_settings(self) -> Settings:
        if self.login == "password":
            if self.password_hash is None:
                raise ValueError("password login requires a password hash")
            return self
        if not all(
            (
                self.google_client_id,
                self.google_client_secret_env,
                self.google_allowed_sub,
                self.google_allowed_email,
            )
        ):
            raise ValueError("Google login requires client and account settings")
        if self.google_redirect_path in {
            "/healthz",
            "/mcp",
            "/oauth/authorize",
            "/oauth/login",
            "/oauth/register",
            "/oauth/token",
        } or self.google_redirect_path.startswith("/oauth/login/"):
            raise ValueError("Google callback path is already in use")
        return self

    @property
    def signing_key(self) -> bytes:
        return bytes.fromhex(self.session_signing_key)

    @property
    def identity_generation(self) -> bytes:
        credentials = (
            self.password_hash
            if self.login == "password"
            else [
                self.google_client_id,
                self.google_allowed_sub,
                self.google_allowed_email,
                self.google_redirect_path,
            ]
        )
        identity = json.dumps([self.owner, self.login, credentials, self.redirect_uris]).encode()
        return hmac.digest(self.signing_key, b"owner\0" + identity, "sha256")


def load_settings() -> Settings | None:
    path = Path(os.environ.get("RUMEN_CONFIG") or "config.local.json").expanduser()
    try:
        with _private_file(path, os.O_RDONLY) as fd, os.fdopen(fd, "rb", closefd=False) as config:
            raw = json.loads(config.read(_FILE_LIMIT + 1))
            if not isinstance(raw, dict):
                return None
        settings = Settings.model_validate(raw.get("remote_mcp"))
        audit_path = Path(settings.audit_path)
        if not audit_path.is_absolute() or audit_path.name != AUDIT_NAME:
            return None
        if settings.corpus == "real" and (
            not settings.sources_socket or not Path(settings.sources_socket).is_absolute()
        ):
            return None
        return settings if settings.enabled else None
    except (OSError, ValueError, RecursionError):
        return None


def audit(settings: Settings, now: float, query: str, *, allowed: bool) -> None:
    key = hmac.digest(settings.signing_key, b"query-audit", "sha256")
    entry = {
        "time": datetime.fromtimestamp(now, UTC).isoformat(),
        "principal": settings.owner,
        "corpus": settings.corpus,
        "query_length": len(query),
        "query_hash": hashlib.blake2s(query.encode(errors="surrogatepass"), key=key).hexdigest(),
        "decision": "allowed" if allowed else "rate_limited",
    }
    if settings.log_query_text and settings.corpus == "synthetic":
        entry["query"] = query
    _append_audit(settings, entry)


def audit_google_login(settings: Settings, now: float, decision: str, account: str = "") -> None:
    entry = {
        "time": datetime.fromtimestamp(now, UTC).isoformat(),
        "event": "google_login",
        "decision": decision,
    }
    if account:
        key = hmac.digest(settings.signing_key, b"google-login-audit", "sha256")
        entry["account_hash"] = hashlib.blake2s(
            account.encode(), key=key, digest_size=8
        ).hexdigest()
    _append_audit(settings, entry)


def _append_audit(settings: Settings, entry: dict) -> None:
    path = Path(settings.audit_path)
    directory = path.parent.stat()
    if directory.st_uid != os.getuid() or directory.st_mode & 0o077:
        raise ValueError("expected an owner-only audit directory")
    record = json.dumps(entry, separators=(",", ":")).encode() + b"\n"
    with _private_file(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND) as fd:
        if os.write(fd, record) != len(record):
            raise OSError("incomplete audit record")
