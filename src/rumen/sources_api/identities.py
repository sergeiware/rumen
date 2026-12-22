from __future__ import annotations

import json
import os
import re
import stat
import tomllib
from dataclasses import dataclass
from pathlib import Path

from rumen.sources_api.matcher import Matcher, normalize, phrase_forms, strip_url

IDENTITY_FILE_ENV = "RUMEN_PROTECTED_IDENTITIES"
DEFAULT_IDENTITY_FILE = "~/.config/rumen/protected-identities.toml"
KINDS = ("handles", "numeric_ids", "phrases", "urls")
_HANDLE = re.compile(r"@?[A-Za-z0-9_-]{1,64}")
_NUMERIC_ID = re.compile(r"[0-9]{1,30}")
_MIN_TEXT = 4


class IdentityFileError(ValueError):
    pass


class IdentityFileExistsError(IdentityFileError):
    pass


@dataclass(frozen=True)
class Identity:
    handles: tuple[str, ...]
    numeric_ids: tuple[str, ...]
    phrases: tuple[str, ...]
    urls: tuple[str, ...]


@dataclass(frozen=True)
class ProtectedIdentities:
    identities: tuple[Identity, ...]

    def entries(self, kind: str) -> tuple[str, ...]:
        return tuple(value for identity in self.identities for value in getattr(identity, kind))

    def counts(self) -> dict[str, int]:
        return {"identities": len(self.identities)} | {
            kind: len(self.entries(kind)) for kind in KINDS
        }

    def matcher(self) -> Matcher:
        return Matcher(**{kind: self.entries(kind) for kind in KINDS})


def identity_file_path() -> Path:
    return Path(os.environ.get(IDENTITY_FILE_ENV) or DEFAULT_IDENTITY_FILE).expanduser()


def _check_location(path: Path) -> Path:
    absolute = path.absolute()
    resolved = absolute.resolve()
    projects = Path.home() / "projects"
    roots = {projects.absolute(), projects.resolve()}
    for candidate in (absolute, resolved):
        if any(candidate.is_relative_to(root) for root in roots):
            raise IdentityFileError("file: under the projects root")
    for candidate in (absolute, resolved):
        for parent in candidate.parents:
            git_entry = parent / ".git"
            if git_entry.is_file() or (git_entry / "HEAD").is_file():
                raise IdentityFileError("file: inside a git work tree")
    return resolved


def _read_checked(path: Path) -> bytes:
    try:
        resolved = path.expanduser().resolve(strict=True)
        info = os.stat(resolved)
    except (OSError, RuntimeError):
        raise IdentityFileError("file: absent") from None
    if not stat.S_ISREG(info.st_mode):
        raise IdentityFileError("file: not a regular file")
    if info.st_uid != os.getuid():
        raise IdentityFileError("file: not owned by the user")
    if info.st_mode & 0o077:
        raise IdentityFileError("file: group or other permission bits are set")
    _check_location(path.expanduser())
    try:
        return resolved.read_bytes()
    except OSError:
        raise IdentityFileError("file: unreadable") from None


def _entries(raw: dict, position: int, kind: str) -> tuple[str, ...]:
    values = raw.get(kind, [])
    if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
        raise IdentityFileError(f"identity {position}, {kind}: not a list of strings")
    for index, value in enumerate(values, 1):
        where = f"identity {position}, {kind} entry {index}"
        if kind == "handles" and not _HANDLE.fullmatch(value):
            raise IdentityFileError(f"{where}: not a handle")
        if kind == "numeric_ids" and not _NUMERIC_ID.fullmatch(value):
            raise IdentityFileError(f"{where}: not a number")
        if kind == "phrases" and len(phrase_forms(normalize(value))[0]) < _MIN_TEXT:
            raise IdentityFileError(f"{where}: shorter than {_MIN_TEXT} characters")
        if kind == "urls" and len(strip_url(normalize(value)).strip("/ ")) < _MIN_TEXT:
            raise IdentityFileError(f"{where}: shorter than {_MIN_TEXT} characters")
    if kind == "handles":
        return tuple(value.lstrip("@") for value in values)
    return tuple(values)


def parse_identities(raw: bytes) -> ProtectedIdentities:
    if not raw.strip():
        raise IdentityFileError("file: empty")
    try:
        data = tomllib.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError):
        raise IdentityFileError("file: malformed TOML") from None
    if set(data) - {"version", "identity"}:
        raise IdentityFileError("file: unknown top-level key")
    version = data.get("version")
    if isinstance(version, bool) or version != 1:
        raise IdentityFileError("version: unknown, expected 1")
    tables = data.get("identity")
    if not isinstance(tables, list) or not tables:
        raise IdentityFileError("identity: none")
    identities = []
    for position, table in enumerate(tables, 1):
        if not isinstance(table, dict):
            raise IdentityFileError(f"identity {position}: not a table")
        if set(table) - set(KINDS):
            raise IdentityFileError(f"identity {position}: unknown key")
        identity = Identity(**{kind: _entries(table, position, kind) for kind in KINDS})
        if not identity.handles:
            raise IdentityFileError(f"identity {position}: no handle")
        identities.append(identity)
    return ProtectedIdentities(tuple(identities))


def load_identities(path: Path | None = None) -> ProtectedIdentities:
    return parse_identities(_read_checked(identity_file_path() if path is None else path))


def _config_sources(config_path: str | Path) -> list:
    try:
        data = json.loads(Path(config_path).expanduser().read_text())
    except (OSError, ValueError):
        raise IdentityFileError("config: unreadable") from None
    sources = data.get("sources", []) if isinstance(data, dict) else None
    if not isinstance(sources, list):
        raise IdentityFileError("config: sources is not a list")
    return sources


def config_likes_handles(config_path: str | Path) -> list[tuple[int, str | None]]:
    return [
        (position, spec.get("profile_handle"))
        for position, spec in enumerate(_config_sources(config_path), 1)
        if isinstance(spec, dict) and spec.get("type") == "likes"
    ]


def require_config_handles(identities: ProtectedIdentities, config_path: str | Path) -> None:
    known = {normalize(handle) for handle in identities.entries("handles")}
    for position, handle in config_likes_handles(config_path):
        if not isinstance(handle, str) or normalize(handle).lstrip("@") not in known:
            raise IdentityFileError(
                f"config source {position}: likes profile_handle is not in handles"
            )


def init_identity_file(path: Path, config_path: str | Path) -> int:
    handles: list[str] = []
    for position, handle in config_likes_handles(config_path):
        if not isinstance(handle, str) or not _HANDLE.fullmatch(handle):
            raise IdentityFileError(f"config source {position}: likes profile_handle is invalid")
        bare = handle.lstrip("@")
        if normalize(bare) not in {normalize(seen) for seen in handles}:
            handles.append(bare)
    if not handles:
        raise IdentityFileError("config: no likes source")
    target = path.expanduser().absolute()
    if os.path.lexists(target):
        raise IdentityFileExistsError("file: already exists; refusing to overwrite")
    _check_location(target)
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    body = "version = 1\n\n[[identity]]\nhandles = [{}]\n".format(
        ", ".join(json.dumps(handle) for handle in handles)
    )
    try:
        descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        raise IdentityFileExistsError("file: already exists; refusing to overwrite") from None
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle_file:
        handle_file.write(body)
    return len(handles)
