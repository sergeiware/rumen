from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

SETTINGS_ENV = "RUMEN_SOURCES_API_SETTINGS"
DEFAULT_SETTINGS = "config/sources_api.toml"


class SettingsError(ValueError):
    pass


@dataclass(frozen=True)
class Settings:
    serving_hosts: tuple[str, ...]
    identity_header: str
    allowed_logins_file: Path
    short_link_hosts: tuple[str, ...]
    neutral_x_label: str
    page_limit_max: int
    excerpt_chars: int
    egress_body_max_bytes: int
    search_base_url: str | None = None
    search_socket: str | None = None
    capture_allowed_logins_file: Path | None = None
    capture_beads_dir: Path | None = None
    capture_store_name: str | None = None


def settings_path(explicit: str | None = None) -> Path:
    chosen = explicit or os.environ.get(SETTINGS_ENV)
    if chosen:
        return Path(chosen).expanduser()
    config_home = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    private_default = config_home / "rumen" / "sources_api.toml"
    if private_default.is_file():
        return private_default
    checkout_default = Path(__file__).resolve().parents[3] / DEFAULT_SETTINGS
    return checkout_default if checkout_default.is_file() else Path(DEFAULT_SETTINGS)


def socket_path(configured: str = "") -> Path:
    if configured:
        path = Path(configured)
    else:
        runtime_dir = os.environ.get("XDG_RUNTIME_DIR")
        if not runtime_dir:
            raise SettingsError("--socket requires an absolute path or XDG_RUNTIME_DIR")
        path = Path(runtime_dir) / "rumen" / "sources-api.sock"
    if not path.is_absolute():
        raise SettingsError("--socket path must be absolute")
    return path


def _strings(data: dict, key: str) -> tuple[str, ...]:
    value = data.get(key, [])
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        raise SettingsError(f"settings: {key} must be a list of non-empty strings")
    return tuple(value)


def _string(data: dict, key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value:
        raise SettingsError(f"settings: {key} must be a non-empty string")
    return value


def _positive(data: dict, key: str) -> int:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise SettingsError(f"settings: {key} must be a positive integer")
    return value


def load_settings(path: Path) -> Settings:
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError:
        raise SettingsError("settings: file unreadable") from None
    except (UnicodeDecodeError, tomllib.TOMLDecodeError):
        raise SettingsError("settings: malformed TOML") from None
    search_socket = _string(data, "search_socket") if "search_socket" in data else None
    if search_socket is not None and not Path(search_socket).is_absolute():
        raise SettingsError("settings: search_socket must be an absolute path")
    return Settings(
        serving_hosts=_strings(data, "serving_hosts"),
        identity_header=_string(data, "identity_header"),
        allowed_logins_file=Path(_string(data, "allowed_logins_file")).expanduser(),
        short_link_hosts=_strings(data, "short_link_hosts"),
        neutral_x_label=_string(data, "neutral_x_label"),
        page_limit_max=_positive(data, "page_limit_max"),
        excerpt_chars=_positive(data, "excerpt_chars"),
        egress_body_max_bytes=_positive(data, "egress_body_max_bytes"),
        search_base_url=_string(data, "search_base_url") if "search_base_url" in data else None,
        search_socket=search_socket,
        capture_allowed_logins_file=(
            Path(_string(data, "capture_allowed_logins_file")).expanduser()
            if "capture_allowed_logins_file" in data
            else None
        ),
        capture_beads_dir=(
            Path(_string(data, "capture_beads_dir")).expanduser()
            if "capture_beads_dir" in data
            else None
        ),
        capture_store_name=(
            _string(data, "capture_store_name") if "capture_store_name" in data else None
        ),
    )


def search_endpoint(settings: Settings) -> tuple[str | None, Path | None]:
    from rumen.sources_api.contract import ApiError

    if settings.search_socket is not None:
        path = Path(settings.search_socket)
        if path.is_socket() or path.is_file():
            return None, path
    if settings.search_base_url is not None:
        return settings.search_base_url, None
    raise ApiError("unavailable")


def allowed_logins(settings: Settings) -> frozenset[str]:
    return _read_logins_file(settings.allowed_logins_file)


def capture_allowed_logins(settings: Settings) -> frozenset[str]:
    if settings.capture_allowed_logins_file is None:
        return frozenset()
    return _read_logins_file(settings.capture_allowed_logins_file)


def _read_logins_file(path: Path) -> frozenset[str]:
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return frozenset()
    logins = data.get("logins")
    if not isinstance(logins, list):
        return frozenset()
    return frozenset(login.casefold() for login in logins if isinstance(login, str) and login)
