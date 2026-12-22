from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

DEFAULT_TRACKING_PREFIXES = ("utm_",)
DEFAULT_TRACKING_PARAMS = (
    "gclid",
    "fbclid",
    "msclkid",
    "mc_cid",
    "mc_eid",
    "igshid",
    "ref",
    "ref_src",
)


@runtime_checkable
class IdentityPort(Protocol):
    name: str

    def key(self, url: str) -> str | None: ...


@dataclass(frozen=True)
class DefaultIdentity:
    tracking_params: frozenset[str] = frozenset(DEFAULT_TRACKING_PARAMS)
    tracking_prefixes: tuple[str, ...] = DEFAULT_TRACKING_PREFIXES
    name: str = "default"

    def key(self, url: str) -> str | None:
        try:
            parts = urlsplit(url.strip())
            port = parts.port
        except ValueError:
            return None
        if parts.scheme.lower() not in {"http", "https"} or not parts.hostname:
            return None
        host = parts.hostname.lower().removeprefix("www.")
        if port is not None and port not in (80, 443):
            host = f"{host}:{port}"
        path = parts.path.rstrip("/") or "/"
        query = urlencode(
            [
                (name, value)
                for name, value in parse_qsl(parts.query, keep_blank_values=True)
                if not self._tracking(name)
            ]
        )
        return urlunsplit(("https", host, path, query, ""))

    def _tracking(self, name: str) -> bool:
        lowered = name.lower()
        return lowered in self.tracking_params or lowered.startswith(self.tracking_prefixes)
