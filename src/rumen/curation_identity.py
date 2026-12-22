from __future__ import annotations

from urllib.parse import urlsplit, urlunsplit

from rumen.grouping.canonicalize import canonicalize_url

_X_HOSTS = frozenset({"x.com", "twitter.com", "mobile.twitter.com", "mobile.x.com"})


class RumenIdentity:
    name = "rumen-canonicalize"

    def key(self, url: str) -> str | None:
        try:
            parts = urlsplit(url.strip())
        except ValueError:
            return None
        if parts.scheme.lower() not in {"http", "https"} or not parts.hostname:
            return None
        canonical = urlsplit(canonicalize_url(url.strip()))
        if canonical.hostname in _X_HOSTS:
            return urlunsplit(canonical._replace(netloc="x.com"))
        return urlunsplit(canonical)
