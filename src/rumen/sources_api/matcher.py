from __future__ import annotations

import html
import re
import unicodedata
from collections.abc import Iterable
from urllib.parse import unquote

_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff"))
_DECODE_ROUNDS = 4
_SCHEME = re.compile(r"[a-z][a-z0-9+.-]*://")
_HOST_PREFIX = re.compile(r"(?<![\w.-])(?:www|mobile)\.")
_PUNCTUATION = re.compile(r"[^\w\s]")
_SPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    current = text
    for _ in range(_DECODE_ROUNDS):
        decoded = unquote(html.unescape(current))
        decoded = unicodedata.normalize("NFKC", decoded).casefold().translate(_ZERO_WIDTH)
        if decoded == current:
            break
        current = decoded
    return current


def _collapse(text: str) -> str:
    return _SPACE.sub(" ", text).strip()


def phrase_forms(text: str) -> tuple[str, str, str]:
    return (
        _collapse(text),
        _collapse(_PUNCTUATION.sub("", text)),
        _collapse(_PUNCTUATION.sub(" ", text)),
    )


def strip_url(text: str) -> str:
    return _HOST_PREFIX.sub("", _SCHEME.sub("", text))


def _alternation(values: Iterable[str]) -> str | None:
    unique = sorted({value for value in values if value}, key=len, reverse=True)
    return "|".join(re.escape(value) for value in unique) or None


class Matcher:
    def __init__(
        self,
        *,
        handles: Iterable[str] = (),
        numeric_ids: Iterable[str] = (),
        phrases: Iterable[str] = (),
        urls: Iterable[str] = (),
    ) -> None:
        handle_terms = _alternation(normalize(value).lstrip("@") for value in handles)
        id_terms = _alternation(normalize(value) for value in numeric_ids)
        self._handles = re.compile(rf"(?<!\w)(?:{handle_terms})(?!\w)") if handle_terms else None
        self._ids = re.compile(rf"(?<!\d)(?:{id_terms})(?!\d)") if id_terms else None
        self._phrases = [phrase_forms(normalize(value)) for value in phrases]
        self._urls = [
            stripped
            for stripped in (strip_url(normalize(value)).rstrip("/") for value in urls)
            if stripped
        ]

    def hit(self, text: str) -> bool:
        normal = normalize(text)
        if self._handles and self._handles.search(normal):
            return True
        if self._ids and self._ids.search(normal):
            return True
        if self._phrases:
            forms = phrase_forms(normal)
            for phrase in self._phrases:
                if any(part and part in form for part, form in zip(phrase, forms, strict=True)):
                    return True
        if self._urls:
            stripped = strip_url(normal)
            if any(url in stripped for url in self._urls):
                return True
        return False

    def hit_value(self, value: object) -> bool:
        if isinstance(value, str):
            return self.hit(value)
        if isinstance(value, bool) or value is None:
            return False
        if isinstance(value, (int, float)):
            return self.hit(str(value))
        if isinstance(value, dict):
            return any(self.hit_value(key) or self.hit_value(item) for key, item in value.items())
        if isinstance(value, (list, tuple, set, frozenset)):
            return any(self.hit_value(item) for item in value)
        return self.hit(str(value))


def _short_link_pattern(hosts: Iterable[str]) -> re.Pattern[str] | None:
    terms = _alternation(host.casefold() for host in hosts)
    if terms is None:
        return None
    return re.compile(
        rf"(?<![\w.-])(?:[a-z][a-z0-9+.-]*://)?(?:www\.)?(?:{terms})(?![\w.-])(?:[/?#]\S*)?",
        re.IGNORECASE,
    )


def cut_short_links(text: str, hosts: Iterable[str]) -> str:
    pattern = _short_link_pattern(hosts)
    return pattern.sub("", text) if pattern else text


def has_short_link(text: str, hosts: Iterable[str]) -> bool:
    pattern = _short_link_pattern(hosts)
    return bool(pattern and pattern.search(normalize(text)))


def is_short_link(url: str, hosts: Iterable[str]) -> bool:
    stripped = strip_url(normalize(url).strip())
    host = re.split(r"[/?#:]", stripped, maxsplit=1)[0]
    return host in {value.casefold() for value in hosts}
