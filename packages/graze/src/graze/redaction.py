"""Runtime redaction of protected identities, sensitive headers, and tokens."""

from __future__ import annotations

import json
import logging
import os
import re
import stat
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

REDACTED = "[REDACTED]"

SENSITIVE_HEADER_NAMES: frozenset[str] = frozenset(
    {
        "cookie",
        "set-cookie",
        "authorization",
        "x-csrf-token",
    }
)

SENSITIVE_FIELD_NAMES: frozenset[str] = SENSITIVE_HEADER_NAMES | frozenset(
    {
        "auth_token",
        "ct0",
        "access_token",
        "refresh_token",
        "api_key",
        "secret",
        "password",
    }
)

_TOKEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9\-._~+/]+=*"),
    re.compile(r"(?i)((?:auth_token|ct0|x-csrf-token|cookie|set-cookie)\s*[=:]\s*)[^\s;,\"']+"),
)


class Redactor:
    """Scrubs protected identities, cookies, and tokens from text, dicts, and headers."""

    def __init__(
        self,
        identities: Iterable[str] = (),
        *,
        identities_file: str | Path | None = None,
        strict_permissions: bool = True,
    ) -> None:
        self._identities: list[str] = []
        self._patterns: list[re.Pattern[str]] = []
        collected: set[str] = {item.strip() for item in identities if item and item.strip()}
        if identities_file:
            collected.update(
                self._load_identities_file(
                    Path(os.path.expandvars(str(identities_file))).expanduser(),
                    strict_permissions=strict_permissions,
                )
            )
        self._set_identities(collected)

    @property
    def identity_count(self) -> int:
        """Return the number of loaded protected identity terms."""
        return len(self._identities)

    @staticmethod
    def _load_identities_file(path: Path, *, strict_permissions: bool) -> set[str]:
        if not path.exists():
            return set()
        mode = stat.S_IMODE(path.stat().st_mode)
        if strict_permissions and (mode & 0o077):
            raise PermissionError(
                f"Protected identities file {path} must have 0600 permissions, got {oct(mode)}"
            )
        content = path.read_text(encoding="utf-8").strip()
        if not content:
            return set()
        if content.startswith("{") or content.startswith("["):
            parsed = json.loads(content)
            return _extract_terms(parsed)
        return {line.strip() for line in content.splitlines() if line.strip()}

    def _set_identities(self, terms: set[str]) -> None:
        expanded: set[str] = set()
        for term in terms:
            cleaned = term.strip()
            if not cleaned:
                continue
            expanded.add(cleaned)
            if cleaned.startswith("@") and len(cleaned) > 1:
                expanded.add(cleaned[1:])
        ordered = sorted(expanded, key=len, reverse=True)
        self._identities = ordered
        self._patterns = [re.compile(re.escape(term), re.IGNORECASE) for term in ordered]

    def redact_text(self, text: str) -> str:
        """Return text with protected identities and credential tokens replaced."""
        if not text:
            return text
        result = text
        for pattern in _TOKEN_PATTERNS:
            result = pattern.sub(rf"\1{REDACTED}", result)
        for pattern in self._patterns:
            result = pattern.sub(REDACTED, result)
        return result

    def redact_value(self, value: Any) -> Any:
        """Recursively redact strings and sensitive fields in nested structures."""
        if isinstance(value, str):
            return self.redact_text(value)
        if isinstance(value, Mapping):
            sanitized: dict[str, Any] = {}
            for key, item in value.items():
                key_str = str(key)
                if key_str.lower() in SENSITIVE_FIELD_NAMES:
                    sanitized[key_str] = REDACTED
                else:
                    sanitized[key_str] = self.redact_value(item)
            return sanitized
        if isinstance(value, list):
            return [self.redact_value(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self.redact_value(item) for item in value)
        return value

    def strip_headers(self, headers: Mapping[str, str]) -> dict[str, str]:
        """Remove sensitive authentication and cookie headers and redact remaining values."""
        cleaned: dict[str, str] = {}
        for key, value in headers.items():
            if key.lower() in SENSITIVE_HEADER_NAMES:
                continue
            cleaned[key] = self.redact_text(str(value))
        return cleaned

    @staticmethod
    def create_diagnostic_dir(base_dir: str | Path, subdir: str | None = None) -> Path:
        """Create and lock a 0700 diagnostic directory for sensitive artifacts."""
        root = Path(os.path.expandvars(str(base_dir))).expanduser()
        target = root / subdir if subdir else root
        root.mkdir(parents=True, exist_ok=True)
        os.chmod(root, 0o700)
        target.mkdir(parents=True, exist_ok=True)
        os.chmod(target, 0o700)
        return target


class RedactingLogFilter(logging.Filter):
    """Logging filter that redacts protected identities and tokens from log records."""

    def __init__(self, redactor: Redactor) -> None:
        super().__init__()
        self._redactor = redactor

    def filter(self, record: logging.LogRecord) -> bool:
        """Scrub message text and arguments in place before emission."""
        if isinstance(record.msg, str):
            record.msg = self._redactor.redact_text(record.msg)
        if isinstance(record.args, tuple):
            record.args = tuple(self._redactor.redact_value(arg) for arg in record.args)
        elif isinstance(record.args, Mapping):
            record.args = self._redactor.redact_value(record.args)
        return True


def _extract_terms(parsed: Any) -> set[str]:
    terms: set[str] = set()
    if isinstance(parsed, str) and parsed.strip():
        terms.add(parsed.strip())
    elif isinstance(parsed, list):
        for entry in parsed:
            terms.update(_extract_terms(entry))
    elif isinstance(parsed, Mapping):
        for value in parsed.values():
            terms.update(_extract_terms(value))
    return terms
