"""Export scrubbed FeedItem evidence using a configurable JSONL schema."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Any, Protocol

from sqlalchemy import select
from sqlalchemy.orm import Session

from rumen.adapters import is_x_derived
from rumen.models import FeedItem
from rumen.sources_api.identities import IdentityFileError, load_identities
from rumen.sources_api.matcher import Matcher, cut_short_links, has_short_link, is_short_link
from rumen.sources_api.settings import (
    SETTINGS_ENV,
    SettingsError,
    load_settings,
    settings_path,
)

MAPPING_PATH = Path(__file__).with_suffix(".json")
if not MAPPING_PATH.is_file():
    MAPPING_PATH = Path(__file__).resolve().parents[2] / "config" / "evidence_export.json"

DEFAULT_SHORT_LINK_HOSTS = (
    "t.co",
    "bit.ly",
    "buff.ly",
    "ow.ly",
    "tinyurl.com",
    "dlvr.it",
    "lnkd.in",
    "is.gd",
)
DEFAULT_NEUTRAL_X_LABEL = "x:saved"

_INPUT_FIELDS = {
    "source_id",
    "url",
    "source",
    "title",
    "content",
    "extracted_at",
    "content_sha256",
    "labelled_outcome",
}
Record = dict[str, Any]


class Scrubber(Protocol):
    """Scrub extracted fields under their stable input names, or drop the record."""

    def scrub(self, record: Record) -> Record | None: ...


class EvidenceExportError(Exception):
    """A diagnostic safe to print without including record or config values."""


def _has_short_link_value(value: object, hosts: tuple[str, ...]) -> bool:
    if isinstance(value, str):
        return has_short_link(value, hosts)
    if isinstance(value, bool) or value is None:
        return False
    if isinstance(value, (int, float)):
        return has_short_link(str(value), hosts)
    if isinstance(value, dict):
        return any(
            _has_short_link_value(k, hosts) or _has_short_link_value(v, hosts)
            for k, v in value.items()
        )
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(_has_short_link_value(item, hosts) for item in value)
    return has_short_link(str(value), hosts)


class ProtectedIdentityScrubber:
    """Scrubs FeedItem export records using the Sources API protected-identity matcher."""

    def __init__(
        self,
        matcher: Matcher,
        *,
        short_link_hosts: tuple[str, ...] = DEFAULT_SHORT_LINK_HOSTS,
        neutral_x_label: str = DEFAULT_NEUTRAL_X_LABEL,
    ) -> None:
        self._matcher = matcher
        self._short_link_hosts = short_link_hosts
        self._neutral_x_label = neutral_x_label

    def scrub(self, record: Record) -> Record | None:
        url = record.get("url")
        if isinstance(url, str) and is_short_link(url, self._short_link_hosts):
            return None
        cleaned = dict(record)
        source = cleaned.get("source")
        if isinstance(source, str) and is_x_derived(source):
            cleaned["source"] = self._neutral_x_label
        for field in ("title", "content"):
            value = cleaned.get(field)
            if isinstance(value, str):
                cleaned[field] = cut_short_links(value, self._short_link_hosts)
        if self._matcher.hit_value(cleaned):
            return None
        if _has_short_link_value(cleaned, self._short_link_hosts):
            return None
        return cleaned


def load_default_scrubber() -> Scrubber:
    """Load the protected-identity file and build the default export scrubber."""
    try:
        identities = load_identities()
    except IdentityFileError:
        raise EvidenceExportError(
            "scrubber unavailable: protected-identity file is missing or invalid"
        ) from None

    short_link_hosts = DEFAULT_SHORT_LINK_HOSTS
    neutral_x_label = DEFAULT_NEUTRAL_X_LABEL
    explicit_settings = os.environ.get(SETTINGS_ENV)
    candidate_settings = settings_path()
    if explicit_settings or candidate_settings.is_file():
        try:
            loaded = load_settings(candidate_settings)
        except SettingsError:
            raise EvidenceExportError(
                "scrubber unavailable: sources API settings are invalid"
            ) from None
        short_link_hosts = loaded.short_link_hosts
        neutral_x_label = loaded.neutral_x_label

    return ProtectedIdentityScrubber(
        identities.matcher(),
        short_link_hosts=short_link_hosts,
        neutral_x_label=neutral_x_label,
    )


def _load_mapping() -> dict[str, str]:
    try:
        mapping = json.loads(MAPPING_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise EvidenceExportError("cannot read the evidence field mapping") from None
    if (
        not isinstance(mapping, dict)
        or mapping.keys() != _INPUT_FIELDS
        or any(not isinstance(name, str) or not name.strip() for name in mapping.values())
        or len(set(mapping.values())) != len(mapping)
    ):
        raise EvidenceExportError("evidence field mapping must name each field uniquely")
    return mapping


def export_evidence(session: Session, out: Path, scrubber: Scrubber, *, extracted_at: str) -> int:
    """Publish a complete scrubbed snapshot at a new output path."""
    mapping = _load_mapping()
    items = (
        select(
            FeedItem.source_id,
            FeedItem.url,
            FeedItem.source,
            FeedItem.title,
            FeedItem.content,
            FeedItem.category,
            FeedItem.classification_method,
            FeedItem.classification_confidence,
        )
        .where(FeedItem.source_deleted_at.is_(None))
        .order_by(FeedItem.id)
        .execution_options(yield_per=500, autoflush=False)
    )
    written = 0
    with TemporaryDirectory(dir=out.parent) as directory:
        with NamedTemporaryFile("w", encoding="utf-8", dir=directory, delete=False) as stream:
            pending = Path(stream.name)
            for item in session.execute(items):
                outcome = None
                if item.category not in (None, "unclassified") or item.classification_method:
                    outcome = {
                        "category": item.category,
                        "method": item.classification_method,
                        "confidence": item.classification_confidence,
                    }
                record = {
                    "source_id": item.source_id,
                    "url": item.url,
                    "source": item.source,
                    "title": item.title,
                    "content": item.content or "",
                    "extracted_at": extracted_at,
                    "labelled_outcome": outcome,
                }
                try:
                    scrubbed = scrubber.scrub(record)
                except Exception:
                    raise EvidenceExportError("scrubber failed") from None
                if scrubbed is None:
                    continue
                text = f"{scrubbed['title']}\n{scrubbed['content']}"
                scrubbed["content_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
                payload = {name: scrubbed[field] for field, name in mapping.items()}
                stream.write(json.dumps(payload, allow_nan=False) + "\n")
                written += 1
        try:
            os.link(pending, out)
        except FileExistsError:
            raise EvidenceExportError("output path already exists") from None
    return written
