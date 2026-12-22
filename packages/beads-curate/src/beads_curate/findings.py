from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass

CHECK_SCHEMA = "curation-check/1"
BLOCK_SCHEMA = "curation/1"
METADATA_KEY = "curation"
REVIEW_LABEL = "curation:review"

EXACT_URL_DUPLICATE = "exact_url_duplicate"
EXACT_CONTENT_DUPLICATE = "exact_content_duplicate"
NEAR_DUPLICATE = "near_duplicate"
SUGGESTED_RELATES_TO = "suggested_relates_to"
SUGGESTED_PARENT = "suggested_parent"
MISSING_SECTIONS = "missing_sections"
FINDING_KINDS = (
    EXACT_URL_DUPLICATE,
    EXACT_CONTENT_DUPLICATE,
    NEAR_DUPLICATE,
    SUGGESTED_RELATES_TO,
    SUGGESTED_PARENT,
    MISSING_SECTIONS,
)

CHECK_PRINCIPAL = "check:beads-curate"
PRINCIPALS = frozenset(
    {"ai:curation-pass", "ai:curation-evaluator", CHECK_PRINCIPAL, "human:owner"}
)

_HOST_NAME = re.compile(r"\b[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9-]+)*\.[a-z]{2,}\b", re.I)
_IPV4 = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
_LOCALHOST = re.compile(r"\blocalhost\b", re.I)
_POSIX_PATH = re.compile(r"(?:^|[\s\"'(=:])(?:~|\.{1,2})?/[^\s/]+(?:/|$|\s)")
_WINDOWS_PATH = re.compile(r"(?:\b[A-Za-z]:)?\\")


class PrivacyError(ValueError):
    pass


@dataclass(frozen=True)
class Target:
    store: str
    key: str

    def to_json(self) -> dict[str, str]:
        return {"store": self.store, "key": self.key}


@dataclass(frozen=True)
class Finding:
    kind: str
    target: Target | None
    score: float | None
    detail: str

    def __post_init__(self) -> None:
        if self.kind not in FINDING_KINDS:
            raise ValueError(f"unknown finding kind {self.kind!r}")

    @property
    def identity(self) -> tuple[str, str | None, str | None]:
        if self.target is None:
            return (self.kind, None, None)
        return (self.kind, self.target.store, self.target.key)

    def to_json(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "target": None if self.target is None else self.target.to_json(),
            "score": self.score,
            "detail": self.detail,
        }


def finding_identity(row: Mapping[str, object]) -> tuple[object, object, object]:
    target = row.get("target")
    if isinstance(target, Mapping):
        return (row.get("kind"), target.get("store"), target.get("key"))
    return (row.get("kind"), None, None)


def empty_block() -> dict[str, object]:
    return {"schema": BLOCK_SCHEMA, "findings": [], "proposals": [], "history": [], "dismissed": []}


def needs_review(block: Mapping[str, object] | None) -> bool:
    if not block:
        return False
    findings = block.get("findings") or []
    proposals = block.get("proposals") or []
    return any(
        isinstance(row, Mapping) and row.get("kind") != MISSING_SECTIONS for row in findings
    ) or any(isinstance(row, Mapping) and row.get("state") == "open" for row in proposals)


def set_findings(
    block: Mapping[str, object], findings: Iterable[Finding]
) -> tuple[dict[str, object], bool]:
    dismissed = {
        finding_identity(row) for row in block.get("dismissed") or [] if isinstance(row, Mapping)
    }
    current: dict[tuple[str, str | None, str | None], Finding] = {}
    for finding in findings:
        if finding.identity not in dismissed:
            current.setdefault(finding.identity, finding)
    rows = [
        current[identity].to_json()
        for identity in sorted(current, key=lambda value: tuple(part or "" for part in value))
    ]
    updated = dict(block)
    updated["findings"] = rows
    return updated, rows != list(block.get("findings") or [])


def validate_block(block: Mapping[str, object], *, deny_terms: Iterable[str] = ()) -> None:
    if block.get("schema") != BLOCK_SCHEMA:
        raise PrivacyError("curation block has an unknown schema")
    for entry in block.get("history") or []:
        if not isinstance(entry, Mapping) or entry.get("actor") not in PRINCIPALS:
            raise PrivacyError("curation history names an actor that is not a fixed principal")
    for proposal in block.get("proposals") or []:
        if not isinstance(proposal, Mapping) or proposal.get("proposed_by") not in PRINCIPALS:
            raise PrivacyError("curation proposal names a proposer that is not a fixed principal")
    for entry in block.get("dismissed") or []:
        if not isinstance(entry, Mapping) or entry.get("actor") not in PRINCIPALS:
            raise PrivacyError("curation dismissal names an actor that is not a fixed principal")
    validate_public_strings(
        (text for path, text in _strings(block, ()) if path != ("schema",)),
        deny_terms=deny_terms,
    )


def validate_public_strings(texts: Iterable[str], *, deny_terms: Iterable[str] = ()) -> None:
    denied = [term.lower() for term in deny_terms if term]
    for text in texts:
        if "@" in text:
            raise PrivacyError("curation text carries an @-qualified name")
        if _POSIX_PATH.search(text) or _WINDOWS_PATH.search(text):
            raise PrivacyError("curation text carries a filesystem path")
        if _HOST_NAME.search(text) or _IPV4.search(text) or _LOCALHOST.search(text):
            raise PrivacyError("curation text carries a host name")
        lowered = text.lower()
        if any(term in lowered for term in denied):
            raise PrivacyError("curation text carries a denied term")


def _strings(value: object, path: tuple[str, ...]) -> Iterator[tuple[tuple[str, ...], str]]:
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield path + (str(key),), str(key)
            yield from _strings(item, path + (str(key),))
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _strings(item, path)
