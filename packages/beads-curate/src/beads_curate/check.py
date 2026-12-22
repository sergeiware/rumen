from __future__ import annotations

import re
import tomllib
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

from beads_curate.findings import (
    CHECK_SCHEMA,
    EXACT_CONTENT_DUPLICATE,
    EXACT_URL_DUPLICATE,
    MISSING_SECTIONS,
    NEAR_DUPLICATE,
    SUGGESTED_PARENT,
    SUGGESTED_RELATES_TO,
    Finding,
    Target,
)
from beads_curate.identity import (
    DEFAULT_TRACKING_PARAMS,
    DEFAULT_TRACKING_PREFIXES,
    DefaultIdentity,
    IdentityPort,
)
from beads_curate.inventory import Inventory, Issue

CREATE = "create"
APPEND_TO_EXISTING = "append_to_existing"
REVIEW = "review"
UNAVAILABLE = "unavailable"
VERDICTS = (CREATE, APPEND_TO_EXISTING, REVIEW, UNAVAILABLE)

_STOPWORDS = frozenset(
    "a an and are as at be by for from has have in into is it its of on or that the then this "
    "to was were will with when what which while should shall would could can not but".split()
)
_URL = re.compile(r"https?://\S+", re.I)
_WORD = re.compile(r"[a-z0-9_]+")
_DEFAULT_SECTIONS = {
    "task": ("Acceptance Criteria",),
    "feature": ("Acceptance Criteria",),
    "bug": ("Steps to Reproduce", "Acceptance Criteria"),
}


@dataclass(frozen=True)
class Config:
    near_duplicate_threshold: float = 0.5
    relates_to_threshold: float = 0.25
    max_candidates: int = 5
    parent_anchor_terms: int = 2
    max_inventory_age_seconds: float = 300.0
    source_url_keys: tuple[str, ...] = ("source_url", "url")
    find_duplicates_threshold: float = 0.5
    tracking_params: tuple[str, ...] = DEFAULT_TRACKING_PARAMS
    tracking_prefixes: tuple[str, ...] = DEFAULT_TRACKING_PREFIXES
    required_sections: Mapping[str, tuple[str, ...]] = field(
        default_factory=lambda: dict(_DEFAULT_SECTIONS)
    )
    deny_terms: tuple[str, ...] = ()

    def identity(self) -> DefaultIdentity:
        return DefaultIdentity(
            tracking_params=frozenset(name.lower() for name in self.tracking_params),
            tracking_prefixes=tuple(prefix.lower() for prefix in self.tracking_prefixes),
        )


_CONFIG_LAYOUT = {
    "check": {
        "near_duplicate_threshold": float,
        "relates_to_threshold": float,
        "max_candidates": int,
        "parent_anchor_terms": int,
        "max_inventory_age_seconds": float,
        "source_url_keys": tuple,
    },
    "sweep": {"find_duplicates_threshold": float},
    "identity": {"tracking_params": tuple, "tracking_prefixes": tuple},
    "privacy": {"deny_terms": tuple},
}


def load_config(path: Path | None) -> Config:
    if path is None:
        return Config()
    with path.open("rb") as handle:
        raw = tomllib.load(handle)
    values: dict[str, object] = {}
    for section, body in raw.items():
        if section == "sections":
            if not isinstance(body, Mapping):
                raise ValueError("config [sections] must be a table")
            values["required_sections"] = {
                str(kind): tuple(str(name) for name in names) for kind, names in body.items()
            }
            continue
        layout = _CONFIG_LAYOUT.get(section)
        if layout is None or not isinstance(body, Mapping):
            raise ValueError(f"unknown config section [{section}]")
        for name, value in body.items():
            kind = layout.get(name)
            if kind is None:
                raise ValueError(f"unknown config key {section}.{name}")
            if kind is tuple and not isinstance(value, list):
                raise ValueError(f"config key {section}.{name} must be a list")
            values[name] = tuple(str(item) for item in value) if kind is tuple else kind(value)
    return Config(**values)


@dataclass(frozen=True)
class ProposedItem:
    title: str
    body: str = ""
    urls: tuple[str, ...] = ()
    labels: tuple[str, ...] = ()
    issue_type: str = "task"
    store: str | None = None
    acceptance_criteria: str = ""

    @classmethod
    def from_json(cls, payload: object) -> ProposedItem:
        if not isinstance(payload, Mapping):
            raise ValueError("item must be a JSON object")
        title = payload.get("title")
        if not isinstance(title, str) or not title.strip():
            raise ValueError("item needs a non-empty title")
        urls = payload.get("urls") or []
        labels = payload.get("labels") or []
        if not all(isinstance(value, str) for value in [*urls, *labels]):
            raise ValueError("item urls and labels must be strings")
        return cls(
            title=title,
            body=_text(payload.get("body")),
            urls=tuple(urls),
            labels=tuple(labels),
            issue_type=_text(payload.get("type")) or "task",
            store=_text(payload.get("store")) or None,
            acceptance_criteria=_text(payload.get("acceptance_criteria")),
        )


@dataclass(frozen=True)
class CheckResult:
    verdict: str
    reason: str | None
    duplicate_of: Target | None
    findings: tuple[Finding, ...]
    inventory: Inventory

    def to_json(self) -> dict[str, object]:
        return {
            "schema": CHECK_SCHEMA,
            "verdict": self.verdict,
            "reason": self.reason,
            "duplicate_of": None if self.duplicate_of is None else self.duplicate_of.to_json(),
            "findings": [finding.to_json() for finding in self.findings],
            "inventory": self.inventory.to_json(),
        }


def check(
    item: ProposedItem,
    inventory: Inventory,
    *,
    config: Config | None = None,
    identity: IdentityPort | None = None,
    now: datetime | None = None,
) -> CheckResult:
    config = config or Config()
    identity = identity or config.identity()
    store = item.store or inventory.store
    problem = inventory.problem(
        now=now or datetime.now(UTC), max_age_seconds=config.max_inventory_age_seconds
    )
    if problem is not None:
        return CheckResult(UNAVAILABLE, problem, None, (), inventory)
    try:
        url_matches = url_duplicates(item.urls, inventory.issues, identity, config)
    except Exception as exc:
        reason = f"identity adapter {adapter_name(identity)} failed: {type(exc).__name__}"
        return CheckResult(UNAVAILABLE, reason, None, (), inventory)

    findings: list[Finding] = [
        Finding(EXACT_URL_DUPLICATE, Target(store, issue.key), 1.0, "same canonical source URL")
        for issue in url_matches
    ]
    content_matches = [issue for issue in _ordered(inventory.issues) if _same_content(item, issue)]
    findings += [
        Finding(EXACT_CONTENT_DUPLICATE, Target(store, issue.key), 1.0, "same title and body")
        for issue in content_matches
        if issue not in url_matches
    ]
    exact = {issue.key for issue in [*url_matches, *content_matches]}

    item_terms = terms(f"{item.title} {item.body}")
    scored = sorted(
        (
            (similarity(item_terms, terms(f"{issue.title} {issue.description}")), issue)
            for issue in inventory.issues
            if issue.key not in exact
        ),
        key=lambda pair: (-pair[0], pair[1].key),
    )
    near = [pair for pair in scored if pair[0] >= config.near_duplicate_threshold]
    related = [
        pair
        for pair in scored
        if config.relates_to_threshold <= pair[0] < config.near_duplicate_threshold
    ]
    findings += [
        Finding(NEAR_DUPLICATE, Target(store, issue.key), round(score, 3), "token similarity")
        for score, issue in near[: config.max_candidates]
    ]
    findings += [
        Finding(SUGGESTED_RELATES_TO, Target(store, issue.key), round(score, 3), "shared terms")
        for score, issue in related[: config.max_candidates]
    ]
    parents = suggested_parents(item.title, item.body, inventory.issues, config)
    findings += [
        Finding(SUGGESTED_PARENT, Target(store, epic.key), float(count), "shared anchor terms")
        for count, epic in parents
    ]
    missing = missing_sections(
        item.issue_type, item.body, item.acceptance_criteria, config.required_sections
    )
    if missing:
        findings.append(Finding(MISSING_SECTIONS, None, None, "missing: " + ", ".join(missing)))

    if url_matches:
        verdict, reason, duplicate = APPEND_TO_EXISTING, EXACT_URL_DUPLICATE, url_matches[0]
    elif content_matches:
        verdict, reason, duplicate = APPEND_TO_EXISTING, EXACT_CONTENT_DUPLICATE, content_matches[0]
    elif near:
        verdict, reason, duplicate = REVIEW, NEAR_DUPLICATE, None
    elif len(parents) > 1:
        verdict, reason, duplicate = REVIEW, "parent_ambiguity", None
    else:
        verdict, reason, duplicate = CREATE, None, None
    return CheckResult(
        verdict,
        reason,
        None if duplicate is None else Target(store, duplicate.key),
        tuple(findings),
        inventory,
    )


def adapter_name(identity: object) -> str:
    name = getattr(identity, "name", None)
    return name if isinstance(name, str) and name else type(identity).__name__


def source_urls(issue: Issue, config: Config) -> list[str]:
    urls = [issue.metadata.get(key) for key in config.source_url_keys]
    urls.append(issue.external_ref)
    return [url for url in urls if isinstance(url, str) and _is_web_url(url)]


def url_duplicates(
    urls: Iterable[str], issues: Sequence[Issue], identity: IdentityPort, config: Config
) -> list[Issue]:
    keys = {key for key in (identity.key(url) for url in urls) if key}
    if not keys:
        return []
    return [
        issue
        for issue in _ordered(issues)
        if any(identity.key(url) in keys for url in source_urls(issue, config))
    ]


def suggested_parents(
    title: str, body: str, issues: Sequence[Issue], config: Config, *, exclude: str | None = None
) -> list[tuple[int, Issue]]:
    anchors = anchor_terms(title, body)
    children: dict[str, list[Issue]] = {}
    for issue in issues:
        if issue.parent:
            children.setdefault(issue.parent, []).append(issue)
    counts = []
    for epic in issues:
        if epic.issue_type != "epic" or not epic.is_open or epic.key == exclude:
            continue
        epic_terms = terms(epic.title).union(
            *(terms(child.title) for child in children.get(epic.key, []) if child.key != exclude)
        )
        shared = len(anchors & epic_terms)
        if shared >= config.parent_anchor_terms:
            counts.append((shared, epic))
    if not counts:
        return []
    best = max(count for count, _ in counts)
    return sorted(
        ((count, epic) for count, epic in counts if count == best), key=lambda pair: pair[1].key
    )


def missing_sections(
    issue_type: str,
    body: str,
    acceptance_criteria: str,
    required: Mapping[str, Sequence[str]],
) -> list[str]:
    missing = []
    for section in required.get(issue_type, ()):
        heading = re.compile(rf"^\s*#+\s*{re.escape(section)}\s*:?\s*$", re.I | re.M)
        if heading.search(body):
            continue
        if section.lower() == "acceptance criteria" and acceptance_criteria.strip():
            continue
        missing.append(section)
    return missing


def terms(text: str) -> set[str]:
    return {
        word
        for word in _WORD.findall(_URL.sub(" ", text).lower())
        if len(word) >= 3 and word not in _STOPWORDS and not word.isdigit()
    }


def anchor_terms(title: str, body: str) -> set[str]:
    return set(_ranked_terms(body, 10)) | set(_ranked_terms(title, 6))


def similarity(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def normalize_text(text: str) -> str:
    return " ".join(text.casefold().split())


def _ranked_terms(text: str, limit: int) -> list[str]:
    words = Counter(
        word
        for word in _WORD.findall(_URL.sub(" ", text).lower())
        if 4 <= len(word) <= 40 and word not in _STOPWORDS and not word.isdigit()
    )
    return sorted(words, key=lambda word: ("_" not in word, -words[word], -len(word), word))[:limit]


def _same_content(item: ProposedItem, issue: Issue) -> bool:
    return normalize_text(item.title) == normalize_text(issue.title) and normalize_text(
        item.body
    ) == normalize_text(issue.description)


def _ordered(issues: Iterable[Issue]) -> list[Issue]:
    return sorted(issues, key=lambda issue: (not issue.is_open, issue.key))


def _is_web_url(value: str) -> bool:
    try:
        return urlsplit(value.strip()).scheme.lower() in {"http", "https"}
    except ValueError:
        return False


def _text(value: object) -> str:
    return value if isinstance(value, str) else ""
