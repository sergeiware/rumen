"""Batch review pipeline: manifest replay, link and topic repair, and reasoned review."""

from __future__ import annotations

import ipaddress
import json
import os
import socket
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit


def _now_utc(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now(UTC)
    if now.tzinfo is None:
        return now.replace(tzinfo=UTC)
    return now.astimezone(UTC)


def _digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256(encoded).hexdigest()


def _require_non_blank(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-blank string")
    return value.strip()


def _normalize_strings(values: object, field_name: str) -> tuple[str, ...]:
    if not isinstance(values, (tuple, list)):
        raise ValueError(f"{field_name} must be a tuple or list of non-blank strings")
    return tuple(dict.fromkeys(_require_non_blank(item, field_name) for item in values))


class BatchReconciliationError(RuntimeError):
    """Raised when batch member accounting is incomplete or double-counted."""


@dataclass(frozen=True, slots=True)
class ManifestMember:
    member_id: str
    domain: str
    source: str
    item_id: str
    item_revision: str
    sequence_no: int
    family_id: str | None = None
    evidence_revision: str | None = None
    is_tombstone: bool = False
    urls: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "member_id", _require_non_blank(self.member_id, "member_id"))
        object.__setattr__(self, "domain", _require_non_blank(self.domain, "domain"))
        object.__setattr__(self, "source", _require_non_blank(self.source, "source"))
        object.__setattr__(self, "item_id", _require_non_blank(self.item_id, "item_id"))
        object.__setattr__(
            self, "item_revision", _require_non_blank(self.item_revision, "item_revision")
        )
        if type(self.sequence_no) is not int or self.sequence_no < 1:
            raise ValueError("sequence_no must be a positive integer")
        if self.family_id is not None:
            object.__setattr__(self, "family_id", _require_non_blank(self.family_id, "family_id"))
        if self.evidence_revision is not None:
            object.__setattr__(
                self,
                "evidence_revision",
                _require_non_blank(self.evidence_revision, "evidence_revision"),
            )
        if not isinstance(self.is_tombstone, bool):
            raise ValueError("is_tombstone must be a bool")
        object.__setattr__(self, "urls", _normalize_strings(self.urls, "urls"))


@dataclass(frozen=True, slots=True)
class BatchManifest:
    batch_id: str
    domain: str
    source: str
    start_sequence: int
    end_sequence: int
    base_sha: str
    policy_revision: str
    members: tuple[ManifestMember, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "batch_id", _require_non_blank(self.batch_id, "batch_id"))
        object.__setattr__(self, "domain", _require_non_blank(self.domain, "domain"))
        object.__setattr__(self, "source", _require_non_blank(self.source, "source"))
        object.__setattr__(self, "base_sha", _require_non_blank(self.base_sha, "base_sha"))
        object.__setattr__(
            self, "policy_revision", _require_non_blank(self.policy_revision, "policy_revision")
        )
        if type(self.start_sequence) is not int or self.start_sequence < 0:
            raise ValueError("start_sequence must be a non-negative integer")
        if type(self.end_sequence) is not int or self.end_sequence < self.start_sequence:
            raise ValueError("end_sequence must be an integer >= start_sequence")
        if not isinstance(self.members, (tuple, list)):
            raise ValueError("members must be a tuple or list of ManifestMember")
        members_tuple = tuple(self.members)
        seen_ids: set[str] = set()
        for member in members_tuple:
            if not isinstance(member, ManifestMember):
                raise ValueError("each manifest member must be a ManifestMember")
            if member.domain != self.domain or member.source != self.source:
                raise ValueError("manifest member domain/source mismatch")
            if not (self.start_sequence <= member.sequence_no <= self.end_sequence):
                raise ValueError("manifest member sequence_no outside manifest bounds")
            if member.member_id in seen_ids:
                raise ValueError(f"duplicate member_id in manifest: {member.member_id}")
            seen_ids.add(member.member_id)
        object.__setattr__(self, "members", members_tuple)

    @property
    def member_ids(self) -> frozenset[str]:
        return frozenset(member.member_id for member in self.members)


@dataclass(frozen=True, slots=True)
class BatchReconciliationReport:
    batch_id: str
    manifest_member_ids: frozenset[str]
    decided_ids: frozenset[str]
    pending_ids: frozenset[str]
    reconciled: bool


class LinkStatus(StrEnum):
    VERIFIED = "verified"
    CONTRADICTED = "contradicted"
    CHANGED = "changed"
    UNAVAILABLE = "unavailable"
    RESTRICTED = "restricted"
    UNSAFE = "unsafe"
    MISSING = "missing"


@dataclass(frozen=True, slots=True)
class LinkObservation:
    url: str
    final_url: str | None
    checked_at: str
    http_status: int | None
    validator: str | None
    representation_hash: str | None
    claim_locator: str | None
    status: LinkStatus
    reason: str


@dataclass(frozen=True, slots=True)
class HttpFetchResult:
    status_code: int
    body: bytes = b""
    headers: Mapping[str, str] = field(default_factory=dict)
    redirect_location: str | None = None


@dataclass(frozen=True, slots=True)
class CachedRepresentation:
    validator: str
    representation_hash: str
    body: bytes

    def __post_init__(self) -> None:
        object.__setattr__(self, "validator", _require_non_blank(self.validator, "validator"))
        object.__setattr__(
            self,
            "representation_hash",
            _require_non_blank(self.representation_hash, "representation_hash"),
        )


ResolverFn = Callable[[str], Sequence[str]]
FetcherFn = Callable[[str, Mapping[str, str]], HttpFetchResult]
ClaimVerifierFn = Callable[[bytes], tuple[LinkStatus, str | None, str]]


def _default_resolver(host: str) -> list[str]:
    return list(
        dict.fromkeys(row[4][0] for row in socket.getaddrinfo(host, None, type=socket.SOCK_STREAM))
    )


def _header_lookup(headers: Mapping[str, str], name: str) -> str | None:
    target = name.lower()
    for key, value in headers.items():
        if key.lower() == target and value.strip():
            return value.strip()
    return None


class ScopedLinkObserver:
    """Validates URL safety and scope before fetch and verifies claims without blind 200 trust."""

    def __init__(
        self,
        *,
        allowed_hosts: Sequence[str] | None = None,
        resolver: ResolverFn = _default_resolver,
        fetcher: FetcherFn | None = None,
        max_redirects: int = 5,
    ) -> None:
        if max_redirects < 0:
            raise ValueError("max_redirects must be non-negative")
        self._allowed_hosts = (
            frozenset(host.strip().lower() for host in allowed_hosts if host.strip())
            if allowed_hosts is not None
            else None
        )
        self._resolver = resolver
        self._fetcher = fetcher
        self._max_redirects = max_redirects

    def _host_in_scope(self, hostname: str, initial_host: str | None = None) -> bool:
        lower = hostname.lower()
        if self._allowed_hosts is not None:
            return any(
                lower == allowed or (allowed.startswith(".") and lower.endswith(allowed))
                for allowed in self._allowed_hosts
            )
        if initial_host is not None:
            return lower == initial_host.lower()
        return True

    def validate_url(
        self, url: str, *, initial_host: str | None = None
    ) -> tuple[bool, str | None, str | None]:
        if not isinstance(url, str) or not url.strip():
            return False, "blank_url", None
        if any(ord(ch) <= 32 or ord(ch) == 127 for ch in url):
            return False, "control_characters_in_url", None
        try:
            parsed = urlsplit(url)
        except ValueError:
            return False, "malformed_url", None
        if parsed.scheme.lower() not in ("http", "https"):
            return False, "unsafe_scheme", None
        if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
            return False, "embedded_credentials", None
        hostname = parsed.hostname
        if not hostname or "%" in hostname:
            return False, "invalid_hostname", None
        try:
            port = parsed.port
        except ValueError:
            return False, "invalid_port", None
        if port is not None and not (1 <= port <= 65535):
            return False, "invalid_port", None
        if not self._host_in_scope(hostname, initial_host=initial_host):
            reason = (
                "unapproved_cross_scope_redirect" if initial_host is not None else "unapproved_host"
            )
            return False, reason, hostname
        try:
            try:
                addresses: Sequence[str] = (str(ipaddress.ip_address(hostname)),)
            except ValueError:
                addresses = tuple(self._resolver(hostname))
            if not addresses:
                return False, "dns_resolution_empty", hostname
            for raw_addr in addresses:
                if "%" in raw_addr:
                    return False, "disallowed_ip_address", hostname
                addr = ipaddress.ip_address(raw_addr)
                if (
                    addr.is_private
                    or addr.is_loopback
                    or addr.is_link_local
                    or addr.is_reserved
                    or addr.is_multicast
                    or addr.is_unspecified
                    or not addr.is_global
                ):
                    return False, "disallowed_ip_address", hostname
        except (OSError, ValueError):
            return False, "dns_resolution_failed", hostname
        return True, None, hostname

    def observe(
        self,
        url: str,
        *,
        claim_verifier: ClaimVerifierFn | None = None,
        expected_representation_hash: str | None = None,
        cached: CachedRepresentation | None = None,
        now: datetime | None = None,
    ) -> LinkObservation:
        checked_at = _now_utc(now).isoformat()
        valid, reason, initial_host = self.validate_url(url)
        if not valid:
            return LinkObservation(
                url=url,
                final_url=None,
                checked_at=checked_at,
                http_status=None,
                validator=None,
                representation_hash=None,
                claim_locator=None,
                status=LinkStatus.UNSAFE,
                reason=reason or "unsafe_url",
            )
        if self._fetcher is None:
            return LinkObservation(
                url=url,
                final_url=url,
                checked_at=checked_at,
                http_status=None,
                validator=None,
                representation_hash=None,
                claim_locator=None,
                status=LinkStatus.UNAVAILABLE,
                reason="no_fetcher_configured",
            )

        current_url = url
        request_headers: dict[str, str] = {}
        if cached is not None:
            request_headers["If-None-Match"] = cached.validator

        for _ in range(self._max_redirects + 1):
            try:
                response = self._fetcher(current_url, request_headers)
            except OSError:
                return LinkObservation(
                    url=url,
                    final_url=current_url,
                    checked_at=checked_at,
                    http_status=None,
                    validator=None,
                    representation_hash=None,
                    claim_locator=None,
                    status=LinkStatus.UNAVAILABLE,
                    reason="transport_error",
                )
            if response.status_code in (301, 302, 303, 307, 308):
                location = response.redirect_location or _header_lookup(
                    response.headers, "Location"
                )
                if not location:
                    return LinkObservation(
                        url=url,
                        final_url=current_url,
                        checked_at=checked_at,
                        http_status=response.status_code,
                        validator=None,
                        representation_hash=None,
                        claim_locator=None,
                        status=LinkStatus.UNSAFE,
                        reason="redirect_missing_location",
                    )
                next_url = urljoin(current_url, location)
                ok, redirect_reason, _ = self.validate_url(next_url, initial_host=initial_host)
                if not ok:
                    return LinkObservation(
                        url=url,
                        final_url=next_url,
                        checked_at=checked_at,
                        http_status=response.status_code,
                        validator=None,
                        representation_hash=None,
                        claim_locator=None,
                        status=LinkStatus.UNSAFE,
                        reason=redirect_reason or "unapproved_cross_scope_redirect",
                    )
                current_url = next_url
                continue

            validator = _header_lookup(response.headers, "ETag") or _header_lookup(
                response.headers, "Last-Modified"
            )
            if response.status_code in (404, 410):
                return LinkObservation(
                    url=url,
                    final_url=current_url,
                    checked_at=checked_at,
                    http_status=response.status_code,
                    validator=validator,
                    representation_hash=None,
                    claim_locator=None,
                    status=LinkStatus.MISSING,
                    reason="http_not_found",
                )
            if response.status_code in (401, 403):
                return LinkObservation(
                    url=url,
                    final_url=current_url,
                    checked_at=checked_at,
                    http_status=response.status_code,
                    validator=validator,
                    representation_hash=None,
                    claim_locator=None,
                    status=LinkStatus.RESTRICTED,
                    reason="http_restricted",
                )
            if response.status_code == 304:
                if cached is None:
                    return LinkObservation(
                        url=url,
                        final_url=current_url,
                        checked_at=checked_at,
                        http_status=304,
                        validator=validator,
                        representation_hash=None,
                        claim_locator=None,
                        status=LinkStatus.UNAVAILABLE,
                        reason="http_304_without_cached_representation",
                    )
                if validator is not None and validator != cached.validator:
                    return LinkObservation(
                        url=url,
                        final_url=current_url,
                        checked_at=checked_at,
                        http_status=304,
                        validator=validator,
                        representation_hash=cached.representation_hash,
                        claim_locator=None,
                        status=LinkStatus.CHANGED,
                        reason="http_304_validator_mismatch",
                    )
                return self._verify_body(
                    url=url,
                    final_url=current_url,
                    checked_at=checked_at,
                    http_status=304,
                    validator=validator or cached.validator,
                    body=cached.body,
                    representation_hash=cached.representation_hash,
                    expected_representation_hash=expected_representation_hash,
                    claim_verifier=claim_verifier,
                )
            if response.status_code == 200:
                rep_hash = sha256(response.body).hexdigest()
                return self._verify_body(
                    url=url,
                    final_url=current_url,
                    checked_at=checked_at,
                    http_status=200,
                    validator=validator,
                    body=response.body,
                    representation_hash=rep_hash,
                    expected_representation_hash=expected_representation_hash,
                    claim_verifier=claim_verifier,
                )
            return LinkObservation(
                url=url,
                final_url=current_url,
                checked_at=checked_at,
                http_status=response.status_code,
                validator=validator,
                representation_hash=None,
                claim_locator=None,
                status=LinkStatus.UNAVAILABLE,
                reason=f"http_status_{response.status_code}",
            )

        return LinkObservation(
            url=url,
            final_url=current_url,
            checked_at=checked_at,
            http_status=None,
            validator=None,
            representation_hash=None,
            claim_locator=None,
            status=LinkStatus.UNSAFE,
            reason="redirect_limit_exceeded",
        )

    @staticmethod
    def _verify_body(
        *,
        url: str,
        final_url: str,
        checked_at: str,
        http_status: int,
        validator: str | None,
        body: bytes,
        representation_hash: str,
        expected_representation_hash: str | None,
        claim_verifier: ClaimVerifierFn | None,
    ) -> LinkObservation:
        if claim_verifier is None:
            if (
                expected_representation_hash is not None
                and representation_hash != expected_representation_hash
            ):
                return LinkObservation(
                    url=url,
                    final_url=final_url,
                    checked_at=checked_at,
                    http_status=http_status,
                    validator=validator,
                    representation_hash=representation_hash,
                    claim_locator=None,
                    status=LinkStatus.CHANGED,
                    reason="representation_hash_changed",
                )
            return LinkObservation(
                url=url,
                final_url=final_url,
                checked_at=checked_at,
                http_status=http_status,
                validator=validator,
                representation_hash=representation_hash,
                claim_locator=None,
                status=LinkStatus.UNAVAILABLE,
                reason="missing_claim_verification",
            )
        verdict_status, claim_locator, verdict_reason = claim_verifier(body)
        if verdict_status is LinkStatus.VERIFIED and not claim_locator:
            return LinkObservation(
                url=url,
                final_url=final_url,
                checked_at=checked_at,
                http_status=http_status,
                validator=validator,
                representation_hash=representation_hash,
                claim_locator=None,
                status=LinkStatus.UNAVAILABLE,
                reason="verified_claim_missing_locator",
            )
        return LinkObservation(
            url=url,
            final_url=final_url,
            checked_at=checked_at,
            http_status=http_status,
            validator=validator,
            representation_hash=representation_hash,
            claim_locator=claim_locator,
            status=verdict_status,
            reason=verdict_reason,
        )


@dataclass(frozen=True, slots=True)
class TopicMappingGap:
    gap_id: str
    scheme: str
    language: str
    family: str
    label: str
    entity_id: str
    broader_entity_id: str | None = None
    previous_binding: str | None = None
    new_binding: str | None = None
    prior_link_count: int = 0

    def __post_init__(self) -> None:
        for field_name in ("gap_id", "scheme", "language", "family", "label", "entity_id"):
            object.__setattr__(
                self, field_name, _require_non_blank(getattr(self, field_name), field_name)
            )
        if self.broader_entity_id is not None:
            object.__setattr__(
                self,
                "broader_entity_id",
                _require_non_blank(self.broader_entity_id, "broader_entity_id"),
            )
        if self.previous_binding is not None:
            object.__setattr__(
                self,
                "previous_binding",
                _require_non_blank(self.previous_binding, "previous_binding"),
            )
        if self.new_binding is not None:
            object.__setattr__(
                self, "new_binding", _require_non_blank(self.new_binding, "new_binding")
            )
        if type(self.prior_link_count) is not int or self.prior_link_count < 0:
            raise ValueError("prior_link_count must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class TopicGapGroup:
    scheme: str
    language: str
    family: str
    family_key: str
    gap_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TopicGapIssue:
    kind: str
    detail: str
    affected_ids: tuple[str, ...]
    held: bool


@dataclass(frozen=True, slots=True)
class TopicGapReport:
    groups: tuple[TopicGapGroup, ...]
    ambiguous_aliases: tuple[TopicGapIssue, ...]
    cycle_rejections: tuple[TopicGapIssue, ...]
    held_binding_changes: tuple[TopicGapIssue, ...]
    new_family_keys: tuple[str, ...]


class TopicGapClassifier:
    """Groups ontology mapping gaps idempotently and holds ambiguous, cyclic, or linked changes."""

    def __init__(self, known_family_keys: Sequence[str] = ()) -> None:
        self._known_family_keys: set[str] = set(known_family_keys)

    @property
    def known_family_keys(self) -> frozenset[str]:
        return frozenset(self._known_family_keys)

    def classify(self, gaps: Sequence[TopicMappingGap]) -> TopicGapReport:
        grouped: dict[tuple[str, str, str], list[str]] = {}
        label_to_entities: dict[tuple[str, str, str], set[str]] = {}
        entity_to_labels: dict[tuple[str, str, str], set[str]] = {}
        broader_edges: dict[tuple[str, str], dict[str, set[str]]] = {}
        held_binding_changes: list[TopicGapIssue] = []

        for gap in gaps:
            group_key = (gap.scheme, gap.language, gap.family)
            grouped.setdefault(group_key, []).append(gap.gap_id)

            norm_label = gap.label.strip().lower()
            label_to_entities.setdefault((gap.scheme, gap.language, norm_label), set()).add(
                gap.entity_id
            )
            entity_to_labels.setdefault((gap.scheme, gap.language, gap.entity_id), set()).add(
                norm_label
            )

            if gap.broader_entity_id is not None:
                graph = broader_edges.setdefault((gap.scheme, gap.language), {})
                graph.setdefault(gap.entity_id, set()).add(gap.broader_entity_id)

            if (
                gap.previous_binding is not None
                and gap.new_binding is not None
                and gap.previous_binding != gap.new_binding
                and gap.prior_link_count > 0
            ):
                held_binding_changes.append(
                    TopicGapIssue(
                        kind="changed_binding_held",
                        detail=(
                            f"binding changed from {gap.previous_binding} to {gap.new_binding} "
                            f"with {gap.prior_link_count} prior links"
                        ),
                        affected_ids=(gap.gap_id, gap.entity_id),
                        held=True,
                    )
                )

        groups: list[TopicGapGroup] = []
        new_family_keys: list[str] = []
        for scheme, language, family in sorted(grouped):
            family_key = _digest([scheme, language, family])
            if family_key not in self._known_family_keys:
                new_family_keys.append(family_key)
                self._known_family_keys.add(family_key)
            groups.append(
                TopicGapGroup(
                    scheme=scheme,
                    language=language,
                    family=family,
                    family_key=family_key,
                    gap_ids=tuple(sorted(dict.fromkeys(grouped[(scheme, language, family)]))),
                )
            )

        ambiguous_aliases: list[TopicGapIssue] = []
        for (scheme, language, norm_label), entities in sorted(label_to_entities.items()):
            if len(entities) > 1:
                ambiguous_aliases.append(
                    TopicGapIssue(
                        kind="ambiguous_label_multi_entity",
                        detail=(
                            f"label '{norm_label}' in {scheme}/{language} maps to multiple entities"
                        ),
                        affected_ids=tuple(sorted(entities)),
                        held=True,
                    )
                )
        for (scheme, language, entity_id), labels in sorted(entity_to_labels.items()):
            if len(labels) > 1:
                ambiguous_aliases.append(
                    TopicGapIssue(
                        kind="ambiguous_alias_multi_label",
                        detail=(
                            f"entity '{entity_id}' in {scheme}/{language} has multiple alias labels"
                        ),
                        affected_ids=(entity_id, *sorted(labels)),
                        held=True,
                    )
                )

        cycle_rejections = self._detect_broader_cycles(broader_edges)
        return TopicGapReport(
            groups=tuple(groups),
            ambiguous_aliases=tuple(ambiguous_aliases),
            cycle_rejections=tuple(cycle_rejections),
            held_binding_changes=tuple(held_binding_changes),
            new_family_keys=tuple(new_family_keys),
        )

    @staticmethod
    def _detect_broader_cycles(
        broader_edges: Mapping[tuple[str, str], Mapping[str, set[str]]],
    ) -> list[TopicGapIssue]:
        issues: list[TopicGapIssue] = []
        for (scheme, language), graph in sorted(broader_edges.items()):
            seen_cycles: set[tuple[str, ...]] = set()
            nodes = sorted(
                set(graph) | {target for targets in graph.values() for target in targets}
            )
            for start in nodes:
                stack: list[tuple[str, list[str]]] = [(start, [start])]
                while stack:
                    current, path = stack.pop()
                    for neighbor in sorted(graph.get(current, ())):
                        if neighbor == start:
                            canonical = tuple(sorted(set(path)))
                            if canonical not in seen_cycles:
                                seen_cycles.add(canonical)
                                issues.append(
                                    TopicGapIssue(
                                        kind="broader_edge_cycle",
                                        detail=(
                                            f"broader-edge cycle in {scheme}/{language}: "
                                            f"{' -> '.join([*path, neighbor])}"
                                        ),
                                        affected_ids=canonical,
                                        held=True,
                                    )
                                )
                        elif neighbor not in path:
                            stack.append((neighbor, [*path, neighbor]))
        return issues


class ReviewAction(StrEnum):
    CREATE = "create"
    AMEND_TASK = "amend_task"
    PATCH_DOCS = "patch_docs"
    PATCH_CODE = "patch_code"
    NO = "no"
    DEFER = "defer"
    EXCLUDE = "exclude"
    DUPLICATE = "duplicate"
    ESCALATE = "escalate"


_DIRECT_ACTIONS = frozenset(
    {
        ReviewAction.NO,
        ReviewAction.EXCLUDE,
        ReviewAction.DUPLICATE,
        ReviewAction.ESCALATE,
    }
)
_MUTATING_ACTIONS = frozenset(
    {
        ReviewAction.CREATE,
        ReviewAction.AMEND_TASK,
        ReviewAction.PATCH_DOCS,
        ReviewAction.PATCH_CODE,
    }
)


@dataclass(frozen=True, slots=True)
class ReviewCandidate:
    member_id: str
    family_id: str
    base_sha: str
    evidence_revision: str
    policy_revision: str
    existing_tasks: tuple[str, ...] = ()
    existing_docs: tuple[str, ...] = ()
    existing_code_refs: tuple[str, ...] = ()
    link_observations: tuple[LinkObservation, ...] = ()

    def __post_init__(self) -> None:
        for field_name in (
            "member_id",
            "family_id",
            "base_sha",
            "evidence_revision",
            "policy_revision",
        ):
            object.__setattr__(
                self, field_name, _require_non_blank(getattr(self, field_name), field_name)
            )
        object.__setattr__(
            self, "existing_tasks", _normalize_strings(self.existing_tasks, "existing_tasks")
        )
        object.__setattr__(
            self, "existing_docs", _normalize_strings(self.existing_docs, "existing_docs")
        )
        object.__setattr__(
            self,
            "existing_code_refs",
            _normalize_strings(self.existing_code_refs, "existing_code_refs"),
        )


@dataclass(frozen=True, slots=True)
class ReviewProposal:
    action: ReviewAction
    score: float | None
    rationale: str
    reason_code: str
    alternatives: tuple[str, ...]
    confidence: float
    actor_model: str
    reconsideration_trigger: str
    target_ref: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "action", ReviewAction(self.action))
        object.__setattr__(self, "rationale", _require_non_blank(self.rationale, "rationale"))
        object.__setattr__(self, "reason_code", _require_non_blank(self.reason_code, "reason_code"))
        object.__setattr__(self, "actor_model", _require_non_blank(self.actor_model, "actor_model"))
        object.__setattr__(
            self,
            "reconsideration_trigger",
            _require_non_blank(self.reconsideration_trigger, "reconsideration_trigger"),
        )
        object.__setattr__(
            self, "alternatives", _normalize_strings(self.alternatives, "alternatives")
        )
        if self.score is not None:
            if type(self.score) not in (int, float) or not (0 <= self.score <= 100):
                raise ValueError("score must be between 0 and 100")
        if type(self.confidence) not in (int, float) or not (0.0 <= self.confidence <= 1.0):
            raise ValueError("confidence must be between 0.0 and 1.0")
        if self.target_ref is not None:
            object.__setattr__(
                self, "target_ref", _require_non_blank(self.target_ref, "target_ref")
            )


@dataclass(frozen=True, slots=True)
class ReviewDecision:
    decision_id: str
    member_id: str
    family_id: str
    base_sha: str
    evidence_revision: str
    policy_revision: str
    action: ReviewAction | None
    pending_cause: str | None
    score: float | None
    rationale: str
    reason_code: str
    alternatives: tuple[str, ...]
    confidence: float
    actor_model: str
    reconsideration_trigger: str
    target_ref: str | None = None
    decided_at: str = ""

    def __post_init__(self) -> None:
        for field_name in (
            "decision_id",
            "member_id",
            "family_id",
            "base_sha",
            "evidence_revision",
            "policy_revision",
            "rationale",
            "reason_code",
            "actor_model",
            "reconsideration_trigger",
        ):
            object.__setattr__(
                self, field_name, _require_non_blank(getattr(self, field_name), field_name)
            )
        object.__setattr__(
            self, "alternatives", _normalize_strings(self.alternatives, "alternatives")
        )
        if (self.action is None) == (self.pending_cause is None):
            raise ValueError("decision must set exactly one of action or pending_cause")
        if self.action is not None:
            object.__setattr__(self, "action", ReviewAction(self.action))
        if self.pending_cause is not None:
            object.__setattr__(
                self, "pending_cause", _require_non_blank(self.pending_cause, "pending_cause")
            )

    @property
    def is_decided(self) -> bool:
        return self.action is not None and self.pending_cause is None

    @property
    def is_pending(self) -> bool:
        return self.pending_cause is not None

    @property
    def is_refusal(self) -> bool:
        return self.action is ReviewAction.NO

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "member_id": self.member_id,
            "family_id": self.family_id,
            "base_sha": self.base_sha,
            "evidence_revision": self.evidence_revision,
            "policy_revision": self.policy_revision,
            "action": self.action.value if self.action is not None else None,
            "pending_cause": self.pending_cause,
            "score": self.score,
            "rationale": self.rationale,
            "reason_code": self.reason_code,
            "alternatives": list(self.alternatives),
            "confidence": self.confidence,
            "actor_model": self.actor_model,
            "reconsideration_trigger": self.reconsideration_trigger,
            "target_ref": self.target_ref,
            "decided_at": self.decided_at,
        }


class BatchReviewLedger:
    """Durable SQLite ledger for manifest replay, CAS cursors, intents, and reconciliation."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path.resolve()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.db_path.parent, 0o700)
        db = sqlite3.connect(self.db_path, timeout=10)
        db.row_factory = sqlite3.Row
        if self.db_path.exists():
            os.chmod(self.db_path, 0o600)
        return db

    def _init_schema(self) -> None:
        self.db_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.db_path.parent, 0o700)
        with closing(sqlite3.connect(self.db_path, timeout=10, isolation_level=None)) as db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN IMMEDIATE")
            try:
                db.execute(
                    """
                    CREATE TABLE IF NOT EXISTS source_cursors (
                        domain TEXT NOT NULL,
                        source TEXT NOT NULL,
                        committed_sequence INTEGER NOT NULL DEFAULT 0,
                        updated_at TEXT NOT NULL,
                        PRIMARY KEY (domain, source)
                    )
                    """
                )
                db.execute(
                    """
                    CREATE TABLE IF NOT EXISTS batch_manifests (
                        batch_id TEXT PRIMARY KEY,
                        domain TEXT NOT NULL,
                        source TEXT NOT NULL,
                        start_sequence INTEGER NOT NULL,
                        end_sequence INTEGER NOT NULL,
                        base_sha TEXT NOT NULL,
                        policy_revision TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                db.execute(
                    """
                    CREATE TABLE IF NOT EXISTS manifest_members (
                        batch_id TEXT NOT NULL,
                        member_id TEXT NOT NULL,
                        domain TEXT NOT NULL,
                        source TEXT NOT NULL,
                        item_id TEXT NOT NULL,
                        item_revision TEXT NOT NULL,
                        sequence_no INTEGER NOT NULL,
                        family_id TEXT,
                        evidence_revision TEXT,
                        is_tombstone INTEGER NOT NULL DEFAULT 0,
                        urls_json TEXT NOT NULL,
                        PRIMARY KEY (batch_id, member_id)
                    )
                    """
                )
                db.execute(
                    """
                    CREATE TABLE IF NOT EXISTS member_intents (
                        domain TEXT NOT NULL,
                        source TEXT NOT NULL,
                        batch_id TEXT NOT NULL,
                        sequence_no INTEGER NOT NULL,
                        member_id TEXT NOT NULL,
                        item_id TEXT NOT NULL,
                        item_revision TEXT NOT NULL,
                        evidence_revision TEXT NOT NULL DEFAULT '',
                        created_at TEXT NOT NULL,
                        PRIMARY KEY (
                            domain, source, batch_id, sequence_no,
                            member_id, item_revision, evidence_revision
                        )
                    )
                    """
                )
                self._upgrade_member_intents_if_needed(db)
                db.execute(
                    """
                    CREATE TABLE IF NOT EXISTS member_decisions (
                        batch_id TEXT NOT NULL,
                        member_id TEXT NOT NULL,
                        decision_id TEXT NOT NULL,
                        action TEXT NOT NULL,
                        reason_code TEXT NOT NULL,
                        rationale TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        recorded_at TEXT NOT NULL,
                        PRIMARY KEY (batch_id, member_id)
                    )
                    """
                )
                db.execute(
                    """
                    CREATE TABLE IF NOT EXISTS member_pending (
                        batch_id TEXT NOT NULL,
                        member_id TEXT NOT NULL,
                        cause TEXT NOT NULL,
                        detail TEXT NOT NULL,
                        recorded_at TEXT NOT NULL,
                        PRIMARY KEY (batch_id, member_id)
                    )
                    """
                )
                db.execute("COMMIT")
            except BaseException:
                if db.in_transaction:
                    db.execute("ROLLBACK")
                raise
        os.chmod(self.db_path, 0o600)

    def _after_member_intents_staged(self, db: sqlite3.Connection) -> None:
        return None

    def _upgrade_member_intents_if_needed(self, db: sqlite3.Connection) -> None:
        table_info = db.execute("PRAGMA table_info(member_intents)").fetchall()
        columns = {row["name"] for row in table_info}
        pk_columns = [
            row["name"]
            for row in sorted(table_info, key=lambda r: int(r["pk"]))
            if int(row["pk"]) > 0
        ]
        expected_pk = [
            "domain",
            "source",
            "batch_id",
            "sequence_no",
            "member_id",
            "item_revision",
            "evidence_revision",
        ]
        if "evidence_revision" in columns and pk_columns == expected_pk:
            return
        required_legacy = {
            "domain",
            "source",
            "batch_id",
            "sequence_no",
            "member_id",
            "item_id",
            "item_revision",
            "created_at",
        }
        if not required_legacy.issubset(columns):
            raise ValueError("unsupported legacy member_intents schema")
        has_evidence_col = "evidence_revision" in columns
        select_cols = (
            "domain, source, batch_id, sequence_no, member_id, item_id, item_revision, "
            "evidence_revision, created_at"
            if has_evidence_col
            else (
                "domain, source, batch_id, sequence_no, member_id, item_id, item_revision, "
                "created_at"
            )
        )
        legacy_rows = db.execute(f"SELECT {select_cols} FROM member_intents").fetchall()
        upgraded_rows: list[tuple[str, str, str, int, str, str, str, str, str]] = []
        seen_keys: set[tuple[str, str, str, int, str, str, str]] = set()
        for row in legacy_rows:
            matches = db.execute(
                """
                SELECT domain, source, sequence_no, item_id, item_revision,
                       COALESCE(evidence_revision, '') AS evidence_revision
                FROM manifest_members
                WHERE batch_id = ? AND member_id = ?
                """,
                (row["batch_id"], row["member_id"]),
            ).fetchall()
            if len(matches) != 1:
                raise ValueError(
                    "ambiguous or missing manifest_members row while upgrading member_intents "
                    f"for batch_id={row['batch_id']!r}, member_id={row['member_id']!r}"
                )
            match = matches[0]
            expected_meta = (
                match["domain"],
                match["source"],
                int(match["sequence_no"]),
                match["item_id"],
                match["item_revision"],
            )
            legacy_meta = (
                row["domain"],
                row["source"],
                int(row["sequence_no"]),
                row["item_id"],
                row["item_revision"],
            )
            if legacy_meta != expected_meta:
                raise ValueError(
                    "mismatched manifest_members metadata while upgrading member_intents "
                    f"for batch_id={row['batch_id']!r}, member_id={row['member_id']!r}"
                )
            backfilled_ev = match["evidence_revision"]
            if has_evidence_col:
                existing_ev = row["evidence_revision"] or ""
                if existing_ev and existing_ev != backfilled_ev:
                    raise ValueError(
                        "conflicting evidence_revision while upgrading member_intents "
                        f"for batch_id={row['batch_id']!r}, member_id={row['member_id']!r}"
                    )
            new_key = (
                row["domain"],
                row["source"],
                row["batch_id"],
                int(row["sequence_no"]),
                row["member_id"],
                row["item_revision"],
                backfilled_ev,
            )
            if new_key in seen_keys:
                raise ValueError(
                    "duplicate upgraded member_intents key "
                    f"for batch_id={row['batch_id']!r}, member_id={row['member_id']!r}"
                )
            seen_keys.add(new_key)
            upgraded_rows.append(
                (
                    row["domain"],
                    row["source"],
                    row["batch_id"],
                    int(row["sequence_no"]),
                    row["member_id"],
                    row["item_id"],
                    row["item_revision"],
                    backfilled_ev,
                    row["created_at"],
                )
            )
        db.execute("DROP TABLE IF EXISTS member_intents_upgraded")
        db.execute(
            """
            CREATE TABLE member_intents_upgraded (
                domain TEXT NOT NULL,
                source TEXT NOT NULL,
                batch_id TEXT NOT NULL,
                sequence_no INTEGER NOT NULL,
                member_id TEXT NOT NULL,
                item_id TEXT NOT NULL,
                item_revision TEXT NOT NULL,
                evidence_revision TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                PRIMARY KEY (
                    domain, source, batch_id, sequence_no,
                    member_id, item_revision, evidence_revision
                )
            )
            """
        )
        db.executemany(
            """
            INSERT INTO member_intents_upgraded (
                domain, source, batch_id, sequence_no, member_id,
                item_id, item_revision, evidence_revision, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            upgraded_rows,
        )
        self._after_member_intents_staged(db)
        db.execute("DROP TABLE member_intents")
        db.execute("ALTER TABLE member_intents_upgraded RENAME TO member_intents")

    def get_cursor(self, domain: str, source: str) -> int:
        with closing(self._connect()) as db:
            row = db.execute(
                """
                SELECT committed_sequence FROM source_cursors
                WHERE domain = ? AND source = ?
                """,
                (domain, source),
            ).fetchone()
        return int(row["committed_sequence"]) if row is not None else 0

    def persist_manifest_and_intents(
        self,
        manifest: BatchManifest,
        *,
        now: datetime | None = None,
    ) -> int:
        timestamp = _now_utc(now).isoformat()
        created_intents = 0
        with closing(self._connect()) as db, db:
            db.execute(
                """
                INSERT OR IGNORE INTO batch_manifests (
                    batch_id, domain, source, start_sequence, end_sequence,
                    base_sha, policy_revision, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    manifest.batch_id,
                    manifest.domain,
                    manifest.source,
                    manifest.start_sequence,
                    manifest.end_sequence,
                    manifest.base_sha,
                    manifest.policy_revision,
                    timestamp,
                ),
            )
            for member in manifest.members:
                ev_rev = member.evidence_revision or ""
                existing_member = db.execute(
                    """
                    SELECT domain, source, sequence_no, item_id, item_revision,
                           COALESCE(evidence_revision, '') AS evidence_revision
                    FROM manifest_members
                    WHERE batch_id = ? AND member_id = ?
                    """,
                    (manifest.batch_id, member.member_id),
                ).fetchone()
                expected_member_tuple = (
                    member.domain,
                    member.source,
                    member.sequence_no,
                    member.item_id,
                    member.item_revision,
                    ev_rev,
                )
                if existing_member is not None:
                    existing_tuple = (
                        existing_member["domain"],
                        existing_member["source"],
                        int(existing_member["sequence_no"]),
                        existing_member["item_id"],
                        existing_member["item_revision"],
                        existing_member["evidence_revision"],
                    )
                    if existing_tuple != expected_member_tuple:
                        raise ValueError(
                            f"conflicting manifest member revision for batch_id={manifest.batch_id!r}, "
                            f"member_id={member.member_id!r}"
                        )
                existing_intents = db.execute(
                    """
                    SELECT domain, source, sequence_no, item_revision,
                           COALESCE(evidence_revision, '') AS evidence_revision
                    FROM member_intents
                    WHERE batch_id = ? AND member_id = ?
                    """,
                    (manifest.batch_id, member.member_id),
                ).fetchall()
                expected_intent_tuple = (
                    member.domain,
                    member.source,
                    member.sequence_no,
                    member.item_revision,
                    ev_rev,
                )
                for intent_row in existing_intents:
                    intent_tuple = (
                        intent_row["domain"],
                        intent_row["source"],
                        int(intent_row["sequence_no"]),
                        intent_row["item_revision"],
                        intent_row["evidence_revision"],
                    )
                    if intent_tuple != expected_intent_tuple:
                        raise ValueError(
                            f"conflicting member intent revision for batch_id={manifest.batch_id!r}, "
                            f"member_id={member.member_id!r}"
                        )
                db.execute(
                    """
                    INSERT OR IGNORE INTO manifest_members (
                        batch_id, member_id, domain, source, item_id, item_revision,
                        sequence_no, family_id, evidence_revision, is_tombstone, urls_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        manifest.batch_id,
                        member.member_id,
                        member.domain,
                        member.source,
                        member.item_id,
                        member.item_revision,
                        member.sequence_no,
                        member.family_id,
                        member.evidence_revision,
                        int(member.is_tombstone),
                        json.dumps(list(member.urls)),
                    ),
                )
                cursor = db.execute(
                    """
                    INSERT OR IGNORE INTO member_intents (
                        domain, source, batch_id, sequence_no, member_id,
                        item_id, item_revision, evidence_revision, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        member.domain,
                        member.source,
                        manifest.batch_id,
                        member.sequence_no,
                        member.member_id,
                        member.item_id,
                        member.item_revision,
                        ev_rev,
                        timestamp,
                    ),
                )
                created_intents += cursor.rowcount
        return created_intents

    def advance_cursor_cas(
        self,
        domain: str,
        source: str,
        *,
        expected_sequence: int,
        new_sequence: int,
        batch_id: str | None = None,
        now: datetime | None = None,
    ) -> bool:
        if new_sequence < expected_sequence:
            raise ValueError("new_sequence must be >= expected_sequence")
        if not isinstance(batch_id, str) or not batch_id.strip():
            return False
        cleaned_batch_id = batch_id.strip()
        timestamp = _now_utc(now).isoformat()
        with closing(self._connect()) as db, db:
            batch_row = db.execute(
                """
                SELECT domain, source, start_sequence, end_sequence
                FROM batch_manifests
                WHERE batch_id = ?
                """,
                (cleaned_batch_id,),
            ).fetchone()
            if batch_row is None:
                return False
            if batch_row["domain"] != domain or batch_row["source"] != source:
                return False
            start_seq = int(batch_row["start_sequence"])
            end_seq = int(batch_row["end_sequence"])
            if start_seq > expected_sequence + 1 or new_sequence != end_seq:
                return False
            manifest_rows = db.execute(
                """
                SELECT domain, source, batch_id, sequence_no, member_id,
                       item_revision, COALESCE(evidence_revision, '') AS evidence_revision
                FROM manifest_members
                WHERE batch_id = ?
                """,
                (cleaned_batch_id,),
            ).fetchall()
            expected_keys = {
                (
                    row["domain"],
                    row["source"],
                    row["batch_id"],
                    int(row["sequence_no"]),
                    row["member_id"],
                    row["item_revision"],
                    row["evidence_revision"],
                )
                for row in manifest_rows
            }
            if not expected_keys:
                return False
            intent_rows = db.execute(
                """
                SELECT domain, source, batch_id, sequence_no, member_id,
                       item_revision, COALESCE(evidence_revision, '') AS evidence_revision
                FROM member_intents
                WHERE domain = ? AND source = ? AND batch_id = ?
                """,
                (domain, source, cleaned_batch_id),
            ).fetchall()
            persisted_keys = {
                (
                    row["domain"],
                    row["source"],
                    row["batch_id"],
                    int(row["sequence_no"]),
                    row["member_id"],
                    row["item_revision"],
                    row["evidence_revision"],
                )
                for row in intent_rows
            }
            if not expected_keys.issubset(persisted_keys):
                return False
            existing = db.execute(
                """
                SELECT committed_sequence FROM source_cursors
                WHERE domain = ? AND source = ?
                """,
                (domain, source),
            ).fetchone()
            if existing is None:
                if expected_sequence != 0:
                    return False
                db.execute(
                    """
                    INSERT INTO source_cursors (domain, source, committed_sequence, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (domain, source, new_sequence, timestamp),
                )
                return True
            cursor = db.execute(
                """
                UPDATE source_cursors
                SET committed_sequence = ?, updated_at = ?
                WHERE domain = ? AND source = ? AND committed_sequence = ?
                """,
                (new_sequence, timestamp, domain, source, expected_sequence),
            )
            return cursor.rowcount == 1

    def replay_range(
        self,
        manifest: BatchManifest,
        *,
        expected_cursor: int | None = None,
        fail_before_cursor_advance: bool = False,
        now: datetime | None = None,
    ) -> tuple[int, bool]:
        prior_cursor = (
            self.get_cursor(manifest.domain, manifest.source)
            if expected_cursor is None
            else expected_cursor
        )
        created = self.persist_manifest_and_intents(manifest, now=now)
        if fail_before_cursor_advance:
            raise RuntimeError("simulated_crash_before_cursor_advance")
        advanced = self.advance_cursor_cas(
            manifest.domain,
            manifest.source,
            expected_sequence=prior_cursor,
            new_sequence=manifest.end_sequence,
            batch_id=manifest.batch_id,
            now=now,
        )
        return created, advanced

    def list_intents(self, domain: str, source: str) -> list[dict[str, Any]]:
        with closing(self._connect()) as db:
            rows = db.execute(
                """
                SELECT domain, source, batch_id, sequence_no, member_id,
                       item_id, item_revision, evidence_revision, created_at
                FROM member_intents
                WHERE domain = ? AND source = ?
                ORDER BY sequence_no ASC, member_id ASC, batch_id ASC
                """,
                (domain, source),
            ).fetchall()
        return [dict(row) for row in rows]

    def record_decision(
        self,
        batch_id: str,
        member_id: str,
        decision: ReviewDecision,
        *,
        clear_pending: bool = True,
        now: datetime | None = None,
    ) -> None:
        if decision.action is None:
            raise ValueError("cannot record a pending decision via record_decision")
        timestamp = _now_utc(now).isoformat()
        with closing(self._connect()) as db, db:
            db.execute(
                """
                INSERT INTO member_decisions (
                    batch_id, member_id, decision_id, action, reason_code,
                    rationale, payload_json, recorded_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(batch_id, member_id) DO UPDATE SET
                    decision_id = excluded.decision_id,
                    action = excluded.action,
                    reason_code = excluded.reason_code,
                    rationale = excluded.rationale,
                    payload_json = excluded.payload_json,
                    recorded_at = excluded.recorded_at
                """,
                (
                    batch_id,
                    member_id,
                    decision.decision_id,
                    decision.action.value,
                    decision.reason_code,
                    decision.rationale,
                    json.dumps(decision.to_dict(), sort_keys=True),
                    timestamp,
                ),
            )
            if clear_pending:
                db.execute(
                    "DELETE FROM member_pending WHERE batch_id = ? AND member_id = ?",
                    (batch_id, member_id),
                )

    def record_pending(
        self,
        batch_id: str,
        member_id: str,
        *,
        cause: str,
        detail: str = "",
        clear_decision: bool = False,
        now: datetime | None = None,
    ) -> None:
        cleaned_cause = _require_non_blank(cause, "cause")
        timestamp = _now_utc(now).isoformat()
        with closing(self._connect()) as db, db:
            db.execute(
                """
                INSERT INTO member_pending (batch_id, member_id, cause, detail, recorded_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(batch_id, member_id) DO UPDATE SET
                    cause = excluded.cause,
                    detail = excluded.detail,
                    recorded_at = excluded.recorded_at
                """,
                (batch_id, member_id, cleaned_cause, detail, timestamp),
            )
            if clear_decision:
                db.execute(
                    "DELETE FROM member_decisions WHERE batch_id = ? AND member_id = ?",
                    (batch_id, member_id),
                )

    def reconcile_batch(self, batch_id: str) -> BatchReconciliationReport:
        with closing(self._connect()) as db:
            batch = db.execute(
                "SELECT batch_id FROM batch_manifests WHERE batch_id = ?",
                (batch_id,),
            ).fetchone()
            if batch is None:
                raise BatchReconciliationError(f"unknown batch_id: {batch_id}")
            manifest_ids = frozenset(
                row["member_id"]
                for row in db.execute(
                    "SELECT member_id FROM manifest_members WHERE batch_id = ?",
                    (batch_id,),
                ).fetchall()
            )
            decided_ids = frozenset(
                row["member_id"]
                for row in db.execute(
                    "SELECT member_id FROM member_decisions WHERE batch_id = ?",
                    (batch_id,),
                ).fetchall()
            )
            pending_ids = frozenset(
                row["member_id"]
                for row in db.execute(
                    "SELECT member_id FROM member_pending WHERE batch_id = ?",
                    (batch_id,),
                ).fetchall()
            )
        overlap = decided_ids & pending_ids
        missing = manifest_ids - (decided_ids | pending_ids)
        unexpected = (decided_ids | pending_ids) - manifest_ids
        errors: list[str] = []
        if overlap:
            errors.append(f"double_counted_ids={sorted(overlap)}")
        if missing:
            errors.append(f"missing_ids={sorted(missing)}")
        if unexpected:
            errors.append(f"unexpected_ids={sorted(unexpected)}")
        if errors:
            raise BatchReconciliationError(
                f"batch reconciliation failed for {batch_id}: {'; '.join(errors)}"
            )
        return BatchReconciliationReport(
            batch_id=batch_id,
            manifest_member_ids=manifest_ids,
            decided_ids=decided_ids,
            pending_ids=pending_ids,
            reconciled=True,
        )


class ReasonedReviewEngine:
    """Evaluates manifest members with 40/70 thresholds, mandatory rationale, and stale guards."""

    def __init__(self, *, defer_threshold: float = 40.0, accept_threshold: float = 70.0) -> None:
        if defer_threshold >= accept_threshold:
            raise ValueError("defer_threshold must be strictly less than accept_threshold")
        self.defer_threshold = defer_threshold
        self.accept_threshold = accept_threshold

    def evaluate(
        self,
        candidate: ReviewCandidate,
        proposal: ReviewProposal,
        *,
        current_evidence_revision: str | None = None,
        ledger: BatchReviewLedger | None = None,
        batch_id: str | None = None,
        apply_edit: Callable[[ReviewDecision], None] | None = None,
        now: datetime | None = None,
    ) -> ReviewDecision:
        decided_at = _now_utc(now).isoformat()
        decision_id = _digest(
            [
                candidate.member_id,
                candidate.family_id,
                candidate.base_sha,
                candidate.evidence_revision,
                candidate.policy_revision,
                proposal.action.value,
                proposal.reason_code,
            ]
        )

        if (
            current_evidence_revision is not None
            and current_evidence_revision != candidate.evidence_revision
        ):
            stale_decision = ReviewDecision(
                decision_id=decision_id,
                member_id=candidate.member_id,
                family_id=candidate.family_id,
                base_sha=candidate.base_sha,
                evidence_revision=candidate.evidence_revision,
                policy_revision=candidate.policy_revision,
                action=None,
                pending_cause="stale_evidence",
                score=proposal.score,
                rationale=proposal.rationale,
                reason_code="stale_evidence",
                alternatives=proposal.alternatives,
                confidence=proposal.confidence,
                actor_model=proposal.actor_model,
                reconsideration_trigger=proposal.reconsideration_trigger,
                target_ref=proposal.target_ref,
                decided_at=decided_at,
            )
            if ledger is not None and batch_id is not None:
                ledger.record_pending(
                    batch_id,
                    candidate.member_id,
                    cause="stale_evidence",
                    detail=f"expected={candidate.evidence_revision} observed={current_evidence_revision}",
                    now=now,
                )
            return stale_decision

        effective_action: ReviewAction | None
        pending_cause: str | None = None
        if proposal.action in _DIRECT_ACTIONS:
            effective_action = proposal.action
        elif proposal.score is not None:
            if proposal.score <= self.defer_threshold:
                effective_action = ReviewAction.DEFER
            elif proposal.score >= self.accept_threshold:
                effective_action = proposal.action
            else:
                effective_action = None
                pending_cause = "borderline_score"
        elif proposal.action is ReviewAction.DEFER:
            effective_action = ReviewAction.DEFER
        else:
            effective_action = None
            pending_cause = "unscored"

        decision = ReviewDecision(
            decision_id=decision_id,
            member_id=candidate.member_id,
            family_id=candidate.family_id,
            base_sha=candidate.base_sha,
            evidence_revision=candidate.evidence_revision,
            policy_revision=candidate.policy_revision,
            action=effective_action,
            pending_cause=pending_cause,
            score=proposal.score,
            rationale=proposal.rationale,
            reason_code=proposal.reason_code,
            alternatives=proposal.alternatives,
            confidence=proposal.confidence,
            actor_model=proposal.actor_model,
            reconsideration_trigger=proposal.reconsideration_trigger,
            target_ref=proposal.target_ref,
            decided_at=decided_at,
        )

        if pending_cause is not None:
            if ledger is not None and batch_id is not None:
                ledger.record_pending(
                    batch_id,
                    candidate.member_id,
                    cause=pending_cause,
                    detail=proposal.reason_code,
                    now=now,
                )
            return decision

        if apply_edit is not None and effective_action in _MUTATING_ACTIONS:
            apply_edit(decision)
        if ledger is not None and batch_id is not None:
            ledger.record_decision(batch_id, candidate.member_id, decision, now=now)
        return decision
