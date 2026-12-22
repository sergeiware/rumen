"""Versioned JSON UI-map with 3-tier AXTree self-healing and triage fallback."""

from __future__ import annotations

import json
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from graze.models import TriageEvent, UIMapEntry, utc_now

QuerySelectorFn = Callable[[str], Awaitable[dict[str, Any] | None]]
GetAXTreeFn = Callable[[], Awaitable[list[dict[str, Any]]]]
TriageCaptureFn = Callable[[str, str, list[dict[str, Any]]], Awaitable[TriageEvent | None]]

SCHEMA_VERSION = 1


class InterfaceDriftError(RuntimeError):
    """Raised when Tier-3 UI drift cannot be resolved and crawl must halt with diagnostics."""

    def __init__(
        self,
        *,
        source: str,
        intent: str,
        reason: str,
        axtree: list[dict[str, Any]] | None = None,
        screenshot_bytes: bytes | None = None,
        page_url: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(reason)
        self.source = source
        self.intent = intent
        self.reason = reason
        self.axtree = axtree
        self.screenshot_bytes = screenshot_bytes
        self.page_url = page_url
        self.metadata = dict(metadata or {})


@dataclass(frozen=True)
class UIResolutionResult:
    """Outcome of resolving a UI intent across the 3-tier self-healing pipeline."""

    intent: str
    tier: Literal[1, 2, 3]
    found: bool
    selector: str = ""
    node: dict[str, Any] | None = None
    healed: bool = False
    triage_event: TriageEvent | None = None


def default_ui_entries() -> dict[str, UIMapEntry]:
    """Return built-in baseline UI-map entries for common social intents."""
    entries = [
        UIMapEntry(
            intent="tweet_article",
            primary_selector='article[data-testid="tweet"]',
            fallback_selectors=['article[role="article"]'],
            aria_role="article",
            aria_name="",
        ),
        UIMapEntry(
            intent="bookmark_button",
            primary_selector='button[data-testid="bookmark"]',
            fallback_selectors=['[aria-label="Bookmark"]'],
            aria_role="button",
            aria_name="Bookmark",
        ),
        UIMapEntry(
            intent="follow_button",
            primary_selector='button[data-testid$="-follow"]',
            fallback_selectors=['button[aria-label^="Follow"]'],
            aria_role="button",
            aria_name="Follow",
        ),
        UIMapEntry(
            intent="search_input",
            primary_selector='input[data-testid="SearchBox_Search_Input"]',
            fallback_selectors=['input[role="combobox"][aria-label*="Search"]'],
            aria_role="combobox",
            aria_name="Search",
        ),
    ]
    return {entry.intent: entry for entry in entries}


def prune_axtree(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compact raw CDP Accessibility tree nodes to non-ignored semantic elements."""
    pruned: list[dict[str, Any]] = []
    for node in nodes:
        if node.get("ignored"):
            continue
        role = _extract_ax_field(node.get("role"))
        name = _extract_ax_field(node.get("name"))
        if not role or role in {"none", "generic", "InlineTextBox", "StaticText"}:
            continue
        compact: dict[str, Any] = {
            "nodeId": node.get("nodeId", ""),
            "backendDOMNodeId": node.get("backendDOMNodeId"),
            "role": role,
            "name": name,
        }
        for key in ("selector", "attributes", "bounds"):
            if key in node and node[key] is not None:
                compact[key] = node[key]
        pruned.append(compact)
    return pruned


class UIMap:
    """Versioned JSON selector map supporting Tier-1 cache, Tier-2 AXTree heal, Tier-3 triage."""

    def __init__(
        self,
        entries: dict[str, UIMapEntry] | None = None,
        *,
        path: str | Path | None = None,
        schema_version: int = SCHEMA_VERSION,
    ) -> None:
        self._path = Path(os.path.expandvars(str(path))).expanduser() if path else None
        self._schema_version = schema_version
        self._entries: dict[str, UIMapEntry] = (
            dict(entries) if entries is not None else default_ui_entries()
        )

    @property
    def schema_version(self) -> int:
        """Return the schema version of this UI map."""
        return self._schema_version

    @classmethod
    def load(cls, path: str | Path) -> UIMap:
        """Load a versioned UIMap from disk, falling back to defaults if missing."""
        resolved = Path(os.path.expandvars(str(path))).expanduser()
        if not resolved.exists():
            return cls(path=resolved)
        payload = json.loads(resolved.read_text(encoding="utf-8"))
        version = int(payload.get("schema_version", SCHEMA_VERSION))
        raw_entries = payload.get("entries", {})
        entries = {
            intent: UIMapEntry.model_validate(entry_data)
            for intent, entry_data in raw_entries.items()
        }
        return cls(entries=entries, path=resolved, schema_version=version)

    def save(self, path: str | Path | None = None) -> Path:
        """Persist the UIMap as versioned JSON."""
        target = Path(os.path.expandvars(str(path))).expanduser() if path else self._path
        if target is None:
            raise ValueError("No path configured for UIMap.save()")
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": self._schema_version,
            "entries": {
                intent: entry.model_dump(mode="json")
                for intent, entry in sorted(self._entries.items())
            },
        }
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        self._path = target
        return target

    def get(self, intent: str) -> UIMapEntry | None:
        """Return a UIMapEntry by intent name."""
        return self._entries.get(intent)

    def register(self, entry: UIMapEntry) -> None:
        """Register or replace a UIMapEntry."""
        self._entries[entry.intent] = entry

    async def resolve(
        self,
        intent: str,
        *,
        query_selector: QuerySelectorFn,
        get_axtree: GetAXTreeFn,
        triage_capture: TriageCaptureFn | None = None,
    ) -> UIResolutionResult:
        """Resolve an intent via Tier 1 selectors, Tier 2 AXTree heal, or Tier 3 triage."""
        entry = self._entries.get(intent)
        if entry is None:
            raise KeyError(f"Unknown UI-map intent: {intent}")

        selectors = [entry.primary_selector, *entry.fallback_selectors]
        for selector in selectors:
            if not selector:
                continue
            matched = await query_selector(selector)
            if matched is not None:
                return UIResolutionResult(
                    intent=intent,
                    tier=1,
                    found=True,
                    selector=selector,
                    node=matched,
                    healed=False,
                )

        raw_tree = await get_axtree()
        pruned_tree = prune_axtree(raw_tree)
        ax_match = _match_axtree_node(pruned_tree, entry)
        if ax_match is not None:
            healed_selector = _derive_selector_from_ax_node(ax_match)
            updated_fallbacks = [
                sel
                for sel in [entry.primary_selector, *entry.fallback_selectors]
                if sel and sel != healed_selector
            ]
            healed_entry = entry.model_copy(
                update={
                    "primary_selector": healed_selector,
                    "fallback_selectors": updated_fallbacks,
                    "version": entry.version + 1,
                    "last_healed_at": utc_now(),
                }
            )
            self._entries[intent] = healed_entry
            if self._path is not None:
                self.save()
            return UIResolutionResult(
                intent=intent,
                tier=2,
                found=True,
                selector=healed_selector,
                node=ax_match,
                healed=True,
            )

        triage_event: TriageEvent | None = None
        if triage_capture is not None:
            reason = (
                f"Failed to resolve intent '{intent}' via Tier 1 selectors "
                f"and Tier 2 AXTree ({entry.aria_role!r}, {entry.aria_name!r})"
            )
            triage_event = await triage_capture(intent, reason, pruned_tree)

        return UIResolutionResult(
            intent=intent,
            tier=3,
            found=False,
            selector="",
            node=None,
            healed=False,
            triage_event=triage_event,
        )


def _extract_ax_field(field: Any) -> str:
    if isinstance(field, dict):
        return str(field.get("value", "")).strip()
    if field is None:
        return ""
    return str(field).strip()


def _match_axtree_node(
    pruned_nodes: list[dict[str, Any]],
    entry: UIMapEntry,
) -> dict[str, Any] | None:
    target_role = entry.aria_role.strip().lower()
    target_name = entry.aria_name.strip().lower()
    if not target_role and not target_name:
        return None

    for node in pruned_nodes:
        role = str(node.get("role", "")).strip().lower()
        name = str(node.get("name", "")).strip().lower()
        if target_role and role != target_role:
            continue
        if target_name and target_name not in name:
            continue
        return node
    return None


def _derive_selector_from_ax_node(node: dict[str, Any]) -> str:
    explicit = node.get("selector")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()

    attrs = node.get("attributes")
    if isinstance(attrs, dict):
        test_id = attrs.get("data-testid")
        if test_id:
            return f'[data-testid="{test_id}"]'
        aria_label = attrs.get("aria-label")
        if aria_label:
            return f'[aria-label="{aria_label}"]'

    role = str(node.get("role", "")).strip()
    name = str(node.get("name", "")).strip()
    if role and name:
        return f'[role="{role}"][aria-label="{name}"]'
    if name:
        return f'[aria-label="{name}"]'
    return f'[role="{role}"]'
