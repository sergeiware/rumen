from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from beads_curate.check import Config, adapter_name, source_urls, suggested_parents
from beads_curate.findings import (
    BLOCK_SCHEMA,
    EXACT_CONTENT_DUPLICATE,
    EXACT_URL_DUPLICATE,
    METADATA_KEY,
    MISSING_SECTIONS,
    NEAR_DUPLICATE,
    REVIEW_LABEL,
    SUGGESTED_PARENT,
    Finding,
    PrivacyError,
    Target,
    empty_block,
    needs_review,
    set_findings,
    validate_block,
)
from beads_curate.identity import IdentityPort
from beads_curate.inventory import (
    Inventory,
    Issue,
    Runner,
    bd_prefix,
    read_beads,
    store_environment,
)

SWEEP_SCHEMA = "curation-sweep/1"


class SweepError(RuntimeError):
    pass


@dataclass(frozen=True)
class Write:
    key: str
    block: dict[str, object] | None
    label: str | None
    findings: int

    def to_json(self) -> dict[str, object]:
        return {
            "key": self.key,
            "metadata": self.block is not None,
            "label": self.label,
            "findings": self.findings,
        }


@dataclass(frozen=True)
class SweepPlan:
    inventory: Inventory
    writes: tuple[Write, ...]

    def to_json(self, *, applied: bool) -> dict[str, object]:
        return {
            "schema": SWEEP_SCHEMA,
            "store": self.inventory.store,
            "issues_checked": sum(1 for issue in self.inventory.issues if issue.is_open),
            "applied": applied,
            "writes": [write.to_json() for write in self.writes],
        }


def plan_sweep(
    directory: Path,
    *,
    config: Config | None = None,
    identity: IdentityPort | None = None,
    store: str | None = None,
    executable: str = "bd",
    runner: Runner = subprocess.run,
) -> SweepPlan:
    config = config or Config()
    identity = identity or config.identity()
    inventory = read_beads(directory, store=store, executable=executable, runner=runner)
    if inventory.unavailable_reason is not None:
        raise SweepError(f"bd list: {inventory.unavailable_reason}")
    duplicates = _bd_json(directory, executable, runner, ["duplicates", "--json"])
    pairs = _bd_json(
        directory,
        executable,
        runner,
        [
            "find-duplicates",
            "--method",
            "mechanical",
            "--json",
            "--threshold",
            str(config.find_duplicates_threshold),
            "--limit",
            "0",
        ],
    )
    lint = _bd_json(directory, executable, runner, ["lint", "--json"])
    found = _findings(inventory, duplicates, pairs, lint, identity, config)
    writes = []
    for issue in inventory.issues:
        if not issue.is_open:
            continue
        write = _plan_issue(issue, found.get(issue.key, []), config)
        if write is not None:
            writes.append(write)
    return SweepPlan(inventory, tuple(writes))


def apply_sweep(
    plan: SweepPlan,
    directory: Path,
    *,
    executable: str = "bd",
    runner: Runner = subprocess.run,
) -> None:
    for write in plan.writes:
        command = [*bd_prefix(executable, directory), "update", write.key]
        if write.block is not None:
            command += ["--metadata", json.dumps({METADATA_KEY: write.block})]
        if write.label == "add":
            command += ["--add-label", REVIEW_LABEL]
        elif write.label == "remove":
            command += ["--remove-label", REVIEW_LABEL]
        try:
            runner(
                command,
                check=True,
                capture_output=True,
                text=True,
                cwd=directory,
                env=store_environment(),
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise SweepError(f"bd update {write.key} failed: {type(exc).__name__}") from exc


def _plan_issue(issue: Issue, findings: list[Finding], config: Config) -> Write | None:
    current = issue.metadata.get(METADATA_KEY)
    if current is not None and (
        not isinstance(current, Mapping) or current.get("schema") != BLOCK_SCHEMA
    ):
        raise SweepError(f"{issue.key} has a curation block with an unknown schema")
    block, changed = set_findings(current or empty_block(), findings)
    if changed:
        try:
            validate_block(block, deny_terms=config.deny_terms)
        except PrivacyError as exc:
            raise SweepError(f"{issue.key}: {exc}") from exc
    wants_label = needs_review(block)
    has_label = REVIEW_LABEL in issue.labels
    label = None if wants_label == has_label else ("add" if wants_label else "remove")
    if not changed and label is None:
        return None
    return Write(issue.key, block if changed else None, label, len(block["findings"]))


def _bd_json(directory: Path, executable: str, runner: Runner, args: Sequence[str]) -> object:
    name = f"bd {args[0]}"
    try:
        completed = runner(
            [*bd_prefix(executable, directory), *args],
            check=False,
            capture_output=True,
            text=True,
            cwd=directory,
            env=store_environment(),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise SweepError(f"{name} failed to run: {type(exc).__name__}") from exc
    if completed.returncode != 0:
        raise SweepError(f"{name} exited {completed.returncode}")
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise SweepError(f"{name} printed unparsable JSON") from exc
    if not isinstance(payload, Mapping):
        raise SweepError(f"{name} printed JSON that is not an object")
    return payload


def _findings(
    inventory: Inventory,
    duplicates: object,
    pairs: object,
    lint: object,
    identity: IdentityPort,
    config: Config,
) -> dict[str, list[Finding]]:
    store = inventory.store
    found: dict[str, list[Finding]] = {}

    def add(key: str, finding: Finding) -> None:
        found.setdefault(key, []).append(finding)

    groups = _rows(duplicates, "groups", "bd duplicates")
    content_pairs = set()
    for group in groups:
        members = [row.get("id") for row in _rows(group, "issues", "bd duplicates")]
        if not all(isinstance(key, str) for key in members):
            raise SweepError("bd duplicates printed a group member without an id")
        for left in members:
            for right in members:
                if left != right:
                    content_pairs.add((left, right))
                    add(
                        left,
                        Finding(EXACT_CONTENT_DUPLICATE, Target(store, right), 1.0, "same content"),
                    )

    try:
        keys: dict[str, set[str]] = {}
        for issue in inventory.issues:
            for url in source_urls(issue, config):
                key = identity.key(url)
                if key:
                    keys.setdefault(key, set()).add(issue.key)
    except Exception as exc:
        raise SweepError(
            f"identity adapter {adapter_name(identity)} failed: {type(exc).__name__}"
        ) from exc
    for members in keys.values():
        for left in sorted(members):
            for right in sorted(members - {left}):
                add(
                    left,
                    Finding(
                        EXACT_URL_DUPLICATE, Target(store, right), 1.0, "same canonical source URL"
                    ),
                )

    for pair in _rows(pairs, "pairs", "bd find-duplicates"):
        left, right, score = pair.get("issue_a_id"), pair.get("issue_b_id"), pair.get("similarity")
        if not (isinstance(left, str) and isinstance(right, str)) or not isinstance(
            score, int | float
        ):
            raise SweepError("bd find-duplicates printed a pair without ids or similarity")
        for one, other in ((left, right), (right, left)):
            if (one, other) not in content_pairs:
                add(
                    one,
                    Finding(
                        NEAR_DUPLICATE, Target(store, other), round(float(score), 3), "similarity"
                    ),
                )

    for result in _rows(lint, "results", "bd lint"):
        key, missing = result.get("id"), result.get("missing") or []
        if not isinstance(key, str) or not isinstance(missing, list):
            raise SweepError("bd lint printed a result without an id or missing list")
        names = [str(name).lstrip("#").strip() for name in missing]
        if names:
            add(key, Finding(MISSING_SECTIONS, None, None, "missing: " + ", ".join(names)))

    for issue in inventory.issues:
        if issue.is_open and issue.issue_type != "epic" and not issue.parent:
            for count, epic in suggested_parents(
                issue.title, issue.description, inventory.issues, config, exclude=issue.key
            ):
                add(
                    issue.key,
                    Finding(
                        SUGGESTED_PARENT, Target(store, epic.key), float(count), "anchor terms"
                    ),
                )
    return found


def _rows(payload: object, field: str, command: str) -> list[Mapping[str, object]]:
    if not isinstance(payload, Mapping):
        raise SweepError(f"{command} printed JSON that is not an object")
    rows = payload.get(field)
    if rows is None:
        return []
    if not isinstance(rows, list) or not all(isinstance(row, Mapping) for row in rows):
        raise SweepError(f"{command} printed a {field} field that is not a list of objects")
    return rows
