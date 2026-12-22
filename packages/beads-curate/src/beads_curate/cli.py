from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from beads_curate.check import (
    APPEND_TO_EXISTING,
    CREATE,
    REVIEW,
    UNAVAILABLE,
    CheckResult,
    Config,
    ProposedItem,
    check,
    load_config,
)
from beads_curate.inventory import Inventory, InventoryError, load_snapshot, read_beads
from beads_curate.sweep import SweepError, SweepPlan, apply_sweep, plan_sweep

EXIT_CODES = {CREATE: 0, APPEND_TO_EXISTING: 3, REVIEW: 4, UNAVAILABLE: 5}
EXIT_USAGE = 2
EXIT_SWEEP_FAILED = 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
    except (OSError, ValueError) as exc:
        _err(f"beads-curate: invalid config: {exc}")
        return EXIT_USAGE
    if args.command == "check":
        return _check(args, config)
    return _sweep(args, config)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="beads-curate", description="Deterministic curation checks for a Beads store."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    check_parser = commands.add_parser("check", help="check one proposed item before it is filed")
    check_parser.add_argument(
        "--item", required=True, help="JSON file with the proposed item, or - for stdin"
    )
    source = check_parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--beads-dir", type=Path, help="directory holding the target Beads store")
    source.add_argument("--inventory", type=Path, help="JSON inventory snapshot file")
    check_parser.add_argument("--store", help="store name used in finding targets")
    check_parser.add_argument("--json", action="store_true", help="print curation-check/1 JSON")
    check_parser.add_argument("--config", type=Path, help="TOML config file")
    check_parser.add_argument("--bd", default="bd", help="bd executable")

    sweep_parser = commands.add_parser("sweep", help="check every issue in a store")
    sweep_parser.add_argument("--beads-dir", type=Path, required=True)
    sweep_parser.add_argument("--store", help="store name used in finding targets")
    sweep_parser.add_argument("--apply", action="store_true", help="write findings and labels")
    sweep_parser.add_argument("--json", action="store_true", help="print curation-sweep/1 JSON")
    sweep_parser.add_argument("--config", type=Path, help="TOML config file")
    sweep_parser.add_argument("--bd", default="bd", help="bd executable")
    return parser


def _check(args: argparse.Namespace, config: Config) -> int:
    try:
        raw = sys.stdin.read() if args.item == "-" else Path(args.item).read_text()
        item = ProposedItem.from_json(json.loads(raw))
    except (OSError, ValueError) as exc:
        _err(f"beads-curate: invalid item: {exc}")
        return EXIT_USAGE
    if args.inventory is not None:
        try:
            inventory = load_snapshot(json.loads(args.inventory.read_text()))
        except (OSError, ValueError) as exc:
            inventory = Inventory.unavailable(args.store or "beads", _snapshot_reason(exc))
        if args.store:
            inventory = replace(inventory, store=args.store)
    else:
        inventory = read_beads(args.beads_dir, store=args.store, executable=args.bd)
    result = check(item, inventory, config=config)
    _out(json.dumps(result.to_json(), indent=2) if args.json else _check_text(result))
    return EXIT_CODES[result.verdict]


def _sweep(args: argparse.Namespace, config: Config) -> int:
    try:
        plan = plan_sweep(args.beads_dir, config=config, store=args.store, executable=args.bd)
    except SweepError as exc:
        _err(f"beads-curate sweep: {exc}; nothing written")
        return EXIT_SWEEP_FAILED
    if args.apply:
        try:
            apply_sweep(plan, args.beads_dir, executable=args.bd)
        except SweepError as exc:
            _err(f"beads-curate sweep: {exc}; stopped, rerun to finish")
            return EXIT_SWEEP_FAILED
    if args.json:
        _out(json.dumps(plan.to_json(applied=args.apply), indent=2))
    else:
        _out(_sweep_text(plan, applied=args.apply))
    return 0


def _check_text(result: CheckResult) -> str:
    lines = [f"verdict: {result.verdict}"]
    if result.reason:
        lines.append(f"reason: {result.reason}")
    if result.duplicate_of is not None:
        lines.append(f"duplicate of: {result.duplicate_of.key}")
    for finding in result.findings:
        target = "" if finding.target is None else f" {finding.target.key}"
        score = "" if finding.score is None else f" score={finding.score}"
        lines.append(f"  {finding.kind}{target}{score}: {finding.detail}")
    return "\n".join(lines)


def _sweep_text(plan: SweepPlan, *, applied: bool) -> str:
    verb = "wrote" if applied else "would write"
    open_count = sum(1 for issue in plan.inventory.issues if issue.is_open)
    lines = [f"store {plan.inventory.store}: {open_count} open issues checked"]
    if not plan.writes:
        lines.append("no changes")
    for write in plan.writes:
        parts = []
        if write.block is not None:
            parts.append(f"set {write.findings} findings")
        if write.label is not None:
            parts.append(f"{write.label} label curation:review")
        lines.append(f"  {verb} {write.key}: {', '.join(parts)}")
    if not applied and plan.writes:
        lines.append("dry run: rerun with --apply to write")
    return "\n".join(lines)


def _snapshot_reason(exc: BaseException) -> str:
    if isinstance(exc, InventoryError):
        return str(exc)
    if isinstance(exc, json.JSONDecodeError):
        return "inventory snapshot is not valid JSON"
    return f"inventory snapshot unreadable: {type(exc).__name__}"


def _out(text: str) -> None:
    sys.stdout.write(text + "\n")


def _err(text: str) -> None:
    sys.stderr.write(text + "\n")
