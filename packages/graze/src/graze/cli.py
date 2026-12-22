"""Command-line interface for graze."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from graze.actions.chrome_bookmarks import NativeMessagingHost, SqliteBookmarkQueue
from graze.config import GrazeConfig, load_config
from graze.engine import EXIT_CONFIG, EXIT_ERROR, EXIT_OK, EXIT_TRANSIENT, CrawlEngine
from graze.plugin_emit import SUPPORTED_SURFACES, build_plugins
from graze.store import (
    SqliteStorageBackend,
    StorageError,
    StorageUnavailableError,
    migrate_storage,
    open_storage_backend,
)

DEFAULT_CONFIG_PATH = Path("~/.config/graze/config.local.toml")


def _default_plugin_root() -> Path:
    return Path(__file__).resolve().parents[2] / "plugin"


def _load_effective_config(config_path: str | None) -> GrazeConfig:
    if config_path:
        return load_config(config_path)
    expanded = DEFAULT_CONFIG_PATH.expanduser()
    if expanded.exists():
        return load_config(expanded)
    return GrazeConfig()


def _emit_output(payload: dict[str, Any], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True, default=str))
        return
    for key, value in payload.items():
        if isinstance(value, (dict, list)):
            print(f"{key}: {json.dumps(value, default=str)}")
        else:
            print(f"{key}: {value}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="graze",
        description="Modular, template-config-driven social and web explorer.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run a bounded exploration cycle.")
    run_p.add_argument("--config", default=None, help="Path to graze TOML config.")
    run_p.add_argument("--dry-run", dest="dry_run", action="store_true", default=None)
    run_p.add_argument("--live", dest="dry_run", action="store_false")
    run_p.add_argument("--source", action="append", dest="sources", default=None)
    run_p.add_argument("--topic", action="append", dest="topics", default=None)
    run_p.add_argument("--max-items", type=int, default=None)
    run_p.add_argument("--digest", action="store_true", default=False)
    run_p.add_argument("--json", action="store_true", default=False)

    exp_p = sub.add_parser("explore", help="Run a targeted topic exploration.")
    exp_p.add_argument("--config", default=None)
    exp_p.add_argument("--topic", action="append", dest="topics", required=True)
    exp_p.add_argument("--source", action="append", dest="sources", default=None)
    exp_p.add_argument("--max-items", type=int, default=25)
    exp_p.add_argument("--json", action="store_true", default=False)

    dig_p = sub.add_parser("digest", help="Compile email, Substack, and bookmark digests.")
    dig_p.add_argument("--config", default=None)
    dig_p.add_argument("--limit", type=int, default=50)
    dig_p.add_argument("--json", action="store_true", default=False)

    stat_p = sub.add_parser("status", help="Show latest run, item counts, and circuit states.")
    stat_p.add_argument("--config", default=None)
    stat_p.add_argument("--json", action="store_true", default=False)

    doc_p = sub.add_parser("doctor", help="Run self-diagnostics and return ops exit codes.")
    doc_p.add_argument("--config", default=None)
    doc_p.add_argument("--json", action="store_true", default=False)

    plug_p = sub.add_parser("plugin", help="Build or install multi-surface plugin packages.")
    plug_sub = plug_p.add_subparsers(dest="plugin_command", required=True)

    pb_p = plug_sub.add_parser("build", help="Emit plugin bundles from forge.toml.")
    pb_p.add_argument("--forge", default=None)
    pb_p.add_argument("--out", default="dist/plugins")
    pb_p.add_argument("--surface", action="append", dest="surfaces", default=None)
    pb_p.add_argument("--json", action="store_true", default=False)

    pi_p = plug_sub.add_parser("install", help="Install graze skills into local CLI surfaces.")
    pi_p.add_argument("--forge", default=None)
    pi_p.add_argument("--surface", action="append", dest="surfaces", default=None)
    pi_p.add_argument("--json", action="store_true", default=False)

    host_p = sub.add_parser("chrome-host", help="Run the Chrome MV3 Native Messaging stdio host.")
    host_p.add_argument("--config", default=None)
    host_p.add_argument("--db", default=None)

    stor_p = sub.add_parser("storage", help="Inspect, migrate, or replay storage backends.")
    stor_sub = stor_p.add_subparsers(dest="storage_command", required=True)

    ss_p = stor_sub.add_parser("status", help="Show active storage backend and replay queue state.")
    ss_p.add_argument("--config", default=None)
    ss_p.add_argument("--json", action="store_true", default=False)

    sm_p = stor_sub.add_parser(
        "migrate", help="Migrate rows from a SQLite store into the configured primary backend."
    )
    sm_p.add_argument("--config", default=None)
    sm_p.add_argument("--from-sqlite", default=None, dest="from_sqlite")
    sm_p.add_argument("--json", action="store_true", default=False)

    sr_p = stor_sub.add_parser(
        "replay", help="Replay queued SQLite fallback writes into the primary backend."
    )
    sr_p.add_argument("--config", default=None)
    sr_p.add_argument("--limit", type=int, default=1000)
    sr_p.add_argument("--json", action="store_true", default=False)

    return parser


def _install_surfaces(plugin_root: Path, surfaces: tuple[str, ...]) -> dict[str, str]:
    installed: dict[str, str] = {}
    targets = {
        "claude-code": Path("~/.claude/plugins/graze").expanduser(),
        "codex": Path("~/.codex/plugins/graze").expanduser(),
        "gemini": Path("~/.gemini/config/plugins/graze").expanduser(),
    }
    for surface in surfaces:
        dest = targets.get(surface)
        if dest is None:
            continue
        artifacts = build_plugins(plugin_root, dest, surfaces=(surface,))
        if artifacts:
            installed[surface] = str(artifacts[0].output_dir)
    return installed


async def _run_async(args: argparse.Namespace) -> int:
    if args.command == "plugin":
        if args.forge:
            forge_arg = Path(args.forge).expanduser()
            plugin_root = forge_arg.parent if forge_arg.is_file() else forge_arg
        else:
            plugin_root = _default_plugin_root()
        surfaces = tuple(args.surfaces) if args.surfaces else SUPPORTED_SURFACES
        if args.plugin_command == "build":
            artifacts = build_plugins(
                plugin_root,
                Path(args.out).expanduser(),
                surfaces=surfaces,
            )
            payload = {art.surface: str(art.output_dir) for art in artifacts}
            _emit_output(payload, as_json=args.json)
            return EXIT_OK
        installed = _install_surfaces(plugin_root, surfaces)
        _emit_output(installed, as_json=args.json)
        return EXIT_OK

    try:
        config = _load_effective_config(args.config)
    except Exception as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return EXIT_CONFIG

    if args.command == "chrome-host":
        if args.db:
            queue_db = Path(args.db).expanduser()
        else:
            export_path = GrazeConfig.resolve_path(config.actions.chrome_export_path)
            queue_db = export_path.parent / "chrome_bookmarks_queue.db"
        host = NativeMessagingHost(SqliteBookmarkQueue(queue_db))
        host.serve_forever()
        return EXIT_OK

    if args.command == "storage":
        try:
            with open_storage_backend(config) as backend:
                if args.storage_command == "status":
                    _emit_output(backend.storage_status().to_dict(), as_json=args.json)
                    return EXIT_OK
                if args.storage_command == "replay":
                    summary = backend.replay_pending(limit=args.limit)
                    payload = {
                        "storage": backend.storage_status().to_dict(),
                        "replay": summary.to_dict(),
                    }
                    _emit_output(payload, as_json=args.json)
                    return EXIT_OK if summary.failed == 0 else EXIT_TRANSIENT
                if args.storage_command == "migrate":
                    if backend.primary is None:
                        _emit_output(
                            {
                                "error": "primary storage backend is not active",
                                "storage": backend.storage_status().to_dict(),
                            },
                            as_json=args.json,
                        )
                        return EXIT_TRANSIENT
                    source_raw = (
                        args.from_sqlite or config.storage.sqlite.path or config.run.db_path
                    )
                    source_path = GrazeConfig.resolve_path(source_raw)
                    if not source_path.exists():
                        _emit_output(
                            {"error": f"source SQLite file not found: {source_path}"},
                            as_json=args.json,
                        )
                        return EXIT_CONFIG
                    with SqliteStorageBackend(source_path) as source_store:
                        migrated = migrate_storage(source_store, backend.primary)
                    payload = {
                        "source_sqlite": str(source_path),
                        "target_backend": backend.primary.backend_name,
                        "migrated": migrated.to_dict(),
                    }
                    _emit_output(payload, as_json=args.json)
                    return EXIT_OK
        except StorageUnavailableError as exc:
            print(f"storage unavailable: {exc}", file=sys.stderr)
            return EXIT_TRANSIENT
        except StorageError as exc:
            print(f"storage error: {exc}", file=sys.stderr)
            return EXIT_CONFIG

    try:
        engine = CrawlEngine(config)
    except StorageUnavailableError as exc:
        print(f"storage unavailable: {exc}", file=sys.stderr)
        return EXIT_TRANSIENT
    except StorageError as exc:
        print(f"storage error: {exc}", file=sys.stderr)
        return EXIT_CONFIG

    with engine:
        if args.command == "doctor":
            code, report = engine.doctor()
            _emit_output(report, as_json=args.json)
            return code

        if args.command == "status":
            _emit_output(engine.status(), as_json=args.json)
            return EXIT_OK

        if args.command == "digest":
            outputs = await engine.compile_digests(limit=args.limit)
            _emit_output(outputs, as_json=args.json)
            return EXIT_OK

        if args.command == "explore":
            run = await engine.run(
                dry_run=True,
                sources=args.sources,
                topics=args.topics,
                max_items=args.max_items,
            )
            _emit_output(run.model_dump(mode="json"), as_json=args.json)
            return EXIT_OK if run.status == "completed" else EXIT_TRANSIENT

        if args.command == "run":
            run = await engine.run(
                dry_run=args.dry_run,
                sources=args.sources,
                topics=args.topics,
                max_items=args.max_items,
            )
            payload: dict[str, Any] = {"run": run.model_dump(mode="json")}
            if args.digest:
                payload["digests"] = await engine.compile_digests(run=run)
            _emit_output(payload, as_json=args.json)
            if run.status == "completed":
                return EXIT_OK
            if run.status == "halted":
                return EXIT_TRANSIENT
            return EXIT_ERROR

    return EXIT_ERROR


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning standard ops exit codes."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    return asyncio.run(_run_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
