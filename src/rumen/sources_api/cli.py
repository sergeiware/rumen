from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from rumen.sources_api.identities import (
    IdentityFileError,
    IdentityFileExistsError,
    identity_file_path,
    init_identity_file,
    load_identities,
    require_config_handles,
)
from rumen.sources_api.settings import SettingsError, load_settings, search_endpoint, settings_path

EXIT_INVALID = 3
SEARCH_USAGE = "invalid search arguments. Run rumen sources-api search --help."
SEARCH_UNAVAILABLE = "Sources API unavailable. Check the configured socket or HTTPS endpoint."


class _SourceCommandParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        if self.get_default("_search_mode"):
            self.exit(2, f"error: {SEARCH_USAGE}\n")
        super().error(message)


def add_parser(sub: argparse._SubParsersAction) -> None:
    api = sub.add_parser("sources-api", help="read-only sources API").add_subparsers(
        dest="sources_api_command", required=True, parser_class=_SourceCommandParser
    )
    identities = api.add_parser(
        "identities", help="manage the protected-identity file"
    ).add_subparsers(dest="identities_command", required=True)
    identities.add_parser("check", help="validate the protected-identity file; prints counts only")
    init = identities.add_parser(
        "init", help="create the protected-identity file from a pipeline config"
    )
    init.add_argument("--from-config", required=True)
    serve = api.add_parser("serve", help="serve the read-only sources API on a loopback port")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--settings")
    serve.add_argument(
        "--socket",
        nargs="?",
        const="",
        metavar="PATH",
        help="also listen on a local Unix socket (default path: $XDG_RUNTIME_DIR/rumen/sources-api.sock)",
    )
    scan = api.add_parser(
        "leak-scan", help="call every route and tool in process; prints counts only"
    )
    scan.add_argument("--settings")
    search = api.add_parser("search", help="search saved items and print one JSON page")
    search.set_defaults(_search_mode=True)
    search.add_argument("--q", help="text to match in titles and content")
    search.add_argument("--source", help="source label")
    search.add_argument("--since", help="inclusive start date or time (ISO-8601)")
    search.add_argument("--until", help="inclusive end date or time (ISO-8601)")
    search.add_argument("--limit", help="maximum items per page")
    search.add_argument("--cursor", help="next_cursor from a previous page")
    endpoint = search.add_mutually_exclusive_group()
    endpoint.add_argument("--socket", metavar="PATH", help="absolute Sources API Unix socket path")
    endpoint.add_argument("--base-url", metavar="URL", help="private Sources API HTTPS base URL")
    search.add_argument(
        "--settings",
        help="managed settings file for search_socket or search_base_url",
    )
    mcp_p = api.add_parser(
        "search-mcp", help="run the read-only stdio MCP search action (one tool: search)"
    )
    mcp_endpoint = mcp_p.add_mutually_exclusive_group()
    mcp_endpoint.add_argument("--socket", metavar="PATH")
    mcp_endpoint.add_argument("--base-url", metavar="URL")
    mcp_p.add_argument("--settings")


def _error(message: str, code: int) -> int:
    sys.stderr.write(f"error: {message}\n")
    return code


def parse_args(parser: argparse.ArgumentParser, argv: list[str] | None) -> argparse.Namespace:
    args, extras = parser.parse_known_args(argv)
    if extras:
        if getattr(args, "_search_mode", False):
            parser.exit(2, f"error: {SEARCH_USAGE}\n")
        return parser.parse_args(argv)
    return args


def _search(args: argparse.Namespace) -> int:
    from rumen.mcp_tools import search_items

    try:
        from rumen.sources_api.contract import ApiError
    except ModuleNotFoundError:
        return _error("install rumen[sources-api] to use this command.", 1)

    try:
        base_url = args.base_url
        local_socket = Path(args.socket) if args.socket is not None else None
        if base_url is None and local_socket is None:
            base_url, local_socket = search_endpoint(load_settings(settings_path(args.settings)))
        page = search_items(
            base_url=base_url,
            socket_path=local_socket,
            q=args.q,
            source=args.source,
            since=args.since,
            until=args.until,
            limit=args.limit,
            cursor=args.cursor,
        )
    except ModuleNotFoundError:
        return _error("install rumen[sources-api] to use this command.", 1)
    except SettingsError:
        return _error(SEARCH_UNAVAILABLE, 1)
    except ApiError as exc:
        if exc.code == "bad_request":
            return _error(SEARCH_USAGE, 2)
        if exc.code == "forbidden":
            return _error("Sources API access refused. Use an admitted host or service account.", 1)
        return _error(SEARCH_UNAVAILABLE, 1)
    sys.stdout.write(json.dumps(page) + "\n")
    return 0


def _check() -> int:
    try:
        identities = load_identities()
        config = os.environ.get("RUMEN_CONFIG")
        if config:
            require_config_handles(identities, config)
    except IdentityFileError as exc:
        return _error(str(exc), EXIT_INVALID)
    sys.stdout.write("".join(f"{kind}: {count}\n" for kind, count in identities.counts().items()))
    return 0


def _init(config_path: str) -> int:
    try:
        written = init_identity_file(identity_file_path(), config_path)
    except IdentityFileExistsError as exc:
        return _error(str(exc), 1)
    except IdentityFileError as exc:
        return _error(str(exc), EXIT_INVALID)
    sys.stdout.write(f"wrote {written} handle{'' if written == 1 else 's'}\n")
    return 0


def _serve_or_scan(args: argparse.Namespace) -> int:
    from rumen.sources_api.server import StartupError, leak_scan, serve

    try:
        if args.sources_api_command == "serve":
            return serve(args.host, args.port, args.settings, args.socket)
        return leak_scan(args.settings)
    except StartupError as exc:
        return _error(str(exc), exc.code)


def run(args: argparse.Namespace) -> int:
    if args.sources_api_command == "search":
        return _search(args)
    if args.sources_api_command == "search-mcp":
        from rumen.sources_api.stdio_search import serve

        return serve(args)
    if args.sources_api_command == "identities":
        if args.identities_command == "check":
            return _check()
        return _init(args.from_config)
    return _serve_or_scan(args)
