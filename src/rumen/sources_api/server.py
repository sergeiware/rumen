from __future__ import annotations

import asyncio
import logging
import os
import socket
import stat
import struct
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

from rumen.sources_api.identities import (
    IdentityFileError,
    load_identities,
    require_config_handles,
)
from rumen.sources_api.settings import (
    Settings,
    SettingsError,
    load_settings,
    settings_path,
    socket_path,
)

EXIT_INVALID = 3
INSTALL_HINT = "install rumen[sources-api] to use `rumen sources-api serve`"


class StartupError(Exception):
    def __init__(self, message: str, code: int) -> None:
        super().__init__(message)
        self.code = code


def _is_loopback(host: str) -> bool:
    from rumen.web import _is_loopback as web_is_loopback

    return web_is_loopback(host)


def prepare(settings_file: str | None) -> Settings:
    try:
        settings = load_settings(settings_path(settings_file))
    except SettingsError as exc:
        raise StartupError(str(exc), 1) from None
    try:
        identities = load_identities()
        config = os.environ.get("RUMEN_CONFIG")
        if config:
            require_config_handles(identities, config)
    except IdentityFileError as exc:
        raise StartupError(str(exc), EXIT_INVALID) from None
    return settings


def configure_logging() -> None:
    from rumen.sources_api.app import IdentityLogFilter

    handler = logging.StreamHandler(sys.stderr)
    handler.addFilter(IdentityLogFilter())
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(os.environ.get("RUMEN_LOG_LEVEL", "INFO"))
    logging.captureWarnings(True)
    log = logging.getLogger("rumen.sources_api")

    def _uncaught(kind, value, traceback) -> None:
        log.error("uncaught exception", exc_info=(kind, value, traceback))

    sys.excepthook = _uncaught
    threading.excepthook = lambda args: _uncaught(
        args.exc_type, args.exc_value or args.exc_type(), args.exc_traceback
    )


def _engine():
    from rumen.db.engine import get_engine

    try:
        return get_engine()
    except (RuntimeError, ValueError):
        raise StartupError("database: RUMEN_DB_DSN is unset or invalid", 1) from None


def _peer_uid(connection: socket.socket) -> int:
    ucred = struct.Struct("iII")
    _, uid, _ = ucred.unpack(
        connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, ucred.size)
    )
    return uid


@contextmanager
def _local_listener(path: Path) -> Iterator[socket.socket]:
    """Hold a private directory lock and recover the stale socket after an abrupt exit."""
    from fcntl import LOCK_EX, LOCK_NB, flock

    path.parent.mkdir(mode=0o700, exist_ok=True)
    directory = os.open(path.parent, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(directory)
        if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700:
            raise StartupError("--socket directory must be service-owned and mode 0700", 1)
        flock(directory, LOCK_EX | LOCK_NB)
        with suppress(FileNotFoundError):
            existing = path.lstat()
            if not stat.S_ISSOCK(existing.st_mode) or existing.st_uid != os.geteuid():
                raise StartupError("--socket path is occupied by an unexpected file", 1)
            with socket.socket(socket.AF_UNIX) as probe:
                probe.settimeout(0.25)
                try:
                    probe.connect(str(path))
                except ConnectionRefusedError:
                    path.unlink()
                else:
                    raise StartupError("--socket is already accepting connections", 1)
        with socket.socket(socket.AF_UNIX) as listener:
            listener.bind(str(path))
            published = path.lstat()
            try:
                path.chmod(0o600)
                yield listener
            finally:
                with suppress(FileNotFoundError):
                    if os.path.samestat(published, path.lstat()):
                        path.unlink()
    finally:
        os.close(directory)


def _run_with_socket(config, path: Path) -> None:
    from uvicorn import Server
    from uvicorn.protocols.http.h11_impl import H11Protocol

    from rumen.sources_api.app import LOCAL_PEER_SOCKET

    class LocalHTTPProtocol(H11Protocol):
        def connection_made(self, transport: asyncio.Transport) -> None:
            super().connection_made(transport)
            app = self.app
            connection = transport.get_extra_info("socket")
            self.ws_protocol_class = None

            async def local_request(scope, receive, send):
                scope[LOCAL_PEER_SOCKET] = connection
                await app(scope, receive, send)

            self.app = local_request

    class DualListenerServer(Server):
        @contextmanager
        def capture_signals(self):
            """Remove the Unix socket before Uvicorn re-raises the shutdown signal."""
            with super().capture_signals(), _local_listener(path) as listener:
                self.local_listener = listener
                yield

        async def startup(self, sockets=None) -> None:
            await super().startup(sockets=sockets)
            loop = asyncio.get_running_loop()
            local = await loop.create_unix_server(
                lambda: LocalHTTPProtocol(config, self.server_state, self.lifespan.state),
                sock=self.local_listener,
            )
            self.servers.append(local)

    try:
        DualListenerServer(config).run()
    except OSError as exc:
        raise StartupError(f"could not start --socket listener ({type(exc).__name__})", 1) from None


def _build_capture_service(settings: Settings):
    from sqlalchemy import create_engine

    from rumen.capture.service import BdTaskStoreAdapter, BeadsCurateAdapter, CaptureService

    capture_dsn = os.environ.get("RUMEN_CAPTURE_DB_DSN", "").strip()
    logins_file = settings.capture_allowed_logins_file
    beads_dir = settings.capture_beads_dir
    if not capture_dsn and logins_file is None and beads_dir is None:
        return None
    if not capture_dsn or logins_file is None or beads_dir is None:
        raise StartupError(
            "capture write route requires capture_allowed_logins_file, capture_beads_dir, "
            "and RUMEN_CAPTURE_DB_DSN",
            2,
        )
    read_dsn = os.environ.get("RUMEN_DB_DSN", "").strip()
    if read_dsn and capture_dsn == read_dsn:
        raise StartupError("RUMEN_CAPTURE_DB_DSN must differ from RUMEN_DB_DSN", 2)
    write_engine = create_engine(capture_dsn)
    return CaptureService(
        write_engine,
        curation=BeadsCurateAdapter(beads_dir),
        task_store=BdTaskStoreAdapter(beads_dir),
        expected_store=settings.capture_store_name,
    )


def serve(
    host: str,
    port: int,
    settings_file: str | None,
    local_socket: str | None = None,
    *,
    peer_uid: Callable[[socket.socket], int | None] = _peer_uid,
) -> int:
    if not _is_loopback(host):
        raise StartupError("--host must be a loopback address", 2)
    settings = prepare(settings_file)
    try:
        import uvicorn

        from rumen.sources_api.app import SourcesApp
    except ModuleNotFoundError:
        raise StartupError(INSTALL_HINT, 1) from None
    configure_logging()
    options = dict(
        host=host,
        port=port,
        access_log=False,
        log_config=None,
        server_header=False,
        lifespan="on",
    )
    capture_service = _build_capture_service(settings)
    if local_socket is None:
        uvicorn.run(SourcesApp(_engine(), settings, capture_service=capture_service), **options)
    else:
        if not hasattr(socket, "SO_PEERCRED"):
            raise StartupError("--socket requires Linux SO_PEERCRED", 1)

        def local_admission(connection: socket.socket | None) -> bool:
            if connection is None:
                return False
            try:
                return peer_uid(connection) == os.geteuid()
            except (OSError, struct.error):
                return False

        try:
            path = socket_path(local_socket)
        except SettingsError as exc:
            raise StartupError(str(exc), 1) from None
        app = SourcesApp(
            _engine(),
            settings,
            local_admission=local_admission,
            capture_service=capture_service,
        )
        _run_with_socket(uvicorn.Config(app, **options), path)
    return 0


async def _scan(app, settings: Settings) -> None:
    import httpx2
    from mcp.client import Client
    from mcp.client.streamable_http import streamable_http_client

    transport = httpx2.ASGITransport(app=app)
    async with app.api.router.lifespan_context(app.api):
        async with httpx2.AsyncClient(transport=transport, base_url="http://127.0.0.1") as http:
            await http.get("/healthz")
            await http.get("/v1/sources")
            await http.get("/v1/digests/latest")
            params: dict[str, str] = {"limit": str(settings.page_limit_max)}
            first_id = None
            while True:
                response = await http.get("/v1/items", params=params)
                if response.status_code != 200:
                    break
                page = response.json()
                if first_id is None and page.get("items"):
                    first_id = page["items"][0]["id"]
                if not page.get("next_cursor"):
                    break
                params["cursor"] = page["next_cursor"]
            if first_id is not None:
                await http.get(f"/v1/items/{first_id}")
            async with Client(
                streamable_http_client("http://127.0.0.1/mcp", http_client=http)
            ) as client:
                await client.list_tools()
                await client.call_tool("search_items", {"limit": settings.page_limit_max})
                await client.call_tool("get_item", {"id": first_id or 1})
                await client.call_tool("list_sources", {})
                await client.call_tool("get_digest", {})


def leak_scan(settings_file: str | None) -> int:
    settings = prepare(settings_file)
    try:
        from rumen.sources_api.app import SourcesApp
        from rumen.sources_api.reads import ScanStats
    except ModuleNotFoundError:
        raise StartupError(INSTALL_HINT, 1) from None
    configure_logging()
    logging.getLogger().setLevel(logging.WARNING)
    stats = ScanStats()
    app = SourcesApp(_engine(), settings, stats=stats, admit_all=True)
    failed = False
    try:
        asyncio.run(_scan(app, settings))
    except Exception:
        failed = True
        logging.getLogger("rumen.sources_api").exception("leak_scan_failed")
    sys.stdout.write(
        f"records scanned: {stats.scanned}\n"
        f"records served: {stats.served}\n"
        f"records withheld: {stats.withheld}\n"
        f"egress blocks: {app.blocks}\n"
    )
    return 1 if app.blocks or failed else 0
