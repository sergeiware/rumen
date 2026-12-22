"""Optional web server for the rumen engine."""

from ipaddress import ip_address

from rumen import storage
from rumen.config import PipelineConfig, migration_target_identity
from rumen.db.migrate import prepare_runtime_store


class WebStartupError(Exception):
    """A web startup error safe to display on the CLI."""


def _is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def start_server(config: PipelineConfig, *, host: str, port: int) -> None:
    if not _is_loopback(host) and not config.web.auth_token:
        raise WebStartupError("web.auth_token is required for a non-loopback bind")

    try:
        import uvicorn

        from rumen.web.app import create_app
    except ModuleNotFoundError as exc:
        if exc.name not in {"fastapi", "jinja2", "uvicorn"}:
            raise
        raise WebStartupError("install rumen[web] to use `rumen web`") from None

    store = storage.open_store(config)
    target_identity = migration_target_identity(config.config_path) if config.config_path else None
    engine = prepare_runtime_store(store, backlog_target_identity=target_identity)
    app = create_app(engine, store=store, auth_token=config.web.auth_token, host=host, port=port)
    uvicorn.run(app, host=host, port=port)
