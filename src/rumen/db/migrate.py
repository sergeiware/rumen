"""Programmatic Alembic runner (design T-01).

Lets the engine, jobs, and tests apply migrations against a live connection
without shelling out to the ``alembic`` CLI. Dialect-agnostic — the injected
connection carries the dialect.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from alembic import command
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.engine import Engine

if TYPE_CHECKING:
    from rumen.storage import CurationStore

_MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"
EXTRA_LOCATIONS_ENV = "RUMEN_MIGRATION_LOCATIONS"


def extra_version_locations() -> list[str]:
    raw = os.environ.get(EXTRA_LOCATIONS_ENV, "")
    return [part for part in raw.split(os.pathsep) if part.strip()]


def _config(connection, *, backlog_target_identity: str | None = None) -> Config:
    cfg = Config()
    cfg.set_main_option("script_location", str(_MIGRATIONS_DIR))
    extras = extra_version_locations()
    if extras:
        cfg.set_main_option("path_separator", "os")
        cfg.set_main_option(
            "version_locations",
            os.pathsep.join([str(_MIGRATIONS_DIR / "versions"), *extras]),
        )
    cfg.attributes["connection"] = connection
    if backlog_target_identity is not None:
        cfg.attributes["backlog_target_identity"] = backlog_target_identity
    return cfg


def upgrade_to_head(engine: Engine, *, backlog_target_identity: str | None = None) -> None:
    """Apply all migrations up to every head, including extra version locations.

    Migrations own their transaction boundaries so a data backfill can make durable
    progress batch-by-batch (D-14) instead of being trapped in this helper's outer
    transaction.
    """
    with engine.connect() as connection:
        command.upgrade(
            _config(connection, backlog_target_identity=backlog_target_identity), "heads"
        )
    if backlog_target_identity:
        with engine.begin() as connection:
            connection.execute(
                text(
                    "UPDATE backlog_candidates "
                    "SET target_identity = :target_identity "
                    "WHERE target_identity IS NULL"
                ),
                {"target_identity": backlog_target_identity},
            )


def downgrade_to_base(engine: Engine) -> None:
    """Revert all migrations back to the empty schema."""
    with engine.begin() as connection:
        command.downgrade(_config(connection), "base")


def prepare_runtime_store(
    store: CurationStore, *, backlog_target_identity: str | None = None
) -> Engine | None:
    from rumen.storage import SqlAlchemyCurationStore

    if isinstance(store, SqlAlchemyCurationStore):
        engine = store.engine
        upgrade_to_head(engine, backlog_target_identity=backlog_target_identity)
        return engine
    return None
