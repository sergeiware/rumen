from __future__ import annotations

from pathlib import Path

import pytest
from alembic import command
from alembic.script import ScriptDirectory
from alembic.util import CommandError
from sqlalchemy import inspect, text

from rumen.db.migrate import EXTRA_LOCATIONS_ENV, _config, upgrade_to_head

_PRIVATE_REVISION = """
from alembic import op
import sqlalchemy as sa

revision = "private_0001"
down_revision = None
branch_labels = ("private",)
depends_on = None


def upgrade() -> None:
    op.create_table("private_probe", sa.Column("id", sa.Integer, primary_key=True))


def downgrade() -> None:
    op.drop_table("private_probe")
"""


def _private_dir(tmp_path: Path) -> Path:
    versions = tmp_path / "private_versions"
    versions.mkdir()
    (versions / "private_0001_probe.py").write_text(_PRIVATE_REVISION)
    return versions


def test_given_no_extra_locations_when_upgraded_then_only_generic_chain_applies(
    sqlite_engine, monkeypatch
) -> None:
    monkeypatch.delenv(EXTRA_LOCATIONS_ENV, raising=False)
    upgrade_to_head(sqlite_engine)
    assert "private_probe" not in inspect(sqlite_engine).get_table_names()


def test_given_extra_location_when_upgraded_then_private_branch_applies_beside_generic(
    sqlite_engine, tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv(EXTRA_LOCATIONS_ENV, str(_private_dir(tmp_path)))
    upgrade_to_head(sqlite_engine)
    tables = inspect(sqlite_engine).get_table_names()
    assert "private_probe" in tables
    assert "backlog_candidates" in tables


def test_given_extra_location_when_heads_listed_then_generic_and_private_heads_both_present(
    sqlite_engine, tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv(EXTRA_LOCATIONS_ENV, str(_private_dir(tmp_path)))
    with sqlite_engine.connect() as connection:
        heads = ScriptDirectory.from_config(_config(connection)).get_heads()
    assert "private_0001" in heads
    assert len(heads) == 2


def test_given_extra_location_when_private_branch_downgraded_then_generic_tables_stay(
    sqlite_engine, tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv(EXTRA_LOCATIONS_ENV, str(_private_dir(tmp_path)))
    upgrade_to_head(sqlite_engine)
    with sqlite_engine.connect() as connection:
        command.downgrade(_config(connection), "private@base")
    tables = inspect(sqlite_engine).get_table_names()
    assert "private_probe" not in tables
    assert "backlog_candidates" in tables


def test_given_database_at_private_revision_when_extra_location_missing_then_upgrade_refuses_by_name(
    sqlite_engine, tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv(EXTRA_LOCATIONS_ENV, str(_private_dir(tmp_path)))
    upgrade_to_head(sqlite_engine)
    monkeypatch.delenv(EXTRA_LOCATIONS_ENV)
    with pytest.raises(CommandError, match="private_0001"):
        upgrade_to_head(sqlite_engine)
    with sqlite_engine.connect() as connection:
        versions = {
            row[0] for row in connection.execute(text("SELECT version_num FROM alembic_version"))
        }
    assert "private_0001" in versions
