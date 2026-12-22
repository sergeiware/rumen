from __future__ import annotations

import os


def test_given_session_start_when_conftest_loaded_then_live_db_variables_are_absent_at_session_scope(
    tmp_path_factory,
) -> None:
    assert "RUMEN_DB_SCHEMA" not in os.environ
    assert not os.environ.get("RUMEN_DB_DSN", "").startswith("postgres")
