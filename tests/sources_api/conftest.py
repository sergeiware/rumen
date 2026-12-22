from __future__ import annotations

from pathlib import Path

import pytest

from tests.sources_api.support import Seed


@pytest.fixture
def home(tmp_path: Path) -> Path:
    path = tmp_path / "home"
    path.mkdir()
    return path


@pytest.fixture
def seed() -> Seed:
    return Seed()
