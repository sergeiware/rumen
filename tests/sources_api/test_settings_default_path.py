from __future__ import annotations

from pathlib import Path

import pytest

from rumen.sources_api import settings


def test_given_no_override_when_cwd_is_elsewhere_then_default_is_the_checkout_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(settings.SETTINGS_ENV, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    path = settings.settings_path()

    checkout = Path(settings.__file__).resolve().parents[3] / settings.DEFAULT_SETTINGS
    expected = checkout if checkout.is_file() else Path(settings.DEFAULT_SETTINGS)
    assert path == expected
    assert path.name == "sources_api.toml"


def test_given_env_override_when_resolving_then_the_override_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(settings.SETTINGS_ENV, str(tmp_path / "x.toml"))

    assert settings.settings_path() == tmp_path / "x.toml"


@pytest.mark.parametrize("use_xdg", [True, False], ids=["xdg", "home-fallback"])
def test_given_private_config_when_resolving_then_it_wins_over_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_xdg: bool
) -> None:
    monkeypatch.delenv(settings.SETTINGS_ENV, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    config_home = tmp_path / ("xdg" if use_xdg else ".config")
    if use_xdg:
        monkeypatch.setenv("XDG_CONFIG_HOME", str(config_home))
    private = config_home / "rumen" / "sources_api.toml"
    private.parent.mkdir(parents=True)
    private.touch()

    assert settings.settings_path() == private
