"""Source types that another package adds through the public entry point group."""

import json
from importlib.metadata import EntryPoint

import pytest

from rumen import config


class _Shelf:
    def __init__(self, label):
        self.label = label

    def source_name(self):
        return f"shelf:{self.label}"

    def fetch_new(self, since):
        return []


def build_shelf(spec):
    return _Shelf(spec["label"])


@pytest.fixture
def plugged_in(monkeypatch):
    offered = EntryPoint("shelf", f"{__name__}:build_shelf", config.SOURCE_ADAPTER_GROUP)

    def entry_points(*, group, name):
        return [offered] if (group, name) == (offered.group, offered.name) else []

    monkeypatch.setattr(config, "entry_points", entry_points)


def _load(tmp_path, source):
    path = tmp_path / "rumen.json"
    path.write_text(
        json.dumps({"classifier_escalation_alarm_threshold": 0.25, "sources": [source]})
    )
    return config.load_config(path).adapters


def test_given_a_package_that_offers_a_source_type_when_configured_then_its_adapter_is_used(
    tmp_path, plugged_in
):
    (adapter,) = _load(tmp_path, {"type": "shelf", "label": "books"})

    assert adapter.source_name() == "shelf:books"


def test_given_a_type_nobody_offers_when_configured_then_it_is_refused(tmp_path, plugged_in):
    with pytest.raises(ValueError, match="unknown source type: 'drawer'"):
        _load(tmp_path, {"type": "drawer"})
