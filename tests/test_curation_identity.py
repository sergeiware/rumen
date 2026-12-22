from __future__ import annotations

import tomllib
from datetime import UTC, datetime
from pathlib import Path

import pytest
from beads_curate import (
    APPEND_TO_EXISTING,
    CREATE,
    DefaultIdentity,
    IdentityPort,
    Inventory,
    Issue,
    ProposedItem,
    check,
)

from rumen.curation_identity import RumenIdentity
from rumen.grouping.canonicalize import canonicalize_url

ROOT = Path(__file__).resolve().parents[1]
NOW = datetime(2026, 12, 14, 12, 0, tzinfo=UTC)

URL_PAIRS = [
    ("http://example.com/a", "https://example.com/a"),
    ("https://www.example.com/a", "https://example.com/a"),
    ("https://example.com/a/", "https://example.com/a"),
    ("https://example.com/a?utm_source=feed", "https://example.com/a"),
    ("https://example.com/a?ref=home&id=3", "https://example.com/a?id=3"),
    ("https://m.example.com/news/story", "https://example.com/news/story"),
    ("https://amp.example.com/news/story", "https://example.com/news/story"),
    ("https://example.com/news/amp/story", "https://example.com/news/story"),
    ("https://example.com/docs/index.html", "https://example.com/docs/"),
    ("https://example.com:443/a", "https://example.com/a"),
    ("https://example.com:8443/a", "https://example.com/a"),
    ("https://example.com/a#section", "https://example.com/a"),
    ("https://example.com/a?id=3", "https://example.com/a?id=4"),
    ("https://example.com/a", "https://example.com/b"),
    ("https://example.com/a", "https://example.org/a"),
    ("https://news.example.com/a", "https://example.com/a"),
]
X_STATUS_PAIRS = [
    (
        "https://x.com/someone/status/1790000000000000000",
        "https://twitter.com/someone/status/1790000000000000000",
    ),
    (
        "https://twitter.com/someone/status/1790000000000000000?s=20",
        "https://x.com/someone/status/1790000000000000000",
    ),
    (
        "https://mobile.twitter.com/someone/status/1790000000000000000",
        "https://www.x.com/someone/status/1790000000000000000/",
    ),
]


@pytest.mark.parametrize(("left", "right"), URL_PAIRS)
def test_given_a_url_pair_when_keyed_by_the_adapter_then_it_agrees_with_rumen(left, right):
    adapter = RumenIdentity()

    rumen_same = canonicalize_url(left) == canonicalize_url(right)

    assert (adapter.key(left) == adapter.key(right)) is rumen_same


def test_given_the_shared_fixture_when_read_then_it_holds_both_outcomes():
    outcomes = {canonicalize_url(left) == canonicalize_url(right) for left, right in URL_PAIRS}

    assert outcomes == {True, False}


@pytest.mark.parametrize(("left", "right"), X_STATUS_PAIRS)
def test_given_an_x_and_a_twitter_status_url_when_keyed_then_they_share_one_key(left, right):
    adapter = RumenIdentity()

    assert adapter.key(left) == adapter.key(right)
    assert adapter.key(left) != adapter.key("https://x.com/someone/status/1790000000000000001")


def test_given_rumen_grouping_when_x_and_twitter_are_canonicalized_then_it_does_not_fold_them():
    left, right = X_STATUS_PAIRS[0]

    assert canonicalize_url(left) != canonicalize_url(right)


@pytest.mark.parametrize("value", ["not a url", "ftp://example.com/a"])
def test_given_a_value_that_is_not_a_web_url_when_keyed_then_it_has_no_key(value):
    assert RumenIdentity().key(value) is None


def test_given_the_adapter_when_checked_against_the_port_then_it_satisfies_it():
    assert isinstance(RumenIdentity(), IdentityPort)


def inventory_with(source_url: str) -> Inventory:
    issue = Issue(
        key="PRB-1", title="Saved story", status="open", metadata={"source_url": source_url}
    )
    return Inventory(store="PRB", issues=(issue,), checked_at=NOW, complete=True)


def test_given_the_adapter_when_a_rumen_equivalent_url_is_checked_then_append():
    item = ProposedItem(title="Fresh headline", urls=("https://m.example.com/news/amp/story",))
    inventory = inventory_with("https://example.com/news/story")

    with_adapter = check(item, inventory, identity=RumenIdentity(), now=NOW)
    with_default = check(item, inventory, identity=DefaultIdentity(), now=NOW)

    assert with_adapter.verdict == APPEND_TO_EXISTING
    assert with_adapter.duplicate_of.key == "PRB-1"
    assert with_default.verdict == CREATE


def test_given_the_adapter_when_an_x_status_is_checked_against_a_twitter_one_then_append():
    left, right = X_STATUS_PAIRS[0]

    result = check(
        ProposedItem(title="A post", urls=(left,)),
        inventory_with(right),
        identity=RumenIdentity(),
        now=NOW,
    )

    assert result.verdict == APPEND_TO_EXISTING


def test_given_the_repo_gate_when_configured_then_it_collects_the_curation_package():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())

    options = pyproject["tool"]["pytest"]["ini_options"]
    assert "packages/beads-curate/tests" in options["testpaths"]
    assert "packages/beads-curate/src" in options["pythonpath"]
    assert "packages/beads-curate" in pyproject["tool"]["uv"]["workspace"]["members"]
    gate = (ROOT / "packages/beads-curate/tests/test_gate.py").read_text()
    assert "test_given_the_package_when_ruff_runs_then_it_is_clean" in gate
