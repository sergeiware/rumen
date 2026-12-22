from __future__ import annotations

import pytest

from rumen.sources_api.reads import is_x_derived


@pytest.mark.parametrize("source", ["likes:personal", "bookmarks", "bookmarks:work"])
def test_given_x_derived_source_when_checked_then_substrate_projection_must_exclude_it(
    source: str,
) -> None:
    assert is_x_derived(source) is True


@pytest.mark.parametrize("source", ["rss:example", "reddit:news", "bookmarks:", "likes:other"])
def test_given_other_source_when_checked_then_it_is_not_x_derived(source: str) -> None:
    assert is_x_derived(source) is False
