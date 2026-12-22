from __future__ import annotations

import pytest

from beads_curate.identity import DefaultIdentity, IdentityPort

SAME = [
    ("http://example.com/post/1", "https://example.com/post/1"),
    ("https://www.example.com/post/1", "https://example.com/post/1"),
    ("https://example.com/post/1/", "https://example.com/post/1"),
    ("https://example.com/post/1?utm_source=feed&utm_medium=rss", "https://example.com/post/1"),
    ("https://example.com/post/1?gclid=abc", "https://example.com/post/1"),
    ("https://example.com/post/1?fbclid=abc&id=7", "https://example.com/post/1?id=7"),
    ("HTTP://WWW.Example.COM/post/1/#comments", "https://example.com/post/1"),
]
DIFFERENT = [
    ("https://example.com/post/1", "https://example.com/post/2"),
    ("https://example.com/post/1", "https://example.com/posts/1"),
    ("https://example.com/post/1?id=7", "https://example.com/post/1?id=8"),
    ("https://example.com/post/1?page=2", "https://example.com/post/1"),
    ("https://example.com/post/1", "https://example.org/post/1"),
]


@pytest.mark.parametrize(("left", "right"), SAME)
def test_given_urls_differing_only_by_folded_parts_when_keyed_then_keys_match(left, right):
    identity = DefaultIdentity()

    assert identity.key(left) == identity.key(right)
    assert identity.key(left) is not None


@pytest.mark.parametrize(("left", "right"), DIFFERENT)
def test_given_urls_differing_in_path_or_real_query_when_keyed_then_keys_differ(left, right):
    identity = DefaultIdentity()

    assert identity.key(left) != identity.key(right)


@pytest.mark.parametrize("value", ["not a url", "ftp://example.com/file", "mailto:someone"])
def test_given_a_value_that_is_not_a_web_url_when_keyed_then_it_has_no_key(value):
    assert DefaultIdentity().key(value) is None


def test_given_configured_tracking_params_when_keyed_then_only_those_are_dropped():
    identity = DefaultIdentity(tracking_params=frozenset({"src"}), tracking_prefixes=())

    assert identity.key("https://example.com/a?src=feed") == identity.key("https://example.com/a")
    assert identity.key("https://example.com/a?utm_source=x") != identity.key(
        "https://example.com/a"
    )


def test_given_the_default_identity_when_checked_against_the_port_then_it_satisfies_it():
    assert isinstance(DefaultIdentity(), IdentityPort)
