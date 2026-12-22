from __future__ import annotations

import pytest

from rumen.sources_api.matcher import Matcher, cut_short_links, has_short_link, is_short_link

HANDLE = "anon_handle_example"
NUMERIC_ID = "1000000000000000001"
PHRASE = "Example Display Name"
URL = "https://example.org/linked_account_example"
SHORT_HOSTS = ("t.co", "bit.ly")


@pytest.fixture
def matcher() -> Matcher:
    return Matcher(handles=[HANDLE], numeric_ids=[NUMERIC_ID], phrases=[PHRASE], urls=[URL])


@pytest.mark.parametrize(
    "text",
    [
        "anon_handle_example",
        "@anon_handle_example",
        "ANON_HANDLE_EXAMPLE",
        "RT @anon_handle_example: quoted text",
        "https://x.com/anon_handle_example/status/1",
        "https://twitter.com/Anon_Handle_Example",
        "https://mobile.twitter.com/anon_handle_example",
        "https://twitter.com/intent/user?screen_name=anon_handle_example",
        "https://nitter.example/anon_handle_example",
        "bookmarks:anon_handle_example",
        "%40anon_handle_example",
        "%2540anon_handle_example",
        "https%3A%2F%2Fx.com%2Fanon_handle_example",
        "\uff20\uff41\uff4e\uff4f\uff4e_handle_example",
        "anon\u200b_handle\u200d_example",
        "anon\ufeff_handle_example",
        "&#64;anon_handle_example",
        "anon&#95;handle&#x5f;example",
        "by anon_handle_example.",
        "https://x.com/i/user/1000000000000000001",
        '{"user_id": 1000000000000000001}',
        "posted by Example Display Name today",
        "posted by example   display\nname today",
        "EXAMPLE DISPLAY NAME",
        "Example, Display Name",
        "Example-Display-Name",
        "Example&nbsp;Display Name",
        "see https://example.org/linked_account_example",
        "see http://www.example.org/linked_account_example/",
        "EXAMPLE.ORG/Linked_Account_Example?ref=1",
        "https%3A%2F%2Fexample.org%2Flinked_account_example",
    ],
)
def test_given_seeded_variant_when_matched_then_it_hits(matcher: Matcher, text: str) -> None:
    assert matcher.hit(text)


@pytest.mark.parametrize(
    "text",
    [
        "anon_handle_example2",
        "xanon_handle_example",
        "anon_handle_example_",
        "anon_handle",
        "21000000000000000001",
        "10000000000000000012",
        "Example Display",
        "example.org/linked_account",
        "a clean post about databases",
    ],
)
def test_given_longer_token_or_clean_text_when_matched_then_it_misses(
    matcher: Matcher, text: str
) -> None:
    assert not matcher.hit(text)


def test_given_entry_in_a_nested_key_when_value_matched_then_it_hits(matcher: Matcher) -> None:
    assert matcher.hit_value({"entries": [{"meta": {"@anon_handle_example": 1}}]})


def test_given_numeric_id_as_json_number_when_value_matched_then_it_hits(
    matcher: Matcher,
) -> None:
    assert matcher.hit_value({"items": [{"id": 1000000000000000001}]})


def test_given_clean_nested_value_when_value_matched_then_it_misses(matcher: Matcher) -> None:
    assert not matcher.hit_value({"items": [{"id": 7, "title": "clean", "tags": ["a", None]}]})


def test_given_empty_matcher_when_matched_then_nothing_hits() -> None:
    assert not Matcher().hit("anything at all")


@pytest.mark.parametrize(
    "url",
    ["https://t.co/abc123", "http://T.CO/x", "t.co/x", "https://www.bit.ly/abc", "https://t.co"],
)
def test_given_short_link_url_when_checked_then_it_is_a_short_link(url: str) -> None:
    assert is_short_link(url, SHORT_HOSTS)


@pytest.mark.parametrize(
    "url",
    ["https://nott.co/abc", "https://t.co.example.org/x", "https://example.org/t.co/x", ""],
)
def test_given_ordinary_url_when_checked_then_it_is_not_a_short_link(url: str) -> None:
    assert not is_short_link(url, SHORT_HOSTS)


def test_given_text_with_short_links_when_cut_then_every_short_link_is_removed() -> None:
    text = "read https://t.co/abc123 and bit.ly/q?x=1 but keep https://example.org/page"

    cut = cut_short_links(text, SHORT_HOSTS)

    assert not has_short_link(cut, SHORT_HOSTS)
    assert "https://example.org/page" in cut
    assert "read" in cut and "and" in cut


def test_given_encoded_short_link_when_checked_then_it_is_found() -> None:
    assert has_short_link("see https%3A%2F%2Ft.co%2Fabc", SHORT_HOSTS)
