"""cite_item on the Search MCP: formatted citation, structured fields, typed failures."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import anyio
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from rumen.models import Base, FeedItem
from rumen.sources_api.matcher import Matcher
from rumen.sources_api.reads import SourcesReader
from rumen.sources_api.settings import Settings
from rumen.sources_api.stdio_search import build_search_server


def _server(items: list[FeedItem]):
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add_all(items)
        session.commit()
    reader = SourcesReader(
        engine,
        Settings(
            serving_hosts=(),
            identity_header="",
            allowed_logins_file=Path(),
            short_link_hosts=("t.co",),
            neutral_x_label="x:saved",
            page_limit_max=50,
            excerpt_chars=400,
            egress_body_max_bytes=65536,
        ),
    )
    matcher = Matcher(handles=())

    async def search(**filters) -> dict:
        return reader.search_items(matcher, **filters)

    async def cite(item_id: int, format: str = "text") -> dict:
        return reader.cite_item(matcher, item_id, format)

    return build_search_server(search, cite_item_dispatch=cite)


def _paper(**overrides) -> FeedItem:
    fields = {
        "source": "paperpile:library",
        "source_id": "w1",
        "url": "https://doi.org/10.1234/abc.5",
        "title": "Attention Is All You Need",
        "author": "Vaswani, Ashish; Shazeer, Noam",
        "published_at": datetime(2017, 6, 12, tzinfo=UTC),
        "link_metadata": {"identifiers": {"doi": "10.1234/abc.5"}, "citation_key": "stored"},
    }
    return FeedItem(**{**fields, **overrides})


def _call(server, arguments: dict):
    return anyio.run(lambda: server.call_tool("cite_item", arguments))


def test_given_paper_item_when_cite_item_called_then_text_citation_and_fields_returned():
    result = _call(_server([_paper()]), {"item_id": 1})

    assert not result.is_error
    assert result.structured_content == {
        "item_id": 1,
        "format": "text",
        "citation": (
            "Vaswani, Ashish; Shazeer, Noam (2017). Attention Is All You Need. "
            "https://doi.org/10.1234/abc.5"
        ),
        "title": "Attention Is All You Need",
        "authors": ["Vaswani, Ashish", "Shazeer, Noam"],
        "year": 2017,
        "doi_url": "https://doi.org/10.1234/abc.5",
        "citation_key": "vaswani2017attention",
        "venue": None,
    }


def test_given_bibtex_format_when_cite_item_called_then_bibtex_entry_uses_derived_key():
    result = _call(_server([_paper()]), {"item_id": 1, "format": "bibtex"})

    assert result.structured_content["citation"] == (
        "@article{vaswani2017attention,\n"
        "  author = {Vaswani, Ashish and Shazeer, Noam},\n"
        "  title = {Attention Is All You Need},\n"
        "  year = {2017},\n"
        "  url = {https://doi.org/10.1234/abc.5}\n"
        "}"
    )


def test_given_item_with_venue_when_cite_item_called_then_venue_in_fields_text_and_bibtex():
    item = _paper(
        link_metadata={"identifiers": {"doi": "10.1234/abc.5"}, "venue": "Nature"},
    )
    server = _server([item])

    text = _call(server, {"item_id": 1})
    bibtex = _call(server, {"item_id": 1, "format": "bibtex"})

    assert text.structured_content["venue"] == "Nature"
    assert text.structured_content["citation"] == (
        "Vaswani, Ashish; Shazeer, Noam (2017). Attention Is All You Need. Nature. "
        "https://doi.org/10.1234/abc.5"
    )
    assert "  journal = {Nature},\n" in bibtex.structured_content["citation"]


def test_given_first_last_author_with_accent_when_cite_item_called_then_key_is_ascii_surname():
    item = _paper(author="Zoë Müller", title="  Deep, Learning  ")

    result = _call(_server([item]), {"item_id": 1})

    assert result.structured_content["citation_key"] == "muller2017deep"


def test_given_item_without_doi_or_authors_when_cite_item_called_then_missing_fields_named():
    plain = FeedItem(
        source="rss:blog",
        source_id="p1",
        url="https://example.org/post",
        title="A post",
        published_at=datetime(2026, 1, 2, tzinfo=UTC),
    )

    result = _call(_server([plain]), {"item_id": 1})

    assert result.is_error
    assert result.structured_content == {
        "error": "insufficient_metadata",
        "missing": ["authors", "doi_url"],
    }


def test_given_unknown_item_or_bad_format_when_cite_item_called_then_typed_errors():
    server = _server([_paper()])

    assert _call(server, {"item_id": 99}).structured_content == {"error": "not_found"}
    assert _call(server, {"item_id": 1, "format": "ris"}).structured_content == {
        "error": "bad_request"
    }
