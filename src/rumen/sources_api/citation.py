"""Citation formatting for saved items.

Key rule: lower-cased ASCII surname of the first author, then the four-digit
publication year, then the first alphanumeric word of the title, lower-cased.
"""

from __future__ import annotations

import re
import unicodedata

from rumen.sources_api.contract import ApiError, CitationOut

FORMATS = ("text", "bibtex")
_WORD = re.compile(r"[A-Za-z0-9]+")


def _ascii(value: str) -> str:
    return unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()


def _authors(author: str | None) -> list[str]:
    if not author:
        return []
    return [part.strip() for part in author.split(";") if part.strip()]


def _surname(name: str) -> str:
    if "," in name:
        return name.split(",", 1)[0].strip()
    parts = name.split()
    return parts[-1] if parts else ""


def _doi_url(doi: str | None) -> str | None:
    if not isinstance(doi, str) or not doi.strip():
        return None
    return f"https://doi.org/{doi.strip()}"


def _venue(venue: str | None) -> str | None:
    return venue.strip() if isinstance(venue, str) and venue.strip() else None


def citation_key(first_author: str, year: int, title: str) -> str:
    surname = "".join(_WORD.findall(_ascii(_surname(first_author)))).lower()
    words = _WORD.findall(_ascii(title))
    first_word = words[0].lower() if words else ""
    return f"{surname}{year}{first_word}"


def _bibtex_escape(value: str) -> str:
    return value.replace("\\", "\\textbackslash{}").replace("{", "\\{").replace("}", "\\}")


def _format(  # noqa: PLR0913
    fmt: str,
    key: str,
    authors: list[str],
    year: int,
    title: str,
    doi_url: str,
    venue: str | None,
) -> str:
    if fmt == "bibtex":
        author_field = " and ".join(_bibtex_escape(name) for name in authors)
        venue_line = f"  journal = {{{_bibtex_escape(venue)}}},\n" if venue else ""
        return (
            f"@article{{{key},\n"
            f"  author = {{{author_field}}},\n"
            f"  title = {{{_bibtex_escape(title)}}},\n"
            f"{venue_line}"
            f"  year = {{{year}}},\n"
            f"  url = {{{doi_url}}}\n"
            "}"
        )
    venue_part = f" {venue}." if venue else ""
    return f"{'; '.join(authors)} ({year}). {title}.{venue_part} {doi_url}"


def build_citation(item_id: int, item: dict, doi: str | None, venue: str | None, fmt: str) -> dict:
    if fmt not in FORMATS:
        raise ApiError("bad_request")
    title = (item.get("title") or "").strip()
    authors = _authors(item.get("author"))
    published = item.get("published_at") or ""
    year = int(published[:4]) if published[:4].isdigit() else None
    doi_url = _doi_url(doi)
    missing = tuple(
        name
        for name, value in (
            ("title", title),
            ("authors", authors),
            ("year", year),
            ("doi_url", doi_url),
        )
        if not value
    )
    if missing:
        raise ApiError("insufficient_metadata", missing)
    key = citation_key(authors[0], year, title)
    venue = _venue(venue)
    return CitationOut(
        item_id=item_id,
        format=fmt,
        citation=_format(fmt, key, authors, year, title, doi_url, venue),
        title=title,
        authors=authors,
        year=year,
        doi_url=doi_url,
        citation_key=key,
        venue=venue,
    ).to_payload()
