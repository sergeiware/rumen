from datetime import UTC, datetime

import pytest

from rumen.paperpile.parsers import BibtexParseError, parse_bibtex, parse_bibtex_report


def test_bibtex_when_export_has_unicode_macros_and_identifiers_then_returns_plain_records() -> None:
    records = parse_bibtex(
        """@string{venue = "Journál"}
        @article{curated2026, title={Braced {Unicode} café}, author={Ada Lovelace and Grace Hopper},
        journal=venue, doi={10.1000/Example}, url={https://example.test/paper}, year=2026,
        abstract={A} # { B}}""",
        observed_at=datetime(2026, 9, 1, tzinfo=UTC),
    )
    assert records[0].title == "Braced Unicode café"
    assert records[0].authors == ["Ada Lovelace", "Grace Hopper"]
    assert records[0].identifiers == {"doi": "10.1000/example"}
    assert records[0].date_precision == "year"
    assert records[0].venue == "Journál"


@pytest.mark.parametrize(
    ("entry", "venue"),
    [
        ("journal={Nature}", "Nature"),
        ("booktitle={Proc. {NeurIPS}}", "Proc. NeurIPS"),
        ("", None),
    ],
)
def test_bibtex_when_entry_names_a_journal_or_conference_then_venue_is_stored(
    entry: str, venue: str | None
) -> None:
    record = parse_bibtex(
        f"@article{{x,title={{X}},{entry}}}", observed_at=datetime(2026, 9, 1, tzinfo=UTC)
    )[0]
    assert record.venue == venue


@pytest.mark.parametrize(
    ("entry", "precision"),
    [
        ("date={2026-03-02}", "date"),
        ("year={2026}", "year"),
        ("", "observed"),
    ],
)
def test_bibtex_when_dates_have_different_precision_then_normalizes_deterministically(
    entry: str, precision: str
) -> None:
    observed = datetime(2026, 9, 1, tzinfo=UTC)
    record = parse_bibtex(f"@article{{x,title={{X}},{entry}}}", observed_at=observed)[0]
    assert record.date_precision == precision
    assert record.published_at == (
        datetime(2026, 3, 2, tzinfo=UTC)
        if precision == "date"
        else datetime(2026, 1, 1, tzinfo=UTC)
        if precision == "year"
        else observed
    )


@pytest.mark.parametrize(
    "text",
    ["@article{x,title={X}", "@article{x,title={X}} @article{x,title={Y}}"],
)
def test_bibtex_when_malformed_or_duplicate_then_rejects_without_records(text: str) -> None:
    with pytest.raises(BibtexParseError):
        parse_bibtex(text, observed_at=datetime(2026, 9, 1, tzinfo=UTC))


OBSERVED = datetime(2026, 9, 1, tzinfo=UTC)


def _bulk(count: int) -> str:
    return " ".join(f"@article{{k{i}, title={{T{i}}}}}" for i in range(count))


def test_report_when_entry_is_untitled_then_skips_it_and_lists_its_key() -> None:
    report = parse_bibtex_report(
        _bulk(200) + " @article{nameless, year=2015}", observed_at=OBSERVED
    )

    assert report.untitled == ["nameless"]
    assert len(report.records) == 200
    assert report.conflicts == []


def test_report_when_duplicate_key_is_identical_then_drops_it_silently() -> None:
    text = _bulk(200) + " @article{k3, title={T3}}"

    report = parse_bibtex_report(text, observed_at=OBSERVED)

    assert report.conflicts == []
    assert len(report.records) == 200


def test_report_when_duplicate_key_differs_then_keeps_first_and_lists_conflict() -> None:
    text = _bulk(200) + " @article{k3, title={Other}}"

    report = parse_bibtex_report(text, observed_at=OBSERVED)

    assert report.conflicts == ["k3"]
    assert next(r for r in report.records if r.citation_key == "k3").title == "T3"


def test_report_when_skips_exceed_one_percent_then_aborts_with_counts() -> None:
    text = _bulk(10) + " @article{a, year=1} @article{b, year=2}"

    with pytest.raises(BibtexParseError, match="untitled=2 conflicts=0 entries=12"):
        parse_bibtex_report(text, observed_at=OBSERVED)


def test_report_when_entry_is_structurally_malformed_then_aborts() -> None:
    with pytest.raises(BibtexParseError):
        parse_bibtex_report(_bulk(200) + " @article{broken, title={X}", observed_at=OBSERVED)
