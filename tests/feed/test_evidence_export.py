import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from rumen import evidence_export
from rumen.adapters.bookmarks import BOOKMARKS_SOURCE
from rumen.adapters.x_sources import LIKES_SOURCE
from rumen.cli import main
from rumen.db.migrate import upgrade_to_head
from rumen.models import FeedItem


class FakeScrubber:
    def __init__(self, drop_id=None):
        self.drop_id = drop_id
        self.seen = []

    def scrub(self, record):
        self.seen.append(record["source_id"])
        if record["source_id"] == self.drop_id:
            return None
        return record


@pytest.fixture(autouse=True)
def _isolate_pipeline_config(monkeypatch):
    monkeypatch.delenv("RUMEN_CONFIG", raising=False)


@pytest.fixture
def export_items(sqlite_engine):
    upgrade_to_head(sqlite_engine)
    with Session(sqlite_engine) as session:
        for source_id, content, extra in [
            (
                "classified",
                "Evidence\ntext",
                {
                    "category": "paper",
                    "classification_method": "rule",
                    "classification_confidence": 0.75,
                },
            ),
            ("unclassified", None, {}),
            ("deleted", "Old evidence", {"source_deleted_at": datetime.now(UTC)}),
        ]:
            session.add(
                FeedItem(
                    source_id=source_id,
                    source="synthetic",
                    url=f"https://example.invalid/{source_id}?a=%2F#original",
                    canonical_url="https://example.invalid/canonical",
                    title="Synthetic title",
                    content=content,
                    published_at=datetime.now(UTC),
                    **extra,
                )
            )
        session.commit()


def _read_records(out):
    return [json.loads(line) for line in out.read_text().splitlines()]


def test_given_active_items_when_exported_then_exact_fields_and_hash_are_written(
    export_items, sqlite_engine, tmp_path
):
    out = tmp_path / "evidence.jsonl"
    database = Path(sqlite_engine.url.database)
    original_database = database.read_bytes()
    start = datetime.now(UTC)
    assert main(["export-evidence", "--out", str(out)], scrubber=FakeScrubber()) == 0
    stop = datetime.now(UTC)

    classified, unclassified = _read_records(out)
    timestamp = datetime.fromisoformat(classified["extracted_at"])
    assert timestamp.tzinfo == UTC
    assert start <= timestamp <= stop
    assert classified == {
        "source_id": "classified",
        "source_path": "https://example.invalid/classified?a=%2F#original",
        "kind": "synthetic",
        "title": "Synthetic title",
        "extracted_text": "Evidence\ntext",
        "extracted_at": timestamp.isoformat(),
        "content_sha256": hashlib.sha256(b"Synthetic title\nEvidence\ntext").hexdigest(),
        "labelled_outcome": {"category": "paper", "method": "rule", "confidence": 0.75},
    }
    assert unclassified == {
        **classified,
        "source_id": "unclassified",
        "source_path": "https://example.invalid/unclassified?a=%2F#original",
        "extracted_text": "",
        "content_sha256": hashlib.sha256(b"Synthetic title\n").hexdigest(),
        "labelled_outcome": None,
    }
    assert database.read_bytes() == original_database
    published = out.stat()
    assert main(["export-evidence", "--out", str(out)], scrubber=FakeScrubber()) != 0
    assert (out.stat().st_ino, out.stat().st_mtime_ns) == (published.st_ino, published.st_mtime_ns)

    with Session(sqlite_engine) as session:
        item = session.query(FeedItem).filter_by(source_id="unclassified").one()
        item.category = "unclassified"
        session.commit()
    sentinel_out = tmp_path / "sentinel.jsonl"
    assert main(["export-evidence", "--out", str(sentinel_out)], scrubber=FakeScrubber()) == 0
    assert _read_records(sentinel_out)[1]["labelled_outcome"] is None


def test_given_no_default_scrubber_when_exported_then_it_fails_closed(
    tmp_path, monkeypatch, capsys
):
    marker = "synthetic-identity"
    identities = tmp_path / f"{marker}.json"
    identities.write_text(json.dumps([marker]))
    monkeypatch.setenv("RUMEN_PROTECTED_IDENTITIES", str(identities))
    out = tmp_path / "evidence.jsonl"

    assert main(["export-evidence", "--out", str(out)]) != 0
    captured = capsys.readouterr()
    assert "scrubber" in captured.err.lower()
    assert "unavailable" in captured.err.lower()
    assert marker not in captured.err + captured.out
    assert not out.exists()


def test_given_scrubber_returns_none_when_exported_then_its_item_is_omitted(export_items, tmp_path):
    out = tmp_path / "evidence.jsonl"
    scrubber = FakeScrubber(drop_id="classified")
    assert main(["export-evidence", "--out", str(out)], scrubber=scrubber) == 0
    assert "classified" in scrubber.seen
    assert [record["source_id"] for record in _read_records(out)] == ["unclassified"]


def test_given_source_deleted_item_when_exported_then_it_is_omitted(export_items, tmp_path):
    out = tmp_path / "evidence.jsonl"
    scrubber = FakeScrubber()
    assert main(["export-evidence", "--out", str(out)], scrubber=scrubber) == 0
    assert scrubber.seen == ["classified", "unclassified"]
    assert [record["source_id"] for record in _read_records(out)] == scrubber.seen


def test_given_mapping_rename_when_exported_again_then_new_output_name_is_used(
    export_items, tmp_path, monkeypatch
):
    out = tmp_path / "evidence.jsonl"
    renamed_out = tmp_path / "renamed.jsonl"
    mapping_path = tmp_path / "mapping.json"
    mapping = json.loads(evidence_export.MAPPING_PATH.read_text())
    mapping_path.write_text(json.dumps(mapping))
    monkeypatch.setattr(evidence_export, "MAPPING_PATH", mapping_path)
    assert main(["export-evidence", "--out", str(out)], scrubber=FakeScrubber()) == 0

    mapping["url"] = "origin"
    mapping_path.write_text(json.dumps(mapping))
    assert main(["export-evidence", "--out", str(renamed_out)], scrubber=FakeScrubber()) == 0
    expected = _read_records(out)
    for record in expected:
        record["origin"] = record.pop("source_path")
    assert [
        {**record, "extracted_at": expected[0]["extracted_at"]}
        for record in _read_records(renamed_out)
    ] == expected


def _write_identity_file(path: Path, body: str, *, mode: int = 0o600) -> Path:
    path.write_text(body, encoding="utf-8")
    path.chmod(mode)
    return path


def test_given_valid_protected_identities_when_exported_with_default_scrubber_then_leaks_are_dropped_and_x_source_is_neutralized(
    sqlite_engine, tmp_path, monkeypatch
):
    upgrade_to_head(sqlite_engine)
    identities_file = _write_identity_file(
        tmp_path / "protected-identities.toml",
        (
            "version = 1\n\n"
            "[[identity]]\n"
            'handles = ["synth_anon"]\n'
            'numeric_ids = ["999000111"]\n'
            'phrases = ["secret workspace phrase"]\n'
            'urls = ["private.example.invalid/profile"]\n'
        ),
    )
    monkeypatch.setenv("RUMEN_PROTECTED_IDENTITIES", str(identities_file))
    monkeypatch.delenv("RUMEN_SOURCES_API_SETTINGS", raising=False)

    with Session(sqlite_engine) as session:
        rows = [
            FeedItem(
                source_id="clean-1",
                source="rss",
                url="https://example.invalid/clean-1",
                canonical_url="https://example.invalid/clean-1",
                title="Clean engineering note",
                content="Check https://t.co/xyz123 for details",
                published_at=datetime.now(UTC),
            ),
            FeedItem(
                source_id="x-liked-clean",
                source=LIKES_SOURCE,
                url="https://x.com/public_author/status/42",
                canonical_url="https://x.com/public_author/status/42",
                title="Public benchmark note",
                content="Useful classifier latency result",
                published_at=datetime.now(UTC),
            ),
            FeedItem(
                source_id="x-bookmarked-clean",
                source=f"{BOOKMARKS_SOURCE}:reading",
                url="https://x.com/public_author/status/43",
                canonical_url="https://x.com/public_author/status/43",
                title="Bookmarked classifier note",
                content="Calibration result",
                published_at=datetime.now(UTC),
            ),
            FeedItem(
                source_id="leak-handle",
                source="rss",
                url="https://example.invalid/leak-handle",
                canonical_url="https://example.invalid/leak-handle",
                title="Mentions @synth_anon",
                content="Body",
                published_at=datetime.now(UTC),
            ),
            FeedItem(
                source_id="leak-numeric-id",
                source="rss",
                url="https://example.invalid/leak-id",
                canonical_url="https://example.invalid/leak-id",
                title="Account 999000111",
                content="Body",
                published_at=datetime.now(UTC),
            ),
            FeedItem(
                source_id="leak-phrase",
                source="rss",
                url="https://example.invalid/leak-phrase",
                canonical_url="https://example.invalid/leak-phrase",
                title="Note",
                content="Contains secret workspace phrase inside body",
                published_at=datetime.now(UTC),
            ),
            FeedItem(
                source_id="leak-url",
                source="rss",
                url="https://private.example.invalid/profile/posts",
                canonical_url="https://private.example.invalid/profile/posts",
                title="Private profile",
                content="Body",
                published_at=datetime.now(UTC),
            ),
            FeedItem(
                source_id="short-url-item",
                source="rss",
                url="https://t.co/shortonly",
                canonical_url="https://t.co/shortonly",
                title="Shortened link item",
                content="Body",
                published_at=datetime.now(UTC),
            ),
        ]
        session.add_all(rows)
        session.commit()

    out = tmp_path / "scrubbed.jsonl"
    assert main(["export-evidence", "--out", str(out)]) == 0
    exported = _read_records(out)
    assert [record["source_id"] for record in exported] == [
        "clean-1",
        "x-liked-clean",
        "x-bookmarked-clean",
    ]
    assert exported[0]["extracted_text"] == "Check  for details"
    assert (
        exported[0]["content_sha256"]
        == hashlib.sha256(b"Clean engineering note\nCheck  for details").hexdigest()
    )
    assert exported[1]["kind"] == "x:saved"
    assert exported[2]["kind"] == "x:saved"
    raw_text = out.read_text(encoding="utf-8")
    for forbidden in (
        "synth_anon",
        "999000111",
        "secret workspace phrase",
        "t.co",
        LIKES_SOURCE,
        BOOKMARKS_SOURCE,
    ):
        assert forbidden not in raw_text


def test_given_missing_identity_file_when_exported_with_default_scrubber_then_fails_closed(
    export_items, tmp_path, monkeypatch, capsys
):
    missing = tmp_path / "does-not-exist-marker.toml"
    monkeypatch.setenv("RUMEN_PROTECTED_IDENTITIES", str(missing))
    out = tmp_path / "missing.jsonl"
    assert main(["export-evidence", "--out", str(out)]) != 0
    captured = capsys.readouterr()
    assert "scrubber unavailable" in captured.err.lower()
    assert "does-not-exist-marker" not in captured.err + captured.out
    assert not out.exists()


def test_given_world_readable_identity_file_when_exported_with_default_scrubber_then_fails_closed(
    export_items, tmp_path, monkeypatch, capsys
):
    identities_file = _write_identity_file(
        tmp_path / "loose-perms.toml",
        'version = 1\n\n[[identity]]\nhandles = ["synth_anon"]\n',
        mode=0o644,
    )
    monkeypatch.setenv("RUMEN_PROTECTED_IDENTITIES", str(identities_file))
    out = tmp_path / "loose.jsonl"
    assert main(["export-evidence", "--out", str(out)]) != 0
    captured = capsys.readouterr()
    assert "scrubber unavailable" in captured.err.lower()
    assert "loose-perms" not in captured.err + captured.out
    assert not out.exists()


def test_given_short_links_in_source_id_encoded_url_or_outcome_when_exported_then_dropped_and_clean_control_kept(
    sqlite_engine, tmp_path, monkeypatch
):
    upgrade_to_head(sqlite_engine)
    identities_file = _write_identity_file(
        tmp_path / "protected-identities.toml",
        'version = 1\n\n[[identity]]\nhandles = ["synth_anon"]\n',
    )
    monkeypatch.setenv("RUMEN_PROTECTED_IDENTITIES", str(identities_file))
    monkeypatch.delenv("RUMEN_SOURCES_API_SETTINGS", raising=False)

    with Session(sqlite_engine) as session:
        session.add_all(
            [
                FeedItem(
                    source_id="clean-control",
                    source="rss",
                    url="https://example.invalid/clean-article",
                    canonical_url="https://example.invalid/clean-article",
                    title="Clean control article",
                    content="Safe body text",
                    category="paper",
                    classification_method="rule",
                    classification_confidence=0.9,
                    published_at=datetime.now(UTC),
                ),
                FeedItem(
                    source_id="https://t.co/demo",
                    source="rss",
                    url="https://example.invalid/rss-guid-shortlink",
                    canonical_url="https://example.invalid/rss-guid-shortlink",
                    title="RSS item with short-link GUID",
                    content="Body",
                    published_at=datetime.now(UTC),
                ),
                FeedItem(
                    source_id="encoded-query-shortlink",
                    source="rss",
                    url="https://example.invalid/?ref=https%3A%2F%2Ft.co%2Fdemo",
                    canonical_url="https://example.invalid/?ref=https%3A%2F%2Ft.co%2Fdemo",
                    title="Encoded short-link query",
                    content="Body",
                    published_at=datetime.now(UTC),
                ),
                FeedItem(
                    source_id="nested-outcome-shortlink",
                    source="rss",
                    url="https://example.invalid/nested-outcome",
                    canonical_url="https://example.invalid/nested-outcome",
                    title="Nested outcome short-link",
                    content="Body",
                    category="https://bit.ly/leak",
                    classification_method="rule",
                    classification_confidence=0.5,
                    published_at=datetime.now(UTC),
                ),
            ]
        )
        session.commit()

    out = tmp_path / "recursive-shortlink.jsonl"
    assert main(["export-evidence", "--out", str(out)]) == 0
    exported = _read_records(out)
    assert [record["source_id"] for record in exported] == ["clean-control"]
    raw_text = out.read_text(encoding="utf-8")
    assert "t.co" not in raw_text
    assert "bit.ly" not in raw_text
