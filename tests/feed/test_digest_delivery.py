"""Email delivery through the CLI with a synthetic provider and migrated storage."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from hashlib import sha256

import pytest
from sqlalchemy import text

from rumen.cli import run
from rumen.digest_delivery import TransientDigestDeliveryError
from rumen.models import Digest

PERIOD_START = datetime(2026, 11, 30, tzinfo=UTC)
PERIOD_END = datetime(2026, 12, 7, tzinfo=UTC)
SEND = ["digest-send", "--week-of", "2026-12-09"]
MARKDOWN = (
    "# Weekly digest\n"
    "## Tools\n"
    "- A <script> & [safe](https://example.invalid/?a=1&b=2)\n"
    "- [unsafe](javascript:alert) and [other](//example.invalid)\n"
)
PROVIDER_ERROR = "synthetic provider details that must stay private"


class SimulatedInterruption(BaseException):
    pass


@pytest.fixture
def delivery(monkeypatch, tmp_path):
    calls = []
    errors = []
    config = tmp_path / "config.local.json"

    def configure(**overrides):
        email = {
            "recipient": "synthetic-recipient",
            "sender": "synthetic-sender",
            "transport": f"{__name__}.create_delivery",
            **overrides,
        }
        config.write_text(
            json.dumps({"classifier_escalation_alarm_threshold": 0.25, "digest_email": email}),
            encoding="utf-8",
        )

    def factory(recipient, sender):
        def deliver(edition_id, digest, key, *, store):
            store.record_attempt(edition_id)
            calls.append((recipient, sender, digest.subject, digest.html, digest.text, key))
            if errors:
                error = errors.pop(0)
                if isinstance(error, SimulatedInterruption):
                    raise error
                store.record_failure(edition_id, PROVIDER_ERROR)
                raise error
            store.record_sent(edition_id, "synthetic-message-id")

        return deliver

    monkeypatch.setenv("RUMEN_CONFIG", str(config))
    monkeypatch.setitem(globals(), "create_delivery", factory)
    configure()
    return configure, calls, errors


def _seed(session, markdown=MARKDOWN):
    session.add(
        Digest(
            period_start=PERIOD_START,
            period_end=PERIOD_END,
            content_markdown=markdown,
            content_json={},
        )
    )
    session.commit()


def _editions(session):
    return session.execute(text("SELECT * FROM digest_editions")).mappings().all()


def test_given_stored_period_when_sent_twice_then_one_safe_edition_is_delivered(
    session, delivery, capsys
):
    _, calls, _ = delivery
    _seed(session)

    assert run(SEND, session) == 0
    assert capsys.readouterr().out == "Digest sent.\n"
    assert run(SEND, session) == 0
    assert capsys.readouterr().out == "Digest already sent.\n"

    [edition] = _editions(session)
    [(recipient, sender, subject, html, plain, key)] = calls
    assert (recipient, sender) == ("synthetic-recipient", "synthetic-sender")
    assert subject == "Rumen digest · 2026-11-30 to 2026-12-07"
    assert html == (
        '<!doctype html>\n<html lang="en">\n<head><meta charset="utf-8"></head>\n<body>\n'
        "<h1>Weekly digest</h1>\n<h2>Tools</h2>\n"
        '<p>- A &lt;script&gt; &amp; <a href="https://example.invalid/?a=1&amp;b=2">safe</a></p>\n'
        "<p>- unsafe and other</p>\n</body>\n</html>"
    )
    assert plain == (
        "Weekly digest\nTools\n- A <script> & safe (https://example.invalid/?a=1&b=2)\n"
        "- unsafe and other"
    )
    assert [edition["subject"], edition["html"], edition["text"]] == [subject, html, plain]
    content_hash = sha256(
        json.dumps([subject, html, plain], ensure_ascii=False).encode()
    ).hexdigest()
    assert edition["content_sha256"] == content_hash
    assert (
        key
        == edition["idempotency_key"]
        == sha256(
            f"{PERIOD_START.isoformat()}/{PERIOD_END.isoformat()}{content_hash}".encode()
        ).hexdigest()
    )
    assert edition["status"] == "sent"
    assert edition["attempts"] == 1
    assert edition["provider_message_id"] == "synthetic-message-id"
    assert edition["sent_at"] is not None


@pytest.mark.parametrize(("kind", "status"), [("network", 75), ("server", 75), ("client", 1)])
def test_given_delivery_failure_when_retried_then_saved_bytes_and_key_are_reused(
    session, delivery, capsys, kind, status
):
    _, calls, errors = delivery
    _seed(session)
    error_type = {
        "network": ConnectionError,
        "server": TransientDigestDeliveryError,
        "client": ValueError,
    }[kind]
    errors.append(error_type(PROVIDER_ERROR))

    assert run(SEND, session) == status
    output = capsys.readouterr()
    assert "Digest delivery failed" in output.err
    assert PROVIDER_ERROR not in output.err + output.out
    [failed] = _editions(session)
    assert failed["status"] == "failed"
    assert failed["attempts"] == 1
    assert failed["error"] == "delivery failed"
    assert failed["sent_at"] is None

    session.execute(text("UPDATE digests SET content_markdown = 'A changed later digest'"))
    session.commit()
    assert run(SEND, session) == 0
    assert len(calls) == 2 and calls[0] == calls[1]
    [sent] = _editions(session)
    assert sent["status"] == "sent"
    assert sent["attempts"] == 2
    assert sent["error"] is None


@pytest.mark.parametrize("field", ["recipient", "sender"])
def test_given_address_unset_when_command_runs_then_it_suppresses_before_loading_transport(
    session, delivery, capsys, field
):
    configure, calls, _ = delivery
    configure(**{field: None, "transport": "missing.module"})

    assert run(SEND, session) == 0
    assert capsys.readouterr().out == "Digest email suppressed.\n"
    assert _editions(session) == []
    assert calls == []


def test_given_only_another_period_when_command_runs_then_it_reports_missing_digest(
    session, delivery, capsys
):
    _, calls, _ = delivery
    _seed(session)

    assert run(["digest-send", "--week-of", "2026-12-16"], session) == 1
    assert capsys.readouterr().err == "No stored digest for this period.\n"
    assert _editions(session) == []
    assert calls == []


def test_given_invalid_transport_when_command_runs_then_delivery_failure_is_redacted(
    session, delivery, capsys
):
    configure, calls, _ = delivery
    configure(transport="provider_with_private_name.create_delivery")
    _seed(session)

    assert run(SEND, session) == 1
    assert capsys.readouterr().err == "Digest delivery failed.\n"
    [edition] = _editions(session)
    assert edition["status"] == "failed"
    assert edition["attempts"] == 0
    assert edition["error"] == "delivery failed"
    assert calls == []


def test_given_interruption_after_provider_call_when_retried_then_edition_is_recoverable(
    session, delivery
):
    _, calls, errors = delivery
    _seed(session)
    errors.append(SimulatedInterruption())

    with pytest.raises(SimulatedInterruption):
        run(SEND, session)

    [pending] = _editions(session)
    assert pending["status"] == "rendered"
    assert pending["attempts"] == 1
    assert pending["provider_message_id"] is None

    assert run(SEND, session) == 0
    assert len(calls) == 2 and calls[0] == calls[1]
    [sent] = _editions(session)
    assert sent["status"] == "sent"
    assert sent["attempts"] == 2
