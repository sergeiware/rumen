from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import UTC, datetime
from html import unescape

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from rumen import mcp_tools
from rumen.backlog_mining.repository import CandidateRepository, CandidateTaskLinkRepository
from rumen.cli import main
from rumen.models import (
    BacklogCandidateDisposition,
    BacklogCandidateRecommendation,
    Digest,
    FeedFeedback,
    FeedItem,
    FeedView,
    TopicEntity,
)


@pytest.fixture(autouse=True)
def _isolated_config(monkeypatch):
    monkeypatch.delenv("RUMEN_CONFIG", raising=False)


@pytest.fixture
def serve(monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("jinja2")
    pytest.importorskip("httpx")
    uvicorn = pytest.importorskip("uvicorn")
    from fastapi.testclient import TestClient

    launches = []

    def capture(app, *, host, port):
        launches.append((TestClient(app), host, port))

    monkeypatch.setattr(uvicorn, "run", capture)
    return launches


def test_given_store_factory_when_starting_cli_and_web_then_both_use_its_engine(
    monkeypatch, sqlite_engine
):
    from unittest.mock import Mock

    from rumen import storage

    pytest.importorskip("fastapi")
    pytest.importorskip("jinja2")
    uvicorn = pytest.importorskip("uvicorn")
    from rumen.web import app

    store = storage.SqlAlchemyCurationStore(sqlite_engine)
    open_store = Mock(return_value=store)
    create_app = Mock(wraps=app.create_app)
    run_server = Mock()
    monkeypatch.setattr(storage, "open_store", open_store)
    monkeypatch.setattr(storage, "get_engine", Mock(side_effect=AssertionError("factory bypassed")))
    monkeypatch.setattr(app, "create_app", create_app)
    monkeypatch.setattr(uvicorn, "run", run_server)

    with pytest.raises(SystemExit) as raised:
        main(["--help"])
    assert raised.value.code == 0
    open_store.assert_not_called()

    assert main(["feed", "items"]) == 0
    open_store.assert_called_once()
    open_store.reset_mock()

    assert main(["web"]) == 0
    open_store.assert_called_once()
    assert create_app.call_args.args == (sqlite_engine,)
    run_server.assert_called_once()


@pytest.mark.parametrize("entrypoint", ["status", "health", "scheduled", "mcp", "web"])
def test_given_entrypoint_when_started_then_uses_configured_store(
    entrypoint, monkeypatch, sqlite_engine, tmp_path, capsys, request
):
    from contextlib import contextmanager

    from rumen import storage
    from rumen.db.migrate import upgrade_to_head
    from rumen.models import FeedRun, SkosConcept

    class PortableStore:
        def __init__(self, adapter):
            self.adapter = adapter

        def __getattr__(self, name):
            if name in {"engine", "session", "legacy_ingest_run"}:
                raise AssertionError(f"runtime accessed {name}")
            return getattr(self.adapter, name)

        @contextmanager
        def feed_surface(self, **kwargs):
            with self.adapter.feed_surface(**kwargs) as scoped:
                yield PortableStore(scoped)

    upgrade_to_head(sqlite_engine)
    now = datetime.now(UTC)
    with Session(sqlite_engine) as session, session.begin():
        session.add(FeedRun(source="configured-feed", started_at=now, status="failed"))
        entity = TopicEntity(
            canonical_title="Configured topic",
            canonical_url="https://example.test/configured",
            earliest_seen=now,
        )
        concept = SkosConcept(facet="topic", pref_label="Configured concept", scheme="test")
        session.add_all([entity, concept])
        session.flush()
        entity_id, concept_id = entity.id, concept.id

    config_path = tmp_path / "configured.json"
    config = {"classifier_escalation_alarm_threshold": 0.25}
    if entrypoint == "scheduled":
        config["sources"] = [{"type": "github_releases", "repo": "example/configured"}]
        monkeypatch.setattr(
            "rumen.adapters.github_releases.read_public_text",
            lambda url: '<feed xmlns="http://www.w3.org/2005/Atom"/>',
        )
    config_path.write_text(json.dumps(config))
    monkeypatch.setenv("RUMEN_CONFIG", str(config_path))
    open_store = storage.open_store
    opened = []

    def configured_store(config):
        opened.append(config.config_path)
        return PortableStore(open_store(config))

    monkeypatch.setattr(storage, "open_store", configured_store)

    if entrypoint == "status":
        assert main(["feed", "status"]) == 0
        assert "configured-feed\tfailed" in capsys.readouterr().out
    elif entrypoint == "health":
        assert main(["feed", "health", "--json"]) == 1
        report = json.loads(capsys.readouterr().out)
        assert report["sources"][0]["source"] == "configured-feed"
        assert report["sources"][0]["stale"] is True
    elif entrypoint == "scheduled":
        assert main(["run"]) == 0
        source = "github_releases:example/configured"
        assert json.loads(capsys.readouterr().out)["ingested"] == {source: 0}
        with Session(sqlite_engine) as session:
            assert session.scalar(select(FeedRun.status).where(FeedRun.source == source)) == (
                "completed"
            )
    elif entrypoint == "mcp":
        from rumen.config import load_config

        store = storage.open_store(load_config(config_path))
        assert mcp_tools.get_feed_status(store)["runs"][0]["source"] == "configured-feed"
        assert mcp_tools.rate_feed_entity(store, entity_id, 1)["rating"] == 1
        receipt = mcp_tools.correct_item_classification(
            store,
            item_table="topic_entities",
            item_id=entity_id,
            facet="topic",
            corrected_concept_ids=[concept_id],
            actor="tester",
            rationale="Correct topic",
        )
        assert receipt["item_id"] == entity_id
    else:
        serve = request.getfixturevalue("serve")
        assert main(["web"]) == 0
        [(client, _, _)] = serve
        response = client.get("/")
        assert response.status_code == 200
        assert "configured-feed" in response.text
    assert [str(path) for path in opened] == [str(config_path)]


def test_given_no_token_when_binding_non_loopback_then_cli_refuses(monkeypatch, capsys):
    monkeypatch.delenv("RUMEN_DB_DSN", raising=False)

    assert main(["web", "--host", "0.0.0.0"]) == 1
    assert "web.auth_token is required" in capsys.readouterr().err


def test_given_configured_token_when_requesting_routes_then_bearer_is_required(
    serve, tmp_path, capsys
):
    token = "synthetic-web-test-token"
    config = tmp_path / "web.json"
    config.write_text(
        json.dumps({"classifier_escalation_alarm_threshold": 0.25, "web": {"auth_token": token}})
    )

    assert main(["web", "--host", "0.0.0.0", "--port", "8765", "--config", str(config)]) == 0
    [(client, host, port)] = serve
    assert (host, port) == ("0.0.0.0", 8765)
    response = client.get("/")
    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"
    assert client.get("/", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/missing").status_code == 401
    asset = "/static/htmx-2.0.10.min.js"
    assert client.get(asset).status_code == 401
    headers = {"Authorization": f"Bearer {token}"}
    assert client.get("/", headers=headers).status_code == 200
    assert client.get(asset, headers=headers).status_code == 200
    assert token not in capsys.readouterr().err


@pytest.fixture
def backlog_client(serve, sqlite_engine):
    assert main(["web"]) == 0
    [(client, _, _)] = serve
    with Session(sqlite_engine) as session:
        repo = CandidateRepository(session)
        accepted = repo.create_candidate(
            fingerprint="review-family",
            source_snapshot={},
            content_snapshot={"title": "Review this candidate"},
            assessment={},
            configuration_snapshot={"beads_repo_identity": "example/review"},
            evidence=[{"kind": "source", "excerpt": "Evidence <script>alert(1)</script>"}],
        )
        repo.transition(accepted.id, action="accept", actor="Reviewer", rationale="Worth a look")
        CandidateTaskLinkRepository(session).upsert_link(
            candidate_id=accepted.id, task_store="review", external_task_key="DEMO-123"
        )
        session.add(
            BacklogCandidateRecommendation(
                candidate_id=accepted.id,
                task_store="review",
                rationale="Review in the current session",
                confidence=0.9,
            )
        )
        draft = repo.create_candidate(
            fingerprint="other-family",
            source_snapshot={},
            content_snapshot={},
            assessment={},
            configuration_snapshot={},
        )
        accepted_id, draft_id = accepted.id, draft.id
        session.commit()
    return client, accepted_id, draft_id


def test_given_candidates_when_opening_backlog_then_page_lists_and_links_them(backlog_client):
    client, accepted_id, draft_id = backlog_client
    assert 'href="/backlog"' in client.get("/").text
    response = client.get("/backlog")
    assert response.status_code == 200
    assert f'href="/backlog/{accepted_id}">{accepted_id}</a>' in response.text
    assert f'href="/backlog/{draft_id}">{draft_id}</a>' in response.text
    assert response.text.index("review-family") < response.text.index("other-family")
    assert "<td>accepted</td>" in response.text
    assert "<td>draft</td>" in response.text


def test_given_candidates_when_filtering_backlog_then_only_matching_states_render(backlog_client):
    client, _, _ = backlog_client
    response = client.get("/backlog", params={"state": "draft"})
    assert response.status_code == 200
    assert "other-family" in response.text
    assert "review-family" not in response.text
    assert "No matching candidates." in client.get("/backlog?state=unknown").text


def test_given_candidate_when_opening_detail_then_review_evidence_is_escaped(backlog_client):
    client, accepted_id, _ = backlog_client
    for identifier in (str(accepted_id), "review-family"):
        response = client.get(f"/backlog/{identifier}")
        assert response.status_code == 200
        assert "Review this candidate" in response.text
        assert "Evidence &lt;script&gt;alert(1)&lt;/script&gt;" in response.text
        assert "<script>alert(1)</script>" not in response.text
        assert "Worth a look" in response.text
        assert "DEMO-123" in response.text
        assert "Review in the current session" in response.text
        assert client.post(f"/backlog/{identifier}").status_code == 405


def test_given_unknown_identifier_when_opening_detail_then_backlog_returns_404(backlog_client):
    client, _, _ = backlog_client
    for identifier in ("missing-family", "99999999999999999999"):
        assert client.get(f"/backlog/{identifier}").status_code == 404


def test_given_configured_token_when_opening_backlog_then_both_routes_require_bearer(
    serve, tmp_path, capsys, caplog
):
    token = "synthetic-backlog-test-token"
    config = tmp_path / "web.json"
    config.write_text(
        json.dumps({"classifier_escalation_alarm_threshold": 0.25, "web": {"auth_token": token}})
    )
    assert main(["web", "--config", str(config)]) == 0
    [(client, _, _)] = serve
    for path, status in (("/backlog", 200), ("/backlog/unknown", 404)):
        denied = client.get(path)
        assert denied.status_code == 401
        assert denied.headers["WWW-Authenticate"] == "Bearer"
        allowed = client.get(path, headers={"Authorization": f"Bearer {token}"})
        assert allowed.status_code == status
        assert allowed.headers["Cache-Control"] == "no-store"
        assert token not in allowed.text
    captured = capsys.readouterr()
    assert token not in captured.out + captured.err + caplog.text


@pytest.fixture
def backlog_review_client(serve, sqlite_engine, tmp_path):
    from fastapi.testclient import TestClient

    def launch(*, host="127.0.0.1", token="synthetic-review-token"):
        config = tmp_path / "review-web.json"
        config.write_text(
            json.dumps(
                {"classifier_escalation_alarm_threshold": 0.25, "web": {"auth_token": token}}
            )
        )
        assert main(["web", "--host", host, "--config", str(config)]) == 0
        ((client, _, _),) = serve
        origin = f"http://{host}:8000"
        headers = {"Origin": origin, "HX-Request": "true"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        with Session(sqlite_engine) as session:
            candidate = CandidateRepository(session).create_candidate(
                fingerprint="web-review",
                source_snapshot={"source_claims": [{"url": "https://example.test/source"}]},
                content_snapshot={"title": "Review <draft>"},
                assessment={},
                configuration_snapshot={"task_store": "fake"},
            )
            candidate_id = candidate.id
            session.commit()
        return TestClient(client.app, base_url=origin, headers=headers), f"/backlog/{candidate_id}"

    pytest.importorskip("fastapi")
    return launch


@pytest.mark.parametrize(("host", "token"), [("127.0.0.1", None), ("0.0.0.0", "synthetic")])
def test_given_read_only_bind_when_reviewing_then_write_routes_are_absent(
    backlog_review_client, host, token
):
    client, path = backlog_review_client(host=host, token=token)
    detail = client.get(path)
    assert detail.status_code == 200
    assert "Preview review" not in detail.text
    for step in ("preview", "confirm"):
        assert client.post(f"{path}/review/{step}").status_code == 404


def test_given_loopback_review_when_posting_then_token_and_same_origin_are_required(
    backlog_review_client, sqlite_engine
):
    client, path = backlog_review_client(host="127.0.0.1")
    form = {"action": "accept", "rationale": "Ready"}
    preview = f"{path}/review/preview"
    confirm = f"{path}/review/confirm"
    for endpoint in (preview, confirm):
        assert client.post(endpoint, data=form, headers={"Authorization": ""}).status_code == 401
        assert (
            client.post(endpoint, data=form, headers={"Origin": "http://foreign.test"}).status_code
            == 403
        )
        assert (
            client.post(
                endpoint, data=form, headers={"Referer": "http://foreign.test/"}
            ).status_code
            == 403
        )
    origin = client.headers.pop("Origin")
    assert client.post(preview, data=form).status_code == 403
    assert client.post(preview, data=form, headers={"Referer": origin + path}).status_code == 200
    for endpoint in (preview, confirm):
        assert client.get(endpoint, params=form).status_code == 405
    with Session(sqlite_engine) as session:
        assert session.scalars(select(BacklogCandidateDisposition)).all() == []


def _review_confirmation(client, path, **choices):
    form = {"action": "accept", "rationale": "Reviewed <evidence>", **choices}
    preview = client.post(f"{path}/review/preview", data=form)
    assert preview.status_code == 200
    assert "Reviewed &lt;evidence&gt;" in preview.text
    [ticket] = re.findall(r'name="confirmation" value="([^"]+)"', preview.text)
    return preview, {**form, "confirmation": ticket}


def test_given_review_preview_when_confirmed_then_only_one_web_disposition_is_recorded(
    backlog_review_client, sqlite_engine, monkeypatch
):
    def unexpected_task_write(*args, **kwargs):
        pytest.fail("A disposition alone must not access the task store")

    monkeypatch.setattr(
        "rumen.backlog_mining.promotion.PromotionExecutor._run", unexpected_task_write
    )
    client, path = backlog_review_client(host="localhost")
    detail = client.get(path)
    assert "hx-headers=" in detail.text
    assert "synthetic-review-token" not in detail.text
    for choice in ("create_task", "promote"):
        [control] = re.findall(rf"<input[^>]+name=\"{choice}\"[^>]*>", detail.text)
        assert "checked" not in control
    preview, form = _review_confirmation(client, path)
    assert "No task write" in preview.text
    with Session(sqlite_engine) as session:
        assert session.scalars(select(BacklogCandidateDisposition)).all() == []
    confirm = f"{path}/review/confirm"
    assert client.post(confirm, data={**form, "rationale": "Changed"}).status_code == 422
    for _ in range(2):
        assert client.post(confirm, data=form).status_code == 200
    with Session(sqlite_engine) as session:
        [frame] = session.scalars(select(BacklogCandidateDisposition)).all()
        assert (frame.actor, frame.action, frame.rationale) == (
            "web",
            "accept",
            "Reviewed <evidence>",
        )
        assert isinstance(frame.created_at, datetime)


@pytest.fixture
def fake_web_tasks(monkeypatch):
    tasks = {}
    commands = []
    original_run = subprocess.run

    def fake_run(command, **kwargs):
        if command[0] != "bd":
            return original_run(command, **kwargs)
        _, verb, *args = command
        commands.append((verb, args))
        if verb == "list":
            status = args[args.index("--status") + 1] if "--status" in args else None
            result = [task for task in tasks.values() if status is None or task["status"] == status]
        elif verb == "show":
            result = [tasks[args[0]]]
        else:
            assert verb == "create"
            fields = dict(zip(args[::2], args[1::2], strict=True))
            result = "DEMO-2"
            tasks[result] = {
                "id": result,
                "title": fields["--title"],
                "status": "open",
                "priority": int(fields["--priority"]),
                "labels": fields["--labels"].split(","),
                "description": fields["--description"],
                "external_ref": fields["--external-ref"],
            }
        return subprocess.CompletedProcess(command, 0, json.dumps(result), "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    return tasks, commands


@pytest.mark.parametrize("related", [False, True])
def test_given_task_write_when_confirmed_twice_then_one_task_has_review_defaults(
    backlog_review_client, sqlite_engine, fake_web_tasks, related
):
    tasks, commands = fake_web_tasks
    client, path = backlog_review_client()
    candidate_id = path.rsplit("/", 1)[1]
    if related:
        tasks["DEMO-1"] = {"id": "DEMO-1", "title": "Existing", "status": "open"}
    choices = (
        {"promote": "yes", "existing_task": "fake:DEMO-1"} if related else {"create_task": "yes"}
    )
    preview, form = _review_confirmation(client, path, **choices)
    assert "P3" in preview.text and "source:backlog-mining" in preview.text
    assert "Review &lt;draft&gt;" in preview.text
    assert commands == []
    confirm = f"{path}/review/confirm"
    for _ in range(2):
        response = client.post(confirm, data=form)
        assert response.status_code == 200
        assert "completed" in response.text
    task = tasks["DEMO-2"]
    assert (task["priority"], task["labels"]) == (3, ["source:backlog-mining"])
    assert f"Candidate ID: {candidate_id}" in task["description"]
    [create] = [args for verb, args in commands if verb == "create"]
    assert "--assignee" not in create
    assert ("--deps" in create) is related
    with Session(sqlite_engine) as session:
        [frame] = session.scalars(select(BacklogCandidateDisposition)).all()
        assert frame.actor == "web"


def test_given_status_source_when_opening_index_then_page_renders_runs(serve, monkeypatch):
    monkeypatch.setattr(
        mcp_tools,
        "get_feed_status",
        lambda session: {
            "runs": [{"source": "Source <tag>", "status": "completed", "high_water_mark": "123"}],
            "maintenance": [],
            "stale_views": [],
        },
    )

    assert main(["web"]) == 0
    [(client, host, port)] = serve
    assert (host, port) == ("127.0.0.1", 8000)
    response = client.get("/")
    assert response.status_code == 200
    assert "Run status" in response.text
    assert "Source &lt;tag&gt;" in response.text
    assert "completed" in response.text
    assert "123" in response.text
    assert 'src="/static/htmx-2.0.10.min.js"' in response.text


def test_given_missing_fastapi_when_launching_web_then_cli_names_extra(monkeypatch, capsys):
    monkeypatch.delitem(sys.modules, "rumen.web.app", raising=False)
    monkeypatch.setitem(sys.modules, "fastapi", None)
    monkeypatch.delenv("RUMEN_DB_DSN", raising=False)

    assert main(["web"]) == 1
    assert "rumen[web]" in capsys.readouterr().err


@pytest.fixture
def items_client(serve, sqlite_engine):
    assert main(["web"]) == 0
    [(client, _, _)] = serve
    with Session(sqlite_engine) as session:
        session.add(FeedView(name="Research", filter_json={"category": ["paper"]}))
        for day, source, title, category, score, content in [
            (1, "blog", "Earlier <tool>", "tool", 0.9, None),
            (2, "archive", "Middle paper", "paper", 0.5, "Results on vector search"),
            (3, "blog", "Latest paper", "paper", None, None),
        ]:
            published = datetime(2026, 7, day, tzinfo=UTC)
            url = f"https://example.test/{day}"
            entity_id = None
            if score is not None:
                entity = TopicEntity(
                    canonical_title=title,
                    canonical_url=url,
                    earliest_seen=published,
                    relevance_score=score,
                )
                session.add(entity)
                session.flush()
                entity_id = entity.id
            session.add(
                FeedItem(
                    source=source,
                    source_id=str(day),
                    title=title,
                    url=url,
                    category=category,
                    published_at=published,
                    content=content,
                    topic_entity_id=entity_id,
                )
            )
        session.commit()
    return client


def _row_ids(response):
    assert response.status_code == 200
    return re.findall(r'<tr id="item-(\d+)">', response.text)


def test_given_feed_items_when_opening_items_then_page_lists_and_links_them(items_client):
    assert 'href="/items"' in items_client.get("/").text
    response = items_client.get("/items")
    assert _row_ids(response) == ["3", "2", "1"]
    assert "Earlier &lt;tool&gt;" in response.text
    assert 'href="https://example.test/1"' in response.text
    assert 'hx-post="/items/1/rating/1"' in response.text
    assert 'hx-post="/items/3/rating/' not in response.text


def test_given_feed_items_when_sorting_then_page_reorders_rows(items_client):
    assert _row_ids(items_client.get("/items", params={"sort": "published_at"})) == ["3", "2", "1"]
    assert _row_ids(items_client.get("/items", params={"sort": "score"})) == ["1", "2", "3"]
    assert _row_ids(items_client.get("/items", params={"sort": "source"})) == ["2", "3", "1"]


def test_given_feed_items_when_filtering_then_page_shows_matching_rows(items_client):
    assert _row_ids(items_client.get("/items", params={"view": "Research"})) == ["3", "2"]
    assert _row_ids(items_client.get("/items", params={"category": "tool"})) == ["1"]
    assert _row_ids(items_client.get("/items", params={"source": "archive"})) == ["2"]
    assert _row_ids(items_client.get("/items", params={"q": "VECTOR search"})) == ["2"]
    assert _row_ids(items_client.get("/items", params={"view": "Research", "source": "blog"})) == [
        "3"
    ]
    assert _row_ids(items_client.get("/items", params={"q": "%"})) == []


def test_given_over_limit_when_filtering_and_sorting_then_limit_applies_to_ordered_matches(
    items_client, sqlite_engine
):
    with Session(sqlite_engine) as session:
        session.add_all(
            FeedItem(
                source="archive",
                source_id=f"extra-{index}",
                title=f"Extra item {index}",
                url="https://example.test/extra",
                published_at=datetime(2026, 8, 1, tzinfo=UTC),
            )
            for index in range(101)
        )
        session.commit()
    response = items_client.get("/items", params={"source": "archive", "sort": "published_at"})
    rows = _row_ids(response)
    assert len(rows) == 100
    assert rows[0] == "104"
    assert "Showing the first 100 matches" in response.text


def test_given_grouped_item_when_rated_then_updated_row_and_feedback_persist(
    items_client, sqlite_engine
):
    response = items_client.post("/items/1/rating/1", headers={"HX-Request": "true"})
    assert _row_ids(response) == ["1"]
    assert response.text.strip().startswith('<tr id="item-1">')
    assert "Rating: Valuable" in response.text
    assert "Rating: Valuable" in items_client.get("/items").text
    with Session(sqlite_engine) as session:
        feedback = session.scalars(select(FeedFeedback)).one()
        assert feedback.rating == 1
        assert feedback.topic_entity_id == session.get(FeedItem, 1).topic_entity_id


def test_given_invalid_rating_or_missing_htmx_header_when_posted_then_no_feedback(
    items_client, sqlite_engine
):
    headers = {"HX-Request": "true"}
    assert items_client.post("/items/1/rating/2", headers=headers).status_code == 422
    assert items_client.post("/items/1/rating/1").status_code == 422
    assert items_client.post("/items/3/rating/1", headers=headers).status_code == 422
    assert items_client.post("/items/999/rating/1", headers=headers).status_code == 404
    with Session(sqlite_engine) as session:
        assert session.scalars(select(FeedFeedback)).all() == []


def test_given_token_when_requesting_items_routes_then_bearer_is_required(serve, tmp_path):
    token = "synthetic-items-test-token"
    config = tmp_path / "web.json"
    config.write_text(
        json.dumps({"classifier_escalation_alarm_threshold": 0.25, "web": {"auth_token": token}})
    )
    assert main(["web", "--config", str(config)]) == 0
    [(client, _, _)] = serve
    headers = {"HX-Request": "true"}
    assert client.get("/items").status_code == 401
    assert client.post("/items/1/rating/1", headers=headers).status_code == 401
    headers["Authorization"] = f"Bearer {token}"
    assert client.get("/items", headers=headers).status_code == 200
    assert client.post("/items/1/rating/1", headers=headers).status_code == 404


def test_given_saved_views_when_switching_tabs_then_shared_item_rows_are_swapped(
    items_client, sqlite_engine
):
    with Session(sqlite_engine) as session:
        session.add(
            FeedView(name="Tools & Releases", filter_json={"category": ["tool"]}, is_default=1)
        )
        session.commit()

    assert 'href="/views"' in items_client.get("/").text
    page = items_client.get("/views")
    assert _row_ids(page) == ["1"]
    assert 'aria-current="page">Tools &amp; Releases</a>' in page.text
    assert 'hx-target="#saved-view-panel"' in page.text
    [research_url] = re.findall(r'hx-get="([^"]+view=Research)"', page.text)
    [tools_url] = re.findall(r'hx-get="([^"]+view=Tools[^"]+)"', page.text)

    headers = {"HX-Request": "true"}
    fragment = items_client.get(unescape(research_url), headers=headers)
    assert _row_ids(fragment) == ["3", "2"]
    assert fragment.text.lstrip().startswith('<div id="saved-view-panel">')
    assert 'aria-current="page">Research</a>' in fragment.text
    assert 'hx-post="/items/2/rating/1"' in fragment.text
    assert _row_ids(items_client.get(unescape(tools_url), headers=headers)) == ["1"]
    assert _row_ids(items_client.get(unescape(research_url))) == ["3", "2"]
    assert items_client.get("/views?view=Missing", headers=headers).status_code == 422


def test_given_no_marked_default_when_opening_views_then_all_items_is_the_default(items_client):
    assert _row_ids(items_client.get("/views")) == ["3", "2", "1"]
    assert _row_ids(items_client.get("/views", params={"view": "Research"})) == ["3", "2"]


def test_given_no_saved_views_when_opening_views_then_page_shows_the_all_items_fallback(serve):
    assert main(["web"]) == 0
    [(client, _, _)] = serve
    response = client.get("/views")
    assert _row_ids(response) == []
    assert "All items" in response.text
    assert "No matching items." in response.text


def test_given_saved_digests_when_opening_digest_then_latest_sections_are_expandable(
    items_client, sqlite_engine
):
    start = datetime(2026, 7, 1, tzinfo=UTC)
    end = datetime(2026, 7, 8, tzinfo=UTC)
    with Session(sqlite_engine) as session:
        session.add_all(
            [
                Digest(
                    period_start=start,
                    period_end=end,
                    generated_at=end,
                    content_json={
                        "active_tool_updates": [
                            {
                                "title": "New <tool>",
                                "summary": "A fixture summary.",
                                "action": "Try the new release.",
                                "source": "https://example.test/tool",
                            }
                        ],
                        "noise_suppressed": {"count": 4},
                    },
                    content_markdown="Fixture Markdown",
                ),
                Digest(
                    period_start=start,
                    period_end=end,
                    generated_at=start,
                    content_json={"active_tool_updates": [{"title": "Superseded digest entry"}]},
                    content_markdown="Older Markdown",
                ),
            ]
        )
        session.commit()

    assert 'href="/digest"' in items_client.get("/").text
    response = items_client.get("/digest")
    assert response.status_code == 200
    assert re.findall(r"<details>\s*<summary>(.*?)</summary>", response.text) == [
        "Active Tool Updates",
        "Immediate Techniques",
        "Horizon Developments",
        "Noise Suppressed (4)",
    ]
    assert 'href="https://example.test/tool">New &lt;tool&gt;</a>' in response.text
    assert "A fixture summary." in response.text
    assert "Try the new release." in response.text
    assert "Superseded digest entry" not in response.text


def test_given_no_digest_when_opening_digest_then_page_shows_empty_message(items_client):
    response = items_client.get("/digest")
    assert response.status_code == 200
    assert "No digest yet." in response.text
    assert "<details>" not in response.text


def test_given_token_when_requesting_views_and_digest_then_bearer_is_required(serve, tmp_path):
    token = "synthetic-views-digest-test-token"
    config = tmp_path / "web.json"
    config.write_text(
        json.dumps({"classifier_escalation_alarm_threshold": 0.25, "web": {"auth_token": token}})
    )
    assert main(["web", "--config", str(config)]) == 0
    [(client, _, _)] = serve

    for path, headers in [
        ("/views", {}),
        ("/views", {"HX-Request": "true"}),
        ("/digest", {}),
    ]:
        response = client.get(path, headers=headers)
        assert response.status_code == 401
        assert response.headers["WWW-Authenticate"] == "Bearer"
        response = client.get(path, headers={**headers, "Authorization": f"Bearer {token}"})
        assert response.status_code == 200
        assert response.headers["Cache-Control"] == "no-store"


def test_given_keywords_page_when_submitting_forms_then_add_edit_and_remove_persist(items_client):
    client = items_client
    headers = {"HX-Request": "true"}
    assert 'href="/keywords"' in client.get("/").text
    assert 'hx-post="/keywords/add"' in client.get("/keywords").text

    added = client.post(
        "/keywords/add",
        data={"keyword": " Vector & search ", "keyword_type": "include"},
        headers=headers,
    )
    assert added.status_code == 200
    assert added.text.lstrip().startswith('<li id="keyword-')
    [edit] = re.findall(r'hx-post="(/keywords/\d+/edit)"', added.text)
    assert 'value="Vector &amp; search"' in client.get("/keywords").text

    edited = client.post(
        edit, data={"keyword": "Unwanted", "keyword_type": "suppress"}, headers=headers
    )
    assert edited.status_code == 200
    assert 'value="Unwanted"' in edited.text
    [remove] = re.findall(r'hx-post="(/keywords/\d+/remove)"', edited.text)
    page = client.get("/keywords").text
    assert 'value="Unwanted"' in page
    assert '<option value="suppress" selected>' in page
    assert "Vector &amp; search" not in page

    deleted = client.post(remove, headers=headers)
    assert deleted.status_code == 200
    assert '<li id="keyword-' not in deleted.text
    assert 'value="Unwanted"' not in client.get("/keywords").text


def test_given_views_management_when_creating_renaming_and_deleting_then_shared_views_update(
    items_client, sqlite_engine
):
    client = items_client
    headers = {"HX-Request": "true"}
    assert 'href="/views/manage"' in client.get("/").text
    assert 'value="Research"' in client.get("/views/manage").text

    added = client.post(
        "/views/manage/create",
        data={"name": "Blog tools", "category": "tool", "source": "blog"},
        headers=headers,
    )
    assert added.status_code == 200
    [rename] = re.findall(r'hx-post="(/views/manage/\d+/rename)"', added.text)
    assert _row_ids(client.get("/views", params={"view": "Blog tools"})) == ["1"]

    renamed = client.post(rename, data={"name": "Tools / blog"}, headers=headers)
    assert renamed.status_code == 200
    assert 'value="Tools / blog"' in client.get("/views/manage").text
    assert client.get("/views", params={"view": "Blog tools"}).status_code == 422
    with Session(sqlite_engine) as session:
        assert [item["id"] for item in mcp_tools.get_feed_items(session, view="Tools / blog")] == [
            1
        ]
    [delete] = re.findall(r'hx-post="(/views/manage/\d+/delete)"', renamed.text)
    assert client.post(delete, headers=headers).status_code == 200
    assert client.get("/views", params={"view": "Tools / blog"}).status_code == 422


def test_given_invalid_management_input_when_posted_then_validation_message_is_returned(
    items_client,
):
    headers = {"HX-Request": "true"}
    keyword = {"keyword": "Search", "keyword_type": "include"}
    assert items_client.post("/keywords/add", data=keyword, headers=headers).status_code == 200
    for path, data, message in [
        ("/keywords/add", {"keyword": " ", "keyword_type": "include"}, "Keyword is required"),
        (
            "/keywords/add",
            {"keyword": "Invalid", "keyword_type": "other"},
            "Keyword type must be include or suppress",
        ),
        ("/keywords/add", keyword, "That keyword already exists"),
        ("/views/manage/create", {"name": ""}, "View name is required"),
        ("/views/manage/1/rename", {"name": " "}, "View name is required"),
        ("/views/manage/create", {"name": "Research"}, "A view with that name already exists"),
    ]:
        response = items_client.post(path, data=data, headers=headers)
        assert response.status_code == 422
        assert message in response.text
    keywords = items_client.get("/keywords").text
    assert "Invalid" not in keywords
    assert keywords.count('value="Search"') == 1
    assert items_client.get("/views/manage").text.count('value="Research"') == 1


_MANAGEMENT_POST_ROUTES = (
    "/keywords/add",
    "/keywords/1/edit",
    "/keywords/1/remove",
    "/views/manage/create",
    "/views/manage/1/rename",
    "/views/manage/1/delete",
)


def test_given_management_actions_when_requested_by_get_then_method_is_disallowed(items_client):
    for path in _MANAGEMENT_POST_ROUTES:
        response = items_client.get(path, params={"name": "Changed", "keyword": "Changed"})
        assert response.status_code == 405
        assert response.headers["Allow"] == "POST"
    assert items_client.post("/views/manage/1/delete").status_code == 422
    assert 'value="Research"' in items_client.get("/views/manage").text


def test_given_token_when_requesting_management_routes_then_bearer_is_required(serve, tmp_path):
    token = "synthetic-management-test-token"
    config = tmp_path / "web.json"
    config.write_text(
        json.dumps({"classifier_escalation_alarm_threshold": 0.25, "web": {"auth_token": token}})
    )
    assert main(["web", "--config", str(config)]) == 0
    [(client, _, _)] = serve
    for method, path in [
        ("GET", "/keywords"),
        ("GET", "/views/manage"),
        *(("POST", path) for path in _MANAGEMENT_POST_ROUTES),
    ]:
        response = client.request(method, path, headers={"HX-Request": "true"})
        assert response.status_code == 401
        assert response.headers["WWW-Authenticate"] == "Bearer"

    response = client.post(
        "/keywords/add",
        data={"keyword": "tools", "keyword_type": "include"},
        headers={"Authorization": f"Bearer {token}", "HX-Request": "true"},
    )
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    assert token not in response.text
