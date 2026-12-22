import json

import pytest

from rumen.cli import run
from rumen.embeddings import HashingEmbeddingProvider
from tests.graph.test_relational_graph import NOW, PAPER, REPO, assignment, pointer, topic


def test_given_cross_media_links_when_followed_then_cli_explains_direction_and_type(
    session, capsys, monkeypatch
):
    def unexpected_call(*args, **kwargs):
        pytest.fail("The graph must not call an embedding provider")

    monkeypatch.setattr(HashingEmbeddingProvider, "embed", unexpected_call)
    session.add_all(
        [
            pointer(1, url=PAPER, source="paperpile:example", link_metadata={"links": [REPO]}),
            pointer(2, url=REPO, source="github_stars"),
            pointer(3, source="youtube_playlist:example"),
        ]
    )
    session.commit()
    assert run(["feed", "items", "--limit", "3"], session) == 0
    assert {row["id"] for row in json.loads(capsys.readouterr().out)} == {1, 2, 3}
    assert run(["related-items", "2", "--relationship", "links_to"], session) == 0
    result = json.loads(capsys.readouterr().out)["results"][0]
    assert (result["id"], result["media_type"]) == (1, "paper")
    link = result["path"][0]
    assert (link["type"], link["from"], link["to"]) == ("links_to", "feed_item:1", "feed_item:2")
    assert link["evidence"][0]["pointer_id"] == 1
    assert run(["related-items", "3"], session) == 0
    assert json.loads(capsys.readouterr().out)["results"] == []


def test_given_a_cycle_and_broad_topic_when_read_then_cli_applies_bounds_deterministically(
    session, capsys
):
    session.add(topic(100))
    session.add_all(pointer(item_id) for item_id in range(1, 16))
    session.flush()
    session.add_all(assignment(item_id, 100) for item_id in range(1, 16))
    session.commit()

    def read(*args):
        assert run(["related-items", "1", *args], session) == 0
        return json.loads(capsys.readouterr().out)

    assert read("--hops", "1")["results"] == []
    assert [row["id"] for row in read("--expansion", "3")["results"]] == [2, 3]
    bounded = read("--limit", "1", "--relationship", "about")
    assert [row["id"] for row in bounded["results"]] == [2]
    assert bounded == read("--limit", "1", "--relationship", "about")


def test_given_unavailable_seeds_when_read_then_cli_returns_identical_response(session, capsys):
    session.add_all(
        [
            pointer(1, source="likes:personal"),
            pointer(2, source_deleted_at=NOW, status="deleted"),
        ]
    )
    session.commit()
    for seed in ("1", "2", "3"):
        assert run(["related-items", seed], session) == 1
        assert capsys.readouterr() == ("", "error: item unavailable\n")


@pytest.mark.parametrize(
    "args",
    [("--limit", "0"), ("--hops", "999"), ("--expansion", "-1"), ("--relationship", "similarity")],
)
def test_given_invalid_graph_options_when_read_then_cli_exposes_no_graph_data(
    session, capsys, args
):
    session.add(pointer(1, author="Private seed"))
    session.commit()
    with pytest.raises(SystemExit) as exc:
        run(["related-items", "1", *args], session)
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "error:" in captured.err
    assert "Private seed" not in captured.err
