"""Seed the tier-1 fit from existing labels and gate it on provisional gold."""

from __future__ import annotations

import json
from datetime import UTC, datetime

from rumen.models import FeedItem, ItemConcept, SkosConcept
from rumen.taxonomy.hmc.fit import load_bootstrap_examples
from rumen.taxonomy.hmc.gold_eval import load_gold_examples
from rumen.taxonomy.hmc.gold_sample import sample_for_adjudication


def _item(session, n: int, text: str) -> FeedItem:
    item = FeedItem(
        source="fixture",
        source_id=f"item-{n}",
        url=f"https://example.test/{n}",
        title=text,
        published_at=datetime(2026, 7, 19, tzinfo=UTC),
    )
    session.add(item)
    session.flush()
    return item


def _label(session, item: FeedItem, concept_id: int, method: str) -> None:
    session.add(
        ItemConcept(
            item_table="feed_items",
            item_id=item.id,
            concept_id=concept_id,
            facet="topic",
            confidence=0.9,
            method=method,
        )
    )


def _concepts(session) -> None:
    session.add_all(
        [
            SkosConcept(id=1, facet="topic", pref_label="Economy", scheme="fixture"),
            SkosConcept(id=2, facet="topic", pref_label="Science", scheme="fixture"),
        ]
    )


def test_seed_loader_when_seeding_then_reads_llm_and_rule_but_not_projection_or_gold_items(
    session,
) -> None:
    _concepts(session)
    llm, rule, projected, gold = (_item(session, n, f"story {n}") for n in range(4))
    _label(session, llm, 1, "llm")
    _label(session, rule, 2, "rule")
    _label(session, projected, 1, "projection:survivorship")
    _label(session, gold, 2, "llm")
    session.commit()
    exclude = {("feed_items", gold.id)}

    seeded = load_bootstrap_examples(
        session, facet="topic", seed_existing=True, exclude_items=exclude
    )
    unseeded = load_bootstrap_examples(session, facet="topic")

    assert sorted(e.key for e in seeded) == [
        f"feed_items:{llm.id}:1",
        f"feed_items:{rule.id}:2",
    ]
    assert unseeded == []


def test_gold_loader_when_item_has_human_and_provisional_label_then_human_wins(
    session, tmp_path
) -> None:
    _concepts(session)
    both, provisional_only = _item(session, 1, "both"), _item(session, 2, "provisional only")
    _label(session, both, 1, "human:cli")
    session.commit()
    gold_file = tmp_path / "gold.jsonl"
    rows = [
        {"item_table": "feed_items", "item_id": both.id, "facet": "topic", "concept_id": 2},
        {
            "item_table": "feed_items",
            "item_id": provisional_only.id,
            "facet": "topic",
            "concept_id": 2,
        },
    ]
    gold_file.write_text("\n".join(json.dumps({**r, "method": "gold:provisional"}) for r in rows))

    examples = load_gold_examples(session, facet="topic", provisional_path=gold_file)

    assert {e.item_key: e.concept_ids for e in examples} == {
        ("feed_items", both.id): frozenset({1}),
        ("feed_items", provisional_only.id): frozenset({2}),
    }


def test_gold_sample_when_labels_are_uneven_then_spreads_the_sample_over_concepts(session) -> None:
    _concepts(session)
    for n in range(6):
        _label(session, _item(session, n, f"economy {n}"), 1, "llm")
    _label(session, _item(session, 6, "science"), 2, "llm")
    session.commit()

    sample = sample_for_adjudication(session, facet="topic", count=4, seed=0)

    chosen = {row["item_id"] for row in sample["items"]}
    labels = {
        r.concept_id
        for r in session.query(ItemConcept).filter(ItemConcept.item_id.in_(chosen)).all()
    }
    assert len(chosen) == 4
    assert labels == {1, 2}


class _FakeTeacher:
    def __init__(self, replies: list[str]) -> None:
        self.replies = replies
        self.calls = 0

    def run(self, prompt: str) -> str:
        reply = self.replies[self.calls % len(self.replies)]
        self.calls += 1
        return reply


def test_teacher_pass_when_rerun_then_skips_done_items_and_drops_invalid_replies(
    session, tmp_path
) -> None:
    from rumen.taxonomy.bootstrap.llm_teacher import write_teacher_labels
    from rumen.taxonomy.legacy_crosswalk import ECONOMY

    items = [_item(session, n, f"story {n}") for n in range(3)]
    session.commit()
    out = tmp_path / "teacher.jsonl"
    good = json.dumps({"concept_id": ECONOMY.id, "confidence": 0.8})

    first = write_teacher_labels(items, _FakeTeacher([good, "not json", good]), out, workers=1)
    second = write_teacher_labels(items, _FakeTeacher([good]), out, workers=1)

    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert (first, second) == (2, 1)
    assert sorted(r["item_id"] for r in rows) == sorted(i.id for i in items)
    assert {r["concept_id"] for r in rows} == {ECONOMY.id}


def test_teacher_file_when_loaded_as_bootstrap_then_gold_items_are_excluded(
    session, tmp_path
) -> None:
    _concepts(session)
    train, gold = _item(session, 1, "train me"), _item(session, 2, "held out gold")
    session.commit()
    teacher = tmp_path / "teacher.jsonl"
    teacher.write_text(
        "\n".join(
            json.dumps(
                {
                    "item_table": "feed_items",
                    "item_id": i.id,
                    "facet": "topic",
                    "concept_id": 1,
                    "confidence": 0.9,
                    "method": "bootstrap:llm-teacher",
                }
            )
            for i in (train, gold)
        )
    )

    examples = load_bootstrap_examples(
        session,
        facet="topic",
        exclude_items={("feed_items", gold.id)},
        teacher_path=teacher,
    )

    assert [e.key for e in examples] == [f"feed_items:{train.id}:1"]


def test_teacher_pass_command_when_stored_concept_ids_differ_from_derived_then_writes_stored_ids(
    session, tmp_path
) -> None:
    import sys

    from rumen.cli import run

    _concepts(session)
    items = [_item(session, n, f"story {n}") for n in range(2)]
    _label(session, items[0], 1, "llm")
    _label(session, items[1], 2, "llm")
    session.commit()
    reply = json.dumps({"concept_id": 2, "confidence": 0.9})
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "sources": [],
                "classifier_escalation_alarm_threshold": 0.25,
                "llm_command": [sys.executable, "-c", f"print({reply!r})"],
            }
        )
    )
    out = tmp_path / "teacher.jsonl"

    code = run(
        ["teacher-pass", "--config", str(config), "--count", "2", "--out", str(out)], session
    )

    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert code == 0
    assert {row["concept_id"] for row in rows} == {2}
    assert len(rows) == 2
