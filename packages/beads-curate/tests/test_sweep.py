from __future__ import annotations

import json
from pathlib import Path

import pytest
from _bd_store import (
    PACKAGE_SRC,
    PRESERVED_BLOCK,
    bd,
    create,
    init_store,
    logged_verbs,
    logging_bd,
    needs_bd,
    run_cli,
    seed,
    show,
)

from beads_curate.findings import (
    PRINCIPALS,
    REVIEW_LABEL,
    PrivacyError,
    validate_block,
)

UNCHANGED_FIELDS_IGNORED = {"labels", "metadata", "updated_at", "revision"}
LINK_FIELDS = {"dependencies", "dependents"}
CURATION_SCHEMA = json.loads(
    (PACKAGE_SRC / "beads_curate" / "schemas" / "curation-1.schema.json").read_text()
)
PRESERVED_FIELDS = ("proposals", "history", "dismissed")


def snapshot(store: Path) -> dict[str, dict[str, object]]:
    rows = json.loads(bd(store, "list", "--all", "--json", "--limit", "0"))
    return {row["id"]: show(store, row["id"]) for row in rows}


def curation(row: dict[str, object]) -> dict[str, object]:
    return (row.get("metadata") or {}).get("curation") or {}


def targets(row: dict[str, object], kind: str) -> set[str]:
    return {
        finding["target"]["key"]
        for finding in curation(row).get("findings", [])
        if finding["kind"] == kind and finding["target"]
    }


def edges(links: object) -> list[tuple[object, object]]:
    return sorted(
        (
            link.get("depends_on_id") or link.get("id"),
            link.get("dependency_type") or link.get("type"),
        )
        for link in links or []
    )


def comparable(row: dict[str, object]) -> dict[str, object]:
    fields = {k: v for k, v in row.items() if k not in UNCHANGED_FIELDS_IGNORED | LINK_FIELDS}
    fields["links"] = {name: edges(row.get(name)) for name in sorted(LINK_FIELDS)}
    fields["metadata"] = {k: v for k, v in (row.get("metadata") or {}).items() if k != "curation"}
    return fields


def test_given_rows_differing_only_inside_an_embedded_link_row_then_they_compare_equal():
    link = {"id": "PRB-9", "dependency_type": "parent-child", "labels": [], "metadata": {}}
    swept_link = dict(link, labels=[REVIEW_LABEL], metadata={"curation": {"findings": []}})
    row = {"id": "PRB-1", "title": "T", "dependencies": [link], "metadata": {"a": 1}}

    assert comparable(dict(row, dependencies=[swept_link])) == comparable(row)


@pytest.mark.parametrize(
    "change",
    [
        {"title": "Changed"},
        {"priority": 1},
        {"metadata": {"a": 2}},
        {"metadata": {"a": 1, "b": 1}},
        {"dependencies": [{"id": "PRB-8", "dependency_type": "parent-child"}]},
        {"dependencies": [{"id": "PRB-9", "dependency_type": "blocks"}]},
        {"dependencies": []},
        {"dependents": [{"id": "PRB-7", "dependency_type": "parent-child"}]},
    ],
)
def test_given_rows_differing_in_any_other_field_then_they_compare_unequal(change):
    link = {"id": "PRB-9", "dependency_type": "parent-child", "labels": []}
    row = {"id": "PRB-1", "title": "T", "priority": 2, "dependencies": [link], "metadata": {"a": 1}}

    assert comparable(dict(row, **change)) != comparable(row)


@pytest.fixture
def seeded(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    store = init_store(tmp_path)
    return store, seed(store)


@needs_bd
def test_given_a_seeded_store_when_sweep_applies_then_findings_and_labels_match(seeded, tmp_path):
    store, keys = seeded
    before = snapshot(store)

    applied = run_cli("sweep", "--beads-dir", str(store), "--apply", "--json", cwd=tmp_path)

    assert applied.returncode == 0, applied.stderr
    after = snapshot(store)
    assert targets(after[keys["dup_a"]], "exact_content_duplicate") == {keys["dup_b"]}
    assert targets(after[keys["url_a"]], "exact_url_duplicate") == {keys["url_b"]}
    assert targets(after[keys["url_b"]], "exact_url_duplicate") == {keys["url_a"]}
    assert targets(after[keys["orphan"]], "suggested_parent") == {keys["epic"]}
    for key in (keys["dup_a"], keys["dup_b"], keys["url_a"], keys["url_b"], keys["orphan"]):
        assert REVIEW_LABEL in (after[key].get("labels") or [])
    assert REVIEW_LABEL not in (after[keys["stale_label"]].get("labels") or [])
    assert curation(after[keys["closed"]]) == {}
    assert (
        after[keys["url_a"]]["metadata"]["source_url"]
        == before[keys["url_a"]]["metadata"]["source_url"]
    )
    for key, row in before.items():
        assert comparable(after[key]) == comparable(row), key


@needs_bd
def test_given_a_swept_store_when_swept_again_then_it_makes_zero_writes(seeded, tmp_path):
    store, _ = seeded
    before_first = snapshot(store)
    first = run_cli("sweep", "--beads-dir", str(store), "--apply", "--json", cwd=tmp_path)
    assert first.returncode == 0, first.stderr
    assert json.loads(first.stdout)["writes"]
    after_first = snapshot(store)
    assert after_first != before_first
    wrapper, log = logging_bd(tmp_path)

    second = run_cli(
        "sweep", "--beads-dir", str(store), "--apply", "--json", "--bd", str(wrapper), cwd=tmp_path
    )

    assert second.returncode == 0, second.stderr
    assert json.loads(second.stdout)["writes"] == []
    assert "update" not in logged_verbs(log)
    assert "label" not in logged_verbs(log)
    assert snapshot(store) == after_first


@needs_bd
def test_given_a_store_when_sweep_runs_without_apply_then_it_writes_nothing(seeded, tmp_path):
    store, keys = seeded
    wrapper, log = logging_bd(tmp_path)

    dry = run_cli("sweep", "--beads-dir", str(store), "--json", "--bd", str(wrapper), cwd=tmp_path)

    assert dry.returncode == 0, dry.stderr
    planned = {write["key"] for write in json.loads(dry.stdout)["writes"]}
    assert keys["dup_a"] in planned
    assert "update" not in logged_verbs(log)


@needs_bd
def test_given_a_swept_store_when_blocks_are_read_then_every_principal_is_fixed(seeded, tmp_path):
    store, _ = seeded
    assert run_cli("sweep", "--beads-dir", str(store), "--apply", cwd=tmp_path).returncode == 0

    blocks = [curation(row) for row in snapshot(store).values() if curation(row)]

    jsonschema = pytest.importorskip("jsonschema")
    assert any(block["history"] and block["dismissed"] for block in blocks)
    for block in blocks:
        actors = [entry["actor"] for entry in [*block["history"], *block["dismissed"]]]
        actors += [proposal["proposed_by"] for proposal in block["proposals"]]
        assert set(actors) <= PRINCIPALS
        jsonschema.validate(block, CURATION_SCHEMA)
        validate_block(block)


@needs_bd
def test_given_a_finding_whose_cause_is_gone_when_swept_then_it_is_removed_and_label_follows(
    seeded, tmp_path
):
    store, keys = seeded

    result = run_cli("sweep", "--beads-dir", str(store), "--apply", cwd=tmp_path)

    assert result.returncode == 0, result.stderr
    row = show(store, keys["stale_label"])
    assert curation(row)["findings"] == []
    assert REVIEW_LABEL not in (row.get("labels") or [])


@needs_bd
def test_given_proposals_history_and_dismissed_when_swept_then_they_survive_byte_for_byte(
    seeded, tmp_path
):
    store, keys = seeded

    result = run_cli("sweep", "--beads-dir", str(store), "--apply", cwd=tmp_path)

    assert result.returncode == 0, result.stderr
    stored = curation(show(store, keys["stale_label"]))
    for field in PRESERVED_FIELDS:
        assert json.dumps(stored[field], sort_keys=True) == json.dumps(
            PRESERVED_BLOCK[field], sort_keys=True
        )


@needs_bd
def test_given_a_dismissed_finding_when_sweep_applies_then_it_is_not_added_again(tmp_path):
    store = init_store(tmp_path)
    first = create(store, "Rotate signing keys", "Rotate the signing keys every quarter")
    second = create(store, "Rotate signing keys", "Rotate the signing keys every quarter")
    dismissal = {
        "kind": "exact_content_duplicate",
        "target": {"store": "PRB", "key": second},
        "at": "2026-12-14T11:40:00Z",
        "actor": "human:owner",
    }
    existing = {
        "schema": "curation/1",
        "findings": [],
        "proposals": [],
        "history": [],
        "dismissed": [dismissal],
    }
    bd(store, "update", first, "--metadata", json.dumps({"curation": existing}))

    result = run_cli("sweep", "--beads-dir", str(store), "--apply", cwd=tmp_path)

    assert result.returncode == 0, result.stderr
    assert targets(show(store, second), "exact_content_duplicate") == {first}
    swept = curation(show(store, first))
    assert all(finding["target"] != dismissal["target"] for finding in swept["findings"])
    assert swept["dismissed"] == [dismissal]


@pytest.fixture(scope="module")
def failure_store(tmp_path_factory) -> tuple[Path, dict[str, dict[str, object]]]:
    root = tmp_path_factory.mktemp("failure")
    store = init_store(root)
    seed(store)
    return store, snapshot(store)


@needs_bd
@pytest.mark.parametrize("mode", ["exit", "junk"])
@pytest.mark.parametrize("command", ["duplicates", "find-duplicates", "lint"])
def test_given_a_bd_command_failing_when_sweep_applies_then_it_names_it_and_writes_nothing(
    failure_store, tmp_path, command, mode
):
    store, before = failure_store
    wrapper, log = logging_bd(tmp_path, fail_on=command, mode=mode)

    result = run_cli(
        "sweep", "--beads-dir", str(store), "--apply", "--bd", str(wrapper), cwd=tmp_path
    )

    assert result.returncode != 0
    assert f"bd {command}" in result.stderr
    assert command in logged_verbs(log)
    assert "update" not in logged_verbs(log)
    assert snapshot(store) == before


def block(**overrides) -> dict[str, object]:
    value = {
        "schema": "curation/1",
        "findings": [
            {
                "kind": "near_duplicate",
                "target": {"store": "PRB", "key": "PRB-2"},
                "score": 0.6,
                "detail": "similarity",
            }
        ],
        "proposals": [],
        "history": [
            {
                "at": "2026-12-14T12:00:00Z",
                "actor": "check:beads-curate",
                "action": "finding_added",
                "proposal_id": None,
                "finding_kind": "near_duplicate",
                "target": {"store": "PRB", "key": "PRB-2"},
                "rationale": "duplicate confirmed",
            }
        ],
        "dismissed": [],
    }
    value.update(overrides)
    return value


def test_given_a_block_of_ids_kinds_and_scores_when_validated_then_it_passes():
    validate_block(block())


@pytest.mark.parametrize(
    "text",
    [
        "seen on build-01.internal",
        "fetched from 10.0.4.17",
        "ran on localhost",
        "read /srv/notes/plan.md",
        "see ~/notes",
        "copied from C:\\work\\notes",
        "filed by agent-7@runner",
    ],
)
def test_given_a_block_with_private_text_when_validated_then_it_is_rejected(text):
    finding = {"kind": "near_duplicate", "target": None, "score": None, "detail": text}

    with pytest.raises(PrivacyError):
        validate_block(block(findings=[finding]))


def test_given_a_block_with_a_denied_bare_host_name_when_validated_then_it_is_rejected():
    finding = {"kind": "near_duplicate", "target": None, "score": None, "detail": "from ci-box-3"}

    with pytest.raises(PrivacyError):
        validate_block(block(findings=[finding]), deny_terms=["ci-box-3"])


@pytest.mark.parametrize("actor", ["worker-session", "agent-7@runner", "human:someone"])
def test_given_a_block_whose_actor_is_not_a_fixed_principal_when_validated_then_rejected(actor):
    history = [dict(block()["history"][0], actor=actor)]

    with pytest.raises(PrivacyError):
        validate_block(block(history=history))


def test_given_a_proposal_by_an_unknown_principal_when_validated_then_rejected():
    proposal = {
        "id": "p1",
        "kind": "parent",
        "target": {"store": "PRB", "key": "PRB-9"},
        "payload": {},
        "rationale": "shared terms",
        "proposed_by": "ai:other",
        "proposed_at": "2026-12-14T12:00:00Z",
        "state": "open",
    }

    with pytest.raises(PrivacyError):
        validate_block(block(proposals=[proposal]))


@needs_bd
def test_given_an_existing_block_with_private_text_when_sweep_adds_then_nothing_is_written(
    tmp_path,
):
    store = init_store(tmp_path)
    leaky = {
        "schema": "curation/1",
        "findings": [],
        "proposals": [],
        "history": [
            {
                "at": "2026-12-14T12:00:00Z",
                "actor": "human:owner",
                "action": "dismissed",
                "proposal_id": None,
                "finding_kind": None,
                "target": None,
                "rationale": "see build-01.internal",
            }
        ],
        "dismissed": [],
    }
    create(store, "Rotate signing keys", "Rotate the keys", metadata={"curation": leaky})
    create(store, "Rotate signing keys", "Rotate the keys")
    before = snapshot(store)

    result = run_cli("sweep", "--beads-dir", str(store), "--apply", cwd=tmp_path)

    assert result.returncode != 0
    assert "nothing written" in result.stderr
    assert snapshot(store) == before
