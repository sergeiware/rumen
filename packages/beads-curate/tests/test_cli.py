from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from _bd_store import PACKAGE_SRC, create, init_store, needs_bd, run_cli

jsonschema = pytest.importorskip("jsonschema")

SCHEMA = json.loads(
    (PACKAGE_SRC / "beads_curate" / "schemas" / "curation-check-1.schema.json").read_text()
)

EXISTING = [
    {
        "id": "PRB-1",
        "title": "Read the scheduler paper",
        "status": "open",
        "issue_type": "task",
        "description": "queue fairness",
        "metadata": {"source_url": "https://example.com/paper"},
    },
    {
        "id": "PRB-2",
        "title": "login redirect loop mobile safari",
        "status": "open",
        "issue_type": "task",
        "description": "session cookie expires",
    },
    {
        "id": "PRB-3",
        "title": "Rotate signing keys",
        "status": "closed",
        "issue_type": "task",
        "description": "every quarter",
    },
]
ITEMS = {
    "create": ({"title": "Water the tomatoes", "body": "garden"}, 0),
    "append_to_existing": ({"title": "Paper", "urls": ["https://www.example.com/paper/"]}, 3),
    "review": ({"title": "login redirect loop mobile", "body": "session cookie expires"}, 4),
}


def write(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload))
    return path


def snapshot_file(tmp_path: Path, **overrides) -> Path:
    payload = {
        "store": "PRB",
        "checked_at": datetime.now(UTC).isoformat(),
        "complete": True,
        "issues": EXISTING,
    }
    payload.update(overrides)
    return write(tmp_path / "inventory.json", payload)


def check_cli(tmp_path: Path, item: object, inventory: Path, *extra: str):
    item_file = write(tmp_path / "item.json", item)
    return run_cli(
        "check",
        "--json",
        "--item",
        str(item_file),
        "--inventory",
        str(inventory),
        *extra,
        cwd=tmp_path,
    )


@pytest.mark.parametrize("verdict", sorted(ITEMS))
def test_given_an_item_when_check_json_runs_then_one_schema_object_and_its_exit_code(
    tmp_path, verdict
):
    item, code = ITEMS[verdict]

    result = check_cli(tmp_path, item, snapshot_file(tmp_path))

    payload = json.loads(result.stdout)
    jsonschema.validate(payload, SCHEMA)
    assert payload["verdict"] == verdict
    assert result.returncode == code


@pytest.mark.parametrize(
    "overrides",
    [
        {"complete": False},
        {"checked_at": (datetime.now(UTC) - timedelta(days=1)).isoformat()},
        {"issues": "not a list"},
    ],
    ids=["incomplete", "stale", "malformed"],
)
def test_given_an_unusable_inventory_when_check_json_runs_then_unavailable_exit_5(
    tmp_path, overrides
):
    result = check_cli(tmp_path, ITEMS["create"][0], snapshot_file(tmp_path, **overrides))

    payload = json.loads(result.stdout)
    jsonschema.validate(payload, SCHEMA)
    assert payload["verdict"] == "unavailable"
    assert payload["reason"]
    assert result.returncode == 5


def test_given_a_missing_inventory_file_when_check_runs_then_unavailable_exit_5(tmp_path):
    result = check_cli(tmp_path, ITEMS["create"][0], tmp_path / "absent.json")

    assert json.loads(result.stdout)["verdict"] == "unavailable"
    assert result.returncode == 5


def test_given_a_directory_without_a_store_when_check_runs_then_unavailable_exit_5(tmp_path):
    item_file = write(tmp_path / "item.json", ITEMS["create"][0])

    result = run_cli(
        "check", "--json", "--item", str(item_file), "--beads-dir", str(tmp_path), cwd=tmp_path
    )

    assert json.loads(result.stdout)["verdict"] == "unavailable"
    assert result.returncode == 5


def test_given_an_item_on_stdin_when_check_runs_then_it_is_read(tmp_path):
    result = run_cli(
        "check",
        "--json",
        "--item",
        "-",
        "--inventory",
        str(snapshot_file(tmp_path)),
        cwd=tmp_path,
        stdin=json.dumps(ITEMS["append_to_existing"][0]),
    )

    assert result.returncode == 3
    assert json.loads(result.stdout)["duplicate_of"] == {"store": "PRB", "key": "PRB-1"}


@pytest.mark.parametrize("item", [{"body": "no title"}, ["not", "an", "object"]])
def test_given_an_invalid_item_when_check_runs_then_usage_exit_2(tmp_path, item):
    result = check_cli(tmp_path, item, snapshot_file(tmp_path))

    assert result.returncode == 2
    assert result.stdout == ""


@needs_bd
def test_given_a_real_store_when_check_json_runs_then_it_reads_the_store(tmp_path):
    store = init_store(tmp_path)
    key = create(store, "Saved post", "notes", metadata={"source_url": "https://example.com/p/1"})
    item_file = write(tmp_path / "item.json", {"title": "Post", "urls": ["http://example.com/p/1"]})

    result = run_cli(
        "check", "--json", "--item", str(item_file), "--beads-dir", str(store), cwd=tmp_path
    )

    payload = json.loads(result.stdout)
    jsonschema.validate(payload, SCHEMA)
    assert result.returncode == 3
    assert payload["duplicate_of"] == {"store": "PRB", "key": key}
    assert payload["inventory"]["complete"] is True
