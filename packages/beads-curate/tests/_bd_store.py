from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from beads_curate.findings import REVIEW_LABEL
from beads_curate.inventory import store_environment

BD = shutil.which("bd")
PACKAGE_SRC = Path(__file__).resolve().parents[1] / "src"

needs_bd = pytest.mark.skipif(
    BD is None,
    reason="bd (Beads CLI) is not installed, so no temporary Beads store can be created",
)


def bd(store: Path, *args: str) -> str:
    completed = subprocess.run(
        [BD, "-C", str(store), *args],
        check=True,
        capture_output=True,
        text=True,
        cwd=store,
        env=store_environment(),
    )
    return completed.stdout


def init_store(root: Path, prefix: str = "PRB") -> Path:
    store = root / "store"
    store.mkdir()
    subprocess.run(
        [BD, "init", "--prefix", prefix, "--non-interactive", "--skip-agents", "--skip-hooks"],
        check=True,
        capture_output=True,
        text=True,
        cwd=store,
        env=store_environment(),
    )
    return store


def create(
    store: Path,
    title: str,
    description: str = "",
    *,
    issue_type: str = "task",
    parent: str | None = None,
    labels: tuple[str, ...] = (),
    metadata: dict[str, object] | None = None,
    external_ref: str | None = None,
) -> str:
    args = ["create", "--title", title, "--type", issue_type]
    if description:
        args += ["--description", description]
    if parent:
        args += ["--parent", parent]
    if labels:
        args += ["--labels", ",".join(labels)]
    if external_ref:
        args += ["--external-ref", external_ref]
    if metadata is not None:
        args += ["--metadata", json.dumps(metadata)]
    return bd(store, *args, "--silent").strip()


def close(store: Path, key: str) -> None:
    bd(store, "close", key, "--reason", "done: test fixture")


def show(store: Path, key: str) -> dict[str, object]:
    return json.loads(bd(store, "show", key, "--json"))[0]


def run_cli(*args: str, cwd: Path, stdin: str | None = None) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PACKAGE_SRC)
    return subprocess.run(
        [sys.executable, "-m", "beads_curate", *args],
        capture_output=True,
        text=True,
        cwd=cwd,
        env=env,
        input=stdin,
    )


def logging_bd(root: Path, *, fail_on: str | None = None, mode: str = "exit") -> tuple[Path, Path]:
    log = root / "bd-calls.jsonl"
    script = root / "bd-wrapper"
    script.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "args = sys.argv[1:]\n"
        f"with open({str(log)!r}, 'a') as handle:\n"
        "    handle.write(json.dumps(args) + '\\n')\n"
        "verb = args[2] if args[:1] == ['-C'] else args[0]\n"
        f"if verb == {fail_on!r}:\n"
        f"    if {mode!r} == 'exit':\n"
        "        sys.exit(1)\n"
        "    sys.stdout.write('not json')\n"
        "    sys.exit(0)\n"
        f"os.execv({BD!r}, [{BD!r}, *args])\n"
    )
    script.chmod(0o755)
    return script, log


def logged_verbs(log: Path) -> list[str]:
    if not log.exists():
        return []
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    return [call[2] if call[:1] == ["-C"] else call[0] for call in calls]


PRESERVED_BLOCK = {
    "schema": "curation/1",
    "findings": [
        {
            "kind": "near_duplicate",
            "target": {"store": "PRB", "key": "PRB-gone"},
            "score": 0.7,
            "detail": "similarity",
        }
    ],
    "proposals": [
        {
            "id": "p1",
            "kind": "relates_to",
            "target": {"store": "PRB", "key": "PRB-gone"},
            "payload": {"edge": "related", "weight": 2},
            "rationale": "shared terms",
            "proposed_by": "ai:curation-pass",
            "proposed_at": "2026-12-14T11:00:00Z",
            "state": "rejected",
        }
    ],
    "history": [
        {
            "at": "2026-12-14T11:30:00Z",
            "actor": "human:owner",
            "action": "reject_proposal",
            "proposal_id": "p1",
            "finding_kind": None,
            "target": {"store": "PRB", "key": "PRB-gone"},
            "rationale": "not related",
        }
    ],
    "dismissed": [
        {
            "kind": "suggested_parent",
            "target": {"store": "PRB", "key": "PRB-old"},
            "at": "2026-12-14T11:40:00Z",
            "actor": "human:owner",
        }
    ],
}


def seed(store: Path) -> dict[str, str]:
    keys = {}
    keys["dup_a"] = create(store, "Rotate signing keys", "Rotate the signing keys every quarter")
    keys["dup_b"] = create(store, "Rotate signing keys", "Rotate the signing keys every quarter")
    keys["url_a"] = create(
        store,
        "Read the scheduler paper",
        "notes on queue fairness",
        metadata={"source_url": "https://www.example.com/papers/scheduler/?utm_source=feed"},
    )
    keys["url_b"] = create(
        store,
        "Summarise fairness results",
        "a different write-up entirely",
        external_ref="http://example.com/papers/scheduler",
    )
    keys["epic"] = create(store, "Invoice billing", "billing work", issue_type="epic")
    keys["child"] = create(store, "Invoice export format", "csv layout", parent=keys["epic"])
    keys["orphan"] = create(store, "Invoice export retries", "billing export fails at night")
    keys["stale_label"] = create(
        store,
        "Water the tomatoes",
        "garden chores\n\n## Acceptance Criteria\n- watered",
        labels=(REVIEW_LABEL,),
        metadata={"curation": PRESERVED_BLOCK},
    )
    keys["closed"] = create(store, "Rotate signing keys", "Rotate the signing keys every quarter")
    close(store, keys["closed"])
    return keys
