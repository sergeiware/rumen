from __future__ import annotations

import json
import re
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
OUTPUT = PACKAGE / "docs" / "cli-states"
PLACEHOLDER = "$SCRATCH"
ITEMS = {
    "create": {"title": "Plan the team offsite", "body": "venue and dates"},
    "append_to_existing": {
        "title": "Scheduler paper",
        "urls": ["http://example.com/papers/scheduler"],
    },
    "review": {"title": "Invoice export retries", "body": "billing export fails overnight"},
    "unavailable": {"title": "Plan the team offsite", "body": "venue and dates"},
}
_PRIVATE_PATH = re.compile(r"(?<![\w$])/(?:home|data|tmp|Users|var|srv|root|opt)/")


def command_prefix() -> tuple[list[str], str, dict[str, str]]:
    from beads_curate.inventory import store_environment

    env = store_environment()
    installed = shutil.which("beads-curate")
    if installed:
        return [installed], "beads-curate", env
    env["PYTHONPATH"] = str(PACKAGE / "src")
    return [sys.executable, "-m", "beads_curate"], "python -m beads_curate", env


def record(name: str, args: list[str], scratch: Path) -> int:
    prefix, shown, env = command_prefix()
    result = subprocess.run([*prefix, *args], capture_output=True, text=True, cwd=scratch, env=env)
    text = (
        (
            f"$ {shown} {' '.join(args)}\n"
            f"exit code: {result.returncode}\n"
            f"--- stdout\n{result.stdout}"
            f"--- stderr\n{result.stderr}"
        )
        .replace(str(scratch.resolve()), PLACEHOLDER)
        .replace(str(scratch), PLACEHOLDER)
    )
    if _PRIVATE_PATH.search(text) or socket.gethostname() in text:
        raise SystemExit(f"{name}: transcript still carries a path or host name; not written")
    (OUTPUT / f"{name}.txt").write_text(text)
    return result.returncode


def main() -> int:
    sys.path[:0] = [str(PACKAGE / "src"), str(PACKAGE / "tests")]
    from _bd_store import BD, init_store, seed

    if BD is None:
        sys.stderr.write("record_cli_states: bd is not installed\n")
        return 1
    OUTPUT.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="beads-curate-states-"))
    try:
        return _record_states(scratch, init_store, seed)
    finally:
        shutil.rmtree(scratch)


def _record_states(scratch: Path, init_store, seed) -> int:
    store = init_store(scratch)
    seed(store)
    codes = {}
    for index, (verdict, item) in enumerate(ITEMS.items(), start=1):
        item_file = scratch / f"item-{verdict}.json"
        item_file.write_text(json.dumps(item))
        target = scratch if verdict == "unavailable" else store
        codes[verdict] = record(
            f"0{index}-check-{verdict}",
            ["check", "--json", "--item", str(item_file), "--beads-dir", str(target)],
            scratch,
        )
    codes["sweep"] = record("05-sweep-dry-run", ["sweep", "--beads-dir", str(store)], scratch)
    codes["sweep_apply"] = record(
        "06-sweep-apply", ["sweep", "--beads-dir", str(store), "--apply"], scratch
    )
    expected = {
        "create": 0,
        "append_to_existing": 3,
        "review": 4,
        "unavailable": 5,
        "sweep": 0,
        "sweep_apply": 0,
    }
    sys.stdout.write(json.dumps({"exit_codes": codes, "expected": expected}) + "\n")
    return 0 if codes == expected else 1


if __name__ == "__main__":
    raise SystemExit(main())
