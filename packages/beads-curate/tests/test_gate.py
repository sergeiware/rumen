from __future__ import annotations

import ast
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1]
SOURCE = PACKAGE / "src"
TESTS = PACKAGE / "tests"
TEST_DEPENDENCIES = {"pytest", "jsonschema", "ruff", "_bd_store"}


def imported_roots(root: Path) -> set[str]:
    names = set()
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if isinstance(node, ast.Import):
                names.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names.add(node.module.split(".")[0])
    return names


def test_given_the_package_source_when_scanned_then_it_imports_only_the_stdlib_and_itself():
    foreign = imported_roots(SOURCE) - set(sys.stdlib_module_names) - {"beads_curate"}

    assert foreign == set()


def test_given_the_package_tests_when_scanned_then_they_import_no_rumen_or_harness_code():
    allowed = set(sys.stdlib_module_names) | {"beads_curate"} | TEST_DEPENDENCIES

    assert imported_roots(TESTS) - allowed == set()


def test_given_an_interpreter_without_site_packages_when_check_runs_then_it_works(tmp_path):
    item = tmp_path / "item.json"
    item.write_text(json.dumps({"title": "A new idea", "urls": ["https://example.com/a"]}))
    inventory = tmp_path / "inventory.json"
    inventory.write_text(
        json.dumps(
            {
                "store": "PRB",
                "checked_at": datetime.now(UTC).isoformat(),
                "complete": True,
                "issues": [
                    {
                        "id": "PRB-1",
                        "title": "Saved",
                        "status": "open",
                        "metadata": {"source_url": "https://example.com/a/"},
                    }
                ],
            }
        )
    )
    program = (
        "import sys\n"
        f"sys.path.insert(0, {str(SOURCE)!r})\n"
        "from beads_curate.cli import main\n"
        f"code = main(['check', '--json', '--item', {str(item)!r}, '--inventory', "
        f"{str(inventory)!r}])\n"
        "loaded = sorted(n for n in sys.modules if n.split('.')[0] in {'rumen', 'ai_harness'})\n"
        "sys.stderr.write(repr(loaded))\n"
        "sys.exit(code)\n"
    )

    result = subprocess.run(
        [sys.executable, "-I", "-S", "-c", program], capture_output=True, text=True, cwd=tmp_path
    )

    assert result.returncode == 3, result.stderr
    assert json.loads(result.stdout)["verdict"] == "append_to_existing"
    assert result.stderr == "[]"


@pytest.mark.parametrize("args", [["check"], ["format", "--check"]], ids=["lint", "format"])
def test_given_the_package_when_ruff_runs_then_it_is_clean(args):
    ruff = pytest.importorskip("ruff.__main__")

    result = subprocess.run(
        [ruff.find_ruff_bin(), *args, str(SOURCE), str(TESTS)],
        capture_output=True,
        text=True,
        cwd=PACKAGE,
    )

    assert result.returncode == 0, result.stdout + result.stderr
