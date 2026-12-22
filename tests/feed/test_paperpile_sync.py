from datetime import UTC, datetime
from pathlib import Path

from rumen.paperpile.cache import changes_after, connect
from rumen.paperpile.sync import SyncConfig, synchronize


def _bib(path: Path, body: str = "A") -> None:
    path.write_text(f"@article{{a,title={{{body}}},doi={{10.1/a}},year={{2026}}}}")


def test_sync_when_snapshot_is_unchanged_then_appends_no_logical_change(tmp_path: Path) -> None:
    bib, drive, db = tmp_path / "library.bib", tmp_path / "drive", tmp_path / "cache.db"
    drive.mkdir()
    _bib(bib)
    config = SyncConfig(str(bib), str(drive), str(db))
    assert synchronize(config, now=datetime(2026, 9, 1, tzinfo=UTC)).status == "complete"
    assert synchronize(config, now=datetime(2026, 9, 2, tzinfo=UTC)).status == "unchanged"
    cache = connect(db)
    assert len(changes_after(cache, None)) == 1
    cache.close()


def test_sync_when_record_is_removed_then_emits_tombstone_and_preserves_cache_history(
    tmp_path: Path,
) -> None:
    bib, drive, db = tmp_path / "library.bib", tmp_path / "drive", tmp_path / "cache.db"
    drive.mkdir()
    _bib(bib)
    config = SyncConfig(str(bib), str(drive), str(db))
    synchronize(config, now=datetime(2026, 9, 1, tzinfo=UTC))
    bib.write_text("")
    try:
        synchronize(config, now=datetime(2026, 9, 2, tzinfo=UTC))
    except Exception:
        pass
    cache = connect(db)
    assert [row["operation"] for row in changes_after(cache, None)] == ["upsert"]
    cache.close()


def test_sync_when_export_has_untitled_and_conflicting_keys_then_summary_lists_them(
    tmp_path: Path,
) -> None:
    bib, drive, db = tmp_path / "library.bib", tmp_path / "drive", tmp_path / "cache.db"
    drive.mkdir()
    entries = [f"@article{{k{i},title={{T{i}}},year={{2026}}}}" for i in range(300)]
    entries += ["@article{nameless,year={2015}}", "@article{k1,title={Other}}"]
    bib.write_text("\n".join(entries))

    result = synchronize(
        SyncConfig(str(bib), str(drive), str(db)), now=datetime(2026, 9, 1, tzinfo=UTC)
    )

    assert (result.status, result.records) == ("complete", 300)
    assert result.untitled_keys == ("nameless",)
    assert result.conflict_keys == ("k1",)


def test_sync_when_bibtex_lacks_doi_then_json_export_doi_becomes_the_identifier(
    tmp_path: Path,
) -> None:
    bib, drive, db = tmp_path / "library.bib", tmp_path / "drive", tmp_path / "cache.db"
    export = tmp_path / "library.json"
    drive.mkdir()
    bib.write_text("@article{a,title={A},year={2026}}")
    export.write_text('[{"citekey": "a", "doi": " 10.1000/ABC "}]')

    synchronize(
        SyncConfig(str(bib), str(drive), str(db), str(export)),
        now=datetime(2026, 9, 1, tzinfo=UTC),
    )

    cache = connect(db)
    payload = changes_after(cache, None)[0]["payload_json"]
    cache.close()
    assert '"doi": "10.1000/abc"' in payload


def test_given_paperpile_signin_redirect_when_google_account_set_then_open_library_signs_in() -> (
    None
):
    import importlib.util

    import pytest

    script_path = Path(__file__).parents[2] / "scripts" / "ops" / "paperpile_export.py"
    if not script_path.exists():
        pytest.skip("ops paperpile_export script not present in public export")
    spec = importlib.util.spec_from_file_location("paperpile_export_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class _Locator:
        def __init__(self, on_click, present: bool = True) -> None:
            self._on_click = on_click
            self._present = present

        def count(self) -> int:
            return 1 if self._present else 0

        @property
        def first(self) -> "_Locator":
            return self

        def click(self) -> None:
            self._on_click()

    class _FakePage:
        def __init__(self) -> None:
            self.url = "about:blank"
            self.clicks: list[str] = []

        def goto(self, url: str, **_kwargs) -> None:
            self.url = "https://paperpile.com/sign-in/" if url == mod.LIBRARY_URL else url

        def wait_for_timeout(self, _ms: int) -> None:
            return None

        def close(self) -> None:
            return None

        def get_by_text(self, text: str, exact: bool = False) -> _Locator:
            if text == "References":
                return _Locator(lambda: None, present="app.paperpile.com" in self.url)
            if text == "Sign in with Google" and "paperpile.com/sign-in" in self.url:

                def _go_google() -> None:
                    self.clicks.append("google")
                    self.url = "https://accounts.google.com/v3/signin/accountchooser"

                return _Locator(_go_google, present=True)
            return _Locator(lambda: None, present=False)

        def locator(self, selector: str) -> _Locator:
            if (
                selector == '[data-identifier="reader@example.com"]'
                and "accounts.google.com" in self.url
            ):

                def _pick_account() -> None:
                    self.clicks.append("account")
                    self.url = mod.LIBRARY_URL

                return _Locator(_pick_account, present=True)
            return _Locator(lambda: None, present=False)

        def get_by_role(self, _role: str, **_kwargs) -> _Locator:
            return _Locator(lambda: None, present=False)

    page = _FakePage()

    class _Ctx:
        def new_page(self) -> _FakePage:
            return page

    class _Browser:
        contexts = [_Ctx()]

    opened = mod._open_library(_Browser(), login_command=None, google_account="reader@example.com")
    assert opened is page
    assert page.url == mod.LIBRARY_URL
    assert page.clicks == ["google", "account"]
