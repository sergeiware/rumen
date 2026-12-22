from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from tests.sources_api.support import (
    Seed,
    assert_no_seed,
    cli_env,
    identity_toml,
    run_cli,
    synthetic_handle,
    write_identity_file,
    write_pipeline_config,
)


def _check(home: Path, path: Path, **env: str):
    return run_cli(
        ["identities", "check"],
        cli_env(home, RUMEN_PROTECTED_IDENTITIES=str(path), **env),
    )


def test_given_valid_file_when_check_runs_then_it_exits_zero_and_prints_counts_only(
    tmp_path: Path, home: Path
) -> None:
    seed = Seed(handles=[synthetic_handle(), synthetic_handle()])
    path = write_identity_file(tmp_path / "private" / "ids.toml", seed)

    result = _check(home, path)

    assert result.returncode == 0, result.stderr
    assert result.stdout == "identities: 1\nhandles: 2\nnumeric_ids: 1\nphrases: 1\nurls: 1\n"
    assert_no_seed(result.stdout + result.stderr, seed.values())


def test_given_empty_dot_git_directory_when_check_runs_then_it_accepts_the_file(
    tmp_path: Path, home: Path, seed: Seed
) -> None:
    (tmp_path / ".git").mkdir()
    path = write_identity_file(tmp_path / "private" / "ids.toml", seed)

    result = _check(home, path)

    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("identities: 1\n")
    assert_no_seed(result.stdout + result.stderr, seed.values())


def test_given_no_env_override_when_check_runs_then_it_reads_the_default_home_path(
    home: Path, seed: Seed
) -> None:
    write_identity_file(home / ".config" / "rumen" / "protected-identities.toml", seed)

    result = run_cli(["identities", "check"], cli_env(home))

    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("identities: 1\n")


def _root_owned_file() -> Path:
    if os.getuid() == 0:
        pytest.skip("running as root: every file is owned by the user")
    for candidate in (Path("/etc/passwd"), Path("/etc/hosts"), Path("/etc/hostname")):
        if candidate.is_file() and candidate.stat().st_uid != os.getuid():
            return candidate
    pytest.skip("no regular file owned by another user is available")


def _absent(tmp_path: Path, seed: Seed) -> Path:
    return tmp_path / "missing.toml"


def _dangling_symlink(tmp_path: Path, seed: Seed) -> Path:
    link = tmp_path / "link.toml"
    link.symlink_to(tmp_path / "gone.toml")
    return link


def _directory(tmp_path: Path, seed: Seed) -> Path:
    path = tmp_path / "dir.toml"
    path.mkdir(mode=0o700)
    return path


def _not_owned(tmp_path: Path, seed: Seed) -> Path:
    return _root_owned_file()


def _group_readable(tmp_path: Path, seed: Seed) -> Path:
    return write_identity_file(tmp_path / "ids.toml", seed, mode=0o640)


def _other_readable(tmp_path: Path, seed: Seed) -> Path:
    return write_identity_file(tmp_path / "ids.toml", seed, mode=0o604)


def _inside_git_tree(tmp_path: Path, seed: Seed) -> Path:
    git_dir = tmp_path / "repo" / ".git"
    git_dir.mkdir(parents=True)
    (git_dir / "HEAD").write_text("ref: refs/heads/main\n")
    return write_identity_file(tmp_path / "repo" / "conf" / "ids.toml", seed)


def _inside_git_pointer_tree(tmp_path: Path, seed: Seed) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").write_text("gitdir: ../repo-git-dir\n")
    return write_identity_file(tmp_path / "repo" / "conf" / "ids.toml", seed)


def _under_projects(tmp_path: Path, seed: Seed) -> Path:
    return write_identity_file(tmp_path / "home" / "projects" / "app" / "ids.toml", seed)


def _raw(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "ids.toml"
    path.write_text(text)
    path.chmod(0o600)
    return path


def _malformed(tmp_path: Path, seed: Seed) -> Path:
    return _raw(tmp_path, f'version = 1\n[[identity]\nhandles = ["{seed.handles[0]}"\n')


def _empty(tmp_path: Path, seed: Seed) -> Path:
    return _raw(tmp_path, "")


def _unknown_version(tmp_path: Path, seed: Seed) -> Path:
    return _raw(tmp_path, identity_toml(handles=seed.handles, phrases=seed.phrases, version=2))


def _no_handle(tmp_path: Path, seed: Seed) -> Path:
    return _raw(tmp_path, identity_toml(handles=[], phrases=seed.phrases, urls=seed.urls))


def _second_identity_without_handle(tmp_path: Path, seed: Seed) -> Path:
    text = identity_toml(handles=seed.handles) + (
        f'\n[[identity]]\nphrases = ["{seed.phrases[0]}"]\n'
    )
    return _raw(tmp_path, text)


def _short_phrase(tmp_path: Path, seed: Seed) -> Path:
    seed.phrases.append("zq9")
    return _raw(tmp_path, identity_toml(handles=seed.handles, phrases=seed.phrases))


@pytest.mark.parametrize(
    ("make", "expected"),
    [
        (_absent, "file: absent"),
        (_dangling_symlink, "file: absent"),
        (_directory, "file: not a regular file"),
        (_not_owned, "file: not owned by the user"),
        (_group_readable, "file: group or other permission bits are set"),
        (_other_readable, "file: group or other permission bits are set"),
        (_inside_git_tree, "file: inside a git work tree"),
        (_inside_git_pointer_tree, "file: inside a git work tree"),
        (_under_projects, "file: under the projects root"),
        (_malformed, "file: malformed TOML"),
        (_empty, "file: empty"),
        (_unknown_version, "version: unknown"),
        (_no_handle, "identity 1: no handle"),
        (_second_identity_without_handle, "identity 2: no handle"),
        (_short_phrase, "identity 1, phrases entry 2: shorter than 4 characters"),
    ],
    ids=lambda value: getattr(value, "__name__", value),
)
def test_given_invalid_file_when_check_runs_then_it_exits_3_naming_the_check_without_values(
    tmp_path: Path, home: Path, seed: Seed, make, expected: str
) -> None:
    path = make(tmp_path, seed)

    result = _check(home, path)

    assert result.returncode == 3, result.stderr
    assert expected in result.stderr
    assert result.stdout == ""
    assert_no_seed(result.stdout + result.stderr, [*seed.values(), "zq9"])


def test_given_config_likes_handle_missing_from_handles_when_check_runs_then_it_exits_3(
    tmp_path: Path, home: Path, seed: Seed
) -> None:
    path = write_identity_file(tmp_path / "ids.toml", seed)
    other = synthetic_handle()
    config = write_pipeline_config(
        tmp_path / "config.json",
        [
            {"type": "rss_atom", "profile": "news", "feed_url": "https://example.org/feed"},
            {"type": "likes", "profile_handle": seed.handles[0]},
            {"type": "likes", "host": "elsewhere", "profile_handle": other},
        ],
    )

    result = _check(home, path, RUMEN_CONFIG=str(config))

    assert result.returncode == 3
    assert "config source 3: likes profile_handle is not in handles" in result.stderr
    assert_no_seed(result.stdout + result.stderr, [*seed.values(), other])


def test_given_config_likes_handles_all_listed_when_check_runs_then_it_exits_zero(
    tmp_path: Path, home: Path, seed: Seed
) -> None:
    path = write_identity_file(tmp_path / "ids.toml", seed)
    config = write_pipeline_config(
        tmp_path / "config.json",
        [{"type": "likes", "profile_handle": "@" + seed.handles[0].upper()}],
    )

    result = _check(home, path, RUMEN_CONFIG=str(config))

    assert result.returncode == 0, result.stderr


def test_given_no_file_when_init_runs_then_it_writes_a_0600_file_with_each_likes_handle(
    tmp_path: Path, home: Path
) -> None:
    first, second = synthetic_handle(), synthetic_handle()
    config = write_pipeline_config(
        tmp_path / "config.json",
        [
            {"type": "likes", "profile_handle": first},
            {"type": "github_stars"},
            {"type": "likes", "host": "elsewhere", "profile_handle": second},
            {"type": "likes", "profile_handle": first.upper()},
        ],
    )
    target = home / ".config" / "rumen" / "protected-identities.toml"

    result = run_cli(["identities", "init", "--from-config", str(config)], cli_env(home))

    assert result.returncode == 0, result.stderr
    assert result.stdout == "wrote 2 handles\n"
    assert_no_seed(result.stdout + result.stderr, [first, second])
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    written = target.read_text()
    assert first in written and second in written
    check = run_cli(["identities", "check"], cli_env(home, RUMEN_CONFIG=str(config)))
    assert check.returncode == 0, check.stderr
    assert check.stdout.startswith("identities: 1\nhandles: 2\n")


def test_given_existing_file_when_init_runs_then_it_fails_and_leaves_the_file_byte_identical(
    tmp_path: Path, home: Path, seed: Seed
) -> None:
    target = write_identity_file(home / ".config" / "rumen" / "protected-identities.toml", seed)
    before = target.read_bytes()
    config = write_pipeline_config(
        tmp_path / "config.json", [{"type": "likes", "profile_handle": synthetic_handle()}]
    )

    result = run_cli(["identities", "init", "--from-config", str(config)], cli_env(home))

    assert result.returncode != 0
    assert target.read_bytes() == before
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    assert_no_seed(result.stdout + result.stderr, seed.values())


def test_given_env_path_when_init_runs_then_it_writes_there(tmp_path: Path, home: Path) -> None:
    handle = synthetic_handle()
    config = write_pipeline_config(
        tmp_path / "config.json", [{"type": "likes", "profile_handle": handle}]
    )
    target = tmp_path / "private" / "ids.toml"

    result = run_cli(
        ["identities", "init", "--from-config", str(config)],
        cli_env(home, RUMEN_PROTECTED_IDENTITIES=str(target)),
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout == "wrote 1 handle\n"
    assert handle in target.read_text()
