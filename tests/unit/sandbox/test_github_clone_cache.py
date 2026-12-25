"""The shared repository cache, against real git repositories on disk."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest

from aios.config import get_settings
from aios.sandbox import github_clone
from aios.sandbox.github_clone import ensure_cache_clone

_URL = "https://github.com/acme/widgets"


def _git(repo: Path, *args: str) -> str:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    done = subprocess.run(
        ["git", *identity, "-C", str(repo), *args], capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


def _commit(repo: Path, message: str) -> str:
    _git(repo, "commit", "-q", "--allow-empty", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def upstream(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A repository that stands in for the one on GitHub."""
    repo = tmp_path / "upstream"
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
    _commit(repo, "first")
    monkeypatch.setenv("AIOS_WORKSPACE_ROOT", str(tmp_path / "workspaces"))
    monkeypatch.setenv("AIOS_WORKSPACES_OWNER_UID", str(os.getuid()))
    monkeypatch.setenv("AIOS_WORKSPACES_OWNER_GID", str(os.getgid()))
    monkeypatch.setattr(github_clone, "_build_auth_url", lambda url, token: f"file://{repo}")
    get_settings.cache_clear()
    yield repo
    get_settings.cache_clear()


async def test_a_refresh_puts_new_commits_on_their_branches(upstream: Path) -> None:
    """The branches are what a clone that references the cache looks at to decide what
    it need not download."""
    cache = await ensure_cache_clone(_URL, "token")
    second = _commit(upstream, "second")
    _git(upstream, "branch", "topic")

    assert await ensure_cache_clone(_URL, "token") == cache

    assert _git(cache, "for-each-ref", "--format=%(refname:short) %(objectname)").split("\n") == [
        f"main {second}",
        f"topic {second}",
    ]


async def test_a_cache_that_another_user_owns_is_cloned_afresh(
    upstream: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its config and hooks would run as the worker, so nothing in it is kept."""
    cache = await ensure_cache_clone(_URL, "token")
    planted = cache / "hooks" / "planted"
    planted.write_text("")
    second = _commit(upstream, "second")
    monkeypatch.setattr(os, "geteuid", lambda: os.getuid() + 1)

    assert await ensure_cache_clone(_URL, "token") == cache

    assert not planted.exists()
    assert _git(cache, "rev-parse", "main") == second


async def test_a_link_in_place_of_the_cache_is_not_followed(upstream: Path, tmp_path: Path) -> None:
    """It could lead to a repository of ours that someone else filled, such as a
    session's."""
    cache = await ensure_cache_clone(_URL, "token")
    elsewhere = tmp_path / "elsewhere"
    cache.rename(elsewhere)
    cache.symlink_to(elsewhere)

    assert await ensure_cache_clone(_URL, "token") == cache

    assert not cache.is_symlink()
    assert (cache / "HEAD").exists()
    assert (elsewhere / "HEAD").exists()


@pytest.mark.parametrize("linked", [True, False], ids=["a-link", "another-users"])
async def test_a_cache_directory_that_is_not_ours_is_replaced(
    upstream: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, linked: bool
) -> None:
    """Whoever controls the directory above could put any repository of ours in it."""
    cache = await ensure_cache_clone(_URL, "token")
    (cache / "hooks" / "planted").write_text("")
    root = cache.parent
    if linked:
        root.rename(tmp_path / "elsewhere")
        root.symlink_to(tmp_path / "elsewhere")
    else:
        monkeypatch.setattr(os, "geteuid", lambda: os.getuid() + 1)

    assert await ensure_cache_clone(_URL, "token") == cache

    assert not root.is_symlink()
    assert not (cache / "hooks" / "planted").exists()
    assert [entry.name for entry in root.parent.iterdir()] == [root.name]
    if linked:
        assert (tmp_path / "elsewhere" / cache.name / "HEAD").exists()


async def test_a_refresh_that_times_out_leaves_the_cache_usable(
    upstream: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = await ensure_cache_clone(_URL, "token")

    async def timed_out(argv: list[str], *, timeout_s: float) -> tuple[int, bytes, bytes, bool]:
        return -1, b"", b"", True

    monkeypatch.setattr(github_clone, "run_subprocess_with_timeout", timed_out)
    assert await ensure_cache_clone(_URL, "token") == cache
