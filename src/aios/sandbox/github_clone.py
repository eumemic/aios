"""Host-side ``git`` operations for ``github_repository`` session resources.

Two host directories per attached repo:

1. **Cache dir** — a bare clone shared across all sessions referencing
   the same upstream URL, stored at
   ``<workspace_root>/_github_repos/<sha256(repo_url)>/``. Created on
   first use, fetched on subsequent uses (best-effort).

2. **Per-session working tree** — a full checkout cloned with
   ``--reference <cache_dir>`` so object data is shared with the cache.
   Stored at ``<session_workspace>/_repos/<repo_id>/`` and bind-mounted
   into the container at the user-supplied ``mount_path``.

The auth token is used only on the host-side ``git clone`` call;
we then ``git remote set-url origin`` the working tree to a per-session
:class:`aios.sandbox.git_proxy.GitProxy` URL so the bind-mounted
``.git/config`` inside the sandbox carries no credential. The proxy
holds the token in worker-process memory and forwards smart-HTTP traffic
to ``github.com`` with ``Authorization`` injected — the agent inside
the container can ``git fetch`` / ``push`` as normal but the PAT itself
is not readable from inside the container. Cache refreshes happen on
the host outside the container.

The host process running this module needs ``git`` on PATH.
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import hashlib
import os
import shutil
import stat
import uuid
from pathlib import Path

from aios.config import get_settings
from aios.logging import get_logger
from aios.sandbox._subprocess import run_subprocess_with_timeout
from aios.sandbox.volumes import (
    ensure_owned_dir,
    github_repo_cache_dir,
    github_repo_cache_lock_path,
    session_repo_working_tree_dir,
    session_repos_root,
    unresolved_github_repos_cache_root,
)

log = get_logger("aios.sandbox.github_clone")


# Case-insensitive substrings that mark a git clone/fetch failure as
# AUTH-SHAPED — a dead/expired/invalid credential — rather than a transient
# timeout / network / GitHub-5xx blip. Only auth-shaped failures earn the
# breaker's long (1h) cooldown and the ``AUTH-FAILED`` prelude label; a
# transient class must re-probe fast (issue #1720 seat-gate fix — the 1h
# lockout after a recovered GitHub outage was a regression). Matched against
# git's stderr, which is already token-redacted at the raise sites. Kept
# CONSERVATIVE on purpose: mis-labeling a transient failure as auth is the
# harmful direction (wrong 1h lockout + wrong "rotate your token" prompt),
# so only unambiguous auth-rejection signatures are listed.
_AUTH_FAILURE_SIGNATURES = (
    "invalid username or token",
    "authentication failed",
    "error: 401",
    "error: 403",
    "http 401",
    "http 403",
    "401 unauthorized",
    "403 forbidden",
)


def is_auth_failure_message(message: str) -> bool:
    """True if ``message`` (a git stderr / error string) looks like an auth
    failure (dead/expired/invalid token) as opposed to a transient
    timeout/network/5xx failure. Case-insensitive substring match against the
    known git auth-rejection signatures (issue #1720)."""
    low = message.lower()
    return any(sig in low for sig in _AUTH_FAILURE_SIGNATURES)


class GithubCloneError(Exception):
    """Raised when a clone or fetch fails in a way the agent can't recover
    from (e.g. invalid token, repo missing). The provisioner catches this,
    logs a lifecycle event, and continues so the agent sees the failure
    context without the session halting.

    Carries ``auth_failure`` (issue #1720): whether this failure is
    auth-shaped (dead/expired token) vs transient (timeout/network/5xx). The
    circuit breaker keys its cooldown length + AUTH label on this so a
    transient GitHub blip doesn't earn a 1h lockout or a false ``AUTH-FAILED``
    prelude line. When not passed explicitly it is auto-derived from the
    message text — every raise site's message already carries the (redacted)
    git stderr the signatures live in.
    """

    def __init__(self, message: str, *, auth_failure: bool | None = None) -> None:
        super().__init__(message)
        self.auth_failure: bool = (
            auth_failure if auth_failure is not None else is_auth_failure_message(message)
        )


def url_hash(repo_url: str) -> str:
    """Stable cache key for a repo URL. SHA-256 over the raw URL string —
    different mount paths share the same cache dir, since cache content
    is just objects (which only depend on the upstream)."""
    return hashlib.sha256(repo_url.encode("utf-8")).hexdigest()


def _build_auth_url(repo_url: str, token: str) -> str:
    """Embed the token in the clone URL.

    Accepts ``https://github.com/owner/repo`` or
    ``https://github.com/owner/repo.git``. Anything else is left to git
    to reject. Format is ``https://x-access-token:$TOKEN@github.com/...``
    which is what GitHub expects for PAT-authenticated HTTPS clones.
    """
    if not repo_url.startswith(("https://", "http://")):
        raise GithubCloneError(
            f"only https:// and http:// repo URLs are supported (got {repo_url!r})"
        )
    # Split on `://` once.
    scheme, rest = repo_url.split("://", 1)
    return f"{scheme}://x-access-token:{token}@{rest}"


async def _run_git(
    argv: list[str],
    *,
    timeout_s: float,
    cwd: Path | None = None,
    op: str = "git",
) -> tuple[int, bytes, bytes]:
    """Launch ``git`` with the timeout and error semantics we rely on.

    ``op`` is a short label used in the timeout error message — never
    the raw argv, which carries the auth-embedded URL on clone/fetch
    paths and would leak the token into logs and the session event log.

    ``timeout_s`` is required — it's the per-call wall-clock bound this
    helper threads into :func:`run_subprocess_with_timeout`. Callers
    resolve it from ``Settings.github_clone_session_timeout_seconds`` or
    ``Settings.github_clone_cache_timeout_seconds`` depending on which
    budget the call sits inside (issue #697).
    """
    full_argv = ["git", *argv]
    if cwd is not None:
        full_argv = ["git", "-C", str(cwd), *argv]
    rc, stdout, stderr, timed_out = await run_subprocess_with_timeout(
        full_argv, timeout_s=timeout_s
    )
    if timed_out:
        raise GithubCloneError(f"git {op} timed out after {timeout_s}s")
    return rc, stdout, stderr


def _raise_redacted_git_error(stderr: bytes, *, message: str, token: str) -> None:
    """Raise :class:`GithubCloneError` with ``stderr`` decoded and
    token-redacted appended to ``message``.

    Used by every raise site whose preceding ``_run_git`` operation
    carried the auth-embedded URL (clone, fetch, remote set-url) and
    whose stderr could therefore leak the token if echoed verbatim.
    """
    redacted = _redact_token_from_message(stderr.decode("utf-8", errors="replace"), token)
    raise GithubCloneError(f"{message}: {redacted}")


def _is_own_directory(path: Path) -> bool:
    """Whether ``path`` is a directory of this process's user, and not a link to one."""
    try:
        found = path.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISDIR(found.st_mode) and found.st_uid == os.geteuid()


async def _own_cache_root() -> None:
    """Make sure the directory the caches are in is this process's own.

    git runs what a repository's config and hooks say as this process, so nobody else
    may be able to put a repository there. One that belongs to another user, or a link,
    is moved aside in one step and removed with everything in it.
    """
    root = unresolved_github_repos_cache_root()
    if _is_own_directory(root):
        return
    aside = root.with_name(f"{root.name}.{uuid.uuid4().hex}")
    with contextlib.suppress(FileNotFoundError):
        root.rename(aside)
    root.mkdir(parents=True)
    if aside.is_symlink():
        aside.unlink()
    elif aside.exists():
        await asyncio.to_thread(shutil.rmtree, aside, ignore_errors=True)


async def ensure_cache_clone(repo_url: str, token: str) -> Path:
    """Ensure ``<cache_root>/<url_hash>`` is a populated bare clone.

    Holds a per-cache file lock so two sessions racing on first-clone
    serialize. The loser sees the existing dir on its second check and
    falls through to fetch.

    Returns the cache dir path. Raises :class:`GithubCloneError` if the
    initial clone fails — the caller (provisioner) logs a session.error
    and continues.
    """
    settings = get_settings()
    await _own_cache_root()
    url_key = url_hash(repo_url)
    cache_dir = github_repo_cache_dir(url_key)
    lock_path = github_repo_cache_lock_path(url_key)

    auth_url = _build_auth_url(repo_url, token)

    def _usable() -> bool:
        # Bare clone has HEAD at the root, not under .git/.
        return _is_own_directory(cache_dir) and (cache_dir / "HEAD").exists()

    # Fast path: cache exists, just fetch (best-effort) and return.
    if _usable():
        await _fetch_cache(cache_dir, auth_url, repo_url)
        return cache_dir

    # Slow path: clone under a file lock so we don't race.
    with lock_path.open("w") as lock_file:
        await asyncio.get_event_loop().run_in_executor(
            None, fcntl.flock, lock_file.fileno(), fcntl.LOCK_EX
        )
        try:
            if _usable():
                await _fetch_cache(cache_dir, auth_url, repo_url)
                return cache_dir
            # Clean any partial dir left by a crashed prior attempt, or not our own.
            if cache_dir.is_symlink():
                cache_dir.unlink()
            elif cache_dir.exists():
                shutil.rmtree(cache_dir)
            rc, _stdout, stderr = await _run_git(
                ["clone", "--bare", auth_url, str(cache_dir)],
                op="clone --bare",
                timeout_s=settings.github_clone_cache_timeout_seconds,
            )
            if rc != 0:
                # Drop any partial dir so the next attempt re-clones from scratch.
                if cache_dir.exists():
                    shutil.rmtree(cache_dir, ignore_errors=True)
                _raise_redacted_git_error(
                    stderr, message=f"git clone --bare failed for {repo_url!r}", token=token
                )
            # Disable gc on the bare cache so it can't reap objects that
            # per-session working trees alternate against. Part of cache
            # initialization — must share the cache budget so a timeout
            # here doesn't leave a bare-clone dir behind with gc.auto
            # still enabled (the next call's _usable() fast path would
            # skip re-running this and the cache would silently reap
            # objects referenced by --reference --dissociate working
            # trees).
            await _run_git(
                ["config", "gc.auto", "0"],
                cwd=cache_dir,
                op="config gc.auto",
                timeout_s=settings.github_clone_cache_timeout_seconds,
            )
            log.info(
                "github_clone.cache_created",
                repo_url=repo_url,
                url_hash=url_hash(repo_url),
            )
            return cache_dir
        finally:
            await asyncio.get_event_loop().run_in_executor(
                None, fcntl.flock, lock_file.fileno(), fcntl.LOCK_UN
            )


async def _fetch_cache(cache_dir: Path, auth_url: str, repo_url: str) -> None:
    """Best-effort ``git fetch`` of the cache. Failures are logged and
    swallowed — a stale cache still works for read; the cost of a fresh
    push from the per-session clone is the same either way.
    """
    settings = get_settings()
    try:
        rc, _stdout, stderr = await _run_git(
            [
                # A one-shot URL, so the token never enters the cache's stored config.
                "-c",
                f"remote.origin.url={auth_url}",
                "fetch",
                "--quiet",
                "--prune",
                "origin",
                # A bare clone maps no branches. Without this the new commits arrive
                # under none, and a clone that references the cache downloads them again.
                "+refs/heads/*:refs/heads/*",
            ],
            cwd=cache_dir,
            op="fetch",
            timeout_s=settings.github_clone_cache_timeout_seconds,
        )
    except GithubCloneError as err:  # timed out
        rc, stderr = -1, str(err).encode()
    if rc != 0:
        log.warning(
            "github_clone.cache_fetch_failed",
            repo_url=repo_url,
            stderr=stderr.decode("utf-8", errors="replace")[:500],
        )


async def ensure_session_working_tree(
    *,
    session_id: str,
    resource_id: str,
    repo_url: str,
    token: str,
    cache_dir: Path,
    proxy_url: str,
    git_user_name: str | None = None,
    git_user_email: str | None = None,
) -> Path:
    """Create a per-session working tree from the cache, then rewrite
    ``origin`` to point at the per-session ``GitProxy`` URL so the
    bind-mounted ``.git/config`` inside the sandbox carries no
    credential.

    Always recreates the working tree on call: that way token rotation
    (which bumps ``updated_at`` on the resource and hence the mount
    snapshot) takes effect on the next provision without any "is this
    stale?" detection logic. The ``--reference`` clone is fast because
    object data is reused from the cache.

    When ``git_user_name`` and/or ``git_user_email`` are set, the
    resulting working tree's ``.git/config`` is stamped via
    ``git config`` so commits inside the sandbox carry that identity
    without the agent self-correcting from git's "Please tell me who
    you are" error (#207).  Both ``None`` means "no identity
    configured" — pre-#207 v1 behavior, preserved.
    """
    settings = get_settings()
    session_timeout_s = settings.github_clone_session_timeout_seconds

    work_dir = session_repo_working_tree_dir(session_id, resource_id)
    ensure_owned_dir(session_repos_root(session_id))

    if work_dir.exists():
        shutil.rmtree(work_dir)

    auth_url = _build_auth_url(repo_url, token)
    # `--dissociate` copies needed objects into the working clone so cache
    # GC can't break it later. We trade disk for safety. This is the
    # load-bearing per-session budget call (#697): tight enough that a
    # hung clone can't burn a whole user turn.
    rc, _stdout, stderr = await _run_git(
        [
            "clone",
            "--reference",
            str(cache_dir),
            "--dissociate",
            auth_url,
            str(work_dir),
        ],
        op="clone --reference",
        timeout_s=session_timeout_s,
    )
    if rc != 0:
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
        _raise_redacted_git_error(
            stderr,
            message=f"git clone --reference failed for session {session_id} repo {resource_id}",
            token=token,
        )

    # Replace the auth-embedded origin URL with the proxy URL. The bind
    # mount is about to expose this .git/config inside the sandbox; if we
    # left the auth URL in place, the agent could read the PAT via
    # `cat .git/config` or `git remote -v`. Short local op.
    rc, _stdout, stderr = await _run_git(
        ["remote", "set-url", "origin", proxy_url],
        cwd=work_dir,
        op="remote set-url",
        timeout_s=session_timeout_s,
    )
    if rc != 0:
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
        _raise_redacted_git_error(
            stderr,
            message=f"failed to scrub origin URL for session {session_id} repo {resource_id}",
            token=token,
        )

    for key, value in (("user.name", git_user_name), ("user.email", git_user_email)):
        if value is None:
            continue
        rc, _stdout, stderr = await _run_git(
            ["config", key, value],
            cwd=work_dir,
            op=f"config {key}",
            timeout_s=session_timeout_s,
        )
        if rc != 0:
            raise GithubCloneError(
                f"failed to set git {key} for session {session_id} repo {resource_id}: "
                f"{stderr.decode('utf-8', errors='replace')}"
            )

    log.info(
        "github_clone.session_clone_created",
        session_id=session_id,
        resource_id=resource_id,
        repo_url=repo_url,
    )
    return work_dir


def remove_session_working_tree(session_id: str, resource_id: str) -> None:
    """Best-effort delete of a per-session working tree. Used by the
    full-list-replace path on session update — when a repo is detached,
    its host dir should disappear so subsequent provisioning doesn't see
    a stale mount."""
    work_dir = session_repo_working_tree_dir(session_id, resource_id)
    with contextlib.suppress(FileNotFoundError):
        shutil.rmtree(work_dir)


def _redact_token_from_message(msg: str, token: str) -> str:
    """Strip the auth token from any error message before it lands in
    a log or session event. Tokens are unique enough that simple
    substitution is reliable.
    """
    return msg.replace(token, "<redacted>")


__all__ = [
    "GithubCloneError",
    "ensure_cache_clone",
    "ensure_session_working_tree",
    "is_auth_failure_message",
    "remove_session_working_tree",
    "url_hash",
]
