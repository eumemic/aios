"""DB-backed shared-run keep-set and activation-vs-reap mutex tests (#1970)."""

from __future__ import annotations

import asyncio
import shutil
import threading
from pathlib import Path
from typing import Any

import asyncpg
import pytest

from aios.config import get_settings
from aios.db import queries
from aios.db.pool import create_pool
from aios.db.queries.sessions import _default_workspace_path
from aios.harness import workspace_reaper
from aios.harness.workspace_reaper import sweep_archived_workspaces
from aios.sandbox.volumes import purge_session_directories
from aios.workflows.determinism import HOST_SEMANTICS_EPOCH

pytestmark = [pytest.mark.integration, pytest.mark.docker]


async def _seed(conn: asyncpg.Connection[Any]) -> None:
    await conn.execute(
        """
        INSERT INTO accounts (id, parent_account_id, can_mint_children, display_name)
        VALUES ('acc_reaper', NULL, TRUE, 'reaper')
        """
    )
    await conn.execute(
        "INSERT INTO environments (id, name, config, account_id) VALUES "
        "('env_reaper', 'reaper', '{}'::jsonb, 'acc_reaper')"
    )
    await conn.execute(
        "INSERT INTO agents (id, account_id, name, model, system, version) VALUES "
        "('agent_reaper', 'acc_reaper', 'reaper', 'test/model', '', 1)"
    )
    await conn.execute(
        "INSERT INTO workflows (id, account_id, name, script) VALUES "
        "('wf_reaper', 'acc_reaper', 'reaper', 'async def main(input): return input')"
    )
    await conn.execute(
        "INSERT INTO wf_scripts (sha, script) VALUES ('sha', 'async def main(input): return input')"
    )


async def _insert_run(
    conn: asyncpg.Connection[Any],
    run_id: str,
    status: str,
    mode: str,
    path: str,
    *,
    archived: bool = False,
) -> None:
    await conn.execute(
        """
        INSERT INTO wf_runs
          (id, workflow_id, account_id, environment_id, script_sha,
           host_semantics_epoch, status, workspace_mode, workspace_path, archived_at)
        VALUES ($1, 'wf_reaper', 'acc_reaper', 'env_reaper', 'sha', $6, $2, $3, $4,
                CASE WHEN $5 THEN now() ELSE NULL END)
        """,
        run_id,
        status,
        mode,
        path,
        archived,
        HOST_SEMANTICS_EPOCH,
    )


async def test_shared_run_keep_set_sql_semantics(
    migrated_db_url: str, _reset_db_state: None
) -> None:
    """Real rows prove pending/running/suspended live shared pointers only are kept."""
    conn = await asyncpg.connect(migrated_db_url)
    try:
        await _seed(conn)
        rows = [
            ("run_pending", "pending", "shared", "/ws/pending", False),
            ("run_running", "running", "shared", "/ws/running", False),
            ("run_suspended", "suspended", "shared", "/ws/suspended", False),
            ("run_terminal", "completed", "shared", "/ws/terminal", False),
            ("run_fresh", "running", "fresh", "/ws/fresh", False),
            ("run_archived", "running", "shared", "/ws/archived", True),
        ]
        for row in rows:
            await _insert_run(conn, *row[:4], archived=row[4])
        assert set(await queries.unscoped_live_workspace_volume_paths(conn)) == {
            "/ws/pending",
            "/ws/running",
            "/ws/suspended",
        }
    finally:
        await conn.close()


async def test_delete_guard_keeps_workspace_borrowed_by_live_clone(
    migrated_db_url: str,
    _reset_db_state: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Real keep-set query feeds the rmtree guard for the default clone-sharing shape."""
    settings = get_settings()
    monkeypatch.setattr(settings, "workspace_root", tmp_path)
    parent_id = "sess_parent"
    path = tmp_path / "acc_reaper" / parent_id
    path.mkdir(parents=True)
    (path / "live-data").write_text("clone")
    conn = await asyncpg.connect(migrated_db_url)
    try:
        await _seed(conn)
        await conn.execute(
            "INSERT INTO sessions (id, agent_id, environment_id, agent_version, title, "
            "metadata, workspace_volume_path, env, account_id, last_event_seq) VALUES "
            "('sess_clone', 'agent_reaper', 'env_reaper', 1, 'clone', '{}'::jsonb, "
            "$1, '{}'::jsonb, 'acc_reaper', 0)",
            str(path),
        )
        live = tuple(await queries.unscoped_live_workspace_volume_paths(conn))
        purge_session_directories(
            parent_id, path, account_id="acc_reaper", live_workspace_paths=live
        )
        assert (path / "live-data").read_text() == "clone"
        assert "borrowed by a live session or run" in caplog.text
    finally:
        await conn.close()


async def test_delete_guard_keeps_launcher_workspace_borrowed_by_live_shared_run(
    migrated_db_url: str,
    _reset_db_state: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A running shared run keeps its deleted launcher's canonical workspace alive."""
    settings = get_settings()
    monkeypatch.setattr(settings, "workspace_root", tmp_path)
    launcher_id = "sess_launcher"
    path = tmp_path / "acc_reaper" / launcher_id
    path.mkdir(parents=True)
    (path / "live-data").write_text("run")
    conn = await asyncpg.connect(migrated_db_url)
    try:
        await _seed(conn)
        await _insert_run(conn, "run_live", "running", "shared", str(path))
        live = tuple(await queries.unscoped_live_workspace_volume_paths(conn))
        purge_session_directories(
            launcher_id, path, account_id="acc_reaper", live_workspace_paths=live
        )
        assert (path / "live-data").read_text() == "run"
    finally:
        await conn.close()


async def test_delete_guard_reclaims_unshared_workspace_positive_control(
    migrated_db_url: str,
    _reset_db_state: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = get_settings()
    monkeypatch.setattr(settings, "workspace_root", tmp_path)
    session_id = "sess_unshared"
    path = tmp_path / "acc_reaper" / session_id
    path.mkdir(parents=True)
    (path / "data").write_text("ordinary")
    conn = await asyncpg.connect(migrated_db_url)
    try:
        await _seed(conn)
        live = tuple(await queries.unscoped_live_workspace_volume_paths(conn))
        purge_session_directories(
            session_id, path, account_id="acc_reaper", live_workspace_paths=live
        )
        assert not path.exists()
    finally:
        await conn.close()


async def test_shared_activation_serializes_with_reap(
    migrated_db_url: str, _reset_db_state: None, tmp_path: Path
) -> None:
    """Activation persists under the mutex; a racing reaper then rechecks and keeps it."""
    pool = await create_pool(migrated_db_url, min_size=1, max_size=2)
    path = str((tmp_path / "workspace").resolve())
    activation_locked = asyncio.Event()
    release = asyncio.Event()
    reaper_locked = asyncio.Event()
    try:
        async with pool.acquire() as conn:
            await _seed(conn)

        async def activate() -> None:
            async with pool.acquire() as conn, conn.transaction():
                await queries.acquire_workspace_advisory_xact_lock(conn, path)
                activation_locked.set()
                await release.wait()
                await _insert_run(conn, "run_racing", "pending", "shared", path)

        async def reaper() -> None:
            await activation_locked.wait()
            async with pool.acquire() as conn, conn.transaction():
                await queries.acquire_workspace_advisory_xact_lock(conn, path)
                reaper_locked.set()
                assert await queries.unscoped_workspace_path_is_live(conn, path)

        activate_task = asyncio.create_task(activate())
        reap_task = asyncio.create_task(reaper())
        await activation_locked.wait()
        await asyncio.sleep(0.05)
        assert not reaper_locked.is_set(), "reaper must not enter activation's persist window"
        release.set()
        await asyncio.gather(activate_task, reap_task)
    finally:
        await pool.close()


async def test_nested_workspace_activation_serializes_with_parent_delete(
    migrated_db_url: str, tmp_path: Path
) -> None:
    """A nested creator and containing delete contend on the parent's key."""
    parent = str((tmp_path / "parent").resolve())
    nested = str((tmp_path / "parent" / "child_ws").resolve())
    owner = await asyncpg.connect(migrated_db_url)
    contender = await asyncpg.connect(migrated_db_url)
    try:
        async with owner.transaction():
            await queries.acquire_workspace_hierarchy_advisory_xact_locks(
                owner, parent, boundary=str(tmp_path)
            )
            entered = asyncio.Event()

            async def activate_nested() -> None:
                async with contender.transaction():
                    await queries.acquire_workspace_hierarchy_advisory_xact_locks(
                        contender, nested, boundary=str(tmp_path)
                    )
                    entered.set()

            task = asyncio.create_task(activate_nested())
            await asyncio.sleep(0.05)
            assert not entered.is_set(), "nested activation entered during parent deletion"
        await asyncio.wait_for(task, timeout=1)
        assert entered.is_set()
    finally:
        await owner.close()
        await contender.close()


@pytest.mark.parametrize("symlinked_root", [False, True], ids=["root", "symlinked-root"])
async def test_sweep_uses_real_pool_locking_path(
    migrated_db_url: str,
    _reset_db_state: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    symlinked_root: bool,
) -> None:
    """The real asyncpg.Pool path locks, rechecks, and performs a real rmtree.

    Under a symlinked ``workspace_root`` the stored default path is spelled
    through the symlink, so the candidate query has to match the configured
    root rather than the resolved one (aios#2581).
    """
    pool = await create_pool(migrated_db_url, min_size=1, max_size=2)
    real_root = tmp_path / "real"
    real_root.mkdir()
    root = real_root
    if symlinked_root:
        root = tmp_path / "link"
        root.symlink_to(real_root, target_is_directory=True)
    target = real_root / "acc_reaper" / "sess_archived"
    target.mkdir(parents=True)
    (target / "payload").write_text("orphan")
    settings = get_settings().model_copy(deep=True)
    # The integration pool targets its per-testcontainer database rather than the
    # parse-only AIOS_DB_URL configured by CI.  Keep the reaper's dedicated lock
    # backend on that same database.
    settings.db_url = migrated_db_url
    settings.workspace_root = root
    settings.workspace_reaper_enabled = True
    settings.workspace_reaper_dry_run = False
    settings.workspace_reaper_min_archived_age_seconds = 0
    settings.workspace_reaper_min_mtime_age_seconds = 0
    monkeypatch.setattr(workspace_reaper, "get_settings", lambda: settings)
    # Session creation reads the global settings to spell the default path.
    monkeypatch.setattr(get_settings(), "workspace_root", root)
    try:
        async with pool.acquire() as conn:
            await _seed(conn)
            await conn.execute(
                """
                INSERT INTO sessions
                  (id, agent_id, environment_id, agent_version, metadata,
                   workspace_volume_path, env, account_id, archived_at)
                VALUES ('sess_archived', 'agent_reaper', 'env_reaper', 1, '{}'::jsonb,
                        $1, '{}'::jsonb, 'acc_reaper', now() - interval '1 day')
                """,
                _default_workspace_path("acc_reaper", "sess_archived"),
            )
        result = await sweep_archived_workspaces(pool)
        assert result.reaped == 1
        assert not target.exists()
    finally:
        await pool.close()


async def test_reaper_lock_survives_real_to_thread_delete(
    migrated_db_url: str, tmp_path: Path
) -> None:
    """A dedicated backend excludes a separate connection across thread deletion."""
    target = tmp_path / "delete-me"
    target.mkdir()
    (target / "payload").write_text("x")
    path = str(target.resolve())
    key = queries.workspace_advisory_lock_key(queries.normalized_workspace_path(path))
    owner = await asyncpg.connect(migrated_db_url)
    contender = await asyncpg.connect(migrated_db_url)
    # threading.Event, not asyncio.Event: both events are touched from the
    # worker thread, and asyncio.Event is not thread-safe — a foreign-thread
    # ``set()`` enqueues the waiter's wakeup without stirring the parked
    # selector, which stalled this test ~300 s per run until unrelated
    # socket activity happened to wake the loop.
    thread_entered = threading.Event()
    release_thread = threading.Event()

    def slow_delete() -> None:
        thread_entered.set()
        # Hold the deletion open until the loop-side assertions have run;
        # a plain blocking wait here leaves the event loop entirely free.
        if not release_thread.wait(timeout=30):
            raise TimeoutError("loop never released the deletion thread")
        shutil.rmtree(target)

    try:
        await owner.execute("SELECT pg_advisory_lock($1::bigint)", key)
        delete_task = asyncio.create_task(asyncio.to_thread(slow_delete))
        assert await asyncio.to_thread(thread_entered.wait, 30)
        blocked = asyncio.create_task(contender.execute("SELECT pg_advisory_lock($1::bigint)", key))
        await asyncio.sleep(0.05)
        assert not blocked.done(), "separate backend entered during to_thread deletion"
        release_thread.set()
        await delete_task
        await owner.close()  # session-lock release happens only after deletion
        await asyncio.wait_for(blocked, timeout=1)
        assert not target.exists()
    finally:
        if not owner.is_closed():
            await owner.close()
        await contender.close()
