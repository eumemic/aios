"""Lookups that want a few rows of a table that keeps every row ever made (0204)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import asyncpg
import pytest

from aios.db.pool import create_pool
from aios.db.queries import children_of
from aios.harness.inflight_tool_registry import InflightToolRegistry
from aios.harness.sweep import wake_sessions_needing_inference
from aios.workflows.determinism import HOST_SEMANTICS_EPOCH

pytestmark = pytest.mark.integration

_OLD = 5_000


@pytest.fixture
async def pool(migrated_db_url: str, _reset_db_state: None) -> AsyncIterator[asyncpg.Pool[Any]]:
    """5,000 archived sessions that each launched a run, and three live ones."""
    pool = await create_pool(migrated_db_url, min_size=1, max_size=1)
    try:
        async with pool.acquire() as conn:
            await conn.execute(
                f"""
                INSERT INTO accounts (id, parent_account_id, can_mint_children, display_name)
                VALUES ('acc', NULL, TRUE, 'acc');
                INSERT INTO environments (id, name, account_id) VALUES ('env', 'env', 'acc');
                INSERT INTO agents (id, name, model, account_id)
                VALUES ('agent', 'agent', 'test/model', 'acc');
                INSERT INTO wf_scripts (sha, script) VALUES ('sha', 's');
                INSERT INTO sessions (id, agent_id, environment_id, workspace_volume_path,
                                      account_id, archived_at)
                SELECT 'sess_' || n, 'agent', 'env', '/tmp/w/' || n, 'acc',
                       CASE WHEN n > 3 THEN now() END
                  FROM generate_series(1, {_OLD}) n;
                INSERT INTO wf_runs (id, account_id, environment_id, launcher_session_id,
                                     script_sha, host_semantics_epoch, status)
                SELECT 'wfr_' || n, 'acc', 'env', 'sess_' || n, 'sha',
                       {HOST_SEMANTICS_EPOCH}, 'completed'
                  FROM generate_series(1, {_OLD}) n;
                ANALYZE sessions; ANALYZE wf_runs;
                """
            )
        yield pool
    finally:
        await pool.close()


async def _rows_scanned(
    pool: asyncpg.Pool[Any], table: str, ask: Callable[[], Awaitable[Any]]
) -> int:
    """Rows of ``table`` that sequential scans read while ``ask`` ran."""

    async def total() -> int:
        async with pool.acquire() as conn:
            # The pool's only connection: what it has counted so far is written out.
            await conn.execute("SELECT pg_stat_force_next_flush()")
            await asyncio.sleep(0.05)
            await conn.execute("SELECT pg_stat_clear_snapshot()")
            read: int = await conn.fetchval(
                "SELECT seq_tup_read FROM pg_stat_all_tables WHERE relname = $1", table
            )
            return read

    before = await total()
    await ask()
    return await total() - before


async def test_a_sweep_reads_only_live_sessions(pool: asyncpg.Pool[Any]) -> None:
    async def ask() -> None:
        await wake_sessions_needing_inference(pool, InflightToolRegistry())

    assert await _rows_scanned(pool, "sessions", ask) == 0


async def test_a_sessions_runs_are_looked_up(pool: asyncpg.Pool[Any]) -> None:
    async def ask() -> None:
        async with pool.acquire() as conn:
            children = await children_of(
                conn, caller_kind="session", caller_id="sess_7", account_id="acc"
            )
        assert [child.id for child in children] == ["wfr_7"]

    assert await _rows_scanned(pool, "wf_runs", ask) == 0
