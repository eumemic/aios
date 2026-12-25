"""Reads and edits of a workflow run's rows that production code has no use for."""

from __future__ import annotations

from typing import Any

import asyncpg

from aios.workflows.journal import forget_journal


async def run_signals(conn: asyncpg.Connection[Any], run_id: str) -> list[asyncpg.Record]:
    """Every signal of a run. A wake reads only those of its open calls."""
    return list(await conn.fetch("SELECT * FROM wf_run_signals WHERE run_id = $1", run_id))


async def age_open_calls(conn: asyncpg.Connection[Any], run_id: str, *, by: str) -> None:
    """Make a run's calls look opened ``by`` an interval ago. A journal is append-only,
    so this worker's copy of it has to go too."""
    await conn.execute(
        "UPDATE wf_run_events SET created_at = created_at - $2::text::interval "
        "WHERE run_id = $1 AND type = 'call_started'",
        run_id,
        by,
    )
    forget_journal(run_id)
