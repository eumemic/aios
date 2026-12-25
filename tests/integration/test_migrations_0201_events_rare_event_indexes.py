"""Migration 0201 against a live Postgres: it builds what is missing or broken and
keeps an index that was built ahead of it. That the indexes answer the lookups they
are for is checked in ``tests/e2e/test_turn_path_bounded_reads.py``.
"""

from __future__ import annotations

import asyncio

import asyncpg
import pytest

from tests.conftest import needs_docker
from tests.helpers.alembic import run_alembic

_NAMES = ["events_attachments_idx", "events_interrupt_idx", "events_wake_lineage_idx"]


def _indexes(db_url: str, *statements: str) -> dict[str, tuple[int, bool]]:
    """Run ``statements``, then return the oid and validity of the three by name."""

    async def run() -> list[asyncpg.Record]:
        conn = await asyncpg.connect(db_url)
        try:
            for statement in statements:
                await conn.execute(statement)
            rows: list[asyncpg.Record] = await conn.fetch(
                "SELECT c.relname, c.oid, i.indisvalid FROM pg_index i "
                "  JOIN pg_class c ON c.oid = i.indexrelid WHERE c.relname = ANY($1::text[])",
                _NAMES,
            )
            return rows
        finally:
            await conn.close()

    return {r["relname"]: (r["oid"], r["indisvalid"]) for r in asyncio.run(run())}


@needs_docker
@pytest.mark.integration
def test_keeps_what_is_built_and_builds_the_rest(migration_db_url: str) -> None:
    assert run_alembic(["upgrade", "0200"], migration_db_url).returncode == 0
    before = _indexes(
        migration_db_url,
        "CREATE INDEX events_interrupt_idx ON events (session_id, seq) WHERE kind = 'interrupt'",
        "CREATE INDEX events_wake_lineage_idx ON events (seq)",
        "UPDATE pg_index SET indisvalid = false "
        " WHERE indexrelid = 'events_wake_lineage_idx'::regclass",
    )
    assert {name: valid for name, (_, valid) in before.items()} == {
        "events_interrupt_idx": True,
        "events_wake_lineage_idx": False,
    }

    up = run_alembic(["upgrade", "0201"], migration_db_url)
    assert up.returncode == 0, up.stderr
    after = _indexes(migration_db_url)
    assert {name: valid for name, (_, valid) in after.items()} == dict.fromkeys(_NAMES, True)
    assert after["events_interrupt_idx"] == before["events_interrupt_idx"]
    assert after["events_wake_lineage_idx"][0] != before["events_wake_lineage_idx"][0]

    down = run_alembic(["downgrade", "0200"], migration_db_url)
    assert down.returncode == 0, down.stderr
    assert _indexes(migration_db_url) == {}
