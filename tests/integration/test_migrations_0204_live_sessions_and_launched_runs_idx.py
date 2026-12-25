"""Migration 0204 builds what is missing or broken and keeps an index that is there.
That the lookups use them is checked in ``test_live_sessions_are_looked_up.py``."""

from __future__ import annotations

import psycopg
import pytest

from tests.conftest import needs_docker
from tests.helpers.alembic import run_alembic


def _indexes(db_url: str, *statements: str) -> dict[str, tuple[int, bool]]:
    """Run ``statements``, then return the oid and validity of the two by name."""
    with psycopg.connect(db_url, autocommit=True) as conn:
        for statement in statements:
            conn.execute(statement)
        rows = conn.execute(
            "SELECT c.relname, c.oid, i.indisvalid FROM pg_index i "
            "  JOIN pg_class c ON c.oid = i.indexrelid "
            " WHERE c.relname IN ('sessions_live_idx', 'wf_runs_launcher_idx')"
        ).fetchall()
    return {name: (oid, valid) for name, oid, valid in rows}


@needs_docker
@pytest.mark.integration
def test_keeps_what_is_built_and_builds_the_rest(migration_db_url: str) -> None:
    assert run_alembic(["upgrade", "0203"], migration_db_url).returncode == 0
    before = _indexes(
        migration_db_url,
        "CREATE INDEX sessions_live_idx ON sessions (id) WHERE archived_at IS NULL",
        "CREATE INDEX wf_runs_launcher_idx ON wf_runs (id)",
        "UPDATE pg_index SET indisvalid = false "
        " WHERE indexrelid = 'wf_runs_launcher_idx'::regclass",
    )

    up = run_alembic(["upgrade", "0204"], migration_db_url)
    assert up.returncode == 0, up.stderr
    after = _indexes(migration_db_url)
    assert after["sessions_live_idx"] == before["sessions_live_idx"]
    assert after["wf_runs_launcher_idx"][0] != before["wf_runs_launcher_idx"][0]
    assert all(valid for _, valid in after.values())

    down = run_alembic(["downgrade", "0203"], migration_db_url)
    assert down.returncode == 0, down.stderr
    assert _indexes(migration_db_url) == {}
