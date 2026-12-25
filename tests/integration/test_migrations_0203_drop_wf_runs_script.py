"""Migration 0203: the runs' own copies of their scripts are gone, nothing else is."""

from __future__ import annotations

import psycopg
import pytest

from tests.conftest import needs_docker
from tests.helpers.alembic import run_alembic

pytestmark = [needs_docker, pytest.mark.integration]


def _alembic(action: str, revision: str, db_url: str) -> None:
    done = run_alembic([action, revision], db_url)
    assert done.returncode == 0, f"{action} to {revision} failed:\n{done.stderr}\n{done.stdout}"


def test_drops_the_copies_and_gives_them_back(migration_db_url: str) -> None:
    insert_run = (
        "INSERT INTO wf_runs (id, account_id, environment_id, script_sha, host_semantics_epoch) "
        "VALUES (%s, 'acc', 'env', %s, 0)"
    )
    _alembic("upgrade", "0202", migration_db_url)
    with psycopg.connect(migration_db_url, autocommit=True) as conn:
        conn.execute(
            "INSERT INTO accounts (id, parent_account_id, can_mint_children, display_name) "
            "VALUES ('acc', NULL, TRUE, 'acc')"
        )
        conn.execute("INSERT INTO environments (id, name, account_id) VALUES ('env', 'env', 'acc')")
        conn.execute("INSERT INTO wf_scripts (sha, script) VALUES ('sha-a', 'a'), ('sha-b', 'b')")
        conn.execute(insert_run, ("before", "sha-a"))

    _alembic("upgrade", "0203", migration_db_url)
    with psycopg.connect(migration_db_url, autocommit=True) as conn:
        with pytest.raises(psycopg.errors.UndefinedColumn):
            conn.execute("SELECT script FROM wf_runs")
        # The image that ran before, and may run again, writes a run like this.
        conn.execute(insert_run, ("after", "sha-b"))

    _alembic("downgrade", "0202", migration_db_url)
    with psycopg.connect(migration_db_url, autocommit=True) as conn:
        conn.execute(insert_run, ("later", "sha-a"))
        assert dict(conn.execute("SELECT id, script FROM wf_runs").fetchall()) == {
            "before": "a",
            "after": "b",
            "later": "a",
        }
