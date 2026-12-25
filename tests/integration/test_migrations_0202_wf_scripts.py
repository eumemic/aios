"""Migration 0202: every run finds its script in ``wf_scripts``, and the image being
replaced can go on writing and reading ``wf_runs.script``."""

from __future__ import annotations

from typing import Any

import psycopg
import pytest

from tests.conftest import needs_docker
from tests.helpers.alembic import run_alembic

pytestmark = [needs_docker, pytest.mark.integration]


def _alembic(action: str, revision: str, db_url: str) -> None:
    done = run_alembic([action, revision], db_url)
    assert done.returncode == 0, f"{action} to {revision} failed:\n{done.stderr}\n{done.stdout}"


def _seed(conn: psycopg.Connection[Any]) -> None:
    conn.execute(
        "INSERT INTO accounts (id, parent_account_id, can_mint_children, display_name) "
        "VALUES ('acc', NULL, TRUE, 'acc')"
    )
    conn.execute("INSERT INTO environments (id, name, account_id) VALUES ('env', 'env', 'acc')")


def _old_insert(conn: psycopg.Connection[Any], run_id: str, sha: str, script: str) -> None:
    """A run as the image before 0202 writes it."""
    conn.execute(
        "INSERT INTO wf_runs (id, account_id, environment_id, script, script_sha, "
        " host_semantics_epoch) VALUES (%s, 'acc', 'env', %s, %s, 0)",
        (run_id, script, sha),
    )


def _new_insert(conn: psycopg.Connection[Any], run_id: str, sha: str) -> None:
    """A run as the code since 0202 writes it, its script being in ``wf_scripts``."""
    conn.execute(
        "INSERT INTO wf_runs (id, account_id, environment_id, script_sha, host_semantics_epoch) "
        "VALUES (%s, 'acc', 'env', %s, 0)",
        (run_id, sha),
    )


def _scripts(conn: psycopg.Connection[Any]) -> dict[str, str]:
    return dict(conn.execute("SELECT sha, script FROM wf_scripts").fetchall())


def _columns(conn: psycopg.Connection[Any]) -> dict[str, str | None]:
    return dict(conn.execute("SELECT id, script FROM wf_runs").fetchall())


def test_runs_share_their_scripts_and_the_old_image_keeps_working(migration_db_url: str) -> None:
    _alembic("upgrade", "0201", migration_db_url)
    with psycopg.connect(migration_db_url, autocommit=True) as conn:
        _seed(conn)
        for n in range(3):
            _old_insert(conn, f"a{n}", "sha-a", "script a")
        _old_insert(conn, "b", "sha-b", "script b")

    _alembic("upgrade", "0202", migration_db_url)
    with psycopg.connect(migration_db_url, autocommit=True) as conn:
        assert _scripts(conn) == {"sha-a": "script a", "sha-b": "script b"}

        # The replaced image launches a run, then reads one that the new code launched.
        _old_insert(conn, "old", "sha-c", "script c")
        assert _scripts(conn)["sha-c"] == "script c"
        _new_insert(conn, "new", "sha-a")
        assert _columns(conn)["new"] == "script a"

        # No run without its script, and no script taken from under a run.
        with pytest.raises(psycopg.errors.ForeignKeyViolation):
            _new_insert(conn, "none", "sha-nowhere")
        with pytest.raises(psycopg.errors.ForeignKeyViolation):
            conn.execute("DELETE FROM wf_scripts WHERE sha = 'sha-a'")


def test_repeats_after_an_interruption(migration_db_url: str) -> None:
    """All but the version stamp is committed when the copying starts."""
    _alembic("upgrade", "0202", migration_db_url)
    with psycopg.connect(migration_db_url, autocommit=True) as conn:
        conn.execute("UPDATE alembic_version SET version_num = '0201'")
        _seed(conn)
        _old_insert(conn, "a", "sha-a", "script a")
    _alembic("upgrade", "0202", migration_db_url)
    with psycopg.connect(migration_db_url, autocommit=True) as conn:
        assert _scripts(conn) == {"sha-a": "script a"}


def test_downgrade_gives_every_run_its_copy_back(migration_db_url: str) -> None:
    _alembic("upgrade", "0202", migration_db_url)
    with psycopg.connect(migration_db_url, autocommit=True) as conn:
        _seed(conn)
        _old_insert(conn, "a", "sha-a", "script a")
        conn.execute("UPDATE wf_runs SET script = NULL")
    _alembic("downgrade", "0201", migration_db_url)
    with psycopg.connect(migration_db_url, autocommit=True) as conn:
        assert _columns(conn) == {"a": "script a"}
        with pytest.raises(psycopg.errors.NotNullViolation):
            _new_insert(conn, "b", "sha-a")
