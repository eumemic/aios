"""In-process alembic runner for the ``test_migrations_*`` modules.

Mirrors the CLI contract the migration tests are written against —
``returncode`` 0/1, captured ``stdout``, failure text in ``stderr`` — while
skipping the ``uv run`` + interpreter + import cost every invocation used to
pay as a subprocess (~1 s x ~150 call sites).  A migration that raises (e.g.
a guarded downgrade) surfaces as ``returncode`` 1 with the traceback in
``stderr``, which is where the tests grep for messages like
``"cannot downgrade"``.

Nearly every test starts from an empty database and upgrades it to the revision
before its own. That replayed up to 200 migrations each time, always the same ones;
now each worker keeps the databases it got that way and starts from the nearest.
"""

from __future__ import annotations

import io
import os
import subprocess
import traceback
from pathlib import Path
from unittest import mock
from urllib.parse import urlsplit, urlunsplit

import psycopg

from aios.db.migrations import alembic_config

# Databases upgraded from zero, by server and revision.
_UPGRADED: dict[str, dict[int, str]] = {}


def _upgrade_from_zero(db_url: str, revision: str) -> int | None:
    """If ``db_url`` is an empty database about to be upgraded, replace it by a copy of
    one that already is part of the way. Returns the revision to keep it under."""
    from alembic.script import ScriptDirectory

    if revision == "head":
        revision = ScriptDirectory.from_config(alembic_config()).get_current_head() or ""
    with psycopg.connect(db_url) as conn:
        found = conn.execute(
            "SELECT EXISTS (SELECT FROM pg_class WHERE relnamespace = 'public'::regnamespace),"
            "       (SELECT count(*) FROM pg_stat_activity WHERE datname = current_database())"
        ).fetchone()
    if not revision.isdigit() or found != (False, 1):
        return None  # not empty, or the test is connected to it
    parts = urlsplit(db_url)
    upgraded = _UPGRADED.setdefault(parts.netloc, {})
    start = max((r for r in upgraded if r <= int(revision)), default=None)
    if start is not None:
        _copy(db_url, upgraded[start], parts.path[1:])
    return None if start == int(revision) else int(revision)


def _keep(db_url: str, revision: int) -> None:
    parts = urlsplit(db_url)
    kept = f"aios_upgraded_{revision}"
    _copy(db_url, parts.path[1:], kept)
    _UPGRADED[parts.netloc][revision] = kept


def _copy(db_url: str, source: str, target: str) -> None:
    server = urlunsplit(urlsplit(db_url)._replace(path="/postgres"))
    with psycopg.connect(server, autocommit=True) as conn:
        conn.execute(f'DROP DATABASE IF EXISTS "{target}"')
        conn.execute(f'CREATE DATABASE "{target}" TEMPLATE "{source}" STRATEGY FILE_COPY')


def run_alembic(
    args: list[str],
    db_url: str,
    *,
    extra_env: dict[str, str] | None = None,
    migrations: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """In-process ``alembic upgrade|downgrade <revision>`` against ``db_url``.

    ``extra_env`` is for migrations that read configuration from the
    environment (0057 reads ``AIOS_WORKSPACE_ROOT``; 0154 reads
    ``AIOS_VAULT_KEY``). ``migrations`` is a directory to use instead of the
    repository's: to run an altered migration, alter a copy. Other test workers
    load the real files at any moment.
    """
    from alembic import command

    action, revision = args
    runner = {"upgrade": command.upgrade, "downgrade": command.downgrade}[action]
    out = io.StringIO()
    cfg = alembic_config(stdout=out)
    keep = None
    if migrations is not None:
        cfg.set_main_option("script_location", str(migrations))
    elif action == "upgrade":
        keep = _upgrade_from_zero(db_url, revision)
    # ``migrations/env.py`` reads the URL from ``AIOS_DB_URL``.
    with mock.patch.dict(os.environ, {"AIOS_DB_URL": db_url, **(extra_env or {})}):
        try:
            runner(cfg, revision)
        except Exception:
            return subprocess.CompletedProcess(
                ["alembic", *args],
                returncode=1,
                stdout=out.getvalue(),
                stderr=traceback.format_exc(),
            )
    if keep is not None:
        _keep(db_url, keep)
    return subprocess.CompletedProcess(
        ["alembic", *args], returncode=0, stdout=out.getvalue(), stderr=""
    )
