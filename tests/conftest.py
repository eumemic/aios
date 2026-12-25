"""Shared pytest fixtures for aios tests.

* ``postgres_container`` — session-scoped testcontainer running Postgres
* ``migrated_db_url`` — runs alembic upgrade head + applies the procrastinate
  schema and aios lock-release trigger against the testcontainer
* ``seeded_databases`` — session-scoped: databases that take long to fill, filled
  once and copied for each test
* ``_empty_tables_function`` — session-scoped: installs the function that
  empties every public-schema table, once after migrations
* ``_reset_db_state`` — function-scoped: empties all public-schema tables
  before each test so the session-scoped DB stays isolated between tests.
  Yields the asyncpg connection so downstream fixtures (``aios_env``) can
  reuse it without paying a second connect round-trip
* ``aios_env_minimal`` — env vars only, no DB seeding. For tests that
  exercise pre-bootstrap state (bootstrap endpoint tests, etc.)
* ``aios_env`` — ``aios_env_minimal`` plus a bootstrapped root account
  whose key is ``AIOS_API_KEY``. The default for tests that need an
  authenticated route to work without manual setup

Tests that need Docker are marked ``integration``; pytest -m "not integration"
runs only the unit tests, which is what most local dev iterations use.
"""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import os
import secrets
import sys
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest import mock
from urllib.parse import urlsplit, urlunsplit

import asyncpg
import pytest
import structlog

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# Set dummy env vars at conftest IMPORT time (i.e. before pytest collection
# imports any test modules).  Some test modules import production code at
# module level — e.g. ``test_worker_heartbeat.py`` imports
# ``aios.harness.worker`` which transitively imports ``procrastinate_app``
# which calls ``get_settings()`` eagerly.  A session-scoped autouse fixture
# fires too late; collection has already crashed.
#
# ``setdefault`` lets e2e tests override with testcontainer-backed values.
os.environ.setdefault("AIOS_API_KEY", "test-key-for-unit-tests")
os.environ.setdefault(
    "AIOS_VAULT_KEY",
    base64.b64encode(secrets.token_bytes(32)).decode("ascii"),
)
os.environ.setdefault(
    "AIOS_EGRESS_CA_KEY",
    base64.b64encode(secrets.token_bytes(32)).decode("ascii"),
)
os.environ.setdefault("AIOS_DB_URL", "postgresql://x:x@localhost:5432/x")

# Scope ``AIOS_INSTANCE_ID`` per pytest-xdist worker so that
# ``SandboxRegistry.reap_orphans`` (which lists containers by the
# ``aios.instance_id`` label) only ever sees this worker's containers.
# ``Settings.instance_id`` defaults to the literal ``"default"`` —
# without this override, two xdist workers in the same CI job would
# share an instance_id and a hypothetical future test that triggers
# the orphan-reaper path would ``docker rm -f`` the sibling worker's
# live sandbox.  Today no test exercises that path, but pre-empting
# the footgun is cheap and keeps ``-n 2`` safe for future test growth.
# ``PYTEST_XDIST_WORKER`` is set by xdist to ``gw0`` / ``gw1`` / ...
# per worker and is absent in single-process runs.
_xdist_worker = os.environ.get("PYTEST_XDIST_WORKER")
if _xdist_worker:
    os.environ.setdefault("AIOS_INSTANCE_ID", f"test_{_xdist_worker}")


_DOCKER_SKIP_MOD_NAME = "aios_tests_docker_skip"


def _load_docker_skip(path: Path) -> ModuleType:
    """Load ``tests/_docker_skip.py`` by file path (no sys.path dependence)."""
    if _DOCKER_SKIP_MOD_NAME in sys.modules:
        return sys.modules[_DOCKER_SKIP_MOD_NAME]
    spec = importlib.util.spec_from_file_location(_DOCKER_SKIP_MOD_NAME, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[_DOCKER_SKIP_MOD_NAME] = mod  # registered before exec, standard pattern
    spec.loader.exec_module(mod)
    return mod


_docker_skip = _load_docker_skip(Path(__file__).with_name("_docker_skip.py"))

# Red end-of-run banner counting Docker-gated skips (WP-25 X8).
pytest_terminal_summary = _docker_skip.pytest_terminal_summary


def _docker_available() -> bool:
    """Check if Docker is available, ensuring ``DOCKER_HOST`` is set.

    Thin wrapper over ``tests/_docker_skip.py``'s cached probe.
    """
    available: bool = _docker_skip.probe_docker()[0]
    return available


def _docker_skip_reason() -> str:
    reason: str = _docker_skip.docker_skip_reason(_docker_skip.probe_docker()[1])
    return reason


needs_docker = pytest.mark.skipif(
    not _docker_available(),
    reason=_docker_skip_reason(),
)


# The major version production runs, so that query plans are checked against the
# planner that will choose them. ``compose.yml`` starts 16, which CI covers by
# setting ``AIOS_TEST_POSTGRES_IMAGE`` on the non-docker e2e shard.
_POSTGRES_IMAGE = "postgres:18-alpine"


@pytest.fixture(scope="session")
def postgres_container() -> Iterator[Any]:
    if not _docker_available():
        pytest.skip(_docker_skip_reason())
    from testcontainers.postgres import PostgresContainer

    # Ephemeral test server: crash-durability is meaningless for a throwaway
    # container, so trade it for markedly cheaper commits and DDL.  This
    # speeds every alembic replay, most visibly on fsync-slow CI runner disks.
    image = os.environ.get("AIOS_TEST_POSTGRES_IMAGE", _POSTGRES_IMAGE)
    container = PostgresContainer(image).with_command(
        "postgres -c fsync=off -c synchronous_commit=off -c full_page_writes=off"
    )
    container.start()
    try:
        yield container
    finally:
        # Takes 5 to 20 s after a whole suite. A CI runner is thrown away anyway.
        if not os.environ.get("CI"):
            container.stop()


@pytest.fixture(scope="session")
def db_url(request: pytest.FixtureRequest) -> str:
    """Return an external test DB when configured, otherwise start the container."""
    external_url = os.environ.get("AIOS_TEST_DB_URL")
    if external_url:
        return external_url

    postgres_container = request.getfixturevalue("postgres_container")
    host = postgres_container.get_container_host_ip()
    port = postgres_container.get_exposed_port(5432)
    user = postgres_container.username
    password = postgres_container.password
    db = postgres_container.dbname
    return f"postgresql://{user}:{password}@{host}:{port}/{db}"


@pytest.fixture(scope="session")
def migrated_db_url(db_url: str) -> str:
    """Run alembic upgrade head against the testcontainer, then apply the
    procrastinate schema and the aios lock-release trigger. Returns the URL."""
    from aios.db.migrations import apply_procrastinate_schema, upgrade_to_head

    upgrade_to_head(db_url)
    asyncio.run(apply_procrastinate_schema(db_url))
    return db_url


def _sibling(url: str, suffix: str) -> str:
    """The URL of another database on the server of ``url``."""
    parts = urlsplit(url)
    return urlunsplit(parts._replace(path=f"{parts.path}_{suffix}"))


async def _create_database(url: str, *, like: str) -> None:
    """Create the database at ``url``, or replace it, as a copy of the one at ``like``,
    planner statistics included. Takes a tenth of a second for 100 MB. Nobody may be
    connected to ``like``."""
    await _drop_database(url)
    name, original = (urlsplit(one).path[1:] for one in (url, like))
    await _on_server(url, f'CREATE DATABASE "{name}" TEMPLATE "{original}" STRATEGY FILE_COPY')


async def _drop_database(url: str) -> None:
    await _on_server(url, f'DROP DATABASE IF EXISTS "{urlsplit(url).path[1:]}" WITH (FORCE)')


async def _on_server(url: str, sql: str) -> None:
    conn = await asyncpg.connect(urlunsplit(urlsplit(url)._replace(path="/postgres")))
    try:
        await conn.execute(sql)
    finally:
        await conn.close()


class SeededDatabases:
    """Databases that take long to fill: filled once, then copied for each test."""

    def __init__(self, migrated_db_url: str) -> None:
        self._url = migrated_db_url
        self._filled: dict[Callable[..., Any], tuple[str, Any]] = {}

    @asynccontextmanager
    async def copy(
        self, seed: Callable[[asyncpg.Pool[Any]], Awaitable[Any]]
    ) -> AsyncIterator[tuple[asyncpg.Pool[Any], Any]]:
        """A pool on a copy of the database that ``seed`` filled, and what it returned.

        ``seed`` gets a migrated database with the account ``acc_test_stub``.
        """
        async with self.copy_url(seed) as (url, result), self._pool(url) as pool:
            yield pool, result

    @asynccontextmanager
    async def copy_url(
        self, seed: Callable[[asyncpg.Pool[Any]], Awaitable[Any]]
    ) -> AsyncIterator[tuple[str, Any]]:
        if seed not in self._filled:
            url = _sibling(self._url, f"seeded_{len(self._filled)}")
            await _create_database(url, like=await self._empty())
            async with self._pool(url) as pool:
                await pool.execute(_INSERT_ROOT_ACCOUNT)
                self._filled[seed] = url, await seed(pool)
        url, result = self._filled[seed]
        copy_url = _sibling(url, "copy")
        await _create_database(copy_url, like=url)
        try:
            yield copy_url, result
        finally:
            await _drop_database(copy_url)

    async def _empty(self) -> str:
        """A migrated database without any rows. Not a copy of the one the tests share,
        which has connections."""
        from aios.db.migrations import apply_procrastinate_schema, upgrade_to_head

        url = _sibling(self._url, "empty")
        if not self._filled:
            await _drop_database(url)
            await _on_server(url, f'CREATE DATABASE "{urlsplit(url).path[1:]}"')
            await asyncio.to_thread(upgrade_to_head, url)
            await apply_procrastinate_schema(url)
        return url

    @staticmethod
    @asynccontextmanager
    async def _pool(url: str) -> AsyncIterator[asyncpg.Pool[Any]]:
        from aios.db.pool import create_pool

        pool = await create_pool(url, min_size=1, max_size=4)
        try:
            yield pool
        finally:
            await pool.close()


@pytest.fixture(scope="session")
def seeded_databases(migrated_db_url: str) -> SeededDatabases:
    return SeededDatabases(migrated_db_url)


_INSERT_ROOT_ACCOUNT = """
    INSERT INTO accounts (id, parent_account_id, can_mint_children, display_name)
    VALUES ('acc_test_stub', NULL, TRUE, 'test-root')
"""


# Leaves every table of ``public`` empty, as one ``TRUNCATE`` of them all would, but
# touches only those that were used. Truncating 60 mostly unused tables with 200 indexes
# took longer than most tests.
#
# A table that others refer to can only be truncated together with them, which would be
# most of them, so it is emptied with ``DELETE``. But the planner looks at how large a
# table's files are and at what it was last told about them, and tests check its plans:
# a table that has grown, or was analyzed, is truncated after all.
#
# ``alembic_version`` is schema-version *metadata*, not test data: without its row the
# DB reads as "unmigrated", which the boot-admission gate correctly refuses
# (tests/integration/test_boot_admission_gate_db.py).
_EMPTY_TABLES_FUNCTION = """
CREATE SCHEMA test_support;
CREATE FUNCTION test_support.empty_tables() RETURNS void LANGUAGE plpgsql AS $$
DECLARE
    tables regclass[] := ARRAY(
        SELECT oid FROM pg_class
         WHERE relnamespace = 'public'::regnamespace AND relkind = 'r'
           AND relname <> 'alembic_version'
         ORDER BY oid);
    referred_to regclass[] := ARRAY(
        SELECT DISTINCT confrelid FROM pg_constraint WHERE contype = 'f');
    one regclass;
    size bigint;
    rows_known real;
BEGIN
    -- Wait for whatever the last test left running, as TRUNCATE does.
    EXECUTE 'LOCK TABLE ' || array_to_string(tables, ', ') || ' IN ACCESS EXCLUSIVE MODE';
    -- No foreign key checks and no triggers for the DELETEs.
    PERFORM set_config('session_replication_role', 'replica', true);
    FOREACH one IN ARRAY tables LOOP
        SELECT pg_relation_size(oid), reltuples INTO size, rows_known
          FROM pg_class WHERE oid = one;
        IF size = 0 AND rows_known = -1 THEN
            CONTINUE;  -- as a TRUNCATE leaves it
        ELSIF one = ANY (referred_to) AND size <= 2 * 8192 AND rows_known = -1 THEN
            EXECUTE format('DELETE FROM %s', one);
        ELSE
            EXECUTE format('TRUNCATE %s CASCADE', one);
        END IF;
    END LOOP;
    PERFORM setval(format('%I.%I', schemaname, sequencename)::regclass, start_value, false)
       FROM pg_sequences
      WHERE schemaname = 'public' AND last_value IS NOT NULL;
END $$;
"""


@pytest.fixture(scope="session")
def _empty_tables_function(migrated_db_url: str) -> None:
    async def create() -> None:
        conn = await asyncpg.connect(migrated_db_url)
        try:
            await conn.execute(_EMPTY_TABLES_FUNCTION)
        finally:
            await conn.close()

    asyncio.run(create())


@pytest.fixture
async def _reset_db_state(migrated_db_url: str, _empty_tables_function: None) -> AsyncIterator[Any]:
    """Empty every public-schema table before each test, yielding the
    connection so downstream fixtures (``aios_env``) can reuse it instead
    of opening their own.

    Restores the cross-test isolation that module-scoped Postgres used to
    provide.
    """
    conn = await asyncpg.connect(migrated_db_url)
    try:
        await conn.execute("SELECT test_support.empty_tables()")
        yield conn
    finally:
        await conn.close()


@pytest.fixture(autouse=True)
def _reset_sse_starlette_shutdown_state() -> Iterator[None]:
    """Neutralize sse-starlette's cross-test ``AppStatus.should_exit`` contamination.

    ``sse-starlette.sse.AppStatus`` is a module-level class with a class-attribute
    ``should_exit`` flag plus a per-thread background watcher that polls a captured
    ``uvicorn.Server`` instance.  When an in-process uvicorn fixture's teardown sets
    ``server.should_exit = True``, the watcher (if it has had time to poll —
    interval is 0.5 s) latches the global ``AppStatus.should_exit = True`` and is
    never reset.  Every later test's first SSE request then sees
    ``AppStatus.should_exit`` is True at the top of
    :func:`sse_starlette.sse._listen_for_exit_signal`, which returns immediately,
    triggering :func:`cancel_on_finish` in the SSE :class:`EventSourceResponse`'s
    task group and killing the SSE generator before its body iterator yields
    anything.  The client sees ``peer closed connection without sending complete
    message body``; the server logs ``ASGI callable returned without completing
    response.``

    The watcher firing is timing-dependent — fast hosts (developer laptops) often
    finish a test before the next 0.5 s poll, so contamination doesn't latch.  CI
    hosts (slower Ubuntu runners) routinely lose the race, which is why the three
    connector e2e tests (signal register/captcha, telegram multi-connection) flaked
    in CI but never locally.  Tearing the flag back to False before each test
    breaks the contamination chain without disabling the watcher entirely (kept
    on so production deployments still observe SIGTERM-triggered graceful drain).
    See aios#365.
    """
    from sse_starlette.sse import AppStatus

    AppStatus.should_exit = False
    yield
    AppStatus.should_exit = False


@pytest.fixture
def aios_env_minimal(
    migrated_db_url: str, _reset_db_state: Any, tmp_path: Path
) -> Iterator[dict[str, str]]:
    """Set the env vars the FastAPI app needs, without seeding any data.

    Use this when the test specifically needs a fresh-install state —
    e.g. the bootstrap-endpoint tests, which expect no root account
    to exist yet. Most tests want :func:`aios_env`, which layers a
    bootstrapped root on top so the auth dep accepts ``AIOS_API_KEY``
    as a bearer token without further setup.
    """
    env_vars = {
        "AIOS_API_KEY": "aios_" + secrets.token_urlsafe(32),
        "AIOS_VAULT_KEY": base64.b64encode(secrets.token_bytes(32)).decode("ascii"),
        "AIOS_EGRESS_CA_KEY": base64.b64encode(secrets.token_bytes(32)).decode("ascii"),
        "AIOS_DB_URL": migrated_db_url,
        "AIOS_WORKSPACE_ROOT": str(tmp_path / "workspaces"),
        # Tests exercise the production default. Legacy env-key behavior is opt-in.
        "AIOS_INFERENCE_CREDENTIAL_POLICY": "account_only",
        # Issue #807: point the docker_harness-driven e2e provisions at the
        # repo's authored seccomp profile. The config default resolves to the
        # baked /app/docker path, which doesn't exist on the host running the
        # tests; this overrides it to the in-tree file so seccomp is actually
        # enforced on e2e sandboxes (e.g. the Limited-provision regression).
        "AIOS_SANDBOX_SECCOMP_PROFILE": str(
            Path(__file__).parents[1] / "docker" / "seccomp-sandbox.json"
        ),
    }
    with mock.patch.dict(os.environ, env_vars):
        from aios.config import get_settings

        get_settings.cache_clear()
        yield env_vars
        get_settings.cache_clear()


@pytest.fixture
async def aios_env(aios_env_minimal: dict[str, str], _reset_db_state: Any) -> dict[str, str]:
    """Env vars + a bootstrapped root whose key is ``AIOS_API_KEY``.

    Auth looks the bearer token up against ``account_keys``, so any
    test that hits an authenticated route needs a matching DB row.
    This fixture seeds that row using ``AIOS_API_KEY``'s sha256 hash.

    Reuses the connection yielded by :func:`_reset_db_state` to dodge
    a second ``asyncpg.connect`` round-trip per test (~27 ms).

    Async so the seed step runs on the same event loop pytest-asyncio
    drives the test on — avoids the spurious ``asyncio.run`` event-loop
    isolation that caused ASGI-callable teardown flakiness in CI.
    """
    from aios.services.accounts import hash_key

    plaintext = aios_env_minimal["AIOS_API_KEY"]
    conn = _reset_db_state

    # PR 6: insert ``acc_test_stub`` as the root account itself and bind
    # the bootstrap API key directly to it, so auth resolves the bearer
    # to the same account_id every test body uses as its scoping arg.
    # Bypasses ``bootstrap_root_account`` (which would generate a fresh
    # ULID we'd have to thread back through 44 test files).
    await conn.execute(_INSERT_ROOT_ACCOUNT)
    await conn.execute(
        """
        INSERT INTO account_keys (key_id, account_id, hash, label)
        VALUES ('akey_test', 'acc_test_stub', $1, 'test-root')
        """,
        hash_key(plaintext),
    )
    return aios_env_minimal


@pytest.fixture(autouse=True)
def _configure_structlog_for_tests() -> Iterator[None]:
    """Configure structlog before every test so caplog captures all messages.

    Two changes vs. structlog's bare default (which is what tests see when
    nothing calls aios.logging.configure_logging at process start):

    1. logger_factory=structlog.stdlib.LoggerFactory() — routes log records
       through Python's stdlib logging, which is what caplog hooks. The bare
       default uses PrintLoggerFactory, which writes to stdout and is invisible
       to caplog.

    2. cache_logger_on_first_use=False — modules with module-level
       log = structlog.get_logger() bind their config on first call. Caching
       freezes that binding, so tests reconfiguring structlog (e.g., here)
       cannot affect already-bound loggers. Disabling caching costs ~1us
       per call to rebind — negligible at test-suite scale.

    Function scope (not session) is deliberate: mid-suite code reconfigures
    structlog and would otherwise leak across tests. ``aios.api.app.create_app``
    calls ``aios.logging.configure_logging`` (which sets
    cache_logger_on_first_use=True), and the ``capture_logs`` fixtures in
    test_db_pool.py / test_worker_exit_diagnostics.py call
    ``structlog.reset_defaults()`` in teardown. A once-per-session fixture
    cannot defend against either — re-applying before each test does.
    """
    current = structlog.get_config()
    structlog.configure(
        **{
            **current,
            "logger_factory": structlog.stdlib.LoggerFactory(),
            "cache_logger_on_first_use": False,
        }
    )
    yield
    structlog.configure(**current)
