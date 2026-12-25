"""Integration tests for ``get_wake_priority_context`` (#1125).

The DB-backed half of the wake-priority re-key: ``defer_wake`` derives its
foreground/background demotion per-stimulus from the **triggering edge's
up-link** (#1123's ``request_opened`` ``caller``) rather than the run-only
``parent_run_id`` column, so every caller kind (api/session/run) demotes
uniformly when its ancestor is background.

Exercises ``get_wake_priority_context`` against real session + event rows for
each caller kind; the unit tier (``tests/unit/test_wake_priority.py``) covers
the ``defer_wake`` priority wiring with the query mocked.
"""

from __future__ import annotations

import random
from collections.abc import AsyncIterator
from typing import Any

import asyncpg
import pytest

from aios.db import queries
from aios.db.pool import create_pool
from aios.models.sessions import Ok
from tests.integration.conftest import seed_agent_env_session

pytestmark = pytest.mark.integration

_ACCOUNT = "acc_wake_priority"


@pytest.fixture
async def pool_env(
    migrated_db_url: str, _reset_db_state: None
) -> AsyncIterator[tuple[asyncpg.Pool[Any], str, str, str]]:
    """Yield ``(pool, account_id, agent_id, environment_id)`` for a fresh tenant."""
    pool = await create_pool(migrated_db_url, min_size=1, max_size=4)
    try:
        async with pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO accounts (id, parent_account_id, can_mint_children, display_name) "
                "VALUES ($1, NULL, TRUE, 'wake-priority-test')",
                _ACCOUNT,
            )
        agent, env, _session = await seed_agent_env_session(
            pool, account_id=_ACCOUNT, prefix="wake-priority"
        )
        yield pool, _ACCOUNT, agent.id, env.id
    finally:
        await pool.close()


async def _open_edge(
    pool: asyncpg.Pool[Any],
    *,
    session_id: str,
    request_id: str,
    caller: dict[str, Any],
    awaited: bool = True,
) -> None:
    async with pool.acquire() as conn, conn.transaction():
        await queries.append_request_opened(
            conn,
            session_id=session_id,
            account_id=_ACCOUNT,
            request_id=request_id,
            caller=caller,
            depth=0,
            environment_id="env_x",
            frozen_surface={"tools": [], "mcp_servers": [], "http_servers": []},
            vault_ids=[],
            awaited=awaited,
        )


async def _insert_session(
    pool: asyncpg.Pool[Any], *, agent_id: str, environment_id: str, origin: str
) -> str:
    """Insert a bare session with a chosen ``origin``, return its id."""
    async with pool.acquire() as conn:
        session = await queries.insert_session(
            conn,
            account_id=_ACCOUNT,
            agent_id=agent_id,
            environment_id=environment_id,
            agent_version=1,
            title=None,
            metadata={},
        )
        await conn.execute("UPDATE sessions SET origin = $2 WHERE id = $1", session.id, origin)
    return session.id


async def _close_edge(pool: asyncpg.Pool[Any], *, session_id: str, request_id: str) -> None:
    """Answer a request (``request_response``), so its edge is no longer open."""
    async with pool.acquire() as conn:
        wrote = await queries.write_response_if_absent(
            conn,
            session_id,
            account_id=_ACCOUNT,
            request_id=request_id,
            outcome=Ok(result={"ok": True}),
        )
    assert wrote


async def test_no_edge_is_foreground(pool_env: tuple[asyncpg.Pool[Any], str, str, str]) -> None:
    """An ordinary root / fg-user session (no ``request_opened`` edge) → foreground."""
    pool, _account, agent_id, env_id = pool_env
    sid = await _insert_session(pool, agent_id=agent_id, environment_id=env_id, origin="foreground")
    async with pool.acquire() as conn:
        ctx = await queries.get_wake_priority_context(conn, sid)
    assert ctx is not None and ctx[1] is False


async def test_run_caller_is_background(
    pool_env: tuple[asyncpg.Pool[Any], str, str, str],
) -> None:
    """A run-launched request-serving child (``caller.kind='run'``) → background
    (the legacy ``parent_run_id`` run path, behavior-preserved)."""
    pool, _account, agent_id, env_id = pool_env
    sid = await _insert_session(pool, agent_id=agent_id, environment_id=env_id, origin="background")
    await _open_edge(
        pool, session_id=sid, request_id="req_run", caller={"kind": "run", "id": "wfr_1"}
    )
    async with pool.acquire() as conn:
        ctx = await queries.get_wake_priority_context(conn, sid)
    assert ctx is not None and ctx[1] is True


async def test_session_caller_background_root_is_background(
    pool_env: tuple[asyncpg.Pool[Any], str, str, str],
) -> None:
    """A session-launched child whose caller session is itself background-rooted
    (``origin='background'``) → background (the new behavior #1125 unlocks)."""
    pool, _account, agent_id, env_id = pool_env
    caller_sid = await _insert_session(
        pool, agent_id=agent_id, environment_id=env_id, origin="background"
    )
    sid = await _insert_session(pool, agent_id=agent_id, environment_id=env_id, origin="background")
    await _open_edge(
        pool, session_id=sid, request_id="req_s", caller={"kind": "session", "id": caller_sid}
    )
    async with pool.acquire() as conn:
        ctx = await queries.get_wake_priority_context(conn, sid)
    assert ctx is not None and ctx[1] is True


async def test_session_caller_foreground_root_is_foreground(
    pool_env: tuple[asyncpg.Pool[Any], str, str, str],
) -> None:
    """A session-launched child whose caller session is foreground-rooted stays
    foreground — a fg-user session-invoke must not demote."""
    pool, _account, agent_id, env_id = pool_env
    caller_sid = await _insert_session(
        pool, agent_id=agent_id, environment_id=env_id, origin="foreground"
    )
    sid = await _insert_session(pool, agent_id=agent_id, environment_id=env_id, origin="background")
    await _open_edge(
        pool, session_id=sid, request_id="req_s2", caller={"kind": "session", "id": caller_sid}
    )
    async with pool.acquire() as conn:
        ctx = await queries.get_wake_priority_context(conn, sid)
    assert ctx is not None and ctx[1] is False


async def test_api_caller_is_foreground(
    pool_env: tuple[asyncpg.Pool[Any], str, str, str],
) -> None:
    """An api-launched (direct user) request-serving session → foreground."""
    pool, _account, agent_id, env_id = pool_env
    sid = await _insert_session(pool, agent_id=agent_id, environment_id=env_id, origin="foreground")
    await _open_edge(
        pool, session_id=sid, request_id="req_api", caller={"kind": "api", "id": "k_1"}
    )
    async with pool.acquire() as conn:
        ctx = await queries.get_wake_priority_context(conn, sid)
    assert ctx is not None and ctx[1] is False


async def test_missing_session_is_none(
    pool_env: tuple[asyncpg.Pool[Any], str, str, str],
) -> None:
    """Deleted-session race: a vanished row → ``None`` (the foreground fall-through)."""
    pool, _account, _agent_id, _env_id = pool_env
    async with pool.acquire() as conn:
        ctx = await queries.get_wake_priority_context(conn, "ses_does_not_exist")
    assert ctx is None


# --- Multi-edge per-stimulus correctness (#1125 oldest-vs-latest-open) --------
#
# A session that has served more than one request carries several
# ``request_opened`` edges. The priority must reflect the **most-recently-opened
# still-open** edge (the current stimulus), not the oldest-ever one. These cases
# are the reachable inversions once ``POST /v1/tasks target_kind=session``
# (#1128) appends a second edge to a live session; the single-edge cases above
# cannot distinguish oldest from latest.


async def test_latest_open_edge_wins_over_older_open(
    pool_env: tuple[asyncpg.Pool[Any], str, str, str],
) -> None:
    """A background-rooted child (run edge) later invoked at foreground (api edge)
    wakes **foreground** — the latest open edge is the api stimulus, not the
    oldest run edge. The starvation inversion #1125 exists to prevent."""
    pool, _account, agent_id, env_id = pool_env
    sid = await _insert_session(pool, agent_id=agent_id, environment_id=env_id, origin="background")
    await _open_edge(
        pool, session_id=sid, request_id="req_run_old", caller={"kind": "run", "id": "wfr_1"}
    )
    await _open_edge(
        pool, session_id=sid, request_id="req_api_new", caller={"kind": "api", "id": "k_1"}
    )
    async with pool.acquire() as conn:
        ctx = await queries.get_wake_priority_context(conn, sid)
    assert ctx is not None and ctx[1] is False


async def test_latest_open_edge_demotes_when_newer_is_background(
    pool_env: tuple[asyncpg.Pool[Any], str, str, str],
) -> None:
    """The symmetric inversion: a foreground-first session (api edge) later driven
    by a background run edge wakes **background** — the latest open edge is the run
    stimulus, so background fan-out can't compete with user messages."""
    pool, _account, agent_id, env_id = pool_env
    sid = await _insert_session(pool, agent_id=agent_id, environment_id=env_id, origin="background")
    await _open_edge(
        pool, session_id=sid, request_id="req_api_old", caller={"kind": "api", "id": "k_1"}
    )
    await _open_edge(
        pool, session_id=sid, request_id="req_run_new", caller={"kind": "run", "id": "wfr_1"}
    )
    async with pool.acquire() as conn:
        ctx = await queries.get_wake_priority_context(conn, sid)
    assert ctx is not None and ctx[1] is True


async def test_answered_edge_is_excluded(
    pool_env: tuple[asyncpg.Pool[Any], str, str, str],
) -> None:
    """An answered (``request_response``-closed) edge no longer counts: a session
    whose only request has been answered falls back to the foreground default,
    matching the docstring's **still-open** edge contract."""
    pool, _account, agent_id, env_id = pool_env
    sid = await _insert_session(pool, agent_id=agent_id, environment_id=env_id, origin="background")
    await _open_edge(
        pool, session_id=sid, request_id="req_run_done", caller={"kind": "run", "id": "wfr_1"}
    )
    await _close_edge(pool, session_id=sid, request_id="req_run_done")
    async with pool.acquire() as conn:
        ctx = await queries.get_wake_priority_context(conn, sid)
    assert ctx is not None and ctx[1] is False


async def test_unawaited_tell_edge_still_demotes_background(
    pool_env: tuple[asyncpg.Pool[Any], str, str, str],
) -> None:
    """A background-rooted session whose only open edge is an **unawaited**
    ``Tell(NewSession)`` spawn (``awaited=false``, ``caller.kind='run'``) still
    wakes **background**.

    Pins the intentional ``awaited_only=False`` choice in
    :func:`get_wake_priority_context`: the wake-priority demotion keys off *any*
    triggering up-link — a ``Tell``-spawned child of a background run is a fan-out
    descendant and must yield to user-facing sessions — so this query's open set
    is deliberately a **superset** of :func:`get_open_request_ids`'s (which would
    exclude this unawaited edge). A future "tidy" that adds the ``awaited`` filter
    to this reader would break this case loudly.
    """
    pool, _account, agent_id, env_id = pool_env
    sid = await _insert_session(pool, agent_id=agent_id, environment_id=env_id, origin="background")
    await _open_edge(
        pool,
        session_id=sid,
        request_id="req_tell",
        caller={"kind": "run", "id": "wfr_tell"},
        awaited=False,
    )
    async with pool.acquire() as conn:
        ctx = await queries.get_wake_priority_context(conn, sid)
    assert ctx is not None and ctx[1] is True


# ─── the scan floor ──────────────────────────────────────────────────────────
#
# The lookup reads only edges at or above ``open_request_scan_floor``, plus the
# session's first edge. The floor says nothing about unawaited edges, so these
# pin that bounding the read never changes the answer.


async def _advance_floor(pool: asyncpg.Pool[Any], session_id: str) -> None:
    async with pool.acquire() as conn:
        await queries.advance_open_request_scan_floor(conn, session_id, account_id=_ACCOUNT)


async def _is_background(pool: asyncpg.Pool[Any], session_id: str) -> bool:
    async with pool.acquire() as conn:
        ctx = await queries.get_wake_priority_context(conn, session_id)
    assert ctx is not None
    return ctx[1]


async def test_tell_edge_below_the_scan_floor_still_demotes(
    pool_env: tuple[asyncpg.Pool[Any], str, str, str],
) -> None:
    pool, _account, agent_id, env_id = pool_env
    sid = await _insert_session(pool, agent_id=agent_id, environment_id=env_id, origin="background")
    await _open_edge(
        pool,
        session_id=sid,
        request_id="req_tell",
        caller={"kind": "run", "id": "wfr_tell"},
        awaited=False,
    )
    await _open_edge(pool, session_id=sid, request_id="req_api", caller={"kind": "api", "id": "k"})
    await _close_edge(pool, session_id=sid, request_id="req_api")
    await _advance_floor(pool, sid)
    async with pool.acquire() as conn:
        floor, tell_seq = await conn.fetchrow(
            "SELECT s.open_request_scan_floor, (SELECT min(seq) FROM events e "
            " WHERE e.session_id = s.id AND e.data->>'event' = 'request_opened') "
            "FROM sessions s WHERE s.id = $1",
            sid,
        )
    assert floor > tell_seq, "the floor never moved past the Tell edge"
    assert await _is_background(pool, sid) is True


async def test_open_edge_with_a_deleted_caller_outranks_the_first_edge(
    pool_env: tuple[asyncpg.Pool[Any], str, str, str],
) -> None:
    """A newer open edge decides even when its caller is gone (foreground); the
    lookup must not fall through to the older background ``Tell``."""
    pool, _account, agent_id, env_id = pool_env
    sid = await _insert_session(pool, agent_id=agent_id, environment_id=env_id, origin="background")
    await _open_edge(
        pool,
        session_id=sid,
        request_id="req_tell",
        caller={"kind": "run", "id": "wfr_tell"},
        awaited=False,
    )
    await _open_edge(
        pool,
        session_id=sid,
        request_id="req_orphan",
        caller={"kind": "session", "id": "sess_deleted"},
    )
    assert await _is_background(pool, sid) is False


@pytest.mark.parametrize("seed", range(6))
async def test_matches_a_model_over_random_request_histories(
    pool_env: tuple[asyncpg.Pool[Any], str, str, str], seed: int
) -> None:
    """Random opens, answers and floor advances, checked after every step against
    the definition: the newest edge that is still open decides."""
    pool, _account, agent_id, env_id = pool_env
    rng = random.Random(seed)
    sid = await _insert_session(pool, agent_id=agent_id, environment_id=env_id, origin="background")
    background = await _insert_session(
        pool, agent_id=agent_id, environment_id=env_id, origin="background"
    )
    callers: list[tuple[dict[str, Any], bool]] = [
        ({"kind": "run", "id": "wfr_1"}, True),
        ({"kind": "api", "id": "k_1"}, False),
        ({"kind": "session", "id": background}, True),
        ({"kind": "session", "id": "sess_deleted"}, False),
    ]
    still_open: list[tuple[str, bool, bool]] = []  # (request_id, awaited, is_background)
    for i in range(24):
        answerable = [e for e in still_open if e[1]]
        move = rng.random()
        if i == 0 or not answerable or move < 0.4:
            caller, is_background = rng.choice(callers)
            # Only a session's first edge can be unawaited: creation is its one writer.
            awaited = i > 0 or rng.random() < 0.5
            await _open_edge(
                pool, session_id=sid, request_id=f"req_{i}", caller=caller, awaited=awaited
            )
            still_open.append((f"req_{i}", awaited, is_background))
        elif move < 0.8:
            edge = rng.choice(answerable)
            await _close_edge(pool, session_id=sid, request_id=edge[0])
            still_open.remove(edge)
        else:
            await _advance_floor(pool, sid)
        expected = still_open[-1][2] if still_open else False
        assert await _is_background(pool, sid) is expected, (seed, i, still_open)
