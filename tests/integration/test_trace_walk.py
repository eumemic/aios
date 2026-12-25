"""DB-backed trace walk + reverse-index tests (#1149).

Exercises the children-of reverse lookup and the full ``get_trace`` walk against
real ``events`` / ``wf_runs`` / ``wf_run_events`` rows (testcontainer Postgres),
and pins that the new ``0103`` reverse indexes are actually used by the
children-of predicate (the EXPLAIN-asserting test the lock-direction-defer-DDL
plan called for).
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any
from uuid import uuid4

import asyncpg
import pytest

from aios.config import get_settings
from aios.db import queries
from aios.db.pool import create_pool
from aios.db.queries import trace as trace_q
from aios.db.queries import workflows as wf_queries
from aios.errors import ValidationError
from aios.services import trace as trace_service
from aios.services import workflows as wf_service
from tests.integration.conftest import seed_agent_env_session

pytestmark = pytest.mark.integration

_ACCOUNT = "acc_trace_walk"


@pytest.fixture
async def pool_env(
    migrated_db_url: str, _reset_db_state: None
) -> AsyncIterator[tuple[asyncpg.Pool[Any], str, str]]:
    pool = await create_pool(migrated_db_url, min_size=1, max_size=4)
    try:
        async with pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO accounts (id, parent_account_id, can_mint_children, display_name) "
                "VALUES ($1, NULL, TRUE, 'trace-walk-test')",
                _ACCOUNT,
            )
        _agent, env, _session = await seed_agent_env_session(
            pool, account_id=_ACCOUNT, prefix="trace-walk"
        )
        yield pool, _ACCOUNT, env.id
    finally:
        await pool.close()


async def _seed_run(
    pool: asyncpg.Pool[Any],
    *,
    account_id: str,
    environment_id: str,
    caller: dict[str, Any] | None = None,
    request_id: str | None = None,
) -> str:
    wf = await wf_service.create_workflow(
        pool,
        account_id=account_id,
        name=f"trace-walk-wf-{uuid4().hex}",
        script="async def main(input):\n    return None\n",
        description=None,
        tools=[],
    )
    async with pool.acquire() as conn:
        run = await wf_queries.insert_wf_run(
            conn,
            account_id=account_id,
            workflow_id=wf.id,
            environment_id=environment_id,
            parent_run_id=None,
            launcher_session_id=None,
            request_id=request_id,
            caller=caller,
            script=wf.script,
            host_semantics_epoch=1,
            input=None,
            tools=[],
            mcp_servers=[],
            http_servers=[],
            budget_usd=None,
            default_child_model="openrouter/test",
            depth=10,
        )
    return run.id


async def test_children_of_unions_edge_and_fk(
    pool_env: tuple[asyncpg.Pool[Any], str, str],
) -> None:
    pool, account_id, env_id = pool_env
    root = await _seed_run(pool, account_id=account_id, environment_id=env_id)
    # A sub-run whose caller edge names the root run.
    sub = await _seed_run(
        pool,
        account_id=account_id,
        environment_id=env_id,
        caller={"kind": "run", "id": root},
        request_id="req-sub",
    )
    async with pool.acquire() as conn:
        kids = await trace_q.children_of(
            conn, caller_kind="run", caller_id=root, account_id=account_id
        )
    ids = {(k.kind, k.id) for k in kids}
    assert ("run", sub) in ids


async def test_children_of_surfaces_the_awaited_cut(
    pool_env: tuple[asyncpg.Pool[Any], str, str],
) -> None:
    """The cancel cut reads ``ChildNode.awaited`` off the run edge — pin all three cases.

    This is the cut-readability prerequisite the supervision-tree cancel is built on
    (cancel-design §1): an owned (Ask) child carries ``awaited=true`` and dies with its
    parent; a detached (Tell) child carries ``awaited=false`` and an exit never crosses to
    it; a legacy/FK edge with no ``awaited`` key COALESCEs to ``true`` (the safe owned
    default). Held today only by the inline ``COALESCE`` in ``children_of`` — this pins it
    so a future edit can't silently flip the default and over- or under-cancel.
    """
    pool, account_id, env_id = pool_env
    root = await _seed_run(pool, account_id=account_id, environment_id=env_id)
    owned = await _seed_run(
        pool,
        account_id=account_id,
        environment_id=env_id,
        caller={"kind": "run", "id": root, "awaited": True},
        request_id="req-owned",
    )
    detached = await _seed_run(
        pool,
        account_id=account_id,
        environment_id=env_id,
        caller={"kind": "run", "id": root, "awaited": False},
        request_id="req-detached",
    )
    legacy = await _seed_run(
        pool,
        account_id=account_id,
        environment_id=env_id,
        caller={"kind": "run", "id": root},  # no awaited key → COALESCE owned default
        request_id="req-legacy",
    )
    async with pool.acquire() as conn:
        kids = await trace_q.children_of(
            conn, caller_kind="run", caller_id=root, account_id=account_id
        )
    awaited_by_id = {k.id: k.awaited for k in kids}
    assert awaited_by_id[owned] is True
    assert awaited_by_id[detached] is False
    assert awaited_by_id[legacy] is True  # COALESCE legacy → owned


async def test_children_of_is_account_scoped(
    pool_env: tuple[asyncpg.Pool[Any], str, str],
) -> None:
    pool, account_id, env_id = pool_env
    root = await _seed_run(pool, account_id=account_id, environment_id=env_id)
    await _seed_run(
        pool,
        account_id=account_id,
        environment_id=env_id,
        caller={"kind": "run", "id": root},
    )
    # A different tenant must see nothing for this caller id.
    async with pool.acquire() as conn:
        kids = await trace_q.children_of(
            conn, caller_kind="run", caller_id=root, account_id="acc_other"
        )
    assert kids == []


async def test_get_trace_dfs_root_first(
    pool_env: tuple[asyncpg.Pool[Any], str, str],
) -> None:
    pool, account_id, env_id = pool_env
    root = await _seed_run(pool, account_id=account_id, environment_id=env_id)
    sub = await _seed_run(
        pool,
        account_id=account_id,
        environment_id=env_id,
        caller={"kind": "run", "id": root},
        request_id="req-sub",
    )
    resp = await trace_service.get_trace(pool, root_kind="run", root_id=root, account_id=account_id)
    node_ids = [(e.kind, e.id) for e in resp.entries if e.kind in ("run", "session")]
    assert node_ids[0] == ("run", root)  # DFS pre-order: root first
    assert ("run", sub) in node_ids


async def test_get_trace_ceiling_truncates(
    pool_env: tuple[asyncpg.Pool[Any], str, str],
) -> None:
    pool, account_id, env_id = pool_env
    root = await _seed_run(pool, account_id=account_id, environment_id=env_id)
    for _ in range(3):
        await _seed_run(
            pool,
            account_id=account_id,
            environment_id=env_id,
            caller={"kind": "run", "id": root},
        )
    resp = await trace_service.get_trace(
        pool, root_kind="run", root_id=root, account_id=account_id, max_nodes=2
    )
    assert resp.truncated is not None
    assert resp.truncated.at_nodes == 2


async def _seed_session_called_by(
    pool: asyncpg.Pool[Any], *, run_id: str, prefix: str
) -> tuple[str, str]:
    """A session a run asked something, with a long message and a failed tool call.
    Returns its id and the text no trace has any use for."""
    text = "x" * 5_000
    _agent, _env, session = await seed_agent_env_session(pool, account_id=_ACCOUNT, prefix=prefix)
    async with pool.acquire() as conn:
        await queries.append_request_opened(
            conn,
            session_id=session.id,
            account_id=_ACCOUNT,
            request_id=f"req-{prefix}",
            caller={"kind": "run", "id": run_id},
            depth=1,
            environment_id=session.environment_id,
            frozen_surface={"tools": [], "mcp_servers": [], "http_servers": []},
            vault_ids=[],
            output_schema=None,
        )
        for data in (
            {"role": "user", "content": text},
            {"role": "tool", "tool_call_id": "tc", "content": text, "is_error": True},
        ):
            await queries.append_event(
                conn, account_id=_ACCOUNT, session_id=session.id, kind="message", data=data
            )
    return session.id, text


async def test_journals_are_cut_down_in_the_database(
    pool_env: tuple[asyncpg.Pool[Any], str, str],
) -> None:
    """The frames still show, but the text behind them is never sent."""
    pool, account_id, env_id = pool_env
    root = await _seed_run(pool, account_id=account_id, environment_id=env_id)
    session_id, text = await _seed_session_called_by(pool, run_id=root, prefix="cut")
    async with pool.acquire() as conn:
        await wf_queries.append_run_event(
            conn,
            account_id=account_id,
            run_id=root,
            type="call_result",
            payload={"capability": "gate", "result": text},
            call_key="k",
        )
        sessions = await trace_q.read_session_journal_batched(
            conn, [session_id], account_id=account_id, fields=trace_service._SESSION_FRAME_FIELDS
        )
        runs = await trace_q.read_run_journal_batched(
            conn, [root], account_id=account_id, fields=trace_service._RUN_FRAME_FIELDS
        )
    assert text not in json.dumps([sessions, runs], default=str)

    resp = await trace_service.get_trace(
        pool, root_kind="run", root_id=root, account_id=account_id, verbose=True
    )
    shown = [(e.kind, e.summary) for e in resp.entries]
    assert ("request", "request req-cut") in shown
    assert ("message", "user") in shown
    assert ("gate", "gate resumed") in shown


async def test_long_texts_are_cut(
    pool_env: tuple[asyncpg.Pool[Any], str, str],
) -> None:
    """They are shown, so they are fetched, but a line has no use for all of it."""
    pool, account_id, env_id = pool_env
    root = await _seed_run(pool, account_id=account_id, environment_id=env_id)
    long_text = "y" * 500_000
    async with pool.acquire() as conn:
        for key, etype, payload in (
            ("k1", "call_started", {"capability": "tool", "tool_name": "t", "input": long_text}),
            ("k2", "call_started", {"capability": "tool", "tool_name": "t", "input": [long_text]}),
            ("k3", "call_started", {"capability": "tool", "tool_name": "t", "input": {"a": 1}}),
            ("k4", "annotation", {"text": long_text}),
            (
                "k5",
                "run_completed",
                {"is_error": True, "error": {"kind": "boom", "message": long_text, "more": 1}},
            ),
        ):
            await wf_queries.append_run_event(
                conn,
                account_id=account_id,
                run_id=root,
                type=etype,  # type: ignore[arg-type]
                payload=payload,
                call_key=key,
            )
        [journal] = (
            await trace_q.read_run_journal_batched(
                conn,
                [root],
                account_id=account_id,
                fields=trace_service._RUN_FRAME_FIELDS | trace_service._TOOL_CALL_FIELDS,
            )
        ).values()
    assert len(json.dumps(journal, default=str)) < 10_000

    resp = await trace_service.get_trace(
        pool, root_kind="run", root_id=root, account_id=account_id, verbose=True
    )
    lines = [e.summary for e in resp.entries if e.kind in ("tool_call", "annotation")]
    assert lines[0] == "t: " + "y" * 77 + "..."
    assert lines[1].startswith('t: ["yyy')
    assert lines[2] == "t: {'a': 1}"
    assert lines[3].startswith("yyy") and len(lines[3]) == 2_000
    [failed] = [e for e in resp.entries if e.kind == "error"]
    assert (failed.summary, failed.error_kind) == ("run errored: boom", "boom")


@pytest.mark.parametrize("too_long", ["the root", "a child", "all together"])
async def test_a_trace_too_long_to_hold_is_refused(
    pool_env: tuple[asyncpg.Pool[Any], str, str], monkeypatch: pytest.MonkeyPatch, too_long: str
) -> None:
    """Every journal in the tree is read into memory at once, so one session with
    millions of events could take the whole host down. Say no before reading any."""
    pool, account_id, env_id = pool_env
    limit = get_settings().trace_max_events
    root = await _seed_run(pool, account_id=account_id, environment_id=env_id)
    first, _ = await _seed_session_called_by(pool, run_id=root, prefix="first")
    second, _ = await _seed_session_called_by(pool, run_id=root, prefix="second")
    await trace_service.get_trace(pool, root_kind="run", root_id=root, account_id=account_id)

    async with pool.acquire() as conn:
        if too_long == "the root":
            await conn.execute("UPDATE wf_runs SET last_event_seq = $1 WHERE id = $2", limit, root)
        lengths = {
            "the root": {},
            "a child": {first: limit},
            "all together": {first: limit // 2, second: limit // 2},
        }[too_long]
        for session_id, length in lengths.items():
            await conn.execute(
                "UPDATE sessions SET last_event_seq = $1 WHERE id = $2", length, session_id
            )
        await conn.execute("UPDATE wf_runs SET last_event_seq = last_event_seq + 1")

    async def unexpected(*_: Any, **__: Any) -> Any:
        raise AssertionError("read a journal of a trace that is too long")

    monkeypatch.setattr(trace_q, "read_session_journal_batched", unexpected)
    monkeypatch.setattr(trace_q, "read_run_journal_batched", unexpected)
    if too_long == "the root":
        monkeypatch.setattr(trace_service, "_walk", unexpected)
    with pytest.raises(ValidationError, match="more than the 100,000 one request may read"):
        await trace_service.get_trace(pool, root_kind="run", root_id=root, account_id=account_id)


async def test_reverse_index_used_by_children_of_predicate(
    pool_env: tuple[asyncpg.Pool[Any], str, str],
) -> None:
    """EXPLAIN pins the 0103 reverse indexes to the exact children-of predicate."""
    pool, account_id, env_id = pool_env
    root = await _seed_run(pool, account_id=account_id, environment_id=env_id)
    _agent, _env, session = await seed_agent_env_session(
        pool, account_id=account_id, prefix="callers"
    )
    async with pool.acquire() as conn:
        # Requests from many callers: on a nearly empty table every index on them
        # costs the same, and which one is taken is chance.
        await conn.execute(
            "INSERT INTO events (id, session_id, account_id, seq, kind, data) "
            "SELECT 'evt_caller_' || g, $1, $2, 1000 + g, 'lifecycle', jsonb_build_object("
            "  'event', 'request_opened', 'request_id', 'req_' || g,"
            "  'caller', jsonb_build_object('kind', 'run', 'id', 'wfr_' || g)) "
            "FROM generate_series(1, 500) g",
            session.id,
            account_id,
        )
        await conn.execute("ANALYZE events")
        # The runtime planner only prefers the index on a non-trivial table; force
        # index consideration so the plan shape is deterministic in a small test
        # table (seqscan is otherwise cheaper).
        await conn.execute("SET enable_seqscan = off")
        wf_plan = await conn.fetch(
            "EXPLAIN SELECT r.id FROM wf_runs r "
            "WHERE r.account_id = $1 AND r.caller->>'kind' = $2 AND r.caller->>'id' = $3",
            account_id,
            "run",
            root,
        )
        ev_plan = await conn.fetch(
            "EXPLAIN SELECT e.session_id FROM events e "
            "WHERE e.account_id = $1 AND e.kind = 'lifecycle' "
            "AND e.data->>'event' = 'request_opened' "
            "AND e.data->'caller'->>'kind' = $2 AND e.data->'caller'->>'id' = $3",
            account_id,
            "run",
            root,
        )
    wf_text = "\n".join(r["QUERY PLAN"] for r in wf_plan)
    ev_text = "\n".join(r["QUERY PLAN"] for r in ev_plan)
    assert "wf_runs_caller_idx" in wf_text
    assert "events_request_opened_caller_idx" in ev_text
