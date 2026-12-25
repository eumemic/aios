"""Integration tests for the model-facing task verbs — ``cancel_call`` + ``list_calls`` (#1428).

DB-backed (testcontainer Postgres). The model plane keys on ``tool_call_id`` (the handle the
caller already holds, stamped on the servicer edge by ``invoke_session._caller``); these tests
exercise:

* ``list_open_tasks`` (backs ``list_calls``) — only OPEN edges keyed by ``tool_call_id``
  appear; an answered one drops off, and another session's edge is never visible. Both servicer
  kinds (a session servicer + a run servicer).
* ``cancel_call`` — seeds the cancel on the servicer (session arm → cancel-marker; run arm →
  cancel signal, the launcher guard satisfied by construction since ``find_parked_servicer`` pins
  ``caller.id``), reports "already resolved" on a terminal edge, and errors on a foreign/absent
  ``tool_call_id``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any
from unittest import mock
from unittest.mock import AsyncMock

import asyncpg
import pytest

from aios.db import queries
from aios.db.pool import create_pool
from aios.db.queries import workflows as wf_queries
from aios.harness import runtime
from aios.harness.inflight_tool_registry import InflightToolRegistry
from aios.models.agents import ToolSpec
from aios.models.sessions import Err, Ok
from aios.services import sessions as sessions_service
from aios.services import tasks as tasks_service
from aios.services import workflows as wf_service
from aios.tools import tasks as task_tools
from aios.tools import workflow_completion
from aios.tools.invoke import invoke_builtin
from aios.tools.registry import ToolResult
from tests.integration.conftest import seed_agent_env_session

pytestmark = pytest.mark.integration

_ACCOUNT = "acc_tasks"
_FROZEN: dict[str, list[Any]] = {"tools": [], "mcp_servers": [], "http_servers": []}


@pytest.fixture
async def env(
    migrated_db_url: str, _reset_db_state: None
) -> AsyncIterator[tuple[asyncpg.Pool[Any], str]]:
    """Yield ``(pool, account_id)`` with the worker runtime wired so the task handlers run
    without a live worker (the wake/cancel-wake deferrals are patched out)."""
    pool = await create_pool(migrated_db_url, min_size=1, max_size=4)
    prev_pool, prev_reg = runtime.pool, runtime.inflight_tool_registry
    runtime.pool = pool
    runtime.inflight_tool_registry = InflightToolRegistry()
    try:
        async with pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO accounts (id, parent_account_id, can_mint_children, display_name) "
                "VALUES ($1, NULL, TRUE, 'tasks-root')",
                _ACCOUNT,
            )
        with (
            mock.patch("aios.services.sessions.defer_wake", new=AsyncMock()),
            mock.patch("aios.services.tasks.defer_wake", new=AsyncMock()),
            mock.patch("aios.jobs.app.defer_wake", new=AsyncMock()),
            mock.patch("aios.services.workflows.defer_run_wake", new=AsyncMock()),
        ):
            yield pool, _ACCOUNT
    finally:
        runtime.pool, runtime.inflight_tool_registry = prev_pool, prev_reg
        await pool.close()


async def _seed_session(pool: asyncpg.Pool[Any], prefix: str) -> str:
    _agent, _env, session = await seed_agent_env_session(
        pool, account_id=_ACCOUNT, prefix=prefix, tools=[ToolSpec(type="bash")]
    )
    return session.id


async def _write_session_edge(
    pool: asyncpg.Pool[Any],
    *,
    servicer_id: str,
    caller_session_id: str,
    tool_call_id: str,
    request_id: str,
) -> None:
    """Write the servicer's ``request_opened`` edge carrying the caller's tool_call_id — exactly
    what a ``call_session``/``call_agent`` handler stamps via ``_caller``."""
    async with pool.acquire() as conn, conn.transaction():
        await queries.append_request_opened(
            conn,
            session_id=servicer_id,
            account_id=_ACCOUNT,
            request_id=request_id,
            caller={"kind": "session", "id": caller_session_id, "tool_call_id": tool_call_id},
            depth=1,
            environment_id="env_x",
            frozen_surface=_FROZEN,
            vault_ids=[],
            output_schema=None,
        )


async def _seed_run(
    pool: asyncpg.Pool[Any],
    *,
    caller_session_id: str,
    tool_call_id: str,
    request_id: str,
) -> str:
    """Insert a pending run servicer whose caller edge names ``caller_session_id`` (the launcher)
    and carries ``tool_call_id`` — what ``launch_awaited_run`` writes for a ``call_workflow``."""
    wf = await wf_service.create_workflow(
        pool,
        account_id=_ACCOUNT,
        name=f"wf-{tool_call_id}",
        script="async def main(input):\n    return None\n",
        description=None,
        tools=[],
    )
    _agent, environment, _sess = await seed_agent_env_session(
        pool, account_id=_ACCOUNT, prefix=f"runenv-{tool_call_id}"
    )
    async with pool.acquire() as conn:
        run = await wf_queries.insert_wf_run(
            conn,
            account_id=_ACCOUNT,
            workflow_id=wf.id,
            environment_id=environment.id,
            parent_run_id=None,
            launcher_session_id=caller_session_id,
            request_id=request_id,
            caller={
                "kind": "session",
                "id": caller_session_id,
                "tool_call_id": tool_call_id,
                "awaited": True,
            },
            script=wf.script,
            script_sha="x" * 64,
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


# ─── list_open_tasks (backs list_calls) ────────────────────────────────


async def test_list_open_tasks_only_open_and_own(
    env: tuple[asyncpg.Pool[Any], str],
) -> None:
    """Only this session's OPEN edges appear, keyed by tool_call_id — an answered edge and a
    foreign session's edge are both excluded; both servicer kinds are listed."""
    pool, account_id = env
    caller = await _seed_session(pool, "list-caller")

    # tc_open: a session servicer, still pending → listed.
    servicer_open = await _seed_session(pool, "list-srv-open")
    await _write_session_edge(
        pool,
        servicer_id=servicer_open,
        caller_session_id=caller,
        tool_call_id="tc_open",
        request_id="req_open",
    )
    # tc_answered: a session servicer that already answered → dropped.
    servicer_done = await _seed_session(pool, "list-srv-done")
    await _write_session_edge(
        pool,
        servicer_id=servicer_done,
        caller_session_id=caller,
        tool_call_id="tc_answered",
        request_id="req_answered",
    )
    await workflow_completion.respond_to_request(
        pool, servicer_done, request_id="req_answered", outcome=Ok(result={"v": 1})
    )
    # tc_run: a run servicer, pending → listed.
    run_id = await _seed_run(
        pool, caller_session_id=caller, tool_call_id="tc_run", request_id="req_run"
    )
    # tc_foreign: another session's edge → never visible to `caller`.
    other = await _seed_session(pool, "list-other")
    servicer_foreign = await _seed_session(pool, "list-srv-foreign")
    await _write_session_edge(
        pool,
        servicer_id=servicer_foreign,
        caller_session_id=other,
        tool_call_id="tc_foreign",
        request_id="req_foreign",
    )

    open_tasks = await tasks_service.list_open_tasks(pool, session_id=caller, account_id=account_id)
    by_tcid = {i.tool_call_id: i for i in open_tasks}
    assert set(by_tcid) == {"tc_open", "tc_run"}  # answered + foreign excluded
    assert (by_tcid["tc_open"].kind, by_tcid["tc_open"].target) == ("session", servicer_open)
    assert (by_tcid["tc_run"].kind, by_tcid["tc_run"].target) == ("run", run_id)


async def test_list_open_tasks_agrees_with_the_resolvers(
    env: tuple[asyncpg.Pool[Any], str],
) -> None:
    """The roster decides "open" in SQL; it must call the same edges pending as the resolvers
    every awaiter uses, across each way a call can end."""
    pool, account_id = env
    caller = await _seed_session(pool, "agree-caller")

    async def ask(name: str, servicer_id: str) -> None:
        await _write_session_edge(
            pool,
            servicer_id=servicer_id,
            caller_session_id=caller,
            tool_call_id=f"tc_{name}",
            request_id=f"req_{name}",
        )

    # One servicer, two questions: answering one leaves the other open.
    twice = await _seed_session(pool, "agree-twice")
    await ask("twice_open", twice)
    await ask("twice_answered", twice)
    await workflow_completion.respond_to_request(
        pool, twice, request_id="req_twice_answered", outcome=Ok(result={"v": 1})
    )
    failed = await _seed_session(pool, "agree-failed")
    await ask("failed", failed)
    await workflow_completion.respond_to_request(
        pool, failed, request_id="req_failed", outcome=Err(error={"kind": "boom"})
    )
    # Archived before answering: it never will.
    gone = await _seed_session(pool, "agree-gone")
    await ask("gone", gone)
    # A goal the session set itself.
    await ask("goal", caller)
    # Launched without waiting: no handle, so nothing to list or cancel.
    detached = await _seed_session(pool, "agree-detached")
    async with pool.acquire() as conn, conn.transaction():
        await queries.append_request_opened(
            conn,
            session_id=detached,
            account_id=account_id,
            request_id="req_detached",
            caller={"kind": "session", "id": caller},
            depth=1,
            environment_id="env_x",
            frozen_surface=_FROZEN,
            vault_ids=[],
            output_schema=None,
            awaited=False,
        )
    servicers = {
        "twice_open": twice,
        "twice_answered": twice,
        "failed": failed,
        "gone": gone,
        "goal": caller,
    }

    statuses = ("pending", "running", "suspended", "completed", "errored", "cancelled")
    runs = {
        status: await _seed_run(
            pool, caller_session_id=caller, tool_call_id=f"tc_{status}", request_id=f"rq_{status}"
        )
        for status in statuses
    }
    async with pool.acquire() as conn:
        await conn.execute("UPDATE sessions SET archived_at = now() WHERE id = $1", gone)
        for status, run_id in runs.items():
            await conn.execute("UPDATE wf_runs SET status = $2 WHERE id = $1", run_id, status)

        pending = {
            f"tc_{name}"
            for name, servicer_id in servicers.items()
            if await queries.derive_response(
                conn, servicer_id, account_id=account_id, request_id=f"req_{name}"
            )
            is None
        } | {
            f"tc_{status}"
            for status, run_id in runs.items()
            if await wf_queries.derive_run_response(conn, run_id, account_id=account_id) is None
        }

    listed = await tasks_service.list_open_tasks(pool, session_id=caller, account_id=account_id)
    assert {t.tool_call_id for t in listed} == pending
    assert pending == {"tc_twice_open", "tc_goal", "tc_pending", "tc_running", "tc_suspended"}
    assert [t.opened_at for t in listed] == sorted(t.opened_at for t in listed)


async def test_list_calls_handler_shape(env: tuple[asyncpg.Pool[Any], str]) -> None:
    """The list_calls tool returns the open roster as a JSON ``{calls: [...]}`` envelope."""
    pool, _account_id = env
    caller = await _seed_session(pool, "lt-caller")
    servicer = await _seed_session(pool, "lt-srv")
    await _write_session_edge(
        pool,
        servicer_id=servicer,
        caller_session_id=caller,
        tool_call_id="tc_a",
        request_id="req_a",
    )

    out = await task_tools.list_calls_handler(caller, {})
    assert list(out) == ["calls"]
    assert len(out["calls"]) == 1
    entry = out["calls"][0]
    assert entry["tool_call_id"] == "tc_a"
    assert entry["kind"] == "session"
    assert entry["target"] == servicer
    assert "opened_at" in entry


# ─── cancel_call ───────────────────────────────────────────────────────────────


async def test_cancel_call_session_arm_seeds_cancel_marker(
    env: tuple[asyncpg.Pool[Any], str],
) -> None:
    """cancel_call on a session servicer seeds the cancel-marker the target's step harvests."""
    pool, _account_id = env
    caller = await _seed_session(pool, "stop-caller")
    servicer = await _seed_session(pool, "stop-srv")
    await _write_session_edge(
        pool,
        servicer_id=servicer,
        caller_session_id=caller,
        tool_call_id="tc_stop",
        request_id="req_stop",
    )

    out = await task_tools.cancel_call_handler(caller, {"tool_call_id": "tc_stop"})
    assert out == {"ok": "cancel requested"}

    async with pool.acquire() as conn:
        marker = await conn.fetchrow(
            "SELECT 1 FROM session_cancel_markers WHERE session_id = $1 AND request_id = $2",
            servicer,
            "req_stop",
        )
    assert marker is not None


async def test_cancel_call_run_arm_seeds_cancel_signal(
    env: tuple[asyncpg.Pool[Any], str],
) -> None:
    """cancel_call on a run servicer seeds the cancel signal — the launcher guard is satisfied by
    construction (find_parked_servicer pins caller.id = the launching session)."""
    pool, _account_id = env
    caller = await _seed_session(pool, "stop-run-caller")
    run_id = await _seed_run(
        pool, caller_session_id=caller, tool_call_id="tc_run_stop", request_id="req_run_stop"
    )

    out = await task_tools.cancel_call_handler(caller, {"tool_call_id": "tc_run_stop"})
    assert out == {"ok": "cancel requested"}

    async with pool.acquire() as conn:
        signal = await conn.fetchrow(
            "SELECT 1 FROM wf_run_signals WHERE run_id = $1 AND kind = 'cancel'", run_id
        )
    assert signal is not None


async def test_cancel_call_foreign_tool_call_id_errors(
    env: tuple[asyncpg.Pool[Any], str],
) -> None:
    """An absent / foreign tool_call_id resolves to None (caller.id pinned) → a clean
    model-visible error, never another session's task and no cancel seeded."""
    pool, _account_id = env
    caller = await _seed_session(pool, "stop-foreign-caller")
    other = await _seed_session(pool, "stop-foreign-other")
    servicer = await _seed_session(pool, "stop-foreign-srv")
    # An edge owned by `other`, not `caller`.
    await _write_session_edge(
        pool,
        servicer_id=servicer,
        caller_session_id=other,
        tool_call_id="tc_otherown",
        request_id="req_otherown",
    )

    # caller cannot reach other's task by its tool_call_id.
    out = await task_tools.cancel_call_handler(caller, {"tool_call_id": "tc_otherown"})
    assert isinstance(out, ToolResult)
    assert out.is_error is True
    assert isinstance(out.content, str) and "no open call" in out.content

    # No cancel-marker leaked onto the foreign servicer.
    async with pool.acquire() as conn:
        leaked = await conn.fetchrow(
            "SELECT 1 FROM session_cancel_markers WHERE session_id = $1", servicer
        )
    assert leaked is None


async def test_cancel_call_already_resolved(env: tuple[asyncpg.Pool[Any], str]) -> None:
    """A task that already answered reports 'already resolved' and seeds NO cancel."""
    pool, _account_id = env
    caller = await _seed_session(pool, "stop-done-caller")
    servicer = await _seed_session(pool, "stop-done-srv")
    await _write_session_edge(
        pool,
        servicer_id=servicer,
        caller_session_id=caller,
        tool_call_id="tc_done",
        request_id="req_done",
    )
    await workflow_completion.respond_to_request(
        pool, servicer, request_id="req_done", outcome=Ok(result={"v": 9})
    )

    out = await task_tools.cancel_call_handler(caller, {"tool_call_id": "tc_done"})
    assert out == {"ok": "already resolved"}

    async with pool.acquire() as conn:
        marker = await conn.fetchrow(
            "SELECT 1 FROM session_cancel_markers WHERE session_id = $1 AND request_id = $2",
            servicer,
            "req_done",
        )
    assert marker is None  # already terminal → nothing seeded


# ─── goals are self-calls: list_calls (origin=self) + cancel_call reach them (#1516 B2) ──

_GOAL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"shipped": {"type": "boolean"}},
    "required": ["shipped"],
}


async def test_create_goal_is_listed_as_self_call_and_cancel_call_cancels_it(
    env: tuple[asyncpg.Pool[Any], str],
) -> None:
    """A goal opened by ``create_goal`` on the model dispatch path (tool_call_id contextvar set)
    is a self-call: ``list_calls`` shows it with ``origin=self`` under the launching
    ``tool_call_id``, and ``cancel_call`` on that id seeds the cancel on the session ITSELF
    (the self-servicer). The session's own cancel harvest then answers the goal ``cancelled``,
    which closes the obligation, drops it from ``list_calls``, and makes a repeat
    ``cancel_call`` report 'already resolved'."""
    pool, account_id = env
    session_id = await _seed_session(pool, "goal-self-call")

    created = await invoke_builtin(
        session_id,
        "create_goal",
        {"goal": "ship the feature", "output_schema": _GOAL_SCHEMA},
        tool_call_id="tc_goal",
    )
    assert isinstance(created, dict)
    goal_id = created["goal_id"]

    listed = await invoke_builtin(session_id, "list_calls", {}, tool_call_id="tc_list")
    assert isinstance(listed, dict)
    goals = [c for c in listed["calls"] if c["tool_call_id"] == "tc_goal"]
    assert len(goals) == 1
    assert goals[0]["origin"] == "self"
    assert goals[0]["kind"] == "session"
    assert goals[0]["target"] == session_id

    out = await invoke_builtin(
        session_id, "cancel_call", {"tool_call_id": "tc_goal"}, tool_call_id="tc_cancel"
    )
    assert out == {"ok": "cancel requested"}
    async with pool.acquire() as conn:
        marker = await conn.fetchrow(
            "SELECT 1 FROM session_cancel_markers WHERE session_id = $1 AND request_id = $2",
            session_id,
            goal_id,
        )
    assert marker is not None

    # The self-servicer's own leaf harvest answers the goal `cancelled` and closes it.
    harvest = await sessions_service.harvest_session_cancel_markers(
        pool, session_id, account_id=account_id
    )
    assert harvest is not None
    assert harvest.request_ids == (goal_id,)
    # Dropping a goal is not a teardown: the (unowned) session stays alive.
    assert harvest.teardown is False
    async with pool.acquire() as conn:
        assert goal_id not in await queries.get_open_request_ids(
            conn, session_id, account_id=account_id
        )
        resp = await queries.derive_response(
            conn, session_id, account_id=account_id, request_id=goal_id
        )
    assert isinstance(resp, Err)
    assert resp.error == {"kind": "cancelled"}

    after = await invoke_builtin(session_id, "list_calls", {}, tool_call_id="tc_list2")
    assert isinstance(after, dict)
    assert [c for c in after["calls"] if c["tool_call_id"] == "tc_goal"] == []
    again = await invoke_builtin(
        session_id, "cancel_call", {"tool_call_id": "tc_goal"}, tool_call_id="tc_cancel2"
    )
    assert again == {"ok": "already resolved"}
