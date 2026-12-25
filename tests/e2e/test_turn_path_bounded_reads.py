"""Everything a turn does to the event log is bounded by what is new, never by
how long the session has been running.

``test_read_path_complexity.py`` checks reads that somebody registered, on plans
Postgres picks for a small database. Both halves of that failed in production on
2026-12-25: a routine ``ANALYZE`` moved the cost estimates on the largest
session, reads that had always planned well started walking its whole history,
every step hit the 30 s statement timeout, and the session stopped answering.
Several of those reads had never been registered.

So this file does not look at a list, and does not look at plan shapes. It runs
real turns on a session with a long, skewed history, intercepts every statement
the harness sends, and counts the ``events`` rows each one actually examines. It
does that under several ``random_page_cost`` settings, because the regression was
a plan that was only right while the estimates were lucky. A read added to the
turn path tomorrow is covered without anyone registering it.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from dataclasses import replace
from typing import Any

import asyncpg
import pytest

from aios.config import get_settings
from aios.db.queries import (
    _clear_model_token_ratio_cache,
    append_event,
    session_errored_predicate,
)
from aios.db.queries.events import (
    _ASST_TURNS_BY_CALL_ID_SQL,
    _CHANNEL_EVENTS_SQL,
    _CHANNELS_IN_LOG_SQL,
    _FIRST_FROM_PEER_SQL,
    _LAST_READ_IN_FOCUS_SQL,
    _LAST_SWITCH_TO_CHANNEL_SQL,
    _MODEL_TOKEN_RATIO_FIT_SQL,
    _MODEL_TOKEN_RATIO_SAMPLE_LIMIT,
    UNHARVESTED_MODEL_DISPATCH_PARKS_SQL,
)
from aios.db.queries.sessions import (
    _WAKE_PRIORITY_CONTEXT_SQL,
    list_attachment_paths_for_sessions,
)
from aios.harness import runtime
from aios.harness.invariant_sweep import INVARIANT_CANDIDATES_SQL, sweep_session_invariants
from aios.harness.loop import _PREEMPT_STARVATION_COUNT_SQL, _dispatch_confirmed_tools
from aios.harness.sweep import (
    GHOST_ASST_SQL,
    GHOST_LIFECYCLE_SQL,
    GHOST_RESULT_ROWS_SQL,
    GHOST_SPAN_START_SQL,
    OPEN_CANDIDATES_ASST_SQL,
    UNREACTED_ROWS_FLOORED_SQL,
    UNREACTED_ROWS_SQL,
    find_sessions_needing_inference,
    wake_sessions_needing_inference,
)
from aios.harness.tokens import TOKEN_BASELINE_CURRENT
from aios.models.agents import ToolSpec
from aios.services.sessions import (
    find_latest_interrupt_seq,
    get_session_event_stats,
    list_confirmed_unresolved_tool_calls,
)
from aios.services.wake import read_source_wake_depth
from aios.tools.registry import registry
from aios.tools.search_events import MAX_ROWS
from tests.conftest import SeededDatabases, needs_docker
from tests.e2e.conftest import scripted_harness
from tests.e2e.harness import Harness, assistant, tool_call
from tests.support import events_rows_examined

pytestmark = pytest.mark.planner

_ACCOUNT = "acc_test_stub"

# History on the one long session, in the proportions of the largest production
# session: mostly spans, a tenth messages. Ten rows per block: user, assistant
# with a tool call, its result, a lifecycle row, six spans.
_BLOCKS = 6_000
_HISTORY = _BLOCKS * 10
# One request edge pair (opened + answered) every this many blocks.
_BLOCKS_PER_REQUEST = 20
_REQUESTS = _BLOCKS // _BLOCKS_PER_REQUEST
# Tokens per message, so the retained window is a few hundred rows.
_TOKENS = 1_000
# Everyone else: many short sessions. This is what makes "rows per session" look
# small to the planner and the long session an outlier, as in production.
_SMALL_SESSIONS = 2_000
_SMALL_EVENTS = 6

# The most ``events`` rows any one statement may examine. The largest legitimate
# read is the context window itself (~150 messages at these settings); reading
# any one kind of history costs thousands.
_BUDGET = 400

_PAGE_COSTS = (1.1, 4.0, 40.0)

# Reads whose bound is a sample size rather than the session's tail.
_SAMPLED = {_MODEL_TOKEN_RATIO_FIT_SQL: _MODEL_TOKEN_RATIO_SAMPLE_LIMIT}

# Recovery's fleet-wide park scan names no session, so there is no tail to bound
# it by: it reads every park there is, through a partial index holding nothing
# else. ``test_sweep_perf.py`` pins that index at the default costs.
_FLEET_WIDE = frozenset({UNHARVESTED_MODEL_DISPATCH_PARKS_SQL.format(scope_clause="")})


# ─── measuring ───────────────────────────────────────────────────────────────

_READS_EVENTS = re.compile(r"\b(?:FROM|JOIN)\s+events\b", re.IGNORECASE)
_EXPLAINABLE = re.compile(r"^\s*(?:SELECT|WITH|INSERT|UPDATE|DELETE)\b", re.IGNORECASE)
_METHODS = ("fetch", "fetchrow", "fetchval", "execute")
_REAL = {name: getattr(asyncpg.Connection, name) for name in _METHODS}


async def _rows_examined(
    conn: asyncpg.Connection[Any], sql: str, args: tuple[Any, ...]
) -> dict[float, int]:
    """Run ``sql`` under ``EXPLAIN ANALYZE`` once per page cost, undoing it each time."""
    out: dict[float, int] = {}
    for cost in _PAGE_COSTS:
        tx = conn.transaction()
        await tx.start()
        try:
            await _REAL["execute"](conn, f"SET LOCAL random_page_cost = {cost}")
            raw = await _REAL["fetchval"](conn, f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}", *args)
        finally:
            await tx.rollback()
        doc = json.loads(raw) if isinstance(raw, str) else raw
        out[cost] = events_rows_examined(doc[0]["Plan"])
    return out


class EventsWork:
    """Worst ``events`` rows examined per statement text, while recording."""

    def __init__(self) -> None:
        self.recording = False
        self.worst: dict[str, dict[float, int]] = {}

    def over_budget(self) -> dict[str, dict[float, int]]:
        return {
            sql: w
            for sql, w in self.worst.items()
            if sql not in _FLEET_WIDE and max(w.values()) > _SAMPLED.get(sql, _BUDGET)
        }

    @contextmanager
    def record(self) -> Iterator[None]:
        self.recording = True
        try:
            yield
        finally:
            self.recording = False


@pytest.fixture
def events_work(monkeypatch: pytest.MonkeyPatch) -> EventsWork:
    """Measure every statement that reads ``events``, on the connection and at
    the moment the harness sends it (so it sees the same rows)."""
    work = EventsWork()

    def measured(name: str) -> Any:
        real = _REAL[name]

        async def call(conn: Any, sql: str, *args: Any, **kwargs: Any) -> Any:
            if work.recording and _READS_EVENTS.search(sql) and _EXPLAINABLE.match(sql):
                seen = work.worst.setdefault(sql, dict.fromkeys(_PAGE_COSTS, 0))
                for cost, rows in (await _rows_examined(conn, sql, args)).items():
                    seen[cost] = max(seen[cost], rows)
            return await real(conn, sql, *args, **kwargs)

        return call

    for name in _METHODS:
        monkeypatch.setattr(asyncpg.Connection, name, measured(name))
    return work


# ─── the long session ────────────────────────────────────────────────────────


async def _backfill_history(pool: asyncpg.Pool[Any], session_id: str) -> None:
    """Give a freshly idle session a long, fully settled past.

    Every tool call has its result, every request its response, and every
    stimulus was reacted to, so nothing in here is work for the next turn.
    """
    async with pool.acquire() as conn:
        base = await conn.fetchrow(
            "SELECT s.last_event_seq AS seq, e.* FROM sessions s CROSS JOIN LATERAL ("
            "  SELECT cumulative_tokens AS tokens, cumulative_messages AS messages,"
            "         cumulative_text_mass AS text, cumulative_tool_use_mass AS tool_use,"
            "         cumulative_tool_result_mass AS tool_result"
            "    FROM events WHERE session_id = s.id AND cumulative_tokens IS NOT NULL"
            "   ORDER BY seq DESC LIMIT 1) e WHERE s.id = $1",
            session_id,
        )
        assert base is not None
        await conn.execute(
            """
            INSERT INTO events (
                id, session_id, account_id, seq, kind, role, data, created_at,
                cumulative_tokens, cumulative_messages, cumulative_text_mass,
                cumulative_tool_use_mass, cumulative_tool_result_mass, cumulative_thinking_mass)
            SELECT 'evt_hist_' || lpad((b * 10 + k)::text, 12, '0'), $1, $2,
                   $3::bigint + b * 10 + k + 1,
                   CASE WHEN k < 3 THEN 'message' WHEN k = 3 THEN 'lifecycle' ELSE 'span' END,
                   CASE k WHEN 0 THEN 'user' WHEN 1 THEN 'assistant' WHEN 2 THEN 'tool' END,
                   CASE
                     WHEN k = 0 THEN jsonb_build_object('role', 'user', 'content', 'u' || b,
                                                        'metadata', jsonb_build_object('n', b))
                     WHEN k = 1 THEN jsonb_build_object(
                          'role', 'assistant', 'content', '', 'reacting_to', $3::bigint + b * 10 + 1,
                          'tool_calls', jsonb_build_array(jsonb_build_object(
                              'id', 'old_' || b, 'type', 'function',
                              'function', jsonb_build_object('name', 'lookup', 'arguments', '{}'))))
                     WHEN k = 2 THEN jsonb_build_object('role', 'tool', 'name', 'lookup',
                                                        'tool_call_id', 'old_' || b, 'content', 'ok')
                     WHEN k = 3 AND b % $4::int = 0 THEN jsonb_build_object(
                          'event', 'request_opened', 'request_id', 'req_' || b / $4::int,
                          'awaited', true, 'caller', jsonb_build_object('kind', 'run', 'id', 'wfr_x'))
                     WHEN k = 3 AND b % $4::int = 1 THEN jsonb_build_object(
                          'event', 'request_response', 'request_id', 'req_' || b / $4::int,
                          'is_error', false, 'result', 'ok')
                     WHEN k = 3 THEN jsonb_build_object('event', 'turn_ended')
                     WHEN k = 4 THEN jsonb_build_object('event', 'step_start')
                     WHEN k = 5 THEN jsonb_build_object('event', 'tool_execute_start',
                                                        'tool_call_id', 'old_' || b)
                     WHEN k = 6 THEN jsonb_build_object(
                          'event', 'model_request_end', 'is_error', false, 'model', 'fake/test',
                          'token_baseline_v', $12::int, 'local_tokens', 1000 + b % 7,
                          'local_tokens_by_class', jsonb_build_object('text', 1000 + b % 7),
                          'model_usage', jsonb_build_object('input_tokens', 1000 + b % 7))
                     WHEN k = 9 THEN jsonb_build_object('event', 'step_end')
                     ELSE jsonb_build_object('event', 'sweep_start')
                   END,
                   now() - interval '30 days',
                   CASE WHEN k < 3 THEN $5::bigint + $10::bigint * (b * 3 + k + 1) END,
                   CASE WHEN k < 3 THEN $6::bigint + b * 2 + LEAST(k + 1, 2) END,
                   CASE WHEN k < 3 THEN $7::bigint + $10::bigint * (b + 1) END,
                   CASE WHEN k < 3 THEN $8::bigint + $10::bigint * (b + LEAST(k, 1)) END,
                   CASE WHEN k < 3 THEN $9::bigint + $10::bigint * (b + k / 2) END,
                   CASE WHEN k < 3 THEN 0 END
              FROM generate_series(0, $11::int - 1) b, generate_series(0, 9) k
            """,
            session_id,
            _ACCOUNT,
            base["seq"],
            _BLOCKS_PER_REQUEST,
            base["tokens"],
            base["messages"],
            base["text"],
            base["tool_use"],
            base["tool_result"],
            _TOKENS,
            _BLOCKS,
            TOKEN_BASELINE_CURRENT,
        )
        end = base["seq"] + _HISTORY
        await conn.execute(
            "UPDATE sessions SET last_event_seq = $2::bigint, last_reacted_seq = $2::bigint, "
            "       last_user_seq = $2::bigint - 9, last_stimulus_seq = $2::bigint - 7, "
            "       open_tool_call_floor_seq = $2::bigint - 9, open_request_scan_floor = $2::bigint - 9 "
            " WHERE id = $1",
            session_id,
            end,
        )
        await conn.execute(
            "INSERT INTO sessions (id, agent_id, environment_id, workspace_volume_path, "
            "                      account_id, last_event_seq, last_reacted_seq) "
            "SELECT 'sess_small_' || g, s.agent_id, s.environment_id, '/tmp/ws_small', "
            "       s.account_id, $2::bigint, $2::bigint "
            "  FROM sessions s, generate_series(1, $3::int) g WHERE s.id = $1",
            session_id,
            _SMALL_EVENTS,
            _SMALL_SESSIONS,
        )
        await conn.execute(
            "INSERT INTO events (id, session_id, account_id, seq, kind, role, data) "
            "SELECT 'evt_small_' || g || '_' || q, 'sess_small_' || g, $1, q, "
            "       CASE WHEN q % 3 = 0 THEN 'message' ELSE 'span' END, "
            "       CASE WHEN q % 3 = 0 THEN 'user' END, "
            '       CASE WHEN q % 3 = 0 THEN \'{"role": "user", "content": "hi"}\'::jsonb '
            '            ELSE \'{"event": "step_start"}\'::jsonb END '
            "  FROM generate_series(1, $2::int) g, generate_series(1, $3::int) q",
            _ACCOUNT,
            _SMALL_SESSIONS,
            _SMALL_EVENTS,
        )
        await conn.execute("ANALYZE events")
        await conn.execute("ANALYZE sessions")


async def _seed_long_session(pool: asyncpg.Pool[Any]) -> str:
    async with scripted_harness(pool) as harness:
        harness.script_model([assistant("hello")])
        session = await harness.start(
            "hi",
            tool_specs=[
                ToolSpec(
                    type="custom",
                    name=name,
                    description="run by the client",
                    input_schema={"type": "object", "properties": {}},
                )
                for name in ("client_tool", "lookup")
            ],
            preempt_policy="preempt",
        )
        await harness.run_until_idle(session.id)
    await _backfill_history(pool, session.id)
    return session.id


@pytest.fixture
async def aios_env(
    aios_env: dict[str, str], monkeypatch: pytest.MonkeyPatch, seeded_databases: SeededDatabases
) -> AsyncIterator[dict[str, str]]:
    """The environment of a database with the long session, for everything here."""
    # What ``legacy_inference_env`` sets later on, for the scripted model's one reply.
    monkeypatch.setenv("AIOS_INFERENCE_CREDENTIAL_POLICY", "legacy_env")
    get_settings.cache_clear()
    async with seeded_databases.copy_url(_seed_long_session) as (url, session_id):
        monkeypatch.setenv("AIOS_DB_URL", url)
        get_settings.cache_clear()
        yield {**aios_env, "AIOS_DB_URL": url, "LONG_SESSION": session_id}
    get_settings.cache_clear()


@pytest.fixture
async def long_session(harness: Harness, aios_env: dict[str, str]) -> AsyncIterator[str]:
    async def lookup(session_id: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True}

    harness.register_tool("lookup", lookup)
    # A fit cached from before there was any history to sample.
    _clear_model_token_ratio_cache()
    yield aios_env["LONG_SESSION"]
    _clear_model_token_ratio_cache()


# ─── the gate ────────────────────────────────────────────────────────────────


@needs_docker
class TestTurnPathReadsAreBounded:
    async def test_every_statement_of_a_turn(
        self,
        harness: Harness,
        long_session: str,
        events_work: EventsWork,
        open_procrastinate_app: None,
    ) -> None:
        """A user message, a lone tool call, a parallel batch, then a call left
        open for the client; plus the sweeps and wake lookups around them. The
        procrastinate app is open, so tail sweeps enqueue their real wakes."""
        pool = runtime.require_pool()
        registry = runtime.require_inflight_tool_registry()
        harness.script_model(
            [
                assistant(tool_calls=[tool_call("lookup", call_id="new_1")]),
                assistant(
                    tool_calls=[
                        tool_call("lookup", call_id="new_2"),
                        tool_call("lookup", call_id="new_3"),
                    ]
                ),
                assistant(tool_calls=[tool_call("client_tool", call_id="new_4")]),
            ]
        )
        with events_work.record():
            await harness.inject_message(long_session, "do some work")
            # What the preempt watcher asks when this lands mid-inference.
            assert await find_sessions_needing_inference(
                pool, registry, session_id=long_session, reacted_floor=1
            ) == {long_session}
            await harness.run_until_idle(long_session)
            # Parked on the client: the periodic sweep's open-call branch.
            await wake_sessions_needing_inference(pool, registry)

        assert harness._response_idx == 3, "the scripted turn did not run to the end"
        # Not vacuous: the reads that took production down all ran.
        ran = events_work.worst.keys()
        for sql in (
            UNREACTED_ROWS_SQL,
            UNREACTED_ROWS_FLOORED_SQL,
            GHOST_RESULT_ROWS_SQL,
            GHOST_LIFECYCLE_SQL,
            OPEN_CANDIDATES_ASST_SQL,
            _PREEMPT_STARVATION_COUNT_SQL,
            _WAKE_PRIORITY_CONTEXT_SQL,
            _MODEL_TOKEN_RATIO_FIT_SQL,
            UNHARVESTED_MODEL_DISPATCH_PARKS_SQL.format(scope_clause="AND ev.session_id = $1"),
        ):
            assert sql in ran, f"never executed: {sql}"
        assert not events_work.over_budget(), _report(events_work)

    async def test_confirmed_tool_dispatch(
        self, harness: Harness, long_session: str, events_work: EventsWork
    ) -> None:
        """Every step asks which confirmed calls still need dispatching. Both
        answers are bounded: "none", and finding the parent turn of the one."""
        pool = runtime.require_pool()
        with events_work.record():
            assert (
                await list_confirmed_unresolved_tool_calls(pool, long_session, account_id=_ACCOUNT)
                == []
            )
            harness.script_model([assistant(tool_calls=[tool_call("client_tool", call_id="ask")])])
            await harness.inject_message(long_session, "ask first")
            await harness.run_until_idle(long_session)
            async with pool.acquire() as conn:
                await append_event(
                    conn,
                    account_id=_ACCOUNT,
                    session_id=long_session,
                    kind="lifecycle",
                    data={"event": "tool_confirmed", "tool_call_id": "ask", "result": "allow"},
                )
            # As the step does it: also asks whether an interrupt came after the approval.
            calls = await _dispatch_confirmed_tools(
                pool,
                long_session,
                account_id=_ACCOUNT,
                inflight_tool_registry=runtime.require_inflight_tool_registry(),
            )
        assert [c["id"] for c in calls] == ["ask"]
        assert _ASST_TURNS_BY_CALL_ID_SQL in events_work.worst
        assert not events_work.over_budget(), _report(events_work)

    async def test_denying_a_call(
        self, harness: Harness, long_session: str, events_work: EventsWork
    ) -> None:
        """The refusal names the tool, which is in the message that asked for it."""
        harness.script_model([assistant(tool_calls=[tool_call("client_tool", call_id="ask")])])
        await harness.inject_message(long_session, "ask first")
        await harness.run_until_idle(long_session)
        with events_work.record():
            await harness.confirm_tool(long_session, "ask", result="deny")
        refusal = (await harness.events(long_session))[-1]
        assert "Permission to use client_tool has been rejected" in refusal.data["content"]
        assert events_work.worst and not events_work.over_budget(), _report(events_work)

    async def test_recovering_a_lost_call(
        self,
        harness: Harness,
        long_session: str,
        events_work: EventsWork,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Telling "it never ran" from "it may have" means looking for the call's
        start among the spans, and most of a session's history is spans."""
        running = asyncio.Event()

        async def hang(session_id: str, arguments: dict[str, Any]) -> dict[str, Any]:
            running.set()
            await asyncio.Event().wait()
            return {}

        monkeypatch.setitem(
            registry._tools, "lookup", replace(registry.get("lookup"), handler=hang)
        )
        harness.script_model([assistant(tool_calls=[tool_call("lookup", call_id="lost")])])
        await harness.inject_message(long_session, "look it up")
        await harness.run_step(long_session)
        await asyncio.wait_for(running.wait(), timeout=5)
        await harness.simulate_sigkill(long_session)

        with events_work.record():
            assert await harness.run_ghost_repair() == [(long_session, "lost")]
        assert GHOST_SPAN_START_SQL in events_work.worst
        assert not events_work.over_budget(), _report(events_work)


@needs_docker
class TestLastMessagesFromPeople:
    """The agent writes the SQL for ``search_events`` itself, so nothing holds the
    plan in place: the planner has to know what it is dealing with.

    "What did people last say to me" asks for messages, from users, with a
    sender. Those always come together, and are rare: one event in 280. Taken as
    unrelated they multiply to almost nothing, and reading the newest few turns
    into fetching all of them.
    """

    _NEWEST = 12

    @pytest.fixture
    async def session_with_people(self, long_session: str) -> str:
        async with runtime.require_pool().acquire() as conn:
            named = await conn.fetchval(
                "WITH named AS (UPDATE events SET sender_name = 'Matt' WHERE id IN ("
                "  SELECT id FROM (SELECT id, row_number() OVER (ORDER BY seq) AS n FROM events "
                "                   WHERE session_id = $1 AND role = 'user') u WHERE n % 28 = 0) "
                "  RETURNING 1) SELECT count(*) FROM named",
                long_session,
            )
            await conn.execute("ANALYZE events")
        assert named > 10 * self._NEWEST
        return long_session

    @pytest.mark.parametrize(
        "who",
        [
            "sender_name = 'Matt'",
            "sender_name IS NOT NULL",
            "role = 'user' AND sender_name = 'Matt'",
            "role = 'user' AND sender_name IS NOT NULL",
        ],
    )
    async def test_reads_only_the_newest(self, session_with_people: str, who: str) -> None:
        query = (
            "SELECT seq, sender_name, substr(content_text, 1, 300) FROM events_search "
            f"WHERE {who} ORDER BY seq DESC LIMIT {self._NEWEST}"
        )
        async with runtime.require_pool().acquire() as conn, conn.transaction():
            await conn.execute("SELECT set_config('app.session_id', $1, true)", session_with_people)
            examined = await _rows_examined(
                conn, f"SELECT * FROM ({query}) _q LIMIT {MAX_ROWS + 1}", ()
            )
        assert max(examined.values()) == self._NEWEST, examined


@needs_docker
class TestRareEvents:
    """Looked up by session, and usually there is none. Without an index to say so
    (migration 0201), that answer takes a read of the whole history or the whole
    table: 18 s before an approved call, 30 s each time a worker started."""

    @pytest.mark.parametrize("there_is_one", [False, True])
    async def test_finding_it(
        self, long_session: str, events_work: EventsWork, there_is_one: bool
    ) -> None:
        pool = runtime.require_pool()
        everyone = [long_session, *(f"sess_small_{n}" for n in range(1, 400))]
        if there_is_one:
            await self._put_one_at_the_start(pool, long_session)
        with events_work.record():
            interrupt = await find_latest_interrupt_seq(pool, long_session, account_id=_ACCOUNT)
            depth = await read_source_wake_depth(pool, long_session, account_id=_ACCOUNT)
            async with pool.acquire() as conn:
                paths = await list_attachment_paths_for_sessions(conn, everyone)
        assert (interrupt is not None) == there_is_one
        assert depth == (3 if there_is_one else 0)
        assert paths.pop(long_session) == (
            {"/mnt/attachments/signal/a.png"} if there_is_one else set()
        )
        assert paths == {session_id: set() for session_id in everyone[1:]}
        assert len(events_work.worst) == 3
        assert not events_work.over_budget(), _report(events_work)

    async def _put_one_at_the_start(self, pool: asyncpg.Pool[Any], session_id: str) -> None:
        for kind, change in (
            ("lifecycle", "kind = 'interrupt'"),
            ("span", """data = '{"event": "wake_lineage", "wake_depth": 3}'"""),
            (
                "message",
                "data = jsonb_set(data, '{metadata}', "
                """'{"attachments": [{"in_sandbox_path": "/mnt/attachments/signal/a.png"}]}')""",
            ),
        ):
            await pool.execute(
                f"UPDATE events SET {change} WHERE id = ("
                "  SELECT id FROM events WHERE session_id = $1 AND kind = $2 "
                "     AND id LIKE 'evt_hist_%' ORDER BY seq LIMIT 1)",
                session_id,
                kind,
            )


@needs_docker
class TestSwitchingChannelsIsBounded:
    """The recap quotes the last few messages of one channel. Reading the whole log
    for them took 22 s on the largest session, with every other session on the same
    worker standing still while it was decoded."""

    _BUSY, _QUIET, _OTHER = "signal/me/busy", "signal/me/quiet", "signal/me/other"

    @pytest.fixture
    async def session_with_channels(self, long_session: str) -> str:
        """Nearly all of the history is the agent's own work on one channel, on which
        somebody writes every 90 messages. The other was last used at the very start."""
        async with runtime.require_pool().acquire() as conn:
            await conn.execute(
                """
                WITH placed AS (
                    SELECT id, role, data,
                           CASE WHEN n <= 30 THEN $2 ELSE $3 END AS channel,
                           role = 'user' AND (n <= 30 OR n % 90 = 1) AS from_peer
                      FROM (SELECT id, role, data, row_number() OVER (ORDER BY seq) AS n FROM events
                             WHERE session_id = $1 AND kind = 'message' AND id LIKE 'evt_hist_%') m
                )
                UPDATE events e
                   SET channel = p.channel,
                       orig_channel = CASE WHEN p.from_peer THEN p.channel END,
                       focal_channel_at_arrival = CASE WHEN p.role <> 'tool' THEN p.channel END
                  FROM placed p WHERE e.id = p.id
                """,
                long_session,
                self._QUIET,
                self._BUSY,
            )
            await conn.execute(
                "UPDATE sessions SET focal_channel = $2, channels = $3 WHERE id = $1",
                long_session,
                self._BUSY,
                [self._BUSY, self._QUIET],
            )
            # Not just ANALYZE: the update left the GIN index a backlog to merge.
            await conn.execute("VACUUM (ANALYZE) events")
        return long_session

    async def test_there_and_back(
        self,
        harness: Harness,
        session_with_channels: str,
        events_work: EventsWork,
        open_procrastinate_app: None,
    ) -> None:
        harness.script_model(
            [
                assistant(tool_calls=[tool_call("switch_channel", {"channel_id": c}, call_id=c)])
                for c in (self._QUIET, self._BUSY, self._OTHER)
            ]
            + [assistant("done")]
        )
        with events_work.record():
            await harness.inject_message(session_with_channels, "look around")
            await harness.run_until_idle(session_with_channels)
        results = {
            e.data["tool_call_id"]: e
            for e in await harness.events(session_with_channels)
            if e.data.get("name") == "switch_channel" and e.data.get("role") == "tool"
        }
        assert "[you called: lookup({})]" in results[self._QUIET].data["content"]
        assert "[you called: lookup({})]" in results[self._BUSY].data["content"]
        assert results[self._OTHER].data["is_error"], "that channel has never been used"
        for sql in (
            _LAST_SWITCH_TO_CHANNEL_SQL,
            _LAST_READ_IN_FOCUS_SQL,
            _FIRST_FROM_PEER_SQL,
            _CHANNEL_EVENTS_SQL,
            _CHANNELS_IN_LOG_SQL,
        ):
            assert sql in events_work.worst, f"never executed: {sql}"
        assert not events_work.over_budget(), _report(events_work)


@needs_docker
class TestSessionViewIsBounded:
    """``GET /v1/sessions/{id}`` is how anyone looks at a session that seems
    stuck. It must not cost a read of everything the session ever did."""

    async def test_event_stats(self, long_session: str, events_work: EventsWork) -> None:
        pool = runtime.require_pool()
        with events_work.record():
            stats = await get_session_event_stats(pool, long_session, account_id=_ACCOUNT)
        async with pool.acquire() as conn:
            count = await conn.fetchval(
                "SELECT count(*) FROM events WHERE session_id = $1", long_session
            )
            newest = await conn.fetchval(
                "SELECT created_at FROM events WHERE session_id = $1 ORDER BY seq DESC LIMIT 1",
                long_session,
            )
            # Migration 0097 deleted rows, so the last sequence number may have none.
            await conn.execute(
                "DELETE FROM events e USING sessions s "
                " WHERE s.id = $1 AND e.session_id = s.id AND e.seq = s.last_event_seq",
                long_session,
            )
        assert count > _HISTORY
        assert stats == (count, newest)
        assert events_work.worst and not events_work.over_budget(), _report(events_work)
        total, last_at = await get_session_event_stats(pool, long_session, account_id=_ACCOUNT)
        assert total == count and last_at is not None


@needs_docker
class TestInvariantSweepReadsOnlyLiveRequests:
    """The low-cadence invariant sweep covers the fleet, so it reads every
    request an unarchived session ever served, a few times each. It may read
    neither the archived sessions' requests, which are nearly all of them, nor a
    session's responses once per request."""

    async def test_reads_each_live_request_a_fixed_number_of_times(
        self, long_session: str, events_work: EventsWork
    ) -> None:
        pool = runtime.require_pool()
        per_session, keep_one_in = 3, 20
        async with pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO events (id, session_id, account_id, seq, kind, data) "
                "SELECT 'evt_req_' || g || '_' || r || '_' || answered, 'sess_small_' || g, $1, "
                "       $2::int + r * 2 + answered + 1, 'lifecycle', "
                "       jsonb_build_object('request_id', 'small_' || g || '_' || r, 'event', "
                "           CASE answered WHEN 0 THEN 'request_opened' ELSE 'request_response' END) "
                "  FROM generate_series(1, $3::int) g, generate_series(0, $4::int - 1) r, "
                "       generate_series(0, 1) answered",
                _ACCOUNT,
                _SMALL_EVENTS,
                _SMALL_SESSIONS,
                per_session,
            )
            await conn.execute(
                "UPDATE sessions SET archived_at = now() "
                " WHERE id LIKE 'sess_small_%' AND substr(id, 12)::int % $1::int <> 0",
                keep_one_in,
            )
            await conn.execute("ANALYZE events")
            await conn.execute("ANALYZE sessions")
        live = _REQUESTS + per_session * _SMALL_SESSIONS // keep_one_in

        with events_work.record():
            await sweep_session_invariants(pool, dry_run=True)

        work = events_work.worst[INVARIANT_CANDIDATES_SQL]
        assert live < max(work.values()) <= 5 * live, work


# ─── the removed forms ───────────────────────────────────────────────────────
#
# The SQL production ran on 2026-12-25, verbatim. Each replacement returns the
# same answer, and each original blows the budget above, so the gate would have
# caught it.

_REMOVED_PREEMPT_COUNT = """
    SELECT count(*)
      FROM events
     WHERE session_id = $1
       AND account_id = $2
       AND kind = 'span'
       AND data->>'event' = 'step_preempted'
       AND seq > COALESCE((
           SELECT max(a.seq)
             FROM events a
            WHERE a.session_id = $1
              AND a.account_id = $2
              AND a.kind = 'message'
              AND a.role = 'assistant'
       ), 0)
"""

_REMOVED_GHOST_RESULTS = """
    SELECT e.session_id, e.data->>'tool_call_id' AS tool_call_id
      FROM events e
      JOIN sessions s ON s.id = e.session_id
     WHERE e.session_id = ANY($1::text[])
       AND e.kind = 'message'
       AND e.role = 'tool'
       AND e.seq >= s.open_tool_call_floor_seq
"""

_REMOVED_GHOST_ASST = f"""
    SELECT e.session_id, e.seq, e.data->'tool_calls' AS tool_calls, e.created_at
      FROM events e
      JOIN sessions s ON s.id = e.session_id
     WHERE s.archived_at IS NULL
       AND s.open_tool_call_count > 0
       AND NOT {session_errored_predicate("s")}
       AND e.kind = 'message'
       AND e.role = 'assistant'
       AND jsonb_array_length(COALESCE(NULLIF(e.data->'tool_calls', 'null'::jsonb), '[]'::jsonb)) > 0
       AND e.seq >= s.open_tool_call_floor_seq
       AND e.session_id = $1
"""

_REMOVED_WAKE_PRIORITY = """
    SELECT s.account_id,
           COALESCE((
             SELECT CASE req.data->'caller'->>'kind'
                      WHEN 'run' THEN TRUE
                      WHEN 'session' THEN (
                        SELECT caller_s.origin = 'background' FROM sessions caller_s
                         WHERE caller_s.id = req.data->'caller'->>'id')
                      ELSE FALSE
                    END
               FROM events req
              WHERE req.session_id = s.id AND req.account_id = s.account_id
                AND req.kind = 'lifecycle' AND req.data->>'event' = 'request_opened'
                AND req.data->>'request_id' IS NOT NULL
                AND NOT EXISTS (
                      SELECT 1 FROM events resp
                       WHERE resp.session_id = s.id AND resp.account_id = s.account_id
                         AND resp.kind = 'lifecycle'
                         AND resp.data->>'event' = 'request_response'
                         AND resp.data->>'request_id' = req.data->>'request_id')
              ORDER BY req.seq DESC LIMIT 1
           ), FALSE) AS is_background
      FROM sessions s WHERE s.id = $1
"""


@needs_docker
class TestRemovedFormsAgreeAndWouldBeCaught:
    @pytest.mark.parametrize(
        ("removed", "current", "by_account", "as_array"),
        [
            pytest.param(
                _REMOVED_PREEMPT_COUNT, _PREEMPT_STARVATION_COUNT_SQL, True, False, id="preempt"
            ),
            pytest.param(
                _REMOVED_GHOST_RESULTS, GHOST_RESULT_ROWS_SQL, False, True, id="ghost_results"
            ),
            pytest.param(
                _REMOVED_GHOST_ASST,
                GHOST_ASST_SQL.format(scope_clause="AND s.id = $1"),
                False,
                False,
                id="ghost_asst",
            ),
            pytest.param(
                _REMOVED_WAKE_PRIORITY, _WAKE_PRIORITY_CONTEXT_SQL, False, False, id="wake_priority"
            ),
        ],
    )
    async def test_same_answer_unbounded_work(
        self,
        harness: Harness,
        long_session: str,
        removed: str,
        current: str,
        by_account: bool,
        as_array: bool,
    ) -> None:
        # A live tail: preempted twice since the last reply, one call still open.
        pool = runtime.require_pool()
        harness.script_model(
            [
                assistant(
                    tool_calls=[
                        tool_call("lookup", call_id="done"),
                        tool_call("client_tool", call_id="open"),
                    ]
                )
            ]
        )
        await harness.inject_message(long_session, "go")
        await harness.run_until_idle(long_session)
        args: tuple[Any, ...] = ([long_session] if as_array else long_session,)
        if by_account:
            args = (*args, _ACCOUNT)
        async with pool.acquire() as conn:
            for _ in range(2):
                await append_event(
                    conn,
                    account_id=_ACCOUNT,
                    session_id=long_session,
                    kind="span",
                    data={"event": "step_preempted"},
                )
            before = [dict(r) for r in await conn.fetch(removed, *args)]
            after = [dict(r) for r in await conn.fetch(current, *args)]
            old_work = await _rows_examined(conn, removed, args)
            new_work = await _rows_examined(conn, current, args)
        assert after == before
        assert after, "nothing to compare"
        assert max(new_work.values()) <= _BUDGET, new_work
        assert max(old_work.values()) > _BUDGET, old_work


def _report(work: EventsWork) -> str:
    lines = [f"statements examining more than {_BUDGET} events rows of a {_HISTORY}-row history:"]
    for sql, worst in sorted(work.over_budget().items(), key=lambda kv: -max(kv[1].values())):
        lines.append(f"  {worst} (by random_page_cost) :: {' '.join(sql.split())[:400]}")
    return "\n".join(lines)
