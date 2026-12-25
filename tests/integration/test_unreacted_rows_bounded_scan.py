"""#2625: ``UNREACTED_ROWS_SQL`` must bound each session's event read by
``seq > watermark`` BEFORE any JSONB work.

Live incident (Dec 25 03:59 UTC, b6c1bbe9): the sweep's
``conn.fetch(UNREACTED_ROWS_SQL, ...)`` hit the statement timeout on a session
with 2.3M events and fewer than 500 past ``last_reacted_seq``. The pre-fix
``events e JOIN sessions s ... e.seq > s.last_reacted_seq`` let PG scan the
session's ENTIRE message history off ``events_session_message_seq_idx``,
evaluate the JSONB metadata exclusion on every row, and only then apply the
seq gate as a join filter against an inner ``sessions`` scan.

These tests run the ACTUAL production query text against real Postgres on a
synthetic large-history / tiny-tail slate and pin:

* result equivalence with the pre-fix query (kept verbatim below as
  ``_BASELINE_UNREACTED_ROWS_SQL``) across duplicate requested ids, unknown
  ids, empty tails, many sessions, the exact watermark boundary, tool-call ids,
  and the quiet/reminder exclusions — for both the committed and floored twins;
* bounded work: ``EXPLAIN (ANALYZE, BUFFERS)`` under BOTH custom and generic
  plans touches a number of buffers independent of history size, while the
  baseline query (the "mutation" that reverts the fix) blows the same budget —
  so the budget actually discriminates. No elapsed-time assertions.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import asyncpg
import pytest

from aios.harness.sweep import UNREACTED_ROWS_FLOORED_SQL, UNREACTED_ROWS_SQL
from aios.models.events import (
    NON_STIMULUS_EXCLUDE_SQL,
    QUIET_RESULT_METADATA_KEY,
    REMINDER_METADATA_KEY,
)
from tests.conftest import needs_docker
from tests.support import plan_nodes

pytestmark = [pytest.mark.integration, needs_docker]

_ACCOUNT = "acc_test_stub"

# The pre-#2625 template, verbatim. Rendering the fix away (the mutation the
# budget assertions must catch) is exactly running this text.
_BASELINE_TEMPLATE = f"""
    SELECT e.session_id, e.role, e.data->>'tool_call_id' AS tool_call_id
      FROM events e
      JOIN sessions s ON s.id = e.session_id
     WHERE e.session_id = ANY($1::text[])
       AND e.kind = 'message'
       AND e.role <> 'assistant'
       AND {NON_STIMULUS_EXCLUDE_SQL.format(col="e.data")}
       AND e.seq > {{watermark_expr}}
"""
_BASELINE_UNREACTED_ROWS_SQL = _BASELINE_TEMPLATE.format(watermark_expr="s.last_reacted_seq")
_BASELINE_UNREACTED_ROWS_FLOORED_SQL = _BASELINE_TEMPLATE.format(
    watermark_expr="GREATEST(s.last_reacted_seq, $2)"
)

_BIG = "sess_unr_big"
_N_HISTORY = 60_000  # messages BEFORE the watermark on the big session
_WATERMARK = _N_HISTORY
_N_SMALL_SESSIONS = 40

# A buffer budget comfortably above the patched plan's real need (a handful of
# index pages + heap pages for the tiny tails of ~40 sessions) and far below
# what reading the big session's full history costs.
_BUFFER_BUDGET = 400


async def _insert_session(conn: asyncpg.Connection[Any], sid: str, last_reacted: int) -> None:
    await conn.execute(
        "INSERT INTO sessions (id, agent_id, environment_id, workspace_volume_path, "
        "account_id, last_reacted_seq) VALUES ($1, 'agt_unr', 'env_unr', '/tmp/ws_unr', $2, $3)",
        sid,
        _ACCOUNT,
        last_reacted,
    )


async def _insert_event(
    conn: asyncpg.Connection[Any], sid: str, seq: int, data: dict[str, Any], kind: str = "message"
) -> None:
    role = data.get("role") if kind == "message" else None
    await conn.execute(
        "INSERT INTO events (id, session_id, seq, kind, data, role, account_id) "
        "VALUES ($1, $2, $3, $4, $5::jsonb, $6, $7)",
        f"ev_{sid}_{seq}",
        sid,
        seq,
        kind,
        json.dumps(data),
        role,
        _ACCOUNT,
    )


def _tail(sid: str, start: int) -> list[tuple[int, dict[str, Any], str]]:
    """A tiny unreacted tail exercising every filter branch."""
    return [
        (start, {"role": "user", "content": "hi"}, "message"),
        (
            start + 1,
            {"role": "assistant", "content": "", "tool_calls": [{"id": f"{sid}_t1"}]},
            "message",
        ),
        (start + 2, {"role": "tool", "tool_call_id": f"{sid}_t1", "content": "ok"}, "message"),
        (
            start + 3,
            {
                "role": "tool",
                "tool_call_id": f"{sid}_tq",
                "content": "quiet",
                "metadata": {QUIET_RESULT_METADATA_KEY: True},
            },
            "message",
        ),
        (
            start + 4,
            {
                "role": "user",
                "content": "reminder",
                "metadata": {REMINDER_METADATA_KEY: {"section": "x"}},
            },
            "message",
        ),
        (start + 5, {"role": "user", "content": "m", "metadata": {"other": 1}}, "message"),
        (start + 6, {"event": "noise"}, "lifecycle"),
        (
            start + 7,
            {"role": "tool", "tool_call_id": f"{sid}_t2", "content": "ok2", "metadata": "str"},
            "message",
        ),
    ]


@pytest.fixture
async def seeded(aios_env: dict[str, str]) -> AsyncIterator[asyncpg.Pool[Any]]:
    from aios.db.pool import create_pool

    pool = await create_pool(aios_env["AIOS_DB_URL"], min_size=1, max_size=2)
    try:
        async with pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO agents (id, name, model, account_id) "
                "VALUES ('agt_unr', 'unr', 'openrouter/x', $1)",
                _ACCOUNT,
            )
            await conn.execute(
                "INSERT INTO environments (id, name, account_id) VALUES ('env_unr', 'env_unr', $1)",
                _ACCOUNT,
            )
            # Big session: huge reacted history of NON-assistant messages that
            # all carry a JSONB metadata object (so the exclusion is real work
            # if evaluated per row), then the tiny tail past the watermark.
            await _insert_session(conn, _BIG, _WATERMARK)
            await conn.execute(
                """
                INSERT INTO events (id, session_id, seq, kind, data, role, account_id)
                SELECT 'ev_big_' || g, $1, g, 'message',
                       jsonb_build_object(
                           'role', CASE WHEN g % 3 = 0 THEN 'tool' ELSE 'user' END,
                           'tool_call_id', 'old_' || g,
                           'content', repeat('x', 200),
                           'metadata', jsonb_build_object('n', g)),
                       CASE WHEN g % 3 = 0 THEN 'tool' ELSE 'user' END,
                       $2
                  FROM generate_series(1, $3::int) g
                """,
                _BIG,
                _ACCOUNT,
                _N_HISTORY,
            )
            for seq, data, kind in _tail(_BIG, _WATERMARK + 1):
                await _insert_event(conn, _BIG, seq, data, kind)

            # Exact boundary: an event AT the watermark is reacted; +1 is not.
            await _insert_session(conn, "sess_unr_edge", 10)
            await _insert_event(conn, "sess_unr_edge", 10, {"role": "user", "content": "at"})
            await _insert_event(conn, "sess_unr_edge", 11, {"role": "user", "content": "past"})

            # Empty tail: everything reacted. No events at all.
            await _insert_session(conn, "sess_unr_reacted", 3)
            for seq in (1, 2, 3):
                await _insert_event(conn, "sess_unr_reacted", seq, {"role": "user", "content": "r"})
            await _insert_session(conn, "sess_unr_empty", 0)

            # Many small sessions, each with its own tail.
            for i in range(_N_SMALL_SESSIONS):
                sid = f"sess_unr_s{i:03d}"
                await _insert_session(conn, sid, 5)
                for seq in range(1, 6):
                    await _insert_event(conn, sid, seq, {"role": "user", "content": "h"})
                for seq, data, kind in _tail(sid, 6):
                    await _insert_event(conn, sid, seq, data, kind)

            await conn.execute("ANALYZE events")
            await conn.execute("ANALYZE sessions")
        yield pool
    finally:
        await pool.close()


_ALL_SIDS = (
    [_BIG, _BIG, "sess_unr_edge", "sess_unr_reacted", "sess_unr_empty", "sess_unr_missing"]
    + [f"sess_unr_s{i:03d}" for i in range(_N_SMALL_SESSIONS)]
    + ["sess_unr_edge"]
)


def _rows(records: list[Any]) -> list[tuple[str, str | None, str | None]]:
    return sorted((r["session_id"], r["role"], r["tool_call_id"]) for r in records)


def _expected_tail(sid: str) -> list[tuple[str, str | None, str | None]]:
    return sorted(
        [
            (sid, "user", None),
            (sid, "tool", f"{sid}_t1"),
            (sid, "user", None),
            (sid, "tool", f"{sid}_t2"),
        ]
    )


class TestUnreactedRowsSemantics:
    async def test_matches_baseline_and_expected_rows(self, seeded: asyncpg.Pool[Any]) -> None:
        async with seeded.acquire() as conn:
            got = _rows(await conn.fetch(UNREACTED_ROWS_SQL, _ALL_SIDS))
            base = _rows(await conn.fetch(_BASELINE_UNREACTED_ROWS_SQL, _ALL_SIDS))
        assert got == base
        expected = sorted(
            _expected_tail(_BIG)
            + [("sess_unr_edge", "user", None)]
            + [
                row
                for i in range(_N_SMALL_SESSIONS)
                for row in _expected_tail(f"sess_unr_s{i:03d}")
            ]
        )
        # Duplicate requested ids (big, edge) do NOT duplicate rows; reacted,
        # empty and unknown sessions contribute nothing; assistant, lifecycle,
        # quiet and reminder rows are excluded; non-object metadata kept.
        assert got == expected

    async def test_single_session_and_empty_inputs(self, seeded: asyncpg.Pool[Any]) -> None:
        async with seeded.acquire() as conn:
            for sids in (
                [_BIG],
                ["sess_unr_reacted"],
                ["sess_unr_empty"],
                [],
                ["sess_unr_missing"],
            ):
                got = _rows(await conn.fetch(UNREACTED_ROWS_SQL, sids))
                base = _rows(await conn.fetch(_BASELINE_UNREACTED_ROWS_SQL, sids))
                assert got == base, sids
            assert _rows(await conn.fetch(UNREACTED_ROWS_SQL, [_BIG])) == _expected_tail(_BIG)

    @pytest.mark.parametrize("floor", [0, _WATERMARK + 1, _WATERMARK + 3, 10**9])
    async def test_floored_twin_matches_baseline(
        self, seeded: asyncpg.Pool[Any], floor: int
    ) -> None:
        async with seeded.acquire() as conn:
            got = _rows(await conn.fetch(UNREACTED_ROWS_FLOORED_SQL, _ALL_SIDS, floor))
            base = _rows(await conn.fetch(_BASELINE_UNREACTED_ROWS_FLOORED_SQL, _ALL_SIDS, floor))
        assert got == base
        if floor == _WATERMARK + 3:
            big = [r for r in got if r[0] == _BIG]
            assert big == sorted([(_BIG, "user", None), (_BIG, "tool", f"{_BIG}_t2")])


# ─── bounded work: EXPLAIN (ANALYZE, BUFFERS), custom AND generic plans ──────


def _buffers_and_rows(plan: dict[str, Any]) -> tuple[int, int]:
    """Total shared buffers touched by the whole plan, and the max rows any
    ``events`` scan node emitted or removed by filter (per loop x loops)."""
    total = int(plan.get("Shared Hit Blocks", 0)) + int(plan.get("Shared Read Blocks", 0))
    events_rows = 0
    for node in plan_nodes(plan):
        if node.get("Relation Name") == "events":
            loops = int(node.get("Actual Loops", 1))
            seen = float(node.get("Actual Rows", 0)) + float(node.get("Rows Removed by Filter", 0))
            events_rows = max(events_rows, int(seen * loops))
    return total, events_rows


async def _explain_analyze(
    conn: asyncpg.Connection[Any], sql: str, args: tuple[Any, ...], *, generic: bool
) -> tuple[int, int, str]:
    types = "text[]" if len(args) == 1 else "text[], bigint"
    await conn.execute(
        f"SET plan_cache_mode = {'force_generic_plan' if generic else 'force_custom_plan'}"
    )
    await conn.execute(f"PREPARE unr_q ({types}) AS {sql}")
    try:
        # EXECUTE takes no bind parameters; render each argument as a literal.
        literals = [await conn.fetchval("SELECT quote_literal($1::text[]::text)", list(args[0]))]
        literals += [str(int(a)) for a in args[1:]]
        raw = await conn.fetchval(
            f"EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) EXECUTE unr_q ({', '.join(literals)})"
        )
    finally:
        await conn.execute("DEALLOCATE unr_q")
        await conn.execute("RESET plan_cache_mode")
    doc = json.loads(raw) if isinstance(raw, str) else raw
    plan = doc[0]["Plan"]
    buffers, events_rows = _buffers_and_rows(plan)
    return buffers, events_rows, json.dumps(plan)[:2000]


_CASES = [
    ("committed", UNREACTED_ROWS_SQL, _BASELINE_UNREACTED_ROWS_SQL, (_ALL_SIDS,)),
    ("committed_big_only", UNREACTED_ROWS_SQL, _BASELINE_UNREACTED_ROWS_SQL, ([_BIG],)),
    ("floored", UNREACTED_ROWS_FLOORED_SQL, _BASELINE_UNREACTED_ROWS_FLOORED_SQL, (_ALL_SIDS, 0)),
]


class TestUnreactedRowsBoundedWork:
    @pytest.mark.parametrize("generic", [False, True], ids=["custom", "generic"])
    @pytest.mark.parametrize(
        ("name", "sql", "baseline", "args"), _CASES, ids=[c[0] for c in _CASES]
    )
    async def test_patched_is_bounded_and_baseline_is_not(
        self,
        seeded: asyncpg.Pool[Any],
        generic: bool,
        name: str,
        sql: str,
        baseline: str,
        args: tuple[Any, ...],
    ) -> None:
        async with seeded.acquire() as conn:
            buffers, events_rows, plan = await _explain_analyze(conn, sql, args, generic=generic)
            b_buffers, b_events_rows, b_plan = await _explain_analyze(
                conn, baseline, args, generic=generic
            )
        # Patched: work independent of the big session's 60k-row history.
        assert buffers < _BUFFER_BUDGET, f"{name}: {buffers} buffers\n{plan}"
        assert events_rows < 1_000, f"{name}: events scan saw {events_rows} rows\n{plan}"
        # Mutation check: the pre-fix query on the same slate blows the budget,
        # so these assertions actually discriminate the fix.
        assert b_buffers >= _BUFFER_BUDGET or b_events_rows >= _N_HISTORY // 2, (
            f"{name}: baseline unexpectedly bounded ({b_buffers} buffers, "
            f"{b_events_rows} rows) — budget no longer catches the regression\n{b_plan}"
        )
