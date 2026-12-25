"""Foreclosure test for the single-sourced reaction watermark (#1080).

The reaction watermark — ``MAX(COALESCE(reacting_to, seq))`` over assistant
messages — must live in exactly **one** writable place: the ``last_reacted_seq``
``UPDATE`` in ``append_event`` (seeded once by migration 0066's backfill).

Before #1080, ``UNREACTED_ROWS_SQL`` **recomputed** that same watermark via a
duplicate ``session_max_reacting`` CTE (the literal partial migration left by
#750). Any change to reaction semantics had to land in three coordinated places
with nothing forcing the sweep CTE to track — the #155-class drift hazard.

These assertions fail the moment someone reconstitutes the split by authoring a
fresh watermark formula at the sweep site instead of joining the maintained
scalar. They run without Postgres: they inspect the query text directly.
"""

from __future__ import annotations

import re

from aios.harness.sweep import (
    UNREACTED_ROWS_FLOORED_SQL,
    UNREACTED_ROWS_SQL,
    _group_unreacted_rows,
)


def test_unreacted_rows_does_not_redefine_the_watermark() -> None:
    """The duplicate ``session_max_reacting`` CTE — and the watermark formula it
    re-derived — must not exist at the sweep site. Reconstituting the split
    requires deliberately re-authoring this aggregate, which this catches."""
    sql = UNREACTED_ROWS_SQL.lower()

    assert "session_max_reacting" not in sql, (
        "UNREACTED_ROWS_SQL re-introduced the session_max_reacting CTE. The "
        "reaction watermark must be single-sourced from sessions.last_reacted_seq "
        "(maintained in append_event), not recomputed here (#1080)."
    )

    # The watermark formula is MAX(COALESCE(... 'reacting_to' ..., seq)). Catch
    # any re-derivation of it regardless of whitespace/alias choices.
    redefines_watermark = re.search(r"max\s*\(\s*coalesce\s*\(.*reacting_to", sql, re.DOTALL)
    assert redefines_watermark is None, (
        "UNREACTED_ROWS_SQL recomputes the reaction watermark "
        "(MAX(COALESCE(reacting_to, seq))). This formula must live in exactly one "
        "writable place — append_event's last_reacted_seq UPDATE (#1080)."
    )


def test_unreacted_rows_joins_the_maintained_scalar() -> None:
    """The unreacted-rows gate must consume the maintained scalar directly:
    JOIN sessions and filter ``e.seq > s.last_reacted_seq``."""
    sql = UNREACTED_ROWS_SQL.lower()

    assert re.search(r"from\s+sessions\s+s\b", sql), (
        "UNREACTED_ROWS_SQL must read the maintained last_reacted_seq watermark "
        "off the sessions row (#1080), driving from sessions (#2625)."
    )
    assert "last_reacted_seq" in sql, (
        "UNREACTED_ROWS_SQL must filter on the maintained last_reacted_seq scalar (#1080)."
    )
    # The filter compares the candidate event seq against the maintained scalar.
    assert re.search(r"e\.seq\s*>\s*s\.last_reacted_seq", sql), (
        "UNREACTED_ROWS_SQL must gate on e.seq > s.last_reacted_seq (#1080)."
    )


def test_unreacted_rows_still_excludes_assistant_messages() -> None:
    """Behavior preservation: the gate still returns only non-assistant
    ('user' + 'tool') message rows."""
    sql = UNREACTED_ROWS_SQL.lower()
    assert "role <> 'assistant'" in sql or "role != 'assistant'" in sql, (
        "UNREACTED_ROWS_SQL must still exclude assistant messages."
    )
    assert "kind = 'message'" in sql


def test_unreacted_rows_projects_two_fields_not_full_data() -> None:
    """#1738: the sweep's only consumer reads exactly ``role``/``tool_call_id``.
    ``UNREACTED_ROWS_SQL`` must project those fields server-side rather than
    shipping and JSON-decoding the full ``data`` JSONB payload."""
    sql = UNREACTED_ROWS_SQL

    assert "data->>'tool_call_id'" in sql, (
        "UNREACTED_ROWS_SQL must project tool_call_id via data->>'tool_call_id' "
        "instead of fetching the full data payload (#1738)."
    )
    assert not re.search(r"e\.data\s*[,\s]\s*(from|FROM)", sql), (
        "UNREACTED_ROWS_SQL must not select the bare e.data column (#1738)."
    )
    assert re.search(r"select\s+e\.session_id\s*,\s*e\.role\s*,", sql, re.IGNORECASE), (
        "UNREACTED_ROWS_SQL must project e.role directly (the maintained column)."
    )


def test_group_unreacted_rows_groups_by_session_and_handles_none_tcid() -> None:
    """``_group_unreacted_rows`` groups (role, tool_call_id) tuples per
    session_id, preserving None tool_call_ids for downstream exclusion."""

    class FakeRecord(dict[str, object]):
        """Mapping-style fake mimicking asyncpg.Record's __getitem__ access."""

    rows = [
        FakeRecord(session_id="s1", role="user", tool_call_id=None),
        FakeRecord(session_id="s1", role="tool", tool_call_id="tc1"),
        FakeRecord(session_id="s2", role="tool", tool_call_id="tc2"),
    ]

    grouped = _group_unreacted_rows(rows)

    assert grouped == {
        "s1": [("user", None), ("tool", "tc1")],
        "s2": [("tool", "tc2")],
    }


def test_unreacted_rows_bounds_each_session_by_seq_before_json_filtering() -> None:
    """#2625: the pre-fix ``events JOIN sessions`` shape let PG scan a session's
    whole message history (2.3M-event session → ~222k rows), evaluating the JSONB
    metadata exclusion on every row before applying ``seq > last_reacted_seq``
    — statement timeout. The query must drive from the requested sessions and
    read events through a correlated LATERAL bounded by BOTH ``session_id`` and
    ``seq``, with an ``OFFSET 0`` barrier so the planner cannot flatten it back,
    and the JSONB exclusion must sit OUTSIDE that barrier."""
    for sql in (UNREACTED_ROWS_SQL.lower(), UNREACTED_ROWS_FLOORED_SQL.lower()):
        assert "cross join lateral" in sql
        assert re.search(r"where\s+s\.id\s*=\s*any\(\$1::text\[\]\)", sql)
        lateral = sql[sql.index("lateral") : sql.index("offset 0")]
        assert re.search(r"e\.session_id\s*=\s*s\.id", lateral)
        assert re.search(r"e\.seq\s*>", lateral)
        assert "kind = 'message'" in lateral
        assert "metadata" not in lateral, "JSONB exclusion must run after the seq bound"
        assert "metadata" in sql[sql.index("offset 0") :]
