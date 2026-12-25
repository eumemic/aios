"""Keep what each session's and run's descendants have used, instead of re-adding it.

Reading a session's or a run's usage includes the usage of everything it created, directly
or not. Every read walked the whole creation tree, so the cost followed the history below a
node: a session that launches a job every few minutes gathers 200,000 descendants in half a
year, and its page, any list it is on and the usage ranking took seconds, more each day,
toward the 10 s limit past which they fail.

``descendant_usage`` holds one row per node (a session or a run) that has created something
that used something. Triggers on the two meters add each charge to every node above the one
charged, in the same transaction, so the rows are never behind. The database owns this, as
it owns the account's spend (0169), so it also covers the old application image during a
rollout.

Deleting a node deletes its row, but what it used stays in the rows above it: it was spent
on their behalf.

No foreign keys. A charge would have to lock its creator's row to check one, and an agent's
turn holds that row.

Each statement commits by itself. ``CREATE TRIGGER`` holds off every writer of its table
until its transaction ends, and the backfill reads all history, so they must not share one.
The backfill adds the difference between what a walk finds and what the triggers have
recorded by then, both seen in one snapshot. So charges made meanwhile are neither lost nor
counted twice, and a migration that was interrupted can be run again. It commits after each
row: holding many of them at once would deadlock with charges.

Revision ID: 0198
Revises: 0197
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0198"
down_revision: str = "0197"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

LOCK_TIMEOUT = "5s"

_COUNTERS = (
    "cost_microusd",
    "input_tokens",
    "output_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
)
_COUNTER_LIST = ", ".join(_COUNTERS)
_HAS_CREATOR = "COALESCE({0}creator_session_id, {0}creator_run_id) IS NOT NULL"

# Each table's own counters, in ``_COUNTERS`` order, and whether its token counts are complete.
_METERS = {
    "sessions": (_COUNTERS, "TRUE"),
    "wf_runs": (tuple(f"call_llm_{name}" for name in _COUNTERS), "call_llm_tokens_complete"),
}

_CREATE_TABLE = f"""
CREATE TABLE IF NOT EXISTS descendant_usage (
    node_id text PRIMARY KEY,
    {", ".join(f"{name} bigint NOT NULL DEFAULT 0" for name in _COUNTERS)},
    tokens_complete boolean NOT NULL DEFAULT TRUE
)
"""

_ADD_TO_ROW = (
    "ON CONFLICT (node_id) DO UPDATE SET "
    + ", ".join(f"{name} = known.{name} + EXCLUDED.{name}" for name in _COUNTERS)
    + ", tokens_complete = known.tokens_complete AND EXCLUDED.tokens_complete"
)

# From the nearest creator upwards, so two charges in one tree lock the rows they share in
# the same order. ``seen`` ends a malformed legacy cycle.
_CREATE_ADD = f"""
CREATE OR REPLACE FUNCTION _aios_add_descendant_usage(
    node text, up_session text, up_run text,
    {", ".join(f"d_{name} bigint" for name in _COUNTERS)}, d_tokens_complete boolean
) RETURNS void
LANGUAGE plpgsql AS $$
DECLARE
    seen text[] := ARRAY[node];
BEGIN
    WHILE COALESCE(up_session, up_run) <> ALL (seen) LOOP
        seen := seen || COALESCE(up_session, up_run);
        INSERT INTO descendant_usage AS known (node_id, {_COUNTER_LIST}, tokens_complete)
        VALUES (COALESCE(up_session, up_run),
                {", ".join(f"d_{name}" for name in _COUNTERS)}, d_tokens_complete)
        {_ADD_TO_ROW};
        IF up_session IS NOT NULL THEN
            SELECT creator_session_id, creator_run_id INTO up_session, up_run
              FROM sessions WHERE id = up_session;
        ELSE
            SELECT creator_session_id, creator_run_id INTO up_session, up_run
              FROM wf_runs WHERE id = up_run;
        END IF;
    END LOOP;
END
$$
"""

_CREATE_FORGET = """
CREATE OR REPLACE FUNCTION _aios_forget_descendant_usage() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    DELETE FROM descendant_usage WHERE node_id = OLD.id;
    RETURN NULL;
END
$$
"""


def _create_charge(table: str) -> str:
    columns, complete = _METERS[table]
    deltas = ", ".join(f"NEW.{column} - COALESCE(OLD.{column}, 0)" for column in columns)
    return f"""
CREATE OR REPLACE FUNCTION _aios_{table}_descendant_usage() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    PERFORM _aios_add_descendant_usage(
        NEW.id, NEW.creator_session_id, NEW.creator_run_id, {deltas},
        {complete if complete == "TRUE" else f"NEW.{complete}"});
    RETURN NULL;
END
$$
"""


def _create_triggers(table: str) -> list[str]:
    """Named so that a run's charge reaches these rows before ``wf_runs_charge_account_spend_trg``
    locks its account's (triggers fire in name order). A session's charge takes them in that
    order too. If a run's did not, the two could deadlock.
    """
    columns, complete = _METERS[table]
    meters = columns if complete == "TRUE" else (*columns, complete)
    first = [f"NEW.{column} <> 0" for column in columns]
    if complete != "TRUE":
        first.append(f"NOT NEW.{complete}")
    later = [f"NEW.{column} IS DISTINCT FROM OLD.{column}" for column in meters]
    return [
        f"CREATE OR REPLACE TRIGGER {table}_add_descendant_usage_{name}_trg "
        f"AFTER {event} ON {table} FOR EACH ROW "
        f"WHEN ({_HAS_CREATOR.format('NEW.')} AND ({' OR '.join(charged)})) "
        f"EXECUTE FUNCTION _aios_{table}_descendant_usage()"
        for name, event, charged in (
            ("insert", "INSERT", first),
            ("update", f"UPDATE OF {', '.join(meters)}", later),
        )
    ] + [
        f"CREATE OR REPLACE TRIGGER {table}_forget_descendant_usage_trg "
        f"AFTER DELETE ON {table} FOR EACH ROW EXECUTE FUNCTION _aios_forget_descendant_usage()"
    ]


def _nodes(table: str) -> str:
    columns, complete = _METERS[table]
    own = ", ".join(f"{column} AS {name}" for column, name in zip(columns, _COUNTERS, strict=True))
    return (
        f"SELECT id, COALESCE(creator_session_id, creator_run_id) AS creator, {own}, "
        f"{complete} AS tokens_complete FROM {table}"
    )


_BACKFILL = f"""
DO $$
DECLARE
    missing record;
BEGIN
    FOR missing IN
        WITH RECURSIVE
        node AS MATERIALIZED ({" UNION ALL ".join(_nodes(table) for table in _METERS)}),
        above(id, node_id) AS (
            SELECT id, creator FROM node
             WHERE creator IS NOT NULL
               AND (GREATEST({_COUNTER_LIST}) > 0 OR NOT tokens_complete)
            UNION
            SELECT a.id, n.creator
              FROM above a
              JOIN node n ON n.id = a.node_id
             WHERE n.creator IS NOT NULL
        ),
        walked AS (
            SELECT a.node_id,
                   {", ".join(f"SUM(n.{name})::bigint AS {name}" for name in _COUNTERS)},
                   BOOL_AND(n.tokens_complete) AS tokens_complete
              FROM above a
              JOIN node n ON n.id = a.id
             WHERE a.id <> a.node_id
             GROUP BY a.node_id
        )
        SELECT w.node_id,
               {", ".join(f"w.{name} - COALESCE(d.{name}, 0) AS {name}" for name in _COUNTERS)},
               w.tokens_complete
          FROM walked w
          LEFT JOIN descendant_usage d ON d.node_id = w.node_id
    LOOP
        INSERT INTO descendant_usage AS known (node_id, {_COUNTER_LIST}, tokens_complete)
        VALUES (missing.node_id, {", ".join(f"missing.{name}" for name in _COUNTERS)},
                missing.tokens_complete)
        {_ADD_TO_ROW};
        COMMIT;
    END LOOP;
END
$$
"""


def upgrade() -> None:
    with op.get_context().autocommit_block():
        # Session scope: a LOCAL setting would end with each statement. The backfill's many
        # commits need not wait for the disk one by one: the last, recording this revision,
        # waits for them all.
        op.execute(f"SET lock_timeout = '{LOCK_TIMEOUT}'")
        op.execute("SET synchronous_commit = off")
        try:
            op.execute(_CREATE_TABLE)
            op.execute(_CREATE_ADD)
            op.execute(_CREATE_FORGET)
            for table in _METERS:
                op.execute(_create_charge(table))
                for trigger in _create_triggers(table):
                    op.execute(trigger)
            op.execute(_BACKFILL)
        finally:
            op.execute("SET synchronous_commit = DEFAULT")
            op.execute("SET lock_timeout = DEFAULT")


def downgrade() -> None:
    op.execute(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'")
    for table in _METERS:
        for name in ("add_descendant_usage_insert", "add_descendant_usage_update"):
            op.execute(f"DROP TRIGGER {table}_{name}_trg ON {table}")
        op.execute(f"DROP TRIGGER {table}_forget_descendant_usage_trg ON {table}")
        op.execute(f"DROP FUNCTION _aios_{table}_descendant_usage()")
    op.execute("DROP FUNCTION _aios_forget_descendant_usage()")
    op.execute(
        f"DROP FUNCTION _aios_add_descendant_usage(text, text, text{', bigint' * len(_COUNTERS)}, "
        "boolean)"
    )
    op.execute("DROP TABLE descendant_usage")
