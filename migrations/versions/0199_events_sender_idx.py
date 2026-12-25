"""Index the messages people sent, for ``search_events``.

The tool tells agents that ``sender_name`` is an indexed column, but no index
ever carried it.  Both "what did Matt say about X" and "the last messages from
anyone" therefore walked the session's whole message index backwards, fetching
every tool result and assistant turn on the way: about 1 s for twelve messages
in a session with 240,000, and past the tool's time limit when that history had
to come from disk.

``(session_id, seq, sender_name) WHERE sender_name IS NOT NULL`` serves both.
``sender_name = 'Matt'`` and ``sender_name IS NOT NULL`` each imply the
predicate, the rows come out in ``seq`` order so ``ORDER BY seq DESC LIMIT n``
stops early, and the third column rules out other senders without fetching their
rows.  Only messages from named people are indexed (about 1 in 280 events in
production), so it is small and costs other events nothing to write.

Built like 0195: ``CREATE INDEX CONCURRENTLY`` with a bounded lock wait, and any
invalid remnant of an interrupted build dropped first.

Revision ID: 0199
Revises: 0198
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0199"
down_revision: str | None = "0198"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


LOCK_TIMEOUT = "5s"


def upgrade() -> None:
    with op.get_context().autocommit_block():
        # Session scope, not LOCAL: each autocommit statement is its own
        # transaction, so a LOCAL setting would be gone before the build ran.
        op.execute(f"SET lock_timeout = '{LOCK_TIMEOUT}'")
        try:
            op.execute("DROP INDEX CONCURRENTLY IF EXISTS events_session_seq_sender_idx")
            op.execute(
                "CREATE INDEX CONCURRENTLY events_session_seq_sender_idx "
                "ON events (session_id, seq, sender_name) WHERE sender_name IS NOT NULL"
            )
        finally:
            op.execute("SET lock_timeout = DEFAULT")


def downgrade() -> None:
    with op.get_context().autocommit_block():
        op.execute(f"SET lock_timeout = '{LOCK_TIMEOUT}'")
        try:
            op.execute("DROP INDEX CONCURRENTLY IF EXISTS events_session_seq_sender_idx")
        finally:
            op.execute("SET lock_timeout = DEFAULT")
