"""Index three kinds of event that are looked up by session and hardly ever there.

Without an index, "is there one?" costs the whole history when the answer is no,
and Postgres expects so few matches that on a long session it prefers reading the
whole table:

* ``interrupt``: asked before an approved call is launched, twice per automatic
  review (once under the session's lock), and for every busy session when the
  interrupt listener reconnects. There are ten in production, and it took a scan
  of 19 million rows, about 18 s, to find that a session has none;
* ``wake_lineage`` spans: asked when one session wakes another;
* messages with attachments: asked for every session that has files on disk, each
  time a worker starts, before it does anything else. That took 30 s.

Each index holds only those rows and costs other events nothing to write. Built
like 0195: ``CREATE INDEX CONCURRENTLY`` with a bounded lock wait, and any invalid
remnant of an interrupted build dropped first. One that is already there and valid
is kept: each build reads the table twice, so on a large one they are better made
ahead of the deploy, which has a time limit.

Revision ID: 0201
Revises: 0200
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0201"
down_revision: str | None = "0200"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


LOCK_TIMEOUT = "5s"
INDEXES = {
    "events_interrupt_idx": "(session_id, seq) WHERE kind = 'interrupt'",
    "events_wake_lineage_idx": (
        "(session_id, seq) WHERE kind = 'span' AND data->>'event' = 'wake_lineage'"
    ),
    "events_attachments_idx": "(session_id) WHERE data->'metadata' ? 'attachments'",
}


_IS_VALID = sa.text("SELECT indisvalid FROM pg_index WHERE indexrelid = to_regclass(:name)")


def upgrade() -> None:
    with op.get_context().autocommit_block():
        # Session scope, not LOCAL: each autocommit statement is its own
        # transaction, so a LOCAL setting would be gone before the build ran.
        op.execute(f"SET lock_timeout = '{LOCK_TIMEOUT}'")
        try:
            for name, rows in INDEXES.items():
                if op.get_bind().scalar(_IS_VALID, {"name": name}):
                    continue
                op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {name}")
                op.execute(f"CREATE INDEX CONCURRENTLY {name} ON events {rows}")
        finally:
            op.execute("SET lock_timeout = DEFAULT")


def downgrade() -> None:
    with op.get_context().autocommit_block():
        op.execute(f"SET lock_timeout = '{LOCK_TIMEOUT}'")
        try:
            for name in INDEXES:
                op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {name}")
        finally:
            op.execute("SET lock_timeout = DEFAULT")
