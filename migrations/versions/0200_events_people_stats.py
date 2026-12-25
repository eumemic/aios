"""Tell the planner that ``kind``, ``role`` and ``sender_name`` go together.

A message from a person is ``kind = 'message'``, ``role = 'user'`` and has a
``sender_name``.  Postgres keeps statistics per column and multiplies them, as if
the three were unrelated.  In production that came to about 6 rows for a session
that has 39,769, so "the last twelve messages from anyone" looked like a query
that would run out of rows.  Instead of reading twelve off the end of 0199's
index, it fetched and sorted all of them.

An MCV list over the three columns records how often each combination really
occurs.  Measured on production in a transaction that was rolled back: 78 to
226 ms before, 4 ms after.

``ANALYZE`` of just these columns fills the list (3 s on 19 million rows).  It
leaves the statistics of every other column as they are.  Waiting for autovacuum
to do it could take weeks on a table this size.  Neither statement blocks reads
or writes.

To undo at once, should a plan elsewhere turn out worse:
``DROP STATISTICS events_people_stats``.

Revision ID: 0200
Revises: 0199
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0200"
down_revision: str | None = "0199"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '5s'")
    op.execute("CREATE STATISTICS events_people_stats (mcv) ON kind, role, sender_name FROM events")
    op.execute("ANALYZE events (kind, role, sender_name)")


def downgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '5s'")
    op.execute("DROP STATISTICS IF EXISTS events_people_stats")
