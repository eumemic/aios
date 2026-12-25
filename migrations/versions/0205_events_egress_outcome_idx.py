"""Index what became of each sandbox's network rules, by date.

The hourly check of these events wants the last 24 hours. There are a few dozen a day,
and to find them it read everything written in that time: in production about 1 GB, half
of it from disk, which took 17 to 29 s and pushed other data out of the cache.

Built like 0204: ``CREATE INDEX CONCURRENTLY`` with a bounded lock wait, an invalid
remnant of an interrupted build dropped first, and an index that is there and valid
kept.

Revision ID: 0205
Revises: 0204
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0205"
down_revision: str | None = "0204"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


LOCK_TIMEOUT = "5s"
INDEX = "events_egress_outcome_idx"

_IS_VALID = sa.text("SELECT indisvalid FROM pg_index WHERE indexrelid = to_regclass(:name)")


def upgrade() -> None:
    with op.get_context().autocommit_block():
        # Session scope, not LOCAL: each autocommit statement is its own
        # transaction, so a LOCAL setting would be gone before the build ran.
        op.execute(f"SET lock_timeout = '{LOCK_TIMEOUT}'")
        try:
            if not op.get_bind().scalar(_IS_VALID, {"name": INDEX}):
                op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {INDEX}")
                op.execute(
                    f"CREATE INDEX CONCURRENTLY {INDEX} ON events (created_at) "
                    "WHERE kind = 'lifecycle' "
                    "AND data->>'event' IN ('egress_provisioned', 'egress_provision_failed')"
                )
        finally:
            op.execute("SET lock_timeout = DEFAULT")


def downgrade() -> None:
    with op.get_context().autocommit_block():
        op.execute(f"SET lock_timeout = '{LOCK_TIMEOUT}'")
        try:
            op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {INDEX}")
        finally:
            op.execute("SET lock_timeout = DEFAULT")
