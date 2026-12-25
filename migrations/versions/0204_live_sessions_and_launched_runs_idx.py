"""Index the live sessions, and a session's runs.

Two lookups read a whole table to find a handful of rows, and both tables keep
every row ever made:

* the sweeps ask every 30 s, three times, which live sessions need something. In
  production 74 of 53,000 sessions are live, and each question read all of them;
* "which runs did this session launch" is asked whenever a session is archived and
  for every trace that passes through one. It read all 210,000 runs.

Built like 0201: ``CREATE INDEX CONCURRENTLY`` with a bounded lock wait, an invalid
remnant of an interrupted build dropped first, and an index that is there and valid
kept.

Revision ID: 0204
Revises: 0203
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0204"
down_revision: str | None = "0203"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


LOCK_TIMEOUT = "5s"
INDEXES = {
    "sessions_live_idx": "sessions (id) WHERE archived_at IS NULL",
    "wf_runs_launcher_idx": (
        "wf_runs (launcher_session_id) WHERE launcher_session_id IS NOT NULL"
    ),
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
                op.execute(f"CREATE INDEX CONCURRENTLY {name} ON {rows}")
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
