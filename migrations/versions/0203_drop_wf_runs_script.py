"""Drop the copy of its script that each run used to carry.

The contracting half of 0202. Every run finds its script in ``wf_scripts``, as the
foreign key guarantees, and the code since 0202 neither reads nor writes
``wf_runs.script``, so the image being replaced, or rolled back to, does not miss it.

This only marks the column as gone. The room it took is given back when the table
is rewritten, which takes an exclusive lock and is left to the operator:
``VACUUM (FULL, ANALYZE) wf_runs``.

Revision ID: 0203
Revises: 0202
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0203"
down_revision: str | None = "0202"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '5s'")
    op.execute("DROP TRIGGER wf_runs_script_compat_trg ON wf_runs")
    op.execute("DROP FUNCTION _aios_wf_runs_script_compat()")
    op.execute("ALTER TABLE wf_runs DROP COLUMN script")


def downgrade() -> None:
    op.execute("ALTER TABLE wf_runs ADD COLUMN script text")
    op.execute(
        "UPDATE wf_runs r SET script = s.script FROM wf_scripts s WHERE s.sha = r.script_sha"
    )
    op.execute(
        """
        CREATE FUNCTION _aios_wf_runs_script_compat() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
            IF NEW.script IS NULL THEN
                SELECT s.script INTO NEW.script FROM wf_scripts s WHERE s.sha = NEW.script_sha;
            ELSE
                INSERT INTO wf_scripts (sha, script) VALUES (NEW.script_sha, NEW.script)
                ON CONFLICT DO NOTHING;
            END IF;
            RETURN NEW;
        END $$
        """
    )
    op.execute(
        "CREATE TRIGGER wf_runs_script_compat_trg BEFORE INSERT ON wf_runs "
        "FOR EACH ROW EXECUTE FUNCTION _aios_wf_runs_script_compat()"
    )
