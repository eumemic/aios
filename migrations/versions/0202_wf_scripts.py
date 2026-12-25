"""Keep each workflow script once instead of once per run.

A run carried its own copy of the script it was launched from. Runs are kept
forever and few of their scripts differ, so in production 210,000 runs held 19 GB
of text for 140 MB of different scripts, and a nightly dump had to read and
compress 40 GB of it.

``wf_scripts`` holds each text once, by its SHA-256, which every run has always
carried as ``script_sha``. A run's script stays immutable: a row is never changed,
and the foreign key keeps it as long as a run refers to it.

This is the expanding half. The new code neither reads nor writes
``wf_runs.script``, but the image it replaces does both, and goes on doing so while
this one is admitted and after a rollback. ``wf_runs_script_compat_trg`` serves it:
a run written with its script puts the text into ``wf_scripts``, and a run written
without it gets the column filled. A later migration drops the column, and the
trigger with it.

The copying is done without blocking anyone: the trigger is there first, so
nothing written meanwhile is missed, and a constraint validated separately does
not lock the table. Each step can be repeated after an interruption.

Revision ID: 0202
Revises: 0201
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0202"
down_revision: str | None = "0201"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


LOCK_TIMEOUT = "5s"

_COMPAT_FUNCTION = """
CREATE OR REPLACE FUNCTION _aios_wf_runs_script_compat() RETURNS trigger
LANGUAGE plpgsql AS $$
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

# One run per hash, found without reading a script, then only those runs' scripts.
_COPY = """
INSERT INTO wf_scripts (sha, script)
SELECT r.script_sha, r.script
  FROM (SELECT DISTINCT ON (script_sha) id FROM wf_runs) one
  JOIN wf_runs r USING (id)
ON CONFLICT DO NOTHING
"""


def upgrade() -> None:
    op.execute(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'")
    op.execute(
        "CREATE TABLE IF NOT EXISTS wf_scripts (sha text PRIMARY KEY, script text NOT NULL)"
    )
    op.execute("ALTER TABLE wf_runs ALTER COLUMN script DROP NOT NULL")
    op.execute(_COMPAT_FUNCTION)
    op.execute(
        "CREATE OR REPLACE TRIGGER wf_runs_script_compat_trg BEFORE INSERT ON wf_runs "
        "FOR EACH ROW EXECUTE FUNCTION _aios_wf_runs_script_compat()"
    )
    with op.get_context().autocommit_block():
        # Session scope, not LOCAL: each autocommit statement is its own transaction.
        op.execute(f"SET lock_timeout = '{LOCK_TIMEOUT}'")
        try:
            op.execute(_COPY)
            op.execute("ALTER TABLE wf_runs DROP CONSTRAINT IF EXISTS wf_runs_script_sha_fkey")
            op.execute(
                "ALTER TABLE wf_runs ADD CONSTRAINT wf_runs_script_sha_fkey "
                "FOREIGN KEY (script_sha) REFERENCES wf_scripts(sha) NOT VALID"
            )
            op.execute("ALTER TABLE wf_runs VALIDATE CONSTRAINT wf_runs_script_sha_fkey")
        finally:
            op.execute("SET lock_timeout = DEFAULT")


def downgrade() -> None:
    op.execute("ALTER TABLE wf_runs DROP CONSTRAINT IF EXISTS wf_runs_script_sha_fkey")
    op.execute("DROP TRIGGER IF EXISTS wf_runs_script_compat_trg ON wf_runs")
    op.execute("DROP FUNCTION IF EXISTS _aios_wf_runs_script_compat()")
    op.execute(
        "UPDATE wf_runs r SET script = s.script FROM wf_scripts s "
        "WHERE s.sha = r.script_sha AND r.script IS NULL"
    )
    op.execute("ALTER TABLE wf_runs ALTER COLUMN script SET NOT NULL")
    op.execute("DROP TABLE wf_scripts")
