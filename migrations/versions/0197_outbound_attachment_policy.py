"""Add ``outbound_attachment_policy`` jsonb to agents + agent_versions (#2614).

Per-agent outbound-attachment gate: when non-NULL, every attachment on a
connector send through one of the policy's connectors must carry a gate
attestation from a completed run of the operator-pinned workflow (see
:mod:`aios.models.outbound_attachment_policy`). NULL (the default) means no
policy, so every existing agent keeps current behaviour. No CHECK constraint —
the pydantic discriminated union is the single validation point (0139
precedent). Purely additive nullable columns: metadata-only, compatible with
the old application image during admission and after application rollback.

The attestation lookup (``workflow_id`` + ``created_at`` window, then
``status``/``script_sha`` filters) is served by the existing
``wf_runs_workflow_idx (workflow_id, created_at DESC)`` from 0064; no new index
for v1.

Revision ID: 0197
Revises: 0196
Create Date: 2026-11-30
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0197"
down_revision: str = "0196"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("ALTER TABLE agents ADD COLUMN outbound_attachment_policy jsonb;")
    op.execute("ALTER TABLE agent_versions ADD COLUMN outbound_attachment_policy jsonb;")


def downgrade() -> None:
    op.execute("ALTER TABLE agents DROP COLUMN IF EXISTS outbound_attachment_policy;")
    op.execute("ALTER TABLE agent_versions DROP COLUMN IF EXISTS outbound_attachment_policy;")
