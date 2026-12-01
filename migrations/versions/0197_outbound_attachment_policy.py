"""Add nullable ``outbound_attachment_policy`` jsonb to agents + agent_versions (#2617).

Purely additive: NULL means "no outbound-attachment gate" -- every existing
agent keeps current behavior. Versioned like every other agent config field.
The ``OutboundAttachmentPolicy`` discriminated union on the pydantic models is
the single validation point (no CHECK constraint, 0171 precedent).

Revision ID: 0197
Revises: 0196
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0197"
down_revision: str = "0196"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("ALTER TABLE agents ADD COLUMN outbound_attachment_policy jsonb")
    op.execute("ALTER TABLE agent_versions ADD COLUMN outbound_attachment_policy jsonb")


def downgrade() -> None:
    op.execute("ALTER TABLE agents DROP COLUMN IF EXISTS outbound_attachment_policy")
    op.execute("ALTER TABLE agent_versions DROP COLUMN IF EXISTS outbound_attachment_policy")
