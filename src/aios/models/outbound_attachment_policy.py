"""Per-agent outbound-attachment policy (#2614).

An agent may carry an ``outbound_attachment_policy``: a discriminated union over
``kind`` that gates the attachments its connector sends carry. ``NULL`` (the
server default) means no policy — zero behaviour change. Growth rule (mirrors
:mod:`aios.models.inbound_policy`): a new gating behaviour is always a new
``kind``, never a flag on an existing one.

Members
-------
* ``RequireAttestation`` — every attachment on a send through one of
  ``connectors`` must carry a *gate attestation*: its sha256 must appear in the
  output of a ``completed`` run of the operator-pinned registered workflow
  ``workflow_id`` whose ``script_sha`` equals the pinned ``script_sha``, created
  within the last ``window_days``. Inline runs (``workflow_id IS NULL``) never
  attest; editing the workflow changes its ``script_sha`` and so invalidates
  attestation instead of laundering it.

Enforcement lives in the connector SDK (``aios_connector_http.runner``): it
copies each resolved attachment once into a private temp dir, hashes the copy,
asks ``POST /v1/connectors/runtime/attestations/verify`` which shas are
attested, and sends the copies only if every one is. Any error refuses.

Gate workflow contract
----------------------
The pinned workflow must return::

    {"attestations": [{"sha256": "<64 hex>", "filename": "<name>",
                       "gates_passed": ["..."]}]}

and must hash **what it built** (the final bytes it produced), never a file it
was merely pointed at. Anything else in ``output`` — missing, malformed — means
no attestation, and the send fails closed. The agent must send the built file
unchanged.

Write authority: only the operator HTTP plane (``PUT /v1/agents/{id}``) may set,
change or clear the policy. The ``create_agent`` / ``update_agent`` model tools
— from any session, including the target agent's own — are refused with a 403
(:func:`aios.services.agents.reject_session_policy_write`).

Accepted v1 scope boundary: sends by a *different* agent without a policy are
not gated; attestations are account-wide for the pinned workflow; there is no
chat-level scoping; the ``script_sha`` pin covers the script text only.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# Connector *type* names as published by each in-repo connector's
# ``HttpConnector.connector`` (``connectors/*``). A typo in a policy's
# ``connectors`` is a 422, never a silently ungated connector.
KNOWN_CONNECTORS: frozenset[str] = frozenset(
    {"echo", "matrix", "signal", "slack", "sms", "telegram", "whatsapp"}
)


class RequireAttestation(BaseModel):
    """Require a gate attestation for every attachment sent via ``connectors``."""

    model_config = ConfigDict(extra="forbid")
    kind: Literal["require_attestation"] = "require_attestation"
    workflow_id: str = Field(min_length=1)
    script_sha: str = Field(pattern=r"^[0-9a-f]{64}$")
    connectors: list[str] = Field(min_length=1)
    window_days: int = Field(default=14, ge=1, le=365)

    @field_validator("connectors")
    @classmethod
    def _known_connectors(cls, v: list[str]) -> list[str]:
        unknown = sorted(set(v) - KNOWN_CONNECTORS)
        if unknown:
            raise ValueError(
                f"unknown connector type(s) {unknown}; known: {sorted(KNOWN_CONNECTORS)}"
            )
        return sorted(set(v))


OutboundAttachmentPolicy = Annotated[RequireAttestation, Field(discriminator="kind")]
