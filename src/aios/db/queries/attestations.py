"""Outbound-attachment gate lookups (#2617).

Two reads back ``POST /v1/connectors/runtime/attestations/verify``: the policy the
session's agent carries, and which of a set of sha256s a recent completed run of the
operator-pinned gate workflow attested.
"""

from __future__ import annotations

from typing import Any

import asyncpg

from aios.errors import NotFoundError
from aios.models.agents import RequireAttestationPolicy

#: Verify reads at most this many newest matching runs (accepted v1 cost bound).
ATTESTATION_RUN_LIMIT = 200


async def get_session_outbound_attachment_policy(
    conn: asyncpg.Connection[Any], session_id: str, *, account_id: str
) -> RequireAttestationPolicy | None:
    """The ``outbound_attachment_policy`` of the agent version ``session_id`` runs as.

    A version-pinned session reads ``agent_versions``; a floating one reads the live
    ``agents`` row. A session with no agent (a generic workflow child) has no policy.
    Raises :class:`NotFoundError` for a session outside ``account_id``.
    """
    row = await conn.fetchrow(
        """
        SELECT CASE WHEN s.agent_version IS NULL THEN a.outbound_attachment_policy
                    ELSE av.outbound_attachment_policy
               END AS policy
          FROM sessions s
          LEFT JOIN agents a
                 ON a.id = s.agent_id AND a.account_id = s.account_id
          LEFT JOIN agent_versions av
                 ON av.agent_id = s.agent_id AND av.version = s.agent_version
         WHERE s.id = $1 AND s.account_id = $2
        """,
        session_id,
        account_id,
    )
    if row is None:
        raise NotFoundError(f"session {session_id} not found", detail={"id": session_id})
    raw = row["policy"]
    if raw is None:
        return None
    return RequireAttestationPolicy.model_validate(raw)


async def list_attested_shas(
    conn: asyncpg.Connection[Any],
    *,
    account_id: str,
    workflow_id: str,
    script_sha: str,
    window_days: int,
    shas: list[str],
) -> set[str]:
    """The subset of ``shas`` attested by a recent completed run of the gate workflow.

    Reads the newest :data:`ATTESTATION_RUN_LIMIT` runs with ``workflow_id`` and
    ``script_sha`` equal to the pins, ``status = 'completed'``, created inside the
    window, and collects ``output->'attestations'[*]->>'sha256'``. Malformed output
    (no ``attestations`` array, non-object entries, non-string ``sha256``)
    contributes nothing. An inline run has a NULL ``workflow_id`` and never matches.
    """
    if not shas:
        return set()
    rows = await conn.fetch(
        """
        SELECT DISTINCT lower(att->>'sha256') AS sha
          FROM (
                SELECT output
                  FROM wf_runs
                 WHERE account_id = $1
                   AND workflow_id = $2
                   AND status = 'completed'
                   AND script_sha = $3
                   AND created_at > now() - make_interval(days => $4)
                 ORDER BY created_at DESC
                 LIMIT $5
               ) r,
               LATERAL jsonb_array_elements(
                   CASE WHEN jsonb_typeof(r.output) = 'object'
                         AND jsonb_typeof(r.output->'attestations') = 'array'
                        THEN r.output->'attestations'
                        ELSE '[]'::jsonb
                   END
               ) AS att
         WHERE jsonb_typeof(att) = 'object'
           AND jsonb_typeof(att->'sha256') = 'string'
           AND lower(att->>'sha256') = ANY($6::text[])
        """,
        account_id,
        workflow_id,
        script_sha,
        window_days,
        ATTESTATION_RUN_LIMIT,
        [s.lower() for s in shas],
    )
    return {row["sha"] for row in rows}
