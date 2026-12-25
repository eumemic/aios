"""Integration: the #2617 attestation-verify queries against a real schema.

Pins the server half of the outbound-attachment gate: the policy is read off the
session's agent (pinned version vs live row), and a sha is attested only by a
recent ``completed`` run of the pinned workflow with the pinned ``script_sha``.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import asyncpg
import pytest

from aios.db import queries
from aios.db.pool import create_pool, register_jsonb_codec
from aios.ids import SESSION, make_id

pytestmark = pytest.mark.integration

ACCOUNT = "acc_attest"
POLICY = {
    "kind": "require_attestation",
    "workflow_id": "wf_gate",
    "script_sha": "s1",
    "connectors": ["signal"],
    "window_days": 14,
}


@pytest.fixture
async def pool(migrated_db_url: str, _reset_db_state: None) -> AsyncIterator[asyncpg.Pool[Any]]:
    pool = await create_pool(migrated_db_url, min_size=1, max_size=4)
    try:
        async with pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO accounts (id, parent_account_id, can_mint_children, display_name) "
                "VALUES ($1, NULL, TRUE, 'attest')",
                ACCOUNT,
            )
            await conn.execute(
                "INSERT INTO environments (id, account_id, name) VALUES ('env_a', $1, 'e')",
                ACCOUNT,
            )
            await conn.execute(
                "INSERT INTO workflows (id, account_id, name, script) "
                "VALUES ('wf_gate', $1, 'gate', 's')",
                ACCOUNT,
            )
        yield pool
    finally:
        await pool.close()


async def _run(
    conn: asyncpg.Connection[Any],
    *,
    output: Any,
    status: str = "completed",
    script_sha: str = "s1",
    workflow_id: str | None = "wf_gate",
    age_days: int = 0,
) -> None:
    await conn.execute(
        "INSERT INTO wf_scripts (sha, script) VALUES ($1, 's') ON CONFLICT DO NOTHING", script_sha
    )
    await conn.execute(
        "INSERT INTO wf_runs (id, workflow_id, account_id, script_sha, environment_id, "
        "host_semantics_epoch, status, output, created_at) "
        "VALUES ($1, $2, $3, $4, 'env_a', 0, $5, $6::jsonb, "
        "now() - make_interval(days => $7))",
        make_id("wfr"),
        workflow_id,
        ACCOUNT,
        script_sha,
        status,
        json.dumps(output),
        age_days,
    )


async def _shas(conn: asyncpg.Connection[Any], shas: list[str]) -> set[str]:
    return await queries.list_attested_shas(
        conn,
        account_id=ACCOUNT,
        workflow_id="wf_gate",
        script_sha="s1",
        window_days=14,
        shas=shas,
    )


async def test_only_matching_completed_recent_runs_attest(pool: asyncpg.Pool[Any]) -> None:
    async with pool.acquire() as conn:
        await register_jsonb_codec(conn)
        await _run(conn, output={"attestations": [{"sha256": "AA", "filename": "p.zip"}]})
        await _run(conn, output={"attestations": [{"sha256": "bb"}]}, status="errored")
        await _run(conn, output={"attestations": [{"sha256": "cc"}]}, script_sha="other")
        await _run(conn, output={"attestations": [{"sha256": "dd"}]}, age_days=30)
        await _run(conn, output={"attestations": [{"sha256": "ee"}]}, workflow_id=None)
        await _run(conn, output={"attestations": "bogus"})
        await _run(conn, output=[1, 2])
        await _run(conn, output={"attestations": [7, {"sha256": 3}]})
        got = await _shas(conn, ["aa", "bb", "cc", "dd", "ee", "ff"])
    assert got == {"aa"}


async def test_session_policy_pinned_vs_live(pool: asyncpg.Pool[Any]) -> None:
    async with pool.acquire() as conn:
        await register_jsonb_codec(conn)
        await conn.execute(
            "INSERT INTO agents (id, account_id, name, model, system, version, "
            "outbound_attachment_policy) VALUES ('agt_a', $1, 'a', 'm', '', 2, $2::jsonb)",
            ACCOUNT,
            json.dumps(POLICY),
        )
        await conn.execute(
            "INSERT INTO agent_versions (agent_id, version, model, system, account_id) "
            "VALUES ('agt_a', 1, 'm', '', $1)",
            ACCOUNT,
        )
        pinned, floating = make_id(SESSION), make_id(SESSION)
        for sid, ver in ((pinned, 1), (floating, None)):
            await conn.execute(
                "INSERT INTO sessions (id, agent_id, environment_id, agent_version, account_id, "
                "workspace_volume_path) VALUES ($1, 'agt_a', 'env_a', $2, $3, '/w')",
                sid,
                ver,
                ACCOUNT,
            )
        assert (
            await queries.get_session_outbound_attachment_policy(conn, pinned, account_id=ACCOUNT)
            is None
        )
        live = await queries.get_session_outbound_attachment_policy(
            conn, floating, account_id=ACCOUNT
        )
    assert live is not None and live.workflow_id == "wf_gate"


async def test_inline_run_does_not_attest(pool: asyncpg.Pool[Any]) -> None:
    """A completed inline run (NULL ``workflow_id``) whose output attests the sha
    must not satisfy the gate: verify reports the sha ``missing``."""
    from aios.api.routers.connectors import (
        AttestationVerifyRequest,
        verify_runtime_attestations,
    )

    sha = "ab" * 32
    async with pool.acquire() as conn:
        await register_jsonb_codec(conn)
        await conn.execute(
            "INSERT INTO agents (id, account_id, name, model, system, version, "
            "outbound_attachment_policy) VALUES ('agt_i', $1, 'i', 'm', '', 1, $2::jsonb)",
            ACCOUNT,
            json.dumps(POLICY),
        )
        sid = make_id(SESSION)
        await conn.execute(
            "INSERT INTO sessions (id, agent_id, environment_id, agent_version, account_id, "
            "workspace_volume_path) VALUES ($1, 'agt_i', 'env_a', NULL, $2, '/w')",
            sid,
            ACCOUNT,
        )
        await _run(
            conn,
            output={"attestations": [{"sha256": sha, "filename": "p.zip"}]},
            workflow_id=None,
        )
    resp = await verify_runtime_attestations(
        AttestationVerifyRequest(session_id=sid, shas=[sha]),
        pool,
        (None, "signal", ACCOUNT, None),  # type: ignore[arg-type]
    )
    assert resp.policy is not None
    assert resp.verified == []
    assert resp.missing == [sha]
