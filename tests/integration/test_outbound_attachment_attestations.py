"""Attestation lookup SQL for the outbound-attachment gate (#2614).

``list_attested_shas`` must only honour completed, registered (non-inline) runs
of the pinned workflow whose ``script_sha`` equals the pin, inside the window,
and must ignore malformed ``output``. Plus the head-row policy read used by the
verify route, and the operator-only write round trip.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import asyncpg
import pytest

from aios.db import queries
from aios.db.pool import create_pool
from aios.db.queries import workflows as wf_queries
from aios.models.outbound_attachment_policy import RequireAttestation
from aios.services import agents as agents_service

pytestmark = pytest.mark.integration

ACC = "acc_gate"
PIN = "c" * 64
GATED = "a" * 64
HAND = "b" * 64


@pytest.fixture
async def pool(migrated_db_url: str, _reset_db_state: None) -> AsyncIterator[asyncpg.Pool[Any]]:
    pool = await create_pool(migrated_db_url, min_size=1, max_size=4)
    try:
        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO accounts (id, parent_account_id, can_mint_children, display_name)
                VALUES ('acc_gate', NULL, TRUE, 'gate'),
                       ('acc_other', NULL, TRUE, 'other');
                INSERT INTO environments (id, name, account_id)
                VALUES ('env_gate', 'env-gate', 'acc_gate'),
                       ('env_other', 'env-other', 'acc_other');
                INSERT INTO workflows (id, account_id, name, script)
                VALUES ('wf_gate', 'acc_gate', 'make-packet', 'async def main(i):\n    return i\n'),
                       ('wf_other', 'acc_other', 'make-packet', 'async def main(i):\n    return i\n');
                """
            )
        yield pool
    finally:
        await pool.close()


async def _run(
    conn: asyncpg.Connection[Any],
    run_id: str,
    *,
    output: Any,
    workflow_id: str | None = "wf_gate",
    account_id: str = ACC,
    env: str = "env_gate",
    script_sha: str = PIN,
    status: str = "completed",
    age_days: int = 0,
) -> None:
    await conn.execute(
        """
        INSERT INTO wf_runs (id, workflow_id, account_id, environment_id, script, script_sha,
                             status, output, host_semantics_epoch, created_at)
        VALUES ($1, $2, $3, $4, 's', $5, $6, $7::jsonb, 0, now() - make_interval(days => $8))
        """,
        run_id,
        workflow_id,
        account_id,
        env,
        script_sha,
        status,
        json.dumps(output),
        age_days,
    )


def _att(*shas: str) -> dict[str, Any]:
    return {
        "attestations": [{"sha256": s, "filename": "p.zip", "gates_passed": ["rt"]} for s in shas]
    }


async def _lookup(conn: asyncpg.Connection[Any], *shas: str, acc: str = ACC) -> set[str]:
    return await wf_queries.list_attested_shas(
        conn,
        account_id=acc,
        workflow_id="wf_gate",
        script_sha=PIN,
        window_days=14,
        shas=list(shas),
    )


async def test_completed_pinned_run_attests(pool: asyncpg.Pool[Any]) -> None:
    async with pool.acquire() as conn:
        await _run(conn, "run_ok", output=_att(GATED.upper()))
        assert await _lookup(conn, GATED, HAND) == {GATED}


async def test_different_script_sha_does_not_attest(pool: asyncpg.Pool[Any]) -> None:
    async with pool.acquire() as conn:
        await _run(conn, "run_edit", output=_att(HAND), script_sha="d" * 64)
        assert await _lookup(conn, HAND) == set()


async def test_inline_run_does_not_attest(pool: asyncpg.Pool[Any]) -> None:
    async with pool.acquire() as conn:
        await _run(conn, "run_inline", output=_att(HAND), workflow_id=None)
        assert await _lookup(conn, HAND) == set()


@pytest.mark.parametrize("status", ["errored", "cancelled", "running", "pending"])
async def test_non_completed_run_does_not_attest(pool: asyncpg.Pool[Any], status: str) -> None:
    async with pool.acquire() as conn:
        await _run(conn, f"run_{status}", output=_att(HAND), status=status)
        assert await _lookup(conn, HAND) == set()


async def test_outside_window_does_not_attest(pool: asyncpg.Pool[Any]) -> None:
    async with pool.acquire() as conn:
        await _run(conn, "run_old", output=_att(HAND), age_days=15)
        assert await _lookup(conn, HAND) == set()


async def test_other_account_does_not_attest(pool: asyncpg.Pool[Any]) -> None:
    async with pool.acquire() as conn:
        await _run(
            conn,
            "run_x",
            output=_att(HAND),
            account_id="acc_other",
            env="env_other",
            workflow_id="wf_other",
        )
        assert await _lookup(conn, HAND) == set()


@pytest.mark.parametrize(
    "output",
    [
        None,
        "x",
        [HAND],
        {"attestations": HAND},
        {"attestations": [HAND]},
        {"attestations": [{"sha256": 7}]},
        {"sha256": HAND},
    ],
)
async def test_malformed_output_contributes_nothing(pool: asyncpg.Pool[Any], output: Any) -> None:
    async with pool.acquire() as conn:
        await _run(conn, "run_bad", output=output)
        await _run(conn, "run_good", output=_att(GATED))
        assert await _lookup(conn, HAND, GATED) == {GATED}


async def test_policy_operator_round_trip_and_session_read(pool: asyncpg.Pool[Any]) -> None:
    agent = await agents_service.create_agent(
        pool,
        account_id=ACC,
        name="ultron",
        model="openrouter/test",
        system="",
        tools=[],
        description=None,
        metadata={},
        window_min=50_000,
        window_max=150_000,
    )
    assert agent.outbound_attachment_policy is None
    async with pool.acquire() as conn:
        await conn.execute(
            "INSERT INTO sessions (id, agent_id, environment_id, workspace_volume_path, "
            "account_id) VALUES ('sess_g', $1, 'env_gate', '/tmp/ws', $2)",
            agent.id,
            ACC,
        )
        assert (
            await queries.get_session_outbound_attachment_policy(conn, "sess_g", account_id=ACC)
            is None
        )
    policy = RequireAttestation(workflow_id="wf_gate", script_sha=PIN, connectors=["signal"])
    v2 = await agents_service.update_agent(
        pool, agent.id, account_id=ACC, expected_version=1, outbound_attachment_policy=policy
    )
    assert v2.outbound_attachment_policy == policy
    # Omitted on a later update → preserved.
    v3 = await agents_service.update_agent(
        pool, agent.id, account_id=ACC, expected_version=2, system="x"
    )
    assert v3.outbound_attachment_policy == policy
    async with pool.acquire() as conn:
        assert (
            await queries.get_session_outbound_attachment_policy(conn, "sess_g", account_id=ACC)
            == policy
        )
    # Explicit null clears it (the mutation: no policy → hand-made files send).
    v4 = await agents_service.update_agent(
        pool, agent.id, account_id=ACC, expected_version=3, outbound_attachment_policy=None
    )
    assert v4.outbound_attachment_policy is None
