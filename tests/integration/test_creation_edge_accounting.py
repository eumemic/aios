"""Issue #2151 acceptance tests for creation-edge usage accounting."""

from __future__ import annotations

import asyncio
import random
from collections.abc import AsyncIterator
from typing import Any

import asyncpg
import pytest

from aios.db import queries
from aios.db.pool import create_pool
from aios.db.queries import accounting as accounting_queries
from aios.db.queries import workflows as wf_queries
from aios.errors import AiosError
from aios.models.accounting import UsageNodeRef
from aios.services import accounting as accounting_service
from aios.services import sessions as sessions_service
from aios.services import workflows as workflows_service
from aios.workflows.determinism import HOST_SEMANTICS_EPOCH
from tests.integration.conftest import seed_agent_env_session

pytestmark = pytest.mark.integration

ACCOUNT = "acc_creation_accounting"


@pytest.fixture
async def accounting_pool(
    migrated_db_url: str, _reset_db_state: None
) -> AsyncIterator[asyncpg.Pool[Any]]:
    pool = await create_pool(migrated_db_url, min_size=1, max_size=4)
    try:
        async with pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO accounts (id, parent_account_id, can_mint_children, display_name) "
                "VALUES ($1, NULL, TRUE, 'creation accounting')",
                ACCOUNT,
            )
        yield pool
    finally:
        await pool.close()


async def _seed_agent_workflow_agent_chain(
    pool: asyncpg.Pool[Any],
) -> tuple[str, str, str, str, str]:
    """Return ``(root_session, run, child_session, agent, environment)``."""
    agent, environment, root = await seed_agent_env_session(
        pool, account_id=ACCOUNT, prefix="creation-accounting"
    )
    async with pool.acquire() as conn:
        run = await wf_queries.insert_wf_run(
            conn,
            account_id=ACCOUNT,
            workflow_id=None,
            environment_id=environment.id,
            launcher_session_id=root.id,
            caller={"kind": "session", "id": root.id, "awaited": True},
            script="async def main(input):\n    return input\n",
            host_semantics_epoch=HOST_SEMANTICS_EPOCH,
            depth=10,
        )
        child = await queries.insert_child_session(
            conn,
            session_id="ses_creation_child",
            account_id=ACCOUNT,
            agent_id=agent.id,
            environment_id=environment.id,
            agent_version=agent.version,
            model="openrouter/test",
            parent_run_id=run.id,
            tools=[],
            mcp_servers=[],
            http_servers=[],
            ssh_servers=[],
        )
        assert child is not None
    return root.id, run.id, child.id, agent.id, environment.id


async def _charge_known_chain(
    pool: asyncpg.Pool[Any], root_id: str, run_id: str, child_id: str
) -> None:
    async with pool.acquire() as conn:
        await queries.increment_session_usage(
            conn,
            root_id,
            account_id=ACCOUNT,
            input_tokens=10,
            output_tokens=1,
            cost_microusd=100,
            model="test/model",
        )
        await wf_queries.add_run_call_llm_cost_microusd(
            conn,
            run_id,
            200,
            account_id=ACCOUNT,
            input_tokens=20,
            output_tokens=2,
            model="test/model",
        )
        await queries.increment_session_usage(
            conn,
            child_id,
            account_id=ACCOUNT,
            input_tokens=30,
            output_tokens=3,
            cost_microusd=300,
            model="test/model",
        )


async def test_agent_workflow_agent_rolls_up_exact_own_sum_live_and_after_archive(
    accounting_pool: asyncpg.Pool[Any],
) -> None:
    root_id, run_id, child_id, _agent_id, _environment_id = await _seed_agent_workflow_agent_chain(
        accounting_pool
    )
    await _charge_known_chain(accounting_pool, root_id, run_id, child_id)

    # The ordinary resource reads expose the same accounting contract at
    # ``usage.own`` / ``usage.subtree`` on both node types.
    root_read = await sessions_service.get_session(accounting_pool, root_id, account_id=ACCOUNT)
    run_read = await workflows_service.get_run(
        accounting_pool, run_id, account_id=ACCOUNT, reader=None
    )
    assert root_read.usage.own.cost_microusd == 100
    assert root_read.usage.subtree.cost_microusd == 600
    assert run_read.usage is not None
    assert run_read.usage.own.cost_microusd == 200
    assert run_read.usage.subtree.cost_microusd == 500

    async with accounting_pool.acquire() as conn:
        root = await accounting_queries.usage_for_node(
            conn,
            UsageNodeRef(kind="session", id=root_id),
            account_id=ACCOUNT,
            window_seconds=86_400,
        )
        run = await accounting_queries.usage_for_node(
            conn,
            UsageNodeRef(kind="run", id=run_id),
            account_id=ACCOUNT,
            window_seconds=86_400,
        )
        child = await accounting_queries.usage_for_node(
            conn,
            UsageNodeRef(kind="session", id=child_id),
            account_id=ACCOUNT,
            window_seconds=86_400,
        )
        assert root is not None and run is not None and child is not None
        assert [root.own.cost_microusd, run.own.cost_microusd, child.own.cost_microusd] == [
            100,
            200,
            300,
        ]
        assert root.subtree.cost_microusd == 600
        assert root.subtree.input_tokens == 60
        assert run.subtree.cost_microusd == 500
        assert root.subtree_rate is not None
        assert root.subtree_rate.cost_microusd_per_hour > 0

        # Finished work remains owned. A later child charge also updates the
        # already-finished ancestors live.
        await conn.execute("UPDATE sessions SET archived_at = now() WHERE id = $1", child_id)
        await conn.execute(
            "UPDATE wf_runs SET status = 'errored', archived_at = now() WHERE id = $1", run_id
        )
        await queries.increment_session_usage(
            conn,
            child_id,
            account_id=ACCOUNT,
            input_tokens=4,
            output_tokens=0,
            cost_microusd=40,
            model="test/model",
        )
        after_archive = await accounting_queries.usage_for_node(
            conn,
            UsageNodeRef(kind="session", id=root_id),
            account_id=ACCOUNT,
            window_seconds=86_400,
        )
        assert after_archive is not None
        assert after_archive.subtree.cost_microusd == 640
        assert after_archive.subtree.input_tokens == 64


async def test_descendant_mutation_moves_root_by_exact_amount_and_peer_invocation_moves_none(
    accounting_pool: asyncpg.Pool[Any],
) -> None:
    root_id, run_id, child_id, agent_id, environment_id = await _seed_agent_workflow_agent_chain(
        accounting_pool
    )
    await _charge_known_chain(accounting_pool, root_id, run_id, child_id)
    _agent2, _environment2, peer_caller = await seed_agent_env_session(
        accounting_pool, account_id=ACCOUNT, prefix="creation-peer"
    )

    async with accounting_pool.acquire() as conn:
        before = await accounting_queries.usage_for_nodes(
            conn,
            [
                UsageNodeRef(kind="session", id=root_id),
                UsageNodeRef(kind="session", id=peer_caller.id),
            ],
            account_id=ACCOUNT,
            window_seconds=86_400,
        )

        grandchild = await queries.insert_session(
            conn,
            account_id=ACCOUNT,
            agent_id=agent_id,
            environment_id=environment_id,
            agent_version=None,
            title="known mutation",
            metadata={},
            creator_session_id=child_id,
        )
        await queries.increment_session_usage(
            conn,
            grandchild.id,
            account_id=ACCOUNT,
            input_tokens=5,
            output_tokens=1,
            cost_microusd=55,
            model="test/model",
        )

        # This is the persisted shape of call_session against an existing peer.
        # It is an invocation edge only and must not rewrite the creation owner.
        await queries.append_event(
            conn,
            session_id=child_id,
            kind="lifecycle",
            data={
                "event": "request_opened",
                "request_id": "req_peer_invocation",
                "caller": {"kind": "session", "id": peer_caller.id, "awaited": True},
            },
            account_id=ACCOUNT,
        )

        after = await accounting_queries.usage_for_nodes(
            conn,
            [
                UsageNodeRef(kind="session", id=root_id),
                UsageNodeRef(kind="session", id=peer_caller.id),
            ],
            account_id=ACCOUNT,
            window_seconds=86_400,
        )
        assert after[("session", root_id)].subtree.cost_microusd == (
            before[("session", root_id)].subtree.cost_microusd + 55
        )
        assert (
            after[("session", peer_caller.id)].subtree
            == before[("session", peer_caller.id)].subtree
        )


async def _rows_read(conn: asyncpg.Connection[Any]) -> int:
    """Session, run and ledger rows this connection has read, by any plan: compare two calls
    in one transaction. A bitmap scan counts each row it fetches twice."""
    return int(
        await conn.fetchval(
            "SELECT SUM(COALESCE(seq_tup_read, 0) + COALESCE(idx_tup_fetch, 0)) "
            "FROM pg_stat_xact_user_tables "
            "WHERE relname IN ('sessions', 'wf_runs', 'inference_usage_ledger')"
        )
    )


@pytest.mark.parametrize("seed", range(4))
async def test_every_nodes_totals_match_a_walk_in_python(
    accounting_pool: asyncpg.Pool[Any], seed: int
) -> None:
    """Own, subtree and rolling-window totals, for every node of random creation trees."""
    rng = random.Random(seed)
    agent, environment, _session = await seed_agent_env_session(
        accounting_pool, account_id=ACCOUNT, prefix="creation-random"
    )
    counters = ("cost_microusd", "input_tokens", "output_tokens")
    creator: dict[tuple[str, str], tuple[str, str] | None] = {}
    lifetime: dict[tuple[str, str], list[int]] = {}
    recent: dict[tuple[str, str], list[int]] = {}
    complete: dict[tuple[str, str], bool] = {}
    async with accounting_pool.acquire() as conn:
        await conn.execute("INSERT INTO wf_scripts (sha, script) VALUES ('sha', '')")
        for n in range(80):
            kind = rng.choice(["session", "run"])
            node = (kind, f"{kind}_{n:03d}")
            creator[node] = rng.choice(list(creator)) if creator and rng.random() < 0.85 else None
            creators = [
                parent[1] if (parent := creator[node]) is not None and parent[0] == want else None
                for want in ("session", "run")
            ]
            if kind == "session":
                await conn.execute(
                    "INSERT INTO sessions (id, agent_id, environment_id, workspace_volume_path, "
                    " account_id, creator_session_id, creator_run_id) "
                    "VALUES ($1, $2, $3, '/tmp/' || $1, $4, $5, $6)",
                    node[1],
                    agent.id,
                    environment.id,
                    ACCOUNT,
                    *creators,
                )
            else:
                await conn.execute(
                    "INSERT INTO wf_runs (id, account_id, environment_id, script_sha, "
                    " host_semantics_epoch, status, creator_session_id, creator_run_id) "
                    "VALUES ($1, $2, $3, 'sha', $4, 'completed', $5, $6)",
                    node[1],
                    ACCOUNT,
                    environment.id,
                    HOST_SEMANTICS_EPOCH,
                    *creators,
                )
            lifetime[node], recent[node] = [0, 0, 0], [0, 0, 0]
            complete[node] = kind == "session" or rng.random() < 0.7
            for _ in range(rng.randrange(3)):
                deltas = [rng.randrange(1, 1000) for _ in counters]
                inside = rng.random() < 0.5
                await conn.execute(
                    f"INSERT INTO inference_usage_ledger (account_id, {kind}_id, occurred_at, "
                    f" {', '.join(counters)}) VALUES ($1, $2, now() - $3::text::interval, $4, $5, $6)",
                    ACCOUNT,
                    node[1],
                    "50 minutes" if inside else "70 minutes",
                    *deltas,
                )
                for i, delta in enumerate(deltas):
                    lifetime[node][i] += delta
                    recent[node][i] += delta if inside else 0
            prefix = "" if kind == "session" else "call_llm_"
            columns = [f"{prefix}{name} = ${i}" for i, name in enumerate(counters, 2)]
            if kind == "run":
                columns.append(f"call_llm_tokens_complete = {complete[node]}")
            await conn.execute(
                f"UPDATE {'sessions' if kind == 'session' else 'wf_runs'} "
                f"SET {', '.join(columns)} WHERE id = $1",
                node[1],
                *lifetime[node],
            )
        await conn.execute(
            "UPDATE accounts SET usage_ledger_started_at = now() - interval '1 day' WHERE id = $1",
            ACCOUNT,
        )
        usage = await accounting_queries.usage_for_nodes(
            conn,
            [UsageNodeRef(kind=kind, id=node_id) for kind, node_id in creator],
            account_id=ACCOUNT,
            window_seconds=3600,
        )

    def subtree(root: tuple[str, str]) -> list[tuple[str, str]]:
        found = [root]
        for node in found:
            found.extend(child for child, parent in creator.items() if parent == node)
        return found

    assert set(usage) == set(creator)
    for node, got in usage.items():
        below = subtree(node)
        for i, name in enumerate(counters):
            assert getattr(got.own, name) == lifetime[node][i]
            assert getattr(got.subtree, name) == sum(lifetime[n][i] for n in below)
            hourly = f"{name}_per_hour"
            assert getattr(got.own_rate, hourly) == recent[node][i]
            assert getattr(got.subtree_rate, hourly) == sum(recent[n][i] for n in below)
        assert got.own.tokens_complete is complete[node]
        assert got.subtree.tokens_complete is all(complete[n] for n in below)


async def test_reading_totals_does_not_read_the_history_below(
    accounting_pool: asyncpg.Pool[Any],
) -> None:
    """5,000 descendants in an account of 20,000 nodes, of which a few spent recently. A
    root's read used to touch every descendant, so it took longer every day."""
    agent, environment, root = await seed_agent_env_session(
        accounting_pool, account_id=ACCOUNT, prefix="creation-large"
    )
    children, others, recent = 5_000, 15_000, 20
    async with accounting_pool.acquire() as conn:
        await conn.execute(
            "INSERT INTO sessions (id, agent_id, environment_id, workspace_volume_path, "
            " account_id, creator_session_id, cost_microusd) "
            "SELECT 'ses_large_' || n, $1, $2, '/tmp/large', $3, "
            "       CASE WHEN n <= $5 THEN $4 END, 1 FROM generate_series(1, $5::int + $6::int) n",
            agent.id,
            environment.id,
            ACCOUNT,
            root.id,
            children,
            others,
        )
        # Everyone spent two days ago, and ``recent`` children and as many others just now.
        await conn.execute(
            "INSERT INTO inference_usage_ledger (account_id, session_id, occurred_at, cost_microusd) "
            "SELECT $1, 'ses_large_' || n, now() - interval '2 days', 1 "
            "  FROM generate_series(1, $2::int) n "
            "UNION ALL "
            "SELECT $1, 'ses_large_' || (k * $4 + n), now(), 1 "
            "  FROM generate_series(1, $3::int) n, generate_series(0, 1) k",
            ACCOUNT,
            children + others,
            recent,
            children,
        )
        await conn.execute(
            "UPDATE accounts SET usage_ledger_started_at = now() - interval '3 days' WHERE id = $1",
            ACCOUNT,
        )
        await conn.execute("ANALYZE sessions, inference_usage_ledger")
        for node_id, lifetime, window, limit in (
            # Its own row; and for each node that spent, its ledger row, itself and its creator.
            (root.id, children, recent, 1 + 2 * 2 * recent * 3),
            # Without descendants: its own row and ledger rows, whatever others spent.
            ("ses_large_20000", 1, 0, 2 * 2),
        ):
            async with conn.transaction():
                before = await _rows_read(conn)
                usage = await accounting_queries.usage_for_node(
                    conn,
                    UsageNodeRef(kind="session", id=node_id),
                    account_id=ACCOUNT,
                    window_seconds=86_400,
                )
                read = await _rows_read(conn) - before
            assert usage is not None and usage.subtree_rate is not None
            assert usage.subtree.cost_microusd == lifetime
            assert round(usage.subtree_rate.cost_microusd_per_hour * 24) == window
            assert read <= limit


async def test_a_deleted_nodes_usage_stays_with_those_above_it(
    accounting_pool: asyncpg.Pool[Any],
) -> None:
    root_id, run_id, child_id, _agent_id, _environment_id = await _seed_agent_workflow_agent_chain(
        accounting_pool
    )
    await _charge_known_chain(accounting_pool, root_id, run_id, child_id)
    async with accounting_pool.acquire() as conn:
        await conn.execute("DELETE FROM wf_runs WHERE id = $1", run_id)
        usage = await accounting_queries.usage_for_nodes(
            conn,
            [UsageNodeRef(kind="session", id=node) for node in (root_id, child_id)],
            account_id=ACCOUNT,
            window_seconds=86_400,
        )
        kept = await conn.fetch("SELECT node_id FROM descendant_usage")
    assert usage[("session", root_id)].subtree.cost_microusd == 600
    assert usage[("session", child_id)].subtree.cost_microusd == 300
    assert [row["node_id"] for row in kept] == [root_id]


async def test_totals_follow_a_counter_that_is_corrected_downwards(
    accounting_pool: asyncpg.Pool[Any],
) -> None:
    root_id, run_id, child_id, _agent_id, _environment_id = await _seed_agent_workflow_agent_chain(
        accounting_pool
    )
    await _charge_known_chain(accounting_pool, root_id, run_id, child_id)
    async with accounting_pool.acquire() as conn:
        await conn.execute("UPDATE sessions SET cost_microusd = 1 WHERE id = $1", child_id)
        usage = await accounting_queries.usage_for_node(
            conn,
            UsageNodeRef(kind="session", id=root_id),
            account_id=ACCOUNT,
            window_seconds=86_400,
        )
    assert usage is not None
    assert usage.subtree.cost_microusd == 100 + 200 + 1


async def test_charges_in_one_tree_do_not_block_each_other_for_good(
    accounting_pool: asyncpg.Pool[Any],
) -> None:
    """Every charge locks the rows of all nodes above it and its account's row. If a run's
    took them in another order than a session's, two of them could wait for each other."""
    root_id, run_id, child_id, _agent_id, _environment_id = await _seed_agent_workflow_agent_chain(
        accounting_pool
    )
    async with accounting_pool.acquire() as conn:
        firing = await conn.fetch(
            "SELECT tgname FROM pg_trigger WHERE tgrelid = 'wf_runs'::regclass "
            "AND NOT tgisinternal AND tgname ~ '(descendant_usage_update|charge_account_spend)' "
            "ORDER BY tgname"
        )
    assert [row["tgname"] for row in firing] == [
        "wf_runs_add_descendant_usage_update_trg",
        "wf_runs_charge_account_spend_trg",
    ]

    await asyncio.wait_for(
        asyncio.gather(
            *(_charge_known_chain(accounting_pool, root_id, run_id, child_id) for _ in range(40))
        ),
        timeout=30,
    )
    async with accounting_pool.acquire() as conn:
        root = await accounting_queries.usage_for_node(
            conn,
            UsageNodeRef(kind="session", id=root_id),
            account_id=ACCOUNT,
            window_seconds=86_400,
        )
    assert root is not None
    assert (root.own.cost_microusd, root.subtree.cost_microusd) == (40 * 100, 40 * 600)


async def test_cycle_is_bounded_and_each_node_counts_once(
    accounting_pool: asyncpg.Pool[Any],
) -> None:
    root_id, run_id, child_id, _agent_id, _environment_id = await _seed_agent_workflow_agent_chain(
        accounting_pool
    )
    await _charge_known_chain(accounting_pool, root_id, run_id, child_id)
    async with accounting_pool.acquire() as conn:
        # Simulate a malformed legacy re-entry cycle.
        await conn.execute(
            "UPDATE sessions SET creator_session_id = $1 WHERE id = $2", child_id, root_id
        )
        usage = await accounting_queries.usage_for_node(
            conn,
            UsageNodeRef(kind="session", id=root_id),
            account_id=ACCOUNT,
            window_seconds=86_400,
        )
        assert usage is not None
        assert usage.subtree.cost_microusd == 600
        await queries.increment_session_usage(
            conn,
            child_id,
            account_id=ACCOUNT,
            input_tokens=0,
            output_tokens=0,
            cost_microusd=40,
            model="test/model",
        )
        usage = await accounting_queries.usage_for_node(
            conn,
            UsageNodeRef(kind="session", id=root_id),
            account_id=ACCOUNT,
            window_seconds=86_400,
        )
        assert usage is not None
        assert usage.subtree.cost_microusd == 640
        with pytest.raises(AiosError, match="rootless component"):
            await accounting_queries.ranked_consumers(
                conn,
                account_id=ACCOUNT,
                window_seconds=86_400,
                metric="cost_microusd",
                limit=1,
            )


async def test_ranked_view_fingers_known_hot_root(
    accounting_pool: asyncpg.Pool[Any],
) -> None:
    root_id, run_id, child_id, _agent_id, _environment_id = await _seed_agent_workflow_agent_chain(
        accounting_pool
    )
    await _charge_known_chain(accounting_pool, root_id, run_id, child_id)
    _agent2, _environment2, hot = await seed_agent_env_session(
        accounting_pool, account_id=ACCOUNT, prefix="creation-hot"
    )
    async with accounting_pool.acquire() as conn:
        await queries.increment_session_usage(
            conn,
            hot.id,
            account_id=ACCOUNT,
            input_tokens=1_000,
            output_tokens=100,
            cost_microusd=10_000,
            model="test/model",
        )
        coverage, total_rate, consumers = await accounting_queries.ranked_consumers(
            conn,
            account_id=ACCOUNT,
            window_seconds=86_400,
            metric="cost_microusd",
            limit=20,
        )
        assert coverage is not None
        assert total_rate > 0
        assert consumers[0].id == hot.id
        assert consumers[0].usage.subtree.cost_microusd == 10_000
        assert sum(item.share for item in consumers) == pytest.approx(1.0)


async def test_a_charge_at_the_bottom_of_a_deep_chain_reaches_the_root(
    accounting_pool: asyncpg.Pool[Any],
) -> None:
    root_id, _run_id, child_id, agent_id, environment_id = await _seed_agent_workflow_agent_chain(
        accounting_pool
    )
    depth = 256
    rows: list[tuple[str, str, str, str, str, str]] = []
    parent = child_id
    for index in range(depth):
        session_id = f"ses_linear_{index:04d}"
        rows.append(
            (
                session_id,
                agent_id,
                environment_id,
                f"/tmp/{session_id}",
                ACCOUNT,
                parent,
            )
        )
        parent = session_id

    async with accounting_pool.acquire() as conn:
        await conn.executemany(
            "INSERT INTO sessions "
            "(id, agent_id, environment_id, workspace_volume_path, account_id, "
            " creator_session_id) VALUES ($1, $2, $3, $4, $5, $6)",
            rows,
        )
        await queries.increment_session_usage(
            conn,
            parent,
            account_id=ACCOUNT,
            input_tokens=7,
            output_tokens=0,
            cost_microusd=70,
            model="test/model",
        )
        _coverage, _rate, consumers = await accounting_queries.ranked_consumers(
            conn, account_id=ACCOUNT, window_seconds=86_400, metric="cost_microusd", limit=1
        )
    assert [(item.id, item.share) for item in consumers] == [(root_id, 1.0)]
    assert consumers[0].usage.own.cost_microusd == 0
    assert consumers[0].usage.subtree.cost_microusd == 70


async def test_ranked_timeout_rolls_back_and_releases_pool_connection(
    accounting_pool: asyncpg.Pool[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _slow_query(conn: asyncpg.Connection[Any], **_kwargs: Any) -> Any:
        await conn.execute("SELECT pg_sleep(0.05)")
        raise AssertionError("statement timeout did not fire")

    monkeypatch.setattr(accounting_service, "USAGE_STATEMENT_TIMEOUT_MS", 1)
    monkeypatch.setattr(accounting_queries, "ranked_consumers", _slow_query)
    with pytest.raises(asyncpg.QueryCanceledError):
        await accounting_service.ranked_consumers(
            accounting_pool,
            account_id=ACCOUNT,
            window_seconds=86_400,
            metric="cost_microusd",
            limit=1,
        )

    async with accounting_pool.acquire() as conn:
        assert await conn.fetchval("SELECT 1") == 1
