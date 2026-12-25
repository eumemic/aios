"""Migration 0198: the kept totals equal a walk of the tree, whatever is charged meanwhile."""

from __future__ import annotations

import random
import threading
from typing import Any

import psycopg
import pytest

from tests.conftest import needs_docker
from tests.helpers.alembic import run_alembic

pytestmark = [needs_docker, pytest.mark.integration]

Totals = dict[str, tuple[int, int, bool]]


def _alembic(action: str, revision: str, db_url: str) -> None:
    done = run_alembic([action, revision], db_url)
    assert done.returncode == 0, f"{action} to {revision} failed:\n{done.stderr}\n{done.stdout}"


def _seed(conn: psycopg.Connection[Any], rng: random.Random) -> list[str]:
    """Random creation trees of sessions and runs, already charged. Returns the node ids."""
    conn.execute(
        "INSERT INTO accounts (id, parent_account_id, can_mint_children, display_name) "
        "VALUES ('acc_0198', NULL, TRUE, '0198')"
    )
    conn.execute(
        "INSERT INTO environments (id, name, account_id) VALUES ('env_0198', 'env', 'acc_0198')"
    )
    conn.execute(
        "INSERT INTO agents (id, name, model, account_id) "
        "VALUES ('agent_0198', 'agent', 'test/model', 'acc_0198')"
    )
    nodes: list[str] = []
    for n in range(60):
        creator = rng.choice(nodes) if nodes and rng.random() < 0.9 else None
        by_session = creator if creator and creator.startswith("ses") else None
        by_run = creator if creator and creator.startswith("run") else None
        if rng.random() < 0.5:
            nodes.append(f"ses_{n}")
            conn.execute(
                "INSERT INTO sessions (id, agent_id, environment_id, workspace_volume_path, "
                " account_id, creator_session_id, creator_run_id, cost_microusd, input_tokens) "
                "VALUES (%s, 'agent_0198', 'env_0198', '/tmp/0198', 'acc_0198', %s, %s, %s, %s)",
                (nodes[-1], by_session, by_run, rng.randrange(3) * 10, rng.randrange(3)),
            )
        else:
            nodes.append(f"run_{n}")
            conn.execute(
                "INSERT INTO wf_runs (id, account_id, environment_id, script, script_sha, "
                " host_semantics_epoch, creator_session_id, creator_run_id, "
                " call_llm_cost_microusd, call_llm_input_tokens, call_llm_tokens_complete) "
                "VALUES (%s, 'acc_0198', 'env_0198', '', '', 0, %s, %s, %s, %s, %s)",
                (
                    nodes[-1],
                    by_session,
                    by_run,
                    rng.randrange(3) * 10,
                    rng.randrange(3),
                    rng.random() < 0.95,
                ),
            )
    # A malformed legacy cycle: each is below the other, and neither is below itself.
    for node, creator in (("ses_loop_a", None), ("ses_loop_b", "ses_loop_a")):
        conn.execute(
            "INSERT INTO sessions (id, agent_id, environment_id, workspace_volume_path, "
            " account_id, creator_session_id, cost_microusd) "
            "VALUES (%s, 'agent_0198', 'env_0198', '/tmp/0198', 'acc_0198', %s, 10)",
            (node, creator),
        )
    conn.execute("UPDATE sessions SET creator_session_id = 'ses_loop_b' WHERE id = 'ses_loop_a'")
    return [*nodes, "ses_loop_a", "ses_loop_b"]


def _charge_until(stop: threading.Event, db_url: str, nodes: list[str], seed: int) -> None:
    """Charge random nodes the way the application does, one transaction each."""
    rng = random.Random(seed)
    with psycopg.connect(db_url) as conn:
        while not stop.is_set():
            node, amount = rng.choice(nodes), rng.randrange(1, 50)
            if node.startswith("ses"):
                conn.execute(
                    "UPDATE sessions SET cost_microusd = cost_microusd + %s, "
                    "input_tokens = input_tokens + 1 WHERE id = %s",
                    (amount, node),
                )
                conn.execute(
                    "UPDATE accounts SET spent_microusd = spent_microusd + %s "
                    "WHERE id = 'acc_0198'",
                    (amount,),
                )
            else:
                conn.execute(
                    "UPDATE wf_runs SET call_llm_cost_microusd = call_llm_cost_microusd + %s, "
                    "call_llm_input_tokens = call_llm_input_tokens + 1 WHERE id = %s",
                    (amount, node),
                )
            conn.commit()


def _kept_and_walked(conn: psycopg.Connection[Any]) -> tuple[Totals, Totals]:
    kept = {
        node: (int(cost), int(tokens), complete)
        for node, cost, tokens, complete in conn.execute(
            "SELECT node_id, cost_microusd, input_tokens, tokens_complete FROM descendant_usage"
        )
    }
    own = {
        node: (creator, int(cost), int(tokens), complete)
        for node, creator, cost, tokens, complete in conn.execute(
            "SELECT id, COALESCE(creator_session_id, creator_run_id), cost_microusd, "
            "       input_tokens, TRUE FROM sessions "
            "UNION ALL "
            "SELECT id, COALESCE(creator_session_id, creator_run_id), call_llm_cost_microusd, "
            "       call_llm_input_tokens, call_llm_tokens_complete FROM wf_runs"
        )
    }
    walked: Totals = {}
    for node, (creator, cost, tokens, complete) in own.items():
        while creator is not None and creator != node:
            below = walked.get(creator, (0, 0, True))
            walked[creator] = (below[0] + cost, below[1] + tokens, below[2] and complete)
            creator = own[creator][0]
    nothing = (0, 0, True)
    return (
        {node: totals for node, totals in kept.items() if totals != nothing},
        {node: totals for node, totals in walked.items() if totals != nothing},
    )


@pytest.mark.parametrize("seed", range(3))
def test_totals_match_a_walk_after_charges_during_the_migration(
    migration_db_url: str, seed: int
) -> None:
    _alembic("upgrade", "0197", migration_db_url)
    with psycopg.connect(migration_db_url, autocommit=True) as conn:
        nodes = _seed(conn, random.Random(seed))
        stop = threading.Event()
        writers = [
            threading.Thread(target=_charge_until, args=(stop, migration_db_url, nodes, n))
            for n in range(4)
        ]
        for writer in writers:
            writer.start()
        try:
            _alembic("upgrade", "0198", migration_db_url)
        finally:
            stop.set()
            for writer in writers:
                writer.join(timeout=30)
        kept, walked = _kept_and_walked(conn)
        assert walked and kept == walked


def test_an_interrupted_migration_can_be_run_again(migration_db_url: str) -> None:
    _alembic("upgrade", "0197", migration_db_url)
    with psycopg.connect(migration_db_url, autocommit=True) as conn:
        _seed(conn, random.Random(7))
        _alembic("upgrade", "0198", migration_db_url)
        # As if it had stopped halfway through the backfill, and charges went on.
        conn.execute("DELETE FROM descendant_usage WHERE node_id > 'run_3'")
        conn.execute("UPDATE sessions SET cost_microusd = cost_microusd + 5")
        conn.execute("UPDATE alembic_version SET version_num = '0197'")
        _alembic("upgrade", "0198", migration_db_url)
        kept, walked = _kept_and_walked(conn)
        assert walked and kept == walked


def test_downgrade_removes_everything_it_added(migration_db_url: str) -> None:
    _alembic("upgrade", "0198", migration_db_url)
    _alembic("downgrade", "0197", migration_db_url)
    with psycopg.connect(migration_db_url, autocommit=True) as conn:
        left = conn.execute(
            "SELECT tgname FROM pg_trigger WHERE tgname LIKE '%descendant_usage%' "
            "UNION ALL SELECT proname FROM pg_proc WHERE proname LIKE '%descendant_usage%' "
            "UNION ALL SELECT relname FROM pg_class WHERE relname LIKE '%descendant_usage%'"
        ).fetchall()
    assert left == []
