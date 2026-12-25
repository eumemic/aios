"""Creation-edge inference accounting queries (#2151).

Sessions and workflow runs are two node types in one tree.  Every traversal is
account-scoped and uses recursive ``UNION`` (not ``UNION ALL``), so a malformed
legacy cycle terminates and a node is counted at most once per root.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import asyncpg

from aios.errors import AiosError
from aios.models.accounting import (
    AttributedUsage,
    UsageConsumer,
    UsageCounters,
    UsageMetric,
    UsageNodeRef,
    UsageRate,
)

_COUNTER_NAMES = (
    "cost_microusd",
    "input_tokens",
    "output_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
)


def _counters(row: Any, prefix: str, *, tokens_complete: bool = True) -> UsageCounters:
    return UsageCounters(
        **{name: int(row[f"{prefix}_{name}"] or 0) for name in _COUNTER_NAMES},
        tokens_complete=tokens_complete,
    )


def _rate(counters: UsageCounters, *, window_seconds: int, observed_seconds: int) -> UsageRate:
    scale = 3600 / max(1, observed_seconds)
    return UsageRate(
        window_seconds=window_seconds,
        observed_seconds=observed_seconds,
        complete=observed_seconds >= window_seconds,
        cost_microusd_per_hour=counters.cost_microusd * scale,
        input_tokens_per_hour=counters.input_tokens * scale,
        output_tokens_per_hour=counters.output_tokens * scale,
        cache_read_input_tokens_per_hour=counters.cache_read_input_tokens * scale,
        cache_creation_input_tokens_per_hour=counters.cache_creation_input_tokens * scale,
    )


def _attributed(row: Any, *, window_seconds: int) -> AttributedUsage:
    observed_seconds = int(row["observed_seconds"])
    own_window = _counters(row, "own_window")
    subtree_window = _counters(row, "subtree_window")
    return AttributedUsage(
        own=_counters(row, "own", tokens_complete=bool(row["own_tokens_complete"])),
        subtree=_counters(row, "subtree", tokens_complete=bool(row["subtree_tokens_complete"])),
        own_rate=_rate(
            own_window, window_seconds=window_seconds, observed_seconds=observed_seconds
        ),
        subtree_rate=_rate(
            subtree_window, window_seconds=window_seconds, observed_seconds=observed_seconds
        ),
    )


# One bound for every usage statement: the hydration statement (per-fetch asyncpg timeout in
# ``usage_for_nodes``) and the ranked-consumers view (``SET LOCAL`` in its service, which owns
# its own transaction). They take a fraction of a second on the largest production account, so
# this only turns a cold-cache stall into an explicit error well before the pool's 30s
# ``statement_timeout``.
USAGE_STATEMENT_TIMEOUT_MS = 10_000

# The counters a node keeps on its own row, in ``_COUNTER_NAMES`` order, and whether its
# token counts are complete.
_SESSION_COUNTERS = ", ".join(f"s.{name}" for name in _COUNTER_NAMES) + ", TRUE AS tokens_complete"
_RUN_COUNTERS = (
    ", ".join(f"w.call_llm_{name}" for name in _COUNTER_NAMES) + ", w.call_llm_tokens_complete"
)


def _coverage_cte(account_param: str, window_param: str) -> str:
    """The per-account rate-coverage CTE body, shared by both statements.

    ``observed_seconds`` is the behavior-bearing clamp every ``_rate()`` divides
    by; composing it keeps the two from drifting.
    """
    return f"""
    SELECT usage_ledger_started_at AS coverage_started_at,
           LEAST(
               {window_param},
               GREATEST(
                   1,
                   FLOOR(EXTRACT(EPOCH FROM (now() - usage_ledger_started_at)))::integer
               )
           ) AS observed_seconds
      FROM accounts WHERE id = {account_param}
"""


def _window(window_param: str) -> str:
    return f"occurred_at >= now() - ({window_param} * interval '1 second')"


def _sums(source: str = "") -> str:
    return ", ".join(
        f"COALESCE(SUM({source}{name}), 0)::bigint AS {name}" for name in _COUNTER_NAMES
    )


def _spenders(account_param: str, window_param: str, *, only_if: str = "TRUE") -> str:
    """CTEs ``spent``, what each node of the account used in the window, and ``above``, each
    of those nodes paired with every node its usage counts toward: itself and all above it.

    Upwards from the nodes that spent, so the cost follows the account's activity in the
    window and not the size of a tree. A creator is in its node's account by foreign key.
    Recursive ``UNION`` drops a repeated row, so a malformed legacy cycle ends.
    """
    creator = """
           SELECT CASE WHEN {row}.creator_session_id IS NULL THEN 'run' ELSE 'session' END AS kind,
                  COALESCE({row}.creator_session_id, {row}.creator_run_id) AS id
             FROM {table} {row} WHERE a.kind = '{kind}' AND {row}.id = a.id"""
    return f"""
spent AS MATERIALIZED (
    SELECT CASE WHEN session_id IS NULL THEN 'run' ELSE 'session' END AS kind,
           COALESCE(session_id, run_id) AS id, {_sums()}
      FROM inference_usage_ledger
     WHERE account_id = {account_param} AND {_window(window_param)} AND {only_if}
     GROUP BY 1, 2
),
above(spender_kind, spender_id, kind, id) AS (
    SELECT kind, id, kind, id FROM spent
    UNION
    SELECT a.spender_kind, a.spender_id, creator.*
      FROM above a
     CROSS JOIN LATERAL ({creator.format(table="sessions", row="s", kind="session")}
           UNION ALL {creator.format(table="wf_runs", row="w", kind="run")}
      ) creator
     WHERE creator.id IS NOT NULL
)"""


# Each node's own row has its lifetime counters, and ``descendant_usage`` those of all it
# created, which the database adds to with every charge (migration 0198). So lifetime totals
# never depend on how much history there is. The rolling window comes from the ledger: a
# node's own rows by node, and its descendants' through ``above``. That reads the account's
# whole window, so only if a node asked for has descendants.
_USAGE_SQL = f"""
WITH RECURSIVE
node AS (
    SELECT r.kind, r.id, own.*, d.node_id IS NOT NULL AS has_descendants,
           {", ".join(f"COALESCE(d.{name}, 0) AS below_{name}" for name in _COUNTER_NAMES)},
           COALESCE(d.tokens_complete, TRUE) AS below_tokens_complete
      FROM (SELECT DISTINCT * FROM unnest($1::text[], $2::text[])) r(kind, id)
     CROSS JOIN LATERAL (
           SELECT {_SESSION_COUNTERS}
             FROM sessions s
            WHERE r.kind = 'session' AND s.id = r.id AND s.account_id = $3
           UNION ALL
           SELECT {_RUN_COUNTERS}
             FROM wf_runs w
            WHERE r.kind = 'run' AND w.id = r.id AND w.account_id = $3
      ) own
      LEFT JOIN descendant_usage d ON d.node_id = r.id
),
{_spenders("$3", "$4", only_if="EXISTS (SELECT 1 FROM node WHERE has_descendants)")},
below AS (
    SELECT a.kind, a.id, {_sums("spent.")}
      FROM above a
      JOIN spent ON spent.kind = a.spender_kind AND spent.id = a.spender_id
     WHERE (a.kind, a.id) <> (a.spender_kind, a.spender_id)
     GROUP BY a.kind, a.id
),
coverage AS ({_coverage_cte("$3", "$4")})
SELECT node.kind AS root_kind, node.id AS root_id,
       {", ".join(f"node.{name} AS own_{name}" for name in _COUNTER_NAMES)},
       node.tokens_complete AS own_tokens_complete,
       {", ".join(f"node.{name} + node.below_{name} AS subtree_{name}" for name in _COUNTER_NAMES)},
       node.tokens_complete AND node.below_tokens_complete AS subtree_tokens_complete,
       {", ".join(f"own.{name} AS own_window_{name}" for name in _COUNTER_NAMES)},
       {", ".join(f"own.{name} + COALESCE(below.{name}, 0) AS subtree_window_{name}" for name in _COUNTER_NAMES)},
       coverage.coverage_started_at, coverage.observed_seconds
  FROM node
 CROSS JOIN LATERAL (
       SELECT {_sums()}
         FROM (SELECT * FROM inference_usage_ledger
                WHERE node.kind = 'session' AND session_id = node.id AND {_window("$4")}
               UNION ALL
               SELECT * FROM inference_usage_ledger
                WHERE node.kind = 'run' AND run_id = node.id AND {_window("$4")}) l
  ) own
  LEFT JOIN below ON below.kind = node.kind AND below.id = node.id
 CROSS JOIN coverage
"""


async def usage_for_nodes(
    conn: asyncpg.Connection[Any],
    roots: list[UsageNodeRef],
    *,
    account_id: str,
    window_seconds: int,
) -> dict[tuple[str, str], AttributedUsage]:
    """Return coherent own/subtree usage for many roots.

    Bounded client-side (asyncpg cancels the server query on expiry) — statement-scoped
    by construction, unlike a ``SET LOCAL`` inside a caller's transaction.
    """
    if not roots:
        return {}
    rows = await conn.fetch(
        _USAGE_SQL,
        [root.kind for root in roots],
        [root.id for root in roots],
        account_id,
        window_seconds,
        timeout=USAGE_STATEMENT_TIMEOUT_MS / 1000,
    )
    return {
        (str(row["root_kind"]), str(row["root_id"])): _attributed(
            row, window_seconds=window_seconds
        )
        for row in rows
    }


async def usage_for_node(
    conn: asyncpg.Connection[Any],
    root: UsageNodeRef,
    *,
    account_id: str,
    window_seconds: int,
) -> AttributedUsage | None:
    """Point form of :func:`usage_for_nodes`."""
    return (
        await usage_for_nodes(conn, [root], account_id=account_id, window_seconds=window_seconds)
    ).get((root.kind, root.id))


_SESSION_STATUS_SQL = """
CASE WHEN s.archived_at IS NOT NULL THEN 'archived'
     WHEN s.last_error_seq > 0 AND s.last_error_seq > s.last_user_seq THEN 'errored'
     WHEN (s.last_stimulus_seq > s.last_reacted_seq OR s.open_tool_call_count > 0)
          THEN 'active'
     ELSE 'idle' END
"""


def _ranked_consumers_sql(metric: UsageMetric) -> str:
    value = {
        "cost_microusd": "cost_microusd",
        "total_tokens": "input_tokens + spent.output_tokens",
    }[metric]
    return f"""
WITH RECURSIVE
{_spenders("$1", "$2")},
root AS (
    SELECT 'session' AS kind, s.id, COALESCE(s.title, s.agent_id, s.id) AS label,
           {_SESSION_STATUS_SQL} AS status, s.created_at, s.archived_at
      FROM sessions s
     WHERE s.account_id = $1 AND s.creator_session_id IS NULL AND s.creator_run_id IS NULL
    UNION ALL
    SELECT 'run', w.id, COALESCE(w.workflow_id, 'inline workflow ' || w.id),
           w.status, w.created_at, w.archived_at
      FROM wf_runs w
     WHERE w.account_id = $1 AND w.creator_session_id IS NULL AND w.creator_run_id IS NULL
),
rated AS (
    SELECT root.*, COALESCE(used.amount, 0)::bigint AS window_metric
      FROM root
      LEFT JOIN (
           SELECT a.kind, a.id, SUM(spent.{value}) AS amount
             FROM above a
             JOIN spent ON spent.kind = a.spender_kind AND spent.id = a.spender_id
            GROUP BY a.kind, a.id
      ) used USING (kind, id)
)
SELECT ranked.*, coverage.coverage_started_at, coverage.observed_seconds,
       totals.rooted::bigint AS pool_window_metric, totals.rooted = totals.spent AS graph_complete
  FROM (SELECT (SELECT COALESCE(SUM(window_metric), 0) FROM rated) AS rooted,
               (SELECT COALESCE(SUM(spent.{value}), 0) FROM spent) AS spent) totals
 CROSS JOIN ({_coverage_cte("$1", "$2")}) coverage
  LEFT JOIN LATERAL (
       SELECT * FROM rated ORDER BY window_metric DESC, created_at DESC, id DESC LIMIT $3
  ) ranked ON TRUE
 ORDER BY ranked.window_metric DESC, ranked.created_at DESC, ranked.id DESC
"""


async def ranked_consumers(
    conn: asyncpg.Connection[Any],
    *,
    account_id: str,
    window_seconds: int,
    metric: UsageMetric,
    limit: int,
) -> tuple[datetime, float, list[UsageConsumer]]:
    """Rank additive root consumers by rolling subtree rate.

    Two statements, so the caller's transaction is what makes the view coherent."""
    rows = await conn.fetch(_ranked_consumers_sql(metric), account_id, window_seconds, limit)
    if not rows[0]["graph_complete"]:
        raise AiosError(
            "usage creation graph contains a rootless component",
            detail={"account_id": account_id},
        )
    ranked = [row for row in rows if row["id"] is not None]
    usage = await usage_for_nodes(
        conn,
        [UsageNodeRef(kind=row["kind"], id=row["id"]) for row in ranked],
        account_id=account_id,
        window_seconds=window_seconds,
    )
    pool_window = int(rows[0]["pool_window_metric"])
    return (
        rows[0]["coverage_started_at"],
        pool_window * 3600 / max(1, int(rows[0]["observed_seconds"])),
        [
            UsageConsumer(
                rank=rank,
                kind=row["kind"],
                id=row["id"],
                label=row["label"],
                status=row["status"],
                created_at=row["created_at"],
                archived_at=row["archived_at"],
                share=int(row["window_metric"]) / pool_window if pool_window else 0.0,
                usage=usage[(row["kind"], row["id"])],
            )
            for rank, row in enumerate(ranked, start=1)
        ],
    )
