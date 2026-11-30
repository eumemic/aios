"""Database queries for the workflows durable runtime (Block 1).

The workflows subsystem module of the ``aios.db.queries`` package. (The legacy
monolith lives in ``queries/__init__.py`` for now; subsystems are being carved
out into their own modules incrementally — workflows is the first.) Raw SQL
against asyncpg, same conventions as the rest of the package.

The load-bearing function is :func:`append_run_event` — the **single writer** to
``wf_run_events`` (always called under the procrastinate ``lock=run_id`` of a
``run_workflow_step``). It allocates a **gapless** seq and is idempotent on
``(run_id, call_key, type)``: it inserts *first* (computing ``seq =
last_event_seq + 1`` in the same statement) and bumps ``last_event_seq`` **only
when a row is actually inserted** — so an idempotent conflict (the memo dedup) or
a terminal/archived run consumes no seq and leaves no gap.
"""

from __future__ import annotations

import json
from typing import Any, NamedTuple

import asyncpg

from aios.actors import actor_columns, actor_from_row
from aios.db.queries import (
    _archive_scoped,
    _get_scoped,
    _get_versioned,
    _list_scoped,
    _list_versioned,
)
from aios.db.queries import accounting as accounting_queries
from aios.errors import ConflictError, NotFoundError
from aios.ids import WORKFLOW, WORKFLOW_EVENT, WORKFLOW_RUN, make_id
from aios.logging import get_logger
from aios.models.accounting import UsageNodeRef
from aios.models.agents import (
    HttpServerSpec,
    McpServerSpec,
    SshServerSpec,
    ToolSpec,
    load_tool_specs,
)
from aios.models.sessions import Err, Ok, Outcome
from aios.models.workflows import (
    TERMINAL_RUN_STATUSES,
    AsAgent,
    RequestRef,
    RunReader,
    WfRun,
    WfRunEvent,
    WfRunEventType,
    WfRunSignal,
    WfRunSignalKind,
    WfRunStatus,
    Workflow,
    WorkflowVersion,
)
from aios.retirements.epoch import TOOLS_VOCAB_EPOCH

log = get_logger(__name__)

# A reserved ``call_key`` for the run-cancel side-marker. Real call_keys are
# call-site hashes, so this sentinel never collides; the ``(run_id, call_key)`` PK
# makes it one cancel signal per run — i.e. cancellation is idempotent. The next
# ``run_workflow_step`` harvests it (under the lock) and finalizes ``cancelled``.
CANCEL_SIGNAL_CALL_KEY = "__cancel__"


def _row_to_workflow(row: asyncpg.Record) -> Workflow:
    return Workflow(
        id=row["id"],
        account_id=row["account_id"],
        name=row["name"],
        version=row["version"],
        script=row["script"],
        input_schema=row["input_schema"],
        output_schema=row["output_schema"],
        output_model=row["output_model"],
        description=row["description"],
        tools=load_tool_specs(row["tools"]),
        mcp_servers=[McpServerSpec.model_validate_persisted(s) for s in row["mcp_servers"]],
        http_servers=[HttpServerSpec.model_validate(s) for s in row["http_servers"]],
        ssh_servers=[SshServerSpec.model_validate(s) for s in row["ssh_servers"]],
        created_by=actor_from_row(row),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        archived_at=row["archived_at"],
    )


def _row_to_workflow_version(row: asyncpg.Record) -> WorkflowVersion:
    return WorkflowVersion(
        workflow_id=row["workflow_id"],
        version=row["version"],
        name=row["name"],
        script=row["script"],
        input_schema=row["input_schema"],
        output_schema=row["output_schema"],
        output_model=row["output_model"],
        description=row["description"],
        tools=load_tool_specs(row["tools"]),
        mcp_servers=[McpServerSpec.model_validate_persisted(s) for s in row["mcp_servers"]],
        http_servers=[HttpServerSpec.model_validate(s) for s in row["http_servers"]],
        ssh_servers=[SshServerSpec.model_validate(s) for s in row["ssh_servers"]],
        created_at=row["created_at"],
    )


def _row_to_wf_run(row: asyncpg.Record) -> WfRun:
    return WfRun(
        id=row["id"],
        workflow_id=row["workflow_id"],
        account_id=row["account_id"],
        environment_id=row["environment_id"],
        workspace=row.get("workspace_mode", "fresh"),
        workspace_path=row.get("workspace_path"),
        parent_run_id=row["parent_run_id"],
        launcher_session_id=row["launcher_session_id"],
        principal=row["principal"],
        as_agent=(
            AsAgent(agent_id=row["as_agent_id"], version=row["as_agent_version"])
            if row.get("as_agent_id") is not None
            else None
        ),
        request_ref=(
            RequestRef(session_id=row["request_ref_session_id"], request_id=row["request_ref_id"])
            if row.get("request_ref_id") is not None
            else None
        ),
        visibility=row["visibility"],
        depth=row["depth"],
        request_id=row.get("request_id"),
        caller=row.get("caller"),
        request_output_schema=row.get("request_output_schema"),
        script=row["script"],
        script_sha=row["script_sha"],
        source_version=row.get("source_version"),
        host_semantics_epoch=row["host_semantics_epoch"],
        tools=load_tool_specs(row["tools"]),
        mcp_servers=[McpServerSpec.model_validate_persisted(s) for s in row["mcp_servers"]],
        http_servers=[HttpServerSpec.model_validate(s) for s in row["http_servers"]],
        ssh_servers=[SshServerSpec.model_validate(s) for s in row["ssh_servers"]],
        status=row["status"],
        input=row["input"],
        output=row["output"],
        budget_usd=(
            row["budget_total_microusd"] / 1_000_000
            if row.get("budget_total_microusd") is not None
            else None
        ),
        budget_run_id=row.get("budget_run_id"),
        default_child_model=row.get("default_child_model"),
        call_llm_cost_microusd=row.get("call_llm_cost_microusd", 0) or 0,
        call_llm_tokens_complete=bool(row.get("call_llm_tokens_complete", True)),
        last_event_seq=row["last_event_seq"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        archived_at=row["archived_at"],
        terminal_summary=row.get("terminal_summary"),
        journal_pruned_at=row.get("journal_pruned_at"),
        usage_parent=(
            UsageNodeRef(kind="session", id=row["creator_session_id"])
            if row.get("creator_session_id") is not None
            else (
                UsageNodeRef(kind="run", id=row["creator_run_id"])
                if row.get("creator_run_id") is not None
                else None
            )
        ),
    )


def _row_to_wf_run_event(row: asyncpg.Record) -> WfRunEvent:
    return WfRunEvent(
        id=row["id"],
        run_id=row["run_id"],
        seq=row["seq"],
        type=row["type"],
        call_key=row["call_key"],
        payload=row["payload"],
        created_at=row["created_at"],
    )


def _row_to_wf_run_signal(row: asyncpg.Record) -> WfRunSignal:
    return WfRunSignal(
        run_id=row["run_id"],
        call_key=row["call_key"],
        kind=row["kind"],
        result=row["result"],
        delivered_at=row["delivered_at"],
    )


# ─── workflows (definitions) ─────────────────────────────────────────────────


async def insert_workflow(
    conn: asyncpg.Connection[Any],
    *,
    account_id: str,
    name: str,
    script: str,
    input_schema: dict[str, Any] | None = None,
    output_schema: dict[str, Any] | None = None,
    output_model: str | None = None,
    description: str | None = None,
    tools: list[ToolSpec] | None = None,
    mcp_servers: list[McpServerSpec] | None = None,
    http_servers: list[HttpServerSpec] | None = None,
    ssh_servers: list[SshServerSpec] | None = None,
) -> Workflow:
    """Insert a workflow definition at version 1 **and** snapshot it into
    ``workflow_versions(v1)`` in the same transaction. Raises ``ConflictError``
    on a duplicate ``(account_id, name)``.

    Copy-on-write (mirror of ``insert_agent``): the two writes are wrapped in a
    single ``conn.transaction()`` so a fresh workflow can never exist without its
    matching v1 history row. The version snapshot is driven off the ``workflows``
    write's ``RETURNING *`` row, so the two rows cannot disagree."""
    new_id = make_id(WORKFLOW)
    try:
        async with conn.transaction():
            row = await conn.fetchrow(
                """
                INSERT INTO workflows
                    (id, account_id, name, version, script, input_schema, output_schema,
                     output_model, description, tools, mcp_servers, http_servers,
                     tools_vocab_epoch, created_by_type, created_by_ref, ssh_servers)
                VALUES ($1, $2, $3, 1, $4, $5::jsonb, $6::jsonb, $7, $8,
                        $9::jsonb, $10::jsonb, $11::jsonb, $12, $13, $14, $15::jsonb)
                RETURNING *
                """,
                new_id,
                account_id,
                name,
                script,
                json.dumps(input_schema) if input_schema is not None else None,
                json.dumps(output_schema) if output_schema is not None else None,
                output_model,
                description,
                json.dumps([t.model_dump() for t in (tools or [])]),
                json.dumps([s.model_dump() for s in (mcp_servers or [])]),
                json.dumps([s.model_dump() for s in (http_servers or [])]),
                TOOLS_VOCAB_EPOCH,
                *actor_columns(),
                json.dumps([s.model_dump() for s in (ssh_servers or [])]),
            )
            assert row is not None
            await _insert_workflow_version(conn, row)
    except asyncpg.UniqueViolationError as exc:
        raise ConflictError(
            f"workflow {name!r} already exists",
            detail={"name": name},
        ) from exc
    return _row_to_workflow(row)


async def _insert_workflow_version(conn: asyncpg.Connection[Any], wf_row: asyncpg.Record) -> None:
    """Snapshot a ``workflows`` row into ``workflow_versions`` (copy-on-write).

    Driven off the ``workflows`` write's ``RETURNING *`` row so the version row
    cannot disagree with the head it snapshots. The jsonb columns are re-dumped
    from the (already-parsed) record values; ``input_schema``/``output_schema``
    pass through as ``None`` when absent. Called inside the caller's transaction
    (``insert_workflow`` / ``update_workflow``); a torn write — a bumped
    ``workflows.version`` with no version row — would leave the head FK-dead in
    later phases, so the two writes must commit or roll back together."""
    input_schema = wf_row["input_schema"]
    output_schema = wf_row["output_schema"]
    await conn.execute(
        """
        INSERT INTO workflow_versions (
            workflow_id, account_id, version, name, script,
            input_schema, output_schema, output_model, description, tools, mcp_servers,
            http_servers, tools_vocab_epoch, ssh_servers
        )
        VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7::jsonb, $8, $9, $10::jsonb, $11::jsonb,
                $12::jsonb, $13, $14::jsonb)
        """,
        wf_row["id"],
        wf_row["account_id"],
        wf_row["version"],
        wf_row["name"],
        wf_row["script"],
        json.dumps(input_schema) if input_schema is not None else None,
        json.dumps(output_schema) if output_schema is not None else None,
        wf_row["output_model"],
        wf_row["description"],
        json.dumps(wf_row["tools"]),
        json.dumps(wf_row["mcp_servers"]),
        json.dumps(wf_row["http_servers"]),
        # Mirror the head's stamp: the version snapshots the same canonical
        # ``tools`` blob written in this transaction, so it is born current too.
        wf_row["tools_vocab_epoch"],
        json.dumps(wf_row["ssh_servers"]),
    )


async def update_workflow(
    conn: asyncpg.Connection[Any],
    workflow_id: str,
    *,
    account_id: str,
    expected_version: int,
    name: str | None = None,
    script: str | None = None,
    input_schema: dict[str, Any] | None = None,
    output_schema: dict[str, Any] | None = None,
    output_model: str | None = None,
    description: str | None = None,
    tools: list[ToolSpec] | None = None,
    mcp_servers: list[McpServerSpec] | None = None,
    http_servers: list[HttpServerSpec] | None = None,
    ssh_servers: list[SshServerSpec] | None = None,
) -> Workflow:
    """Update a workflow in place, bumping ``version`` (the ``update_agent`` shape,
    minus the version-snapshot — runs pin script + surface onto themselves at launch).

    Requires ``expected_version`` to match the current version (optimistic
    concurrency). Omitted fields are preserved. If nothing changed, the current row
    is returned without a bump (no-op). The version match is enforced by the
    UPDATE's ``AND version = $expected`` — the authoritative serialization point;
    exactly one of two racing writers matches, the other gets a clean 409.
    """
    current = await get_workflow(conn, workflow_id, account_id=account_id)
    if current.archived_at is not None:
        raise ConflictError(f"workflow {workflow_id} is archived", detail={"id": workflow_id})
    if expected_version != current.version:
        # Validate the token up front so the contract is uniform — without this, the
        # write-free no-op path below would return 200 for a stale token + identical
        # values. This is *in addition to* the UPDATE's ``WHERE version`` (which stays
        # the authoritative write-time serializer), not instead of it — the pre-check
        # alone would be racy for the write path (the update_agent lesson).
        raise ConflictError(
            f"version mismatch: expected {expected_version}, current is {current.version}",
            detail={
                "expected": expected_version,
                "current": current.version,
                "id": workflow_id,
            },
        )

    # Resolve final values (omitted = preserve current).
    new_name = name if name is not None else current.name
    new_script = script if script is not None else current.script
    new_input_schema = input_schema if input_schema is not None else current.input_schema
    new_output_schema = output_schema if output_schema is not None else current.output_schema
    new_output_model = output_model if output_model is not None else current.output_model
    new_desc = description if description is not None else current.description
    new_tools = tools if tools is not None else current.tools
    new_mcp = mcp_servers if mcp_servers is not None else current.mcp_servers
    new_http = http_servers if http_servers is not None else current.http_servers
    new_ssh = ssh_servers if ssh_servers is not None else current.ssh_servers

    if (
        new_name == current.name
        and new_script == current.script
        and new_input_schema == current.input_schema
        and new_output_schema == current.output_schema
        and new_output_model == current.output_model
        and new_desc == current.description
        and new_tools == current.tools
        and new_mcp == current.mcp_servers
        and new_http == current.http_servers
        and new_ssh == current.ssh_servers
    ):
        return current

    # Copy-on-write: the version bump and the matching ``workflow_versions``
    # INSERT are wrapped in ONE ``conn.transaction()`` (the table ran autocommit
    # before this — unlike ``insert_agent``, already transaction-wrapped). A torn
    # write (bumped ``workflows.version`` with no version row) is corruption that
    # would leave the head FK-dead in later phases, so the two writes commit or
    # roll back together. The snapshot is driven off the UPDATE's ``RETURNING *``
    # row so the two rows cannot disagree.
    try:
        async with conn.transaction():
            row = await conn.fetchrow(
                """
                UPDATE workflows
                   SET version = workflows.version + 1, name = $3, script = $4,
                       input_schema = $5::jsonb, output_schema = $6::jsonb, description = $7,
                       tools = $8::jsonb, mcp_servers = $9::jsonb, http_servers = $10::jsonb,
                       ssh_servers = $14::jsonb,
                       tools_vocab_epoch = $12, output_model = $13, updated_at = now()
                 WHERE id = $1 AND account_id = $2 AND archived_at IS NULL AND version = $11
                RETURNING *
                """,
                workflow_id,
                account_id,
                new_name,
                new_script,
                json.dumps(new_input_schema) if new_input_schema is not None else None,
                json.dumps(new_output_schema) if new_output_schema is not None else None,
                new_desc,
                json.dumps([t.model_dump() for t in new_tools]),
                json.dumps([s.model_dump() for s in new_mcp]),
                json.dumps([s.model_dump() for s in new_http]),
                expected_version,
                # The new ``tools`` blob is written from canonical model objects,
                # so the bumped head is current — re-stamp it (and the version
                # snapshot it drives) to the current epoch.
                TOOLS_VOCAB_EPOCH,
                new_output_model,
                json.dumps([s.model_dump() for s in new_ssh]),
            )
            if row is None:
                # No row matched (id, account_id, version): a stale/raced
                # ``expected_version``. The re-read makes the 409 message accurate
                # (and would 404 a vanished row, though workflows have no delete
                # path today). Raising rolls back the (empty) transaction.
                fresh = await get_workflow(conn, workflow_id, account_id=account_id)
                raise ConflictError(
                    f"version mismatch: expected {expected_version}, current is {fresh.version}",
                    detail={
                        "expected": expected_version,
                        "current": fresh.version,
                        "id": workflow_id,
                    },
                )
            await _insert_workflow_version(conn, row)
    except asyncpg.UniqueViolationError as exc:
        # A rename onto another live workflow's name (UNIQUE(account_id, name)).
        raise ConflictError(
            f"workflow {new_name!r} already exists",
            detail={"name": new_name},
        ) from exc
    return _row_to_workflow(row)


async def get_workflow(
    conn: asyncpg.Connection[Any], workflow_id: str, *, account_id: str
) -> Workflow:
    return await _get_scoped(
        conn,
        table="workflows",
        id_=workflow_id,
        account_id=account_id,
        row=_row_to_workflow,
        noun="workflow",
    )


async def list_workflows(
    conn: asyncpg.Connection[Any],
    *,
    account_id: str,
    limit: int = 50,
    after: str | None = None,
    name: str | None = None,
) -> list[Workflow]:
    return await _list_scoped(
        conn,
        table="workflows",
        account_id=account_id,
        row=_row_to_workflow,
        limit=limit,
        after=after,
        filters=[("name", name)],
    )


async def archive_workflow(
    conn: asyncpg.Connection[Any], workflow_id: str, *, account_id: str
) -> Workflow:
    row = await _archive_scoped(
        conn,
        table="workflows",
        id_=workflow_id,
        account_id=account_id,
        noun="workflow",
    )
    return _row_to_workflow(row)


async def unarchive_workflow(
    conn: asyncpg.Connection[Any], workflow_id: str, *, account_id: str
) -> Workflow:
    try:
        row = await conn.fetchrow(
            """
            UPDATE workflows
               SET archived_at = NULL, updated_at = now()
             WHERE id = $1 AND account_id = $2 AND archived_at IS NOT NULL
            RETURNING *
            """,
            workflow_id,
            account_id,
        )
    except asyncpg.UniqueViolationError as exc:
        current = await get_workflow(conn, workflow_id, account_id=account_id)
        raise ConflictError(
            f"workflow {current.name!r} already exists",
            detail={"name": current.name},
        ) from exc
    if row is None:
        raise NotFoundError(
            f"workflow {workflow_id} not found or not archived", detail={"id": workflow_id}
        )
    return _row_to_workflow(row)


# ─── workflow_versions (immutable definition history) ────────────────────────


async def get_workflow_version(
    conn: asyncpg.Connection[Any],
    workflow_id: str,
    version: int,
    *,
    account_id: str,
) -> WorkflowVersion:
    """Read one historical version snapshot. Archived-blind on the parent (the
    correct behavior for post-mortem audit of an archived workflow — matches the
    agent version reads)."""
    return await _get_versioned(
        conn,
        table="workflow_versions",
        parent_column="workflow_id",
        parent_id=workflow_id,
        version=version,
        account_id=account_id,
        row=_row_to_workflow_version,
        noun="workflow",
    )


async def list_workflow_versions(
    conn: asyncpg.Connection[Any],
    workflow_id: str,
    *,
    account_id: str,
    limit: int = 50,
    after: int | None = None,
) -> list[WorkflowVersion]:
    """List a workflow's versions in descending order (newest first). Archived-blind
    on the parent (post-mortem audit of an archived workflow — matches agents)."""
    return await _list_versioned(
        conn,
        table="workflow_versions",
        parent_column="workflow_id",
        parent_id=workflow_id,
        account_id=account_id,
        row=_row_to_workflow_version,
        limit=limit,
        after=after,
    )


# ─── wf_runs (execution instances) ───────────────────────────────────────────


async def get_wf_run(conn: asyncpg.Connection[Any], run_id: str, *, account_id: str) -> WfRun:
    """Account-scoped run read (the public surface). Raises ``NotFoundError`` on a
    miss — including a cross-tenant id, so it never leaks another account's run.
    (The unscoped :func:`get_run_for_step` is the internal/trusted variant.)"""
    return await _get_scoped(
        conn,
        table="wf_runs",
        id_=run_id,
        account_id=account_id,
        row=_row_to_wf_run,
        noun="workflow run",
    )


async def run_exists(conn: asyncpg.Connection[Any], run_id: str, *, account_id: str) -> bool:
    """Whether ``run_id`` names a run in ``account_id``, without reading the row."""
    return bool(
        await conn.fetchval(
            "SELECT EXISTS (SELECT 1 FROM wf_runs WHERE id = $1 AND account_id = $2)",
            run_id,
            account_id,
        )
    )


async def get_visible_run(
    conn: asyncpg.Connection[Any], run_id: str, *, account_id: str, reader: RunReader | None
) -> WfRun:
    """:func:`get_wf_run` as ``reader`` may see it (``None``: the operator API, which sees
    every run). A run the reader can't see 404s exactly like a missing or foreign one,
    so an agent can't probe another session's runs."""
    run = await get_wf_run(conn, run_id, account_id=account_id)
    if reader is not None and not reader.can_see(run):
        raise NotFoundError(f"workflow run {run_id} not found", detail={"id": run_id})
    return run


async def get_run_depth(conn: asyncpg.Connection[Any], run_id: str, *, account_id: str) -> int:
    """Read a run's DOWN-counting trusted invoke-depth (#1124), account-scoped.

    The remaining trusted-edge budget on ``run_id`` — what a sub-launch off this run
    may carry as ``depth - 1``. ACCOUNT-SCOPED: a foreign or missing parent raises
    ``NotFoundError`` (the same-account trust the deleted ``run_ancestor_depth`` CTE
    enforced per hop, now a single point read). The depth is immutable once written,
    so the read is race-free without locking.
    """
    depth: int | None = await conn.fetchval(
        "SELECT depth FROM wf_runs WHERE id = $1 AND account_id = $2",
        run_id,
        account_id,
    )
    if depth is None:
        raise NotFoundError(f"workflow run {run_id} not found", detail={"id": run_id})
    return depth


async def list_wf_runs(
    conn: asyncpg.Connection[Any],
    *,
    account_id: str,
    limit: int = 50,
    after: str | None = None,
    workflow_id: str | None = None,
    status: str | None = None,
    parent_run_id: str | None = None,
    launcher_session_id: str | None = None,
    reader: RunReader | None,
    include_archived: bool = False,
) -> list[WfRun]:
    """Keyset-paginated list of an account's runs, newest first: the unarchived ones,
    or every one with ``include_archived``.

    ``reader`` is an agent-side read: it keeps only the runs :meth:`RunReader.can_see`
    admits. ``None`` is the operator API, which lists every run. It has no default, so
    the unfiltered view is always asked for by name (#2513).

    ``parent_run_id`` scopes to a run's children — the runs a workflow's nested
    ``workflow()`` calls spawned, plus (#819) trigger-launched runs whose
    lineage parent it is (a run_completion fire threads the completing run's
    id; a timer fire on a workflow-child session threads that session's own
    parent run). The run-side analog of filtering sessions by
    ``parent_run_id`` for a run's ``agent()`` children.

    Ordering is explicitly ``created_at DESC, id DESC``. The id tiebreaker makes
    equal-timestamp pages stable, while the cursor remains the last run id: its
    timestamp is resolved server-side to form the composite keyset.

    When ``launcher_session_id`` is set, the launcher filter lists ALL of a
    session's runs including terminal ones, so it is NOT fully served by the
    ``wf_runs_launcher_active_idx`` partial index (which covers only ``status IN
    ('pending','running','suspended')``).
    """
    args: list[Any] = [account_id]
    where = ["account_id = $1"] if include_archived else ["archived_at IS NULL", "account_id = $1"]
    for column, value in (
        ("workflow_id", workflow_id),
        ("status", status),
        ("parent_run_id", parent_run_id),
        ("launcher_session_id", launcher_session_id),
    ):
        if value is not None:
            args.append(value)
            where.append(f"{column} = ${len(args)}")
    visible = "TRUE"
    if reader is not None:
        args.append(reader.session_id)
        visible = f"(visibility = 'account' OR launcher_session_id = ${len(args)})"
        where.append(visible)
    if after is not None:
        # The cursor resolves only among runs the reader can see, so an invisible run's
        # id can't be used to probe that it exists.
        args.append(after)
        where.append(
            f"(created_at, id) < (SELECT created_at, id FROM wf_runs "
            f"WHERE id = ${len(args)} AND account_id = $1 AND {visible})"
        )
    args.append(limit)
    rows = await conn.fetch(
        f"SELECT * FROM wf_runs WHERE {' AND '.join(where)} "
        f"ORDER BY created_at DESC, id DESC LIMIT ${len(args)}",
        *args,
    )
    return [_row_to_wf_run(row) for row in rows]


async def archive_run(conn: asyncpg.Connection[Any], run_id: str, *, account_id: str) -> WfRun:
    """Soft-archive a TERMINAL run: ``SET archived_at = now()`` scoped by
    id + account_id, dropping it from the default (``archived_at IS NULL``)
    ``list_wf_runs`` while keeping it fetchable by id and keeping its journal.

    Archival is **terminal-only** — the directive in :func:`count_active_runs`
    ("if one lands, it must refuse non-terminal runs, else an archived-but-running
    run would escape the count while still consuming real capacity"). A run whose
    status is not in ``TERMINAL_RUN_STATUSES`` raises ``ConflictError``; an already
    archived run is an idempotent ``ConflictError``; a missing/cross-tenant run is
    ``NotFoundError``. Terminal+archived is a FINAL state (no ``unarchive_run`` in
    this design) — it is the prune candidate #10 feeds on.

    Note this ``wf_runs.archived_at`` is distinct from the same-named column on
    child ``sessions``: a *run* is archived here as a terminal lifecycle state; a
    run's ``agent()`` *child sessions* carry their own ``archived_at``, surfaced via
    the ``include_archived`` list path (``db/queries/__init__.py``). Same column
    name, two unrelated concepts.
    """
    row = await conn.fetchrow(
        """
        UPDATE wf_runs
           SET archived_at = now(), updated_at = now()
         WHERE id = $1 AND account_id = $2 AND archived_at IS NULL
           AND status = ANY($3::text[])
        RETURNING *
        """,
        run_id,
        account_id,
        list(TERMINAL_RUN_STATUSES),
    )
    if row is not None:
        return _row_to_wf_run(row)
    # The UPDATE matched no row — disambiguate WHY for a precise error. Re-read the
    # run account-scoped (raises NotFoundError on a missing/cross-tenant id).
    run = await get_wf_run(conn, run_id, account_id=account_id)
    if run.archived_at is not None:
        raise ConflictError(f"workflow run {run_id} is already archived", detail={"id": run_id})
    raise ConflictError(
        f"workflow run {run_id} is not terminal (status {run.status!r}); "
        "only completed/errored/cancelled runs can be archived",
        detail={"id": run_id, "status": run.status},
    )


async def insert_wf_run(
    conn: asyncpg.Connection[Any],
    *,
    account_id: str,
    workflow_id: str | None,
    environment_id: str,
    script: str,
    script_sha: str,
    source_version: int | None = None,
    host_semantics_epoch: int,
    input: Any = None,
    run_id: str | None = None,
    parent_run_id: str | None = None,
    launcher_session_id: str | None = None,
    request_id: str | None = None,
    caller: dict[str, Any] | None = None,
    request_output_schema: dict[str, Any] | None = None,
    tools: list[ToolSpec] | None = None,
    mcp_servers: list[McpServerSpec] | None = None,
    http_servers: list[HttpServerSpec] | None = None,
    ssh_servers: list[SshServerSpec] | None = None,
    budget_usd: float | None = None,
    default_child_model: str | None = None,
    depth: int,
    workspace: str = "fresh",
    workspace_path: str | None = None,
    trigger_id: str | None = None,
    as_agent: AsAgent | None = None,
    request_ref: RequestRef | None = None,
    budget_run_id: str | None = None,
) -> WfRun:
    """Insert a fresh ``pending`` run that snapshots ``script`` (+ ``script_sha``) and the
    declared tool surface (``tools``/``mcp_servers``/``http_servers``) — pinned at launch.
    ``launcher_session_id`` records the agent session that launched it (NULL for an
    operator launch). The row's ``principal`` is stamped by the ``wf_runs`` insert trigger
    (0184) from the launcher and the parent run, so no caller passes it.

    ``workflow_id`` is the source definition the snapshot came from, or ``None`` for an
    INLINE run (T5, #1466) — a one-shot run launched from an inline script with NO
    ``workflows`` row. The FKs are MATCH SIMPLE: a NULL ``workflow_id`` exempts the row
    from both the ``workflows`` FK and the composite ``source_version`` FK (which an
    inline run also leaves NULL).

    ``depth`` is the DOWN-counting trusted invoke-depth budget (#1124) carried on the run:
    the remaining hops this run may spend on its OUTGOING trusted edges. The caller
    (``create_run``) computes it — full budget for an edgeless root, ``parent.depth - 1``
    for a nested launch — and refuses BEFORE calling here when the parent has none left,
    so no over-budget run row is ever written.

    ``run_id`` (#1129) pins the id to a deterministic value — the ``invoke_workflow``
    sub-run spawn's replay key. The insert is ``ON CONFLICT (id) DO NOTHING``, so a
    replay re-attaches the existing row (re-fetched here) instead of erroring; the
    default (``None``) mints a fresh ULID for which the conflict can never fire.

    ``trigger_id`` (#2446 d) records the trigger whose fire launched this run —
    the durable link :func:`count_active_runs` counts for the opt-in
    ``max_outstanding_runs`` cap. ``None`` for every non-trigger launch."""
    new_id = run_id if run_id is not None else make_id(WORKFLOW_RUN)
    creator_session_id: str | None = None
    creator_run_id: str | None = None
    caller_kind = caller.get("kind") if caller is not None else None
    caller_id = caller.get("id") if caller is not None else None
    if caller_kind == "session" and isinstance(caller_id, str):
        creator_session_id = caller_id
    elif caller_kind == "run" and isinstance(caller_id, str):
        creator_run_id = caller_id
    elif launcher_session_id is not None:
        # Detached launches have no request caller. Their owning/launching
        # session is the creator; parent_run_id remains execution lineage.
        creator_session_id = launcher_session_id
    elif parent_run_id is not None:
        creator_run_id = parent_run_id
    try:
        row = await conn.fetchrow(
            """
            INSERT INTO wf_runs
                (id, workflow_id, account_id, environment_id, parent_run_id,
                 launcher_session_id, request_id, caller, request_output_schema,
                 workspace_mode, workspace_path,
                 script, script_sha, source_version, host_semantics_epoch, status, input,
                 tools, mcp_servers, http_servers, budget_total_microusd, default_child_model,
                 depth, tools_vocab_epoch, creator_session_id, creator_run_id, ssh_servers,
                 trigger_id, as_agent_id, as_agent_version,
                 request_ref_session_id, request_ref_id, budget_run_id)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8::jsonb, $9::jsonb, $10, $11, $12, $13, $14, $15,
                    'pending', $16::jsonb,
                    $17::jsonb, $18::jsonb, $19::jsonb, $20, $21, $22, $23, $24, $25, $26::jsonb,
                    $27, $28, $29, $30, $31, $32)
            ON CONFLICT (id) DO NOTHING
            RETURNING *
            """,
            new_id,
            workflow_id,
            account_id,
            environment_id,
            parent_run_id,
            launcher_session_id,
            request_id,
            json.dumps(caller) if caller is not None else None,
            json.dumps(request_output_schema) if request_output_schema is not None else None,
            workspace,
            workspace_path,
            script,
            script_sha,
            source_version,
            host_semantics_epoch,
            json.dumps(input) if input is not None else None,
            json.dumps([t.model_dump() for t in (tools or [])]),
            json.dumps([s.model_dump() for s in (mcp_servers or [])]),
            json.dumps([s.model_dump() for s in (http_servers or [])]),
            round(budget_usd * 1_000_000) if budget_usd is not None else None,
            default_child_model,
            depth,
            TOOLS_VOCAB_EPOCH,
            creator_session_id,
            creator_run_id,
            json.dumps([s.model_dump() for s in (ssh_servers or [])]),
            trigger_id,
            as_agent.agent_id if as_agent is not None else None,
            as_agent.version if as_agent is not None else None,
            request_ref.session_id if request_ref is not None else None,
            request_ref.request_id if request_ref is not None else None,
            budget_run_id,
        )
    except asyncpg.ForeignKeyViolationError as exc:
        raise NotFoundError(
            "a referenced resource is gone: workflow, environment, parent run, or launcher session",
            detail={
                "workflow_id": workflow_id,
                "environment_id": environment_id,
                "parent_run_id": parent_run_id,
                "launcher_session_id": launcher_session_id,
            },
        ) from exc
    if row is None:
        # ON CONFLICT DO NOTHING fired — a concurrent replay already inserted this
        # deterministic id. Re-fetch the winning row and re-attach (#1129). Only
        # reachable on the ``run_id``-pinned path; a fresh ULID never conflicts.
        assert run_id is not None
        existing = await conn.fetchrow("SELECT * FROM wf_runs WHERE id = $1", run_id)
        assert existing is not None
        return _row_to_wf_run(existing)
    return _row_to_wf_run(row)


class RunChildrenUsage(NamedTuple):
    input_tokens: int
    output_tokens: int
    cache_read_input_tokens: int
    cache_creation_input_tokens: int
    cost_microusd: int


async def run_children_usage(
    conn: asyncpg.Connection[Any], run_id: str, *, account_id: str
) -> RunChildrenUsage:
    # TODO: this point-reads ``sessions.parent_run_id`` directly. The edge now
    # also carries it (``parent_run_id`` was subsumed into the ``request_opened``
    # edge in #1131); once a future contract migration retires the column, this
    # filter becomes a join through the ``request_opened`` lifecycle events
    # (``caller.kind='run' AND caller.id = $1``). #1123 leaves it untouched — the
    # dual-write keeps ``parent_run_id`` live for that future contract migration.
    row = await conn.fetchrow(
        """
        SELECT
            COALESCE(SUM(input_tokens), 0)::bigint AS input_tokens,
            COALESCE(SUM(output_tokens), 0)::bigint AS output_tokens,
            COALESCE(SUM(cache_read_input_tokens), 0)::bigint AS cache_read_input_tokens,
            COALESCE(SUM(cache_creation_input_tokens), 0)::bigint AS cache_creation_input_tokens,
            COALESCE(SUM(cost_microusd), 0)::bigint AS cost_microusd
          FROM sessions
         WHERE parent_run_id = $1 AND account_id = $2
        """,
        run_id,
        account_id,
    )
    assert row is not None
    return RunChildrenUsage(
        input_tokens=row["input_tokens"],
        output_tokens=row["output_tokens"],
        cache_read_input_tokens=row["cache_read_input_tokens"],
        cache_creation_input_tokens=row["cache_creation_input_tokens"],
        cost_microusd=row["cost_microusd"],
    )


# The run budget reads only the CUMULATIVE subtree cost off the shared rollup; the
# rollup also computes rolling-window counters, which this caller discards. Pin
# the smallest window so its per-node ledger probe scans ~nothing (#2446 b).
_BUDGET_ROLLUP_WINDOW_SECONDS = 1


async def runs_budget_spent_microusd(
    conn: asyncpg.Connection[Any], run_ids: list[str], *, account_id: str
) -> dict[str, int]:
    """Spend counted against each run's ``budget_usd`` (#2446 b): the run's full
    creation SUBTREE cost, from the shared ``accounting`` rollup
    (``subtree_cost_microusd``) -- the run's own ``call_llm`` meter, every child
    session, every grandchild (a child's own ``call_agent``), and every sub-run with
    its descendants. Before #2446 the budget summed direct children only
    (``run_children_usage``: ``sessions WHERE parent_run_id = run``) plus the run's
    ``call_llm`` meter, so spend one level down was invisible to it.

    Account-scoped like the rollup. A run absent from the result reads 0."""
    if not run_ids:
        return {}
    usage = await accounting_queries.usage_for_nodes(
        conn,
        [UsageNodeRef(kind="run", id=run_id) for run_id in run_ids],
        account_id=account_id,
        window_seconds=_BUDGET_ROLLUP_WINDOW_SECONDS,
    )
    return {
        run_id: (usage[("run", run_id)].subtree.cost_microusd if ("run", run_id) in usage else 0)
        for run_id in run_ids
    }


async def run_budget_spent_microusd(
    conn: asyncpg.Connection[Any], run_id: str, *, account_id: str
) -> int:
    """Point form of :func:`runs_budget_spent_microusd`."""
    return (await runs_budget_spent_microusd(conn, [run_id], account_id=account_id))[run_id]


async def get_run_budget_total_microusd(
    conn: asyncpg.Connection[Any], run_id: str, *, account_id: str
) -> int | None:
    """A run's ``budget_usd`` ceiling in micro-USD, or ``None`` when it has none or its
    row is gone: the ceiling a sub-run without a budget of its own inherits (#2476)."""
    total: int | None = await conn.fetchval(
        "SELECT budget_total_microusd FROM wf_runs WHERE id = $1 AND account_id = $2",
        run_id,
        account_id,
    )
    return total


async def get_run_call_llm_cost_microusd(
    conn: asyncpg.Connection[Any], run_id: str, *, account_id: str
) -> int:
    """Read the run's own ``call_llm`` inference-cost meter (#1633).

    The run-level ledger of raw inference spend charged by ``call_llm()`` — the
    spend that has no child-session row (``call_llm`` runs on the worker at the
    run's own inference site, not inside an ``agent()`` child). The over-budget
    gate adds this to ``run_children_usage`` before comparing against the run's
    ``budget_usd`` ceiling. Account-scoped like every run read; a missing/foreign
    run reads ``0`` (the column is ``NOT NULL DEFAULT 0``, so a present run never
    reads NULL).
    """
    row = await conn.fetchrow(
        "SELECT call_llm_cost_microusd FROM wf_runs WHERE id = $1 AND account_id = $2",
        run_id,
        account_id,
    )
    return int(row["call_llm_cost_microusd"]) if row is not None else 0


async def add_run_call_llm_cost_microusd(
    conn: asyncpg.Connection[Any],
    run_id: str,
    delta_microusd: int,
    *,
    account_id: str,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_read_input_tokens: int = 0,
    cache_creation_input_tokens: int = 0,
    model: str | None,
) -> None:
    """Charge one raw ``call_llm`` inference to its run-level meters.

    The cumulative columns and rolling-rate ledger are written atomically, in
    the same outer transaction as the result signal.  Cost-only callers remain
    source-compatible; the token kwargs complete the run's own usage vector.
    """
    deltas = (
        max(0, input_tokens),
        max(0, output_tokens),
        max(0, cache_read_input_tokens),
        max(0, cache_creation_input_tokens),
        max(0, delta_microusd),
    )
    if not any(deltas):
        return
    async with conn.transaction():
        charged_run_id = await conn.fetchval(
            "UPDATE wf_runs SET "
            "call_llm_input_tokens = call_llm_input_tokens + $2, "
            "call_llm_output_tokens = call_llm_output_tokens + $3, "
            "call_llm_cache_read_input_tokens = call_llm_cache_read_input_tokens + $4, "
            "call_llm_cache_creation_input_tokens = "
            "call_llm_cache_creation_input_tokens + $5, "
            "call_llm_cost_microusd = call_llm_cost_microusd + $6 "
            "WHERE id = $1 AND account_id = $7 RETURNING id",
            run_id,
            *deltas,
            account_id,
        )
        if charged_run_id is None:
            return
        await conn.execute(
            "INSERT INTO inference_usage_ledger "
            "(account_id, run_id, input_tokens, output_tokens, "
            " cache_read_input_tokens, cache_creation_input_tokens, cost_microusd, model) "
            "VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
            account_id,
            run_id,
            *deltas,
            model,
        )
        # Migration 0168's wf_runs trigger projects the cost delta into the
        # canonical account meter in this transaction. Keeping that projection
        # in the database also covers old workers during rolling cutover and
        # prevents an old/new application dual-write from charging twice.


async def runs_children_usage(
    conn: asyncpg.Connection[Any], run_ids: list[str], *, account_id: str
) -> dict[str, RunChildrenUsage]:
    """Batched :func:`run_children_usage` for the read path (#1324).

    Sums each run's direct child sessions' usage in ONE grouped query, so
    ``list_runs`` enriches a whole page without an N+1 fan-out of point reads.
    Account-scoped identically to :func:`run_children_usage` (a child session
    of another tenant never contributes). Per-run semantics are verbatim the
    single-run query: ``COALESCE(SUM(...), 0)`` — a run with no children
    *appears in the result* with an all-zero record (a real, observed zero),
    so the caller can distinguish "summed to zero spend" from "run absent".

    Keep the column list and the ``parent_run_id``/``account_id`` filter in
    lockstep with :func:`run_children_usage`; the same #1131 ``parent_run_id``
    point-read note applies.
    """
    if not run_ids:
        return {}
    rows = await conn.fetch(
        """
        SELECT
            parent_run_id AS run_id,
            COALESCE(SUM(input_tokens), 0)::bigint AS input_tokens,
            COALESCE(SUM(output_tokens), 0)::bigint AS output_tokens,
            COALESCE(SUM(cache_read_input_tokens), 0)::bigint AS cache_read_input_tokens,
            COALESCE(SUM(cache_creation_input_tokens), 0)::bigint AS cache_creation_input_tokens,
            COALESCE(SUM(cost_microusd), 0)::bigint AS cost_microusd
          FROM sessions
         WHERE parent_run_id = ANY($1::text[]) AND account_id = $2
         GROUP BY parent_run_id
        """,
        run_ids,
        account_id,
    )
    summed = {
        row["run_id"]: RunChildrenUsage(
            input_tokens=row["input_tokens"],
            output_tokens=row["output_tokens"],
            cache_read_input_tokens=row["cache_read_input_tokens"],
            cache_creation_input_tokens=row["cache_creation_input_tokens"],
            cost_microusd=row["cost_microusd"],
        )
        for row in rows
    }
    # A run with zero child sessions has no GROUP BY row; surface it as a real
    # all-zero record so every requested id is present in the result.
    zero = RunChildrenUsage(0, 0, 0, 0, 0)
    return {run_id: summed.get(run_id, zero) for run_id in run_ids}


async def unscoped_terminal_run_ids(conn: asyncpg.Connection[Any], run_ids: list[str]) -> set[str]:
    """Return the subset of ``run_ids`` whose ``status`` is TERMINAL (#1192).

    TERMINAL = ``status IN ('completed','errored','cancelled')`` (the exact
    members of ``models.workflows.TERMINAL_RUN_STATUSES``). This is the
    reap-set for the ``_runs/<wfr>`` per-run scratch reaper.

    ``_runs`` scratch is **NOT reconstructible** (unlike ``_session_repos``),
    so the reaper deletes ONLY on a *positively observed* terminal status. A
    run that is ``suspended`` (gate-paused, container idle-released) stays
    live in the DB and is absent here — its dir survives. A run id absent
    from the ``wf_runs`` table entirely is likewise absent here and is kept:
    we never delete non-reconstructible scratch on the mere *absence* of
    confirmation. Inverting that would be the data-loss bug PR #1193 shipped.

    Worker-side / unscoped: the reaper holds only the run ids it scraped off
    disk, across all accounts.
    """
    if not run_ids:
        return set()
    rows = await conn.fetch(
        """
        SELECT id FROM wf_runs
         WHERE id = ANY($1::text[])
           AND status IN ('completed','errored','cancelled')
        """,
        run_ids,
    )
    return {row["id"] for row in rows}


async def count_active_runs(
    conn: asyncpg.Connection[Any],
    *,
    account_id: str,
    launcher_session_id: str | None = None,
    trigger_id: str | None = None,
) -> int:
    """Count the account's OUTSTANDING (non-terminal, non-archived) runs — optionally
    only those launched by one session, or only those launched by one trigger's
    fires (the opt-in per-trigger ``max_outstanding_runs`` cap, #2446 d; at most
    one of the two filters). The fan-out cap reads.

    The status list is verbatim-identical to the ``wf_runs_launcher_active_idx``
    predicate (migration 0078) — keep them in sync so the planner uses the partial
    index — and is the exact complement of ``TERMINAL_RUN_STATUSES``.

    Cap invariant: ``archived_at IS NULL`` assumes archival is terminal-only.
    :func:`archive_run` enforces exactly that — it refuses non-terminal runs
    (``status = ANY(TERMINAL_RUN_STATUSES)`` in its UPDATE) — so an archived run is
    always already terminal and thus already absent from the ``status IN
    ('pending','running','suspended')`` count below. No archived-but-running run can
    escape the count while still consuming real capacity.
    """
    if launcher_session_id is not None and trigger_id is not None:
        raise ValueError("count_active_runs takes at most one of launcher_session_id/trigger_id")
    if trigger_id is not None:
        # Predicate matches ``wf_runs_trigger_active_idx`` (migration 0182).
        by_trigger: int = await conn.fetchval(
            """
            SELECT count(*) FROM wf_runs
             WHERE account_id = $1 AND trigger_id = $2 AND archived_at IS NULL
               AND status IN ('pending','running','suspended')
            """,
            account_id,
            trigger_id,
        )
        return by_trigger
    if launcher_session_id is None:
        count: int = await conn.fetchval(
            """
            SELECT count(*) FROM wf_runs
             WHERE account_id = $1 AND archived_at IS NULL
               AND status IN ('pending','running','suspended')
            """,
            account_id,
        )
        return count
    count = await conn.fetchval(
        """
        SELECT count(*) FROM wf_runs
         WHERE account_id = $1 AND launcher_session_id = $2 AND archived_at IS NULL
           AND status IN ('pending','running','suspended')
        """,
        account_id,
        launcher_session_id,
    )
    return count


async def acquire_account_wf_runs_lock(conn: asyncpg.Connection[Any], account_id: str) -> None:
    """Take the per-account, transaction-scoped advisory lock serializing the fan-out
    cap's COUNT+INSERT (released automatically at commit/rollback).

    One account-level lock guards BOTH caps (a launcher's runs are a subset of its
    account's), making them contractual against concurrent launches rather than
    best-effort. The key is ``hashtextextended('aios_wf_runs_cap:' || account_id, 0)``
    — a distinct namespace from the scheduled-tasks and worker-singleton locks, and
    the two cap locks are never co-held in one transaction (no deadlock cycle).
    """
    await conn.execute(
        "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
        f"aios_wf_runs_cap:{account_id}",
    )


async def set_run_vaults(
    conn: asyncpg.Connection[Any],
    run_id: str,
    vault_ids: list[str],
    *,
    account_id: str,
) -> None:
    """Bind vaults to a run, rank-ordered (first-match credential resolution).

    The run analog of :func:`set_session_vaults`, with a tighter ownership guard: each
    vault must exist **and belong to ``account_id``** — a foreign or unknown vault id
    raises ``NotFoundError``, so a run can never bind another account's vault. (The
    ``vault_id`` FK alone checks existence, not ownership — the same tenant-confusion the
    ``create_vault_credential`` lock guards against; we mirror that here rather than
    inherit the gap.) Duplicate ids are de-duplicated (a binding is a set). Called inside
    ``create_run``'s transaction, so its inner ``conn.transaction()`` is a savepoint.
    """
    deduped = list(dict.fromkeys(vault_ids))
    async with conn.transaction():
        await conn.execute(
            "DELETE FROM wf_run_vaults WHERE run_id = $1 AND account_id = $2",
            run_id,
            account_id,
        )
        if not deduped:
            return
        owned = {
            str(r["id"])
            for r in await conn.fetch(
                "SELECT id FROM vaults WHERE id = ANY($1) AND account_id = $2",
                deduped,
                account_id,
            )
        }
        missing = [v for v in deduped if v not in owned]
        if missing:
            raise NotFoundError(
                f"vault(s) not found in this account: {missing}",
                detail={"vault_ids": missing},
            )
        for rank, vault_id in enumerate(deduped):
            await conn.execute(
                "INSERT INTO wf_run_vaults (run_id, vault_id, rank, account_id) "
                "VALUES ($1, $2, $3, $4)",
                run_id,
                vault_id,
                rank,
                account_id,
            )


async def get_run_vault_ids(
    conn: asyncpg.Connection[Any], run_id: str, *, account_id: str
) -> list[str]:
    rows = await conn.fetch(
        "SELECT vault_id FROM wf_run_vaults WHERE run_id = $1 AND account_id = $2 ORDER BY rank",
        run_id,
        account_id,
    )
    return [str(r["vault_id"]) for r in rows]


async def get_run_for_step(conn: asyncpg.Connection[Any], run_id: str) -> WfRun | None:
    """Load a run by id (no account scoping — the step is internal/trusted).

    Returns ``None`` if the run no longer exists, so a stray wake is a no-op.
    """
    row = await conn.fetchrow("SELECT * FROM wf_runs WHERE id = $1", run_id)
    return _row_to_wf_run(row) if row is not None else None


async def set_run_status(
    conn: asyncpg.Connection[Any], run_id: str, status: WfRunStatus, *, account_id: str
) -> None:
    """Set a NON-terminal status transition. Never overwrites a terminal status:
    under procrastinate dual execution (a reaped stale worker resuming next to its
    replacement), a stale step's lease flip or park must not resurrect a run the
    replacement already completed. Terminal writes go through
    :func:`set_run_terminal`."""
    await conn.execute(
        "UPDATE wf_runs SET status = $3, updated_at = now() "
        "WHERE id = $1 AND account_id = $2 "
        "AND status NOT IN ('completed','errored','cancelled')",
        run_id,
        account_id,
        status,
    )


async def set_run_terminal(
    conn: asyncpg.Connection[Any],
    run_id: str,
    *,
    status: WfRunStatus,
    output: Any,
    account_id: str,
    terminal_summary: dict[str, Any] | None = None,
) -> None:
    """Flip a run to its terminal ``status`` and store ``output`` in one UPDATE.

    Called from ``_commit_terminal_and_dispatch`` inside the same txn as the
    ``run_completed`` append. ``output`` is the script's return value on
    success and ``None`` on error (the error detail lives in the
    ``run_completed`` payload).

    First-writer-wins (``status NOT IN`` terminal guard): under procrastinate
    dual execution the journal memo already makes exactly one ``run_completed``
    append win — without this guard the LOSER's flip would still overwrite the
    row last-writer-wins, letting ``wf_runs.status`` diverge from the journal
    bookend and from the run_completion fires the winner dispatched (#819: a
    statuses-filtered watcher's decision must agree with the final row).
    """
    await conn.execute(
        "UPDATE wf_runs SET status = $3, output = $4::jsonb, "
        "terminal_summary = COALESCE($5::jsonb, terminal_summary), updated_at = now() "
        "WHERE id = $1 AND account_id = $2 "
        "AND status NOT IN ('completed', 'errored', 'cancelled')",
        run_id,
        account_id,
        status,
        json.dumps(output) if output is not None else None,
        json.dumps(terminal_summary) if terminal_summary is not None else None,
    )


async def list_run_ids_needing_step(
    conn: asyncpg.Connection[Any],
    *,
    agent_deadline_seconds: float,
    # REQUIRED, deliberately not defaulted. A default of 0 made the ceiling
    # silently inert if a caller forgot to pass it: the reviewer deleted the
    # wiring line from sweep.py and ALL 200 TESTS STILL PASSED. Worse, deleting
    # that line also turns a red CI test green, so the cheapest-looking fix for
    # an unrelated failure is precisely the edit that disables the ceiling in
    # production. The type checker is a better sentinel than a default value.
    # (0 remains the correct *Settings* default -- inert on merge is right.)
    agent_cost_ceiling_microusd: int,
    tool_stale_seconds: float,
    call_llm_stale_seconds: float,
    bash_default_timeout_seconds: float,
    sandbox_provisioning_slack_seconds: float,
    max_bash_timeout_seconds: int,
) -> list[str]:
    """``id`` for every live run with something for a step to DO — the sweep
    predicate (#780). A parked run with nothing new is deliberately NOT matched
    (waking it costs a full memo reship + script replay), so each clause carries a
    recall obligation; the fail direction must always be "wake too much":

    - ``pending``/``running`` — seeded-but-never-stepped, and the step lease
      (every step flips ``running`` before its first journal write, so ANY
      mid-step crash — including the deliberate spawn-failed re-raise — lands
      here until the step's closing park/terminal write).
    - an unharvested signal (``gate_resume``/``tool_result``/``child_done``/
      ``cancel`` row with no matching ``call_result``) — every external resume
      and child completion commits one atomically with its payload, so a lost
      ``defer_run_wake`` is always visible here.
    - a stale inflight call: an ``agent`` past the wall-clock deadline (the step
      must force-resolve its timeout — this clause DRIVES that backstop), a
      ``tool`` past the re-dispatch horizon (its task crashed without a signal),
      or a ``call_llm`` past its re-dispatch horizon (#1706 — a worker-task-backed
      inference whose worker crashed mid-call leaves no signal and no external
      resume, so like ``tool`` it needs this backstop to re-wake and re-dispatch).
      A ``gate`` maps to NULL — resume-driven only, never stale (its recovery is
      the unharvested-signal clause). Operator
      archive/delete of a child BEFORE it answers now COMPLETES the open request
      EAGERLY (the service layer fails it ``child_gone`` and writes a ``child_done``
      signal atomically with the archive/delete, like every other completion), so
      it is recalled via the unharvested-signal clause above within a tick — not
      this deadline. The agent deadline remains only the backstop for a genuinely
      stuck or non-responding LIVE child.

    - an inflight ``agent`` child at/over ``agent_cost_ceiling_microusd`` (#2396).
      The spend analogue of the deadline clause above, and load-bearing for the
      same reason: the ceiling enforced in ``_resolve_agent_call`` can only fire on
      a step that actually runs, and a parent parked behind a burning child has no
      signal and no other traffic to produce one. 0 disables.

    - a PARKED run whose budget (its own ``budget_usd``, else its nearest budgeted
      ancestor's, #2476) is spent by that budget run's creation subtree,
      and which still has an open ``agent()`` call (#2446 c). The run-level analogue
      of the per-child clause above, and live for the same reason: the budget gate
      in the step only runs when a new ``agent()``/``call_llm`` opens, and a run
      parked behind a child whose own sub-agents burn the budget opens nothing. The
      woken step force-resolves the open ``agent()`` calls through the SAME #2440
      exit path (``bound='budget'``). Requiring an open ``agent()`` call is what
      makes this terminate: once they are resolved the run no longer matches, and
      a later ``agent()`` is refused by the gate instead of opening. This is a
      SECOND statement, not an OR-clause: the rollup is a recursive walk that must
      not run per row of the main predicate. Its candidate set is cheap and usually
      empty (a suspended run with a budget or a budgeted ancestor), and only
      candidates pay the batched rollup, once per distinct budget run.

    (No ``account_id``: ``defer_run_wake`` needs none and appends no journal span.)
    """
    rows = await conn.fetch(
        """
        SELECT r.id FROM wf_runs r
        WHERE r.archived_at IS NULL
          AND r.status IN ('pending','running','suspended')
          AND (
            r.status IN ('pending','running')
            OR EXISTS (
              SELECT 1 FROM wf_run_signals s
              WHERE s.run_id = r.id
                AND NOT EXISTS (
                  SELECT 1 FROM wf_run_events e
                  WHERE e.run_id = r.id AND e.call_key = s.call_key
                    AND e.type = 'call_result'))
            OR EXISTS (
              SELECT 1 FROM wf_run_events cs
              WHERE cs.run_id = r.id AND cs.type = 'call_started'
                AND cs.created_at < now() - make_interval(secs =>
                      CASE cs.payload->>'capability'
                        WHEN 'agent' THEN $1::float8
                        WHEN 'tool' THEN
                          CASE WHEN cs.payload->>'tool_name' = 'bash' THEN
                            GREATEST(
                              300.0,
                              COALESCE(
                                CASE
                                  WHEN jsonb_typeof(cs.payload->'resolved_timeout_seconds') = 'number'
                                   AND (cs.payload->>'resolved_timeout_seconds')::numeric > 0
                                  THEN LEAST(
                                    (cs.payload->>'resolved_timeout_seconds')::numeric,
                                    $6::numeric
                                  )::float8
                                END,
                                -- Compatibility for pre-pin call_started rows.
                                -- Those calls were opened before environment-aware
                                -- workflow bash existed: execution used the worker
                                -- global ceiling, optionally shortened by a valid
                                -- request. Do not project today's environment config
                                -- semantics backward onto their recovery horizon.
                                CASE
                                  WHEN jsonb_typeof(cs.payload->'input'->'timeout_seconds') = 'number'
                                   AND (cs.payload->'input'->>'timeout_seconds')::numeric > 0
                                  THEN LEAST(
                                    $4::numeric,
                                    GREATEST(
                                      1::numeric,
                                      trunc(LEAST(
                                        (cs.payload->'input'->>'timeout_seconds')::numeric,
                                        $6::numeric
                                      ))
                                    )
                                  )::float8
                                  ELSE $4::float8
                                END
                              ) + $5::float8
                            )
                          ELSE $2::float8 END
                        WHEN 'call_llm' THEN $3::float8
                      END)
                AND NOT EXISTS (
                  SELECT 1 FROM wf_run_events e
                  WHERE e.run_id = r.id AND e.call_key = cs.call_key
                    AND e.type = 'call_result'))
            -- An inflight agent() child that has reached its SPEND ceiling. Without
            -- this clause the ceiling in _resolve_agent_call is unreachable for the
            -- case it exists to catch: a parent parked behind a burning child has no
            -- signal and no other traffic, so nothing wakes it until the wall-clock
            -- deadline -- by which point the deadline resolves the call anyway and
            -- the ceiling has contributed nothing. A bound enforced on the harvest
            -- path is only as live as the predicate that wakes that path.
            -- $7 = 0 disables (the default), and the clause is then a cheap false.
            OR ($7::bigint > 0 AND EXISTS (
              SELECT 1 FROM wf_run_events cs
              JOIN sessions sess
                ON sess.id = cs.payload->>'child_session_id'
              WHERE cs.run_id = r.id AND cs.type = 'call_started'
                AND cs.payload->>'capability' = 'agent'
                AND sess.cost_microusd >= $7::bigint
                AND NOT EXISTS (
                  SELECT 1 FROM wf_run_events e
                  WHERE e.run_id = r.id AND e.call_key = cs.call_key
                    AND e.type = 'call_result')))
          )
        """,
        agent_deadline_seconds,
        tool_stale_seconds,
        call_llm_stale_seconds,
        bash_default_timeout_seconds,
        sandbox_provisioning_slack_seconds,
        max_bash_timeout_seconds,
        agent_cost_ceiling_microusd,
    )
    ids = [r["id"] for r in rows]
    matched = set(ids)
    # FAIL OPEN: the budget clause is an add-on to the fleet's central liveness
    # query. Whatever it raises (a candidate-fetch error, a broken connection, a
    # rollback that itself fails), the runs the main predicate matched are still
    # returned -- one bad rollup must never stop stepping for every run. Per-account
    # failures are already isolated inside; this catches the rest.
    try:
        over_budget = await list_parked_run_ids_over_budget(conn)
    except Exception as exc:
        log.warning(
            "wf_sweep.budget_clause_failed",
            error_type=type(exc).__name__,
            error=str(exc),
        )
        over_budget = []
    for run_id in over_budget:
        if run_id not in matched:
            ids.append(run_id)
    return ids


async def list_parked_run_ids_over_budget(conn: asyncpg.Connection[Any]) -> list[str]:
    """Suspended runs with an open ``agent()`` call whose budget is spent (#2446 c) --
    the budget clause of :func:`list_run_ids_needing_step`. A run's budget is its own
    ``budget_usd``, else its nearest budgeted ancestor's (``budget_run_id``, #2476),
    spent when that budget run's creation subtree has reached it. ``>=`` matches the
    step's gate and its harvest-side force-resolution, so a run woken here is always
    resolved.

    Fail-open PER ACCOUNT: each account's rollup runs in its own SAVEPOINT. If it
    raises (the rollup's 10s statement timeout, any DB error), the savepoint is
    rolled back -- so the outer transaction is usable again for the next account
    -- the failure is logged as ``wf_sweep.budget_rollup_failed`` with the account
    and exception type, and only that account's budget ids are skipped.
    """
    candidates = await conn.fetch(
        """
        SELECT r.id, r.account_id, b.id AS budget_run_id, b.budget_total_microusd
          FROM wf_runs r
          JOIN wf_runs b
            ON b.id = CASE WHEN r.budget_total_microusd IS NOT NULL
                           THEN r.id ELSE r.budget_run_id END
           AND b.account_id = r.account_id
        WHERE r.archived_at IS NULL
          AND r.status = 'suspended'
          AND (r.budget_total_microusd IS NOT NULL OR r.budget_run_id IS NOT NULL)
          AND b.budget_total_microusd IS NOT NULL
          AND EXISTS (
            SELECT 1 FROM wf_run_events cs
            WHERE cs.run_id = r.id AND cs.type = 'call_started'
              AND cs.payload->>'capability' = 'agent'
              AND NOT EXISTS (
                SELECT 1 FROM wf_run_events e
                WHERE e.run_id = r.id AND e.call_key = cs.call_key
                  AND e.type = 'call_result'))
        ORDER BY r.account_id, r.id
        """
    )
    by_account: dict[str, list[asyncpg.Record]] = {}
    for row in candidates:
        by_account.setdefault(row["account_id"], []).append(row)
    over: list[str] = []
    if not by_account:
        return over
    # JIT off for the batched rollup ONLY. Prod runs jit=on, jit_above_cost=100000.
    # The subtree statement's planner cost crosses that at ~10 roots (EXPLAIN on
    # PG 18 at 50k runs: 15k @1 root, 482k @10, 1.09M @100, 3.75M @500) because
    # PostgreSQL over-estimates the recursive walk. JIT then compiles ~70 functions
    # for ~55ms @10 roots and ~1s @100+, against 1-40ms of real execution. The
    # step's point read (1 root, ~15k) stays under the threshold and is untouched.
    # ``SET LOCAL`` dies with this transaction, so the pooled conn is not altered.
    async with conn.transaction():
        await conn.execute("SET LOCAL jit = off")
        for account_id, rows in by_account.items():
            try:
                async with conn.transaction():  # SAVEPOINT: a failure aborts only this
                    spent = await runs_budget_spent_microusd(
                        conn,
                        sorted({r["budget_run_id"] for r in rows}),
                        account_id=account_id,
                    )
            except Exception as exc:
                log.warning(
                    "wf_sweep.budget_rollup_failed",
                    account_id=account_id,
                    candidates=len(rows),
                    error_type=type(exc).__name__,
                    error=str(exc),
                )
                continue
            over.extend(
                r["id"] for r in rows if spent[r["budget_run_id"]] >= r["budget_total_microusd"]
            )
    return over


async def pin_call_started_timeout(
    conn: asyncpg.Connection[Any],
    *,
    run_id: str,
    call_key: str,
    resolved_timeout_seconds: int,
) -> None:
    """Pin the resolved bash timeout into a legacy (pre-pin) ``call_started`` row.

    A ``call_started`` row opened before environment-aware workflow bash pinned its
    ``resolved_timeout_seconds`` at open carries no pin, so the needs-step sweep's
    legacy branch (:func:`list_run_ids_needing_step`) derives its re-dispatch horizon
    from the worker-global ``bash_default_timeout_seconds`` — the ceiling the ORIGINAL
    exec occupied. The cold re-dispatch's re-drive exec (``run_sandbox._execute``)
    instead resolves the run's environment ceiling, which can far exceed the global
    default. Pinning the env-derived value into the row on first re-drive routes
    subsequent sweep ticks to the pinned branch, whose horizon tracks the same env
    ceiling the re-drive exec occupies — restoring the sweep invariant that the
    horizon MUST exceed the maximum wall-clock a live bash exec can occupy, so the
    sweep never re-drives a still-running exec (the cross-worker duplicate storm
    introduced when c85193b2 made the exec half environment-aware but left the sweep
    half global for legacy rows).

    Unconditional overwrite of the field: the caller calls this only for a row that
    has no valid pin in its payload (the cold re-dispatch short-circuits on an
    existing positive-int pin), so a re-pin on a repeated cold re-dispatch writes the
    same value. The caller passes the same value directly to
    ``launch_sandbox_task`` so the exec and the pin cannot diverge: a crashed pin
    write aborts before the exec starts and re-pins on the next sweep wake, and a
    committed pin survives a later step crash.
    """
    await conn.execute(
        """
        UPDATE wf_run_events
           SET payload = jsonb_set(
                payload,
                '{resolved_timeout_seconds}',
                to_jsonb($3::int)
           )
         WHERE run_id = $1 AND call_key = $2 AND type = 'call_started'
        """,
        run_id,
        call_key,
        resolved_timeout_seconds,
    )


async def signal_stale_suspended_runs(
    conn: asyncpg.Connection[Any], *, older_than_seconds: float
) -> list[str]:
    """Cancel-signal stale suspended runs whose awaited children can no longer answer.

    The journal's unresolved ``call_started`` events are the authoritative awaited
    roster, and the veto below **fails closed** over that whole roster: a run is
    eligible only when EVERY unresolved call is *provably* dead. Only two classes are
    provable, because only they have an authoritative out-of-journal servicer row to
    interrogate — an ``agent``'s session (dead when missing or archived) and an
    ``invoke_workflow``'s run (dead when missing, archived, or terminal). Every other
    capability — ``tool``, ``call_llm``, ``gate``, and any capability added after this
    was written — is worker-task-or-resume backed with no such row, so its liveness
    cannot be established here and it VETOES the reap.

    The ``ELSE FALSE`` in the liveness CASE is the load-bearing character: an
    unrecognised (or NULL) capability takes it, fails the ``IS NOT TRUE`` test, and
    parks the run. Adding a capability next month therefore makes this reaper strictly
    MORE conservative with no edit here — the failure direction is a parked run an
    operator can cancel by hand, never a cancel-signal fired into live work. A
    long-running ``tool`` exec is exactly the case that must never be reaped: it can
    legitimately occupy hours and its own re-dispatch backstop lives in
    ``list_run_ids_needing_step``, not here.

    An unharvested signal means the run has real work pending and belongs to the normal
    needs-step sweep, not the reaper. Cancellation is inserted through the same durable
    side table as the operator actuator, preserving the run step as journal single writer.
    ``ON CONFLICT`` makes concurrent/startup/periodic passes idempotent.
    """
    rows = await conn.fetch(
        """
        INSERT INTO wf_run_signals (run_id, call_key, kind, result)
        SELECT r.id, $2, 'cancel', $3::jsonb
          FROM wf_runs r
         WHERE r.status = 'suspended' AND r.archived_at IS NULL
           AND r.updated_at < now() - make_interval(secs => $1)
           AND EXISTS (
             SELECT 1 FROM wf_run_events awaited
              WHERE awaited.run_id = r.id AND awaited.type = 'call_started'
                AND awaited.payload->>'capability' IN ('agent', 'invoke_workflow')
                AND NOT EXISTS (
                  SELECT 1 FROM wf_run_events done
                   WHERE done.run_id = r.id AND done.call_key = awaited.call_key
                     AND done.type = 'call_result'))
           AND NOT EXISTS (
             SELECT 1 FROM wf_run_signals s
              WHERE s.run_id = r.id
                AND NOT EXISTS (
                  SELECT 1 FROM wf_run_events done
                   WHERE done.run_id = r.id AND done.call_key = s.call_key
                     AND done.type = 'call_result'))
           AND NOT EXISTS (
             SELECT 1 FROM wf_run_events started
              WHERE started.run_id = r.id AND started.type = 'call_started'
                AND NOT EXISTS (
                  SELECT 1 FROM wf_run_events done
                   WHERE done.run_id = r.id AND done.call_key = started.call_key
                     AND done.type = 'call_result')
                -- Fail closed: this arm asks "is this unresolved call PROVABLY DEAD?"
                -- and vetoes unless the answer is a definite TRUE. Only the two
                -- servicer-row-backed capabilities can answer; everything else --
                -- tool / call_llm / gate / any capability added later -- falls to
                -- ELSE FALSE and parks the run. `IS NOT TRUE` also absorbs a NULL
                -- (missing/!= JSON capability key) into the veto.
                AND (CASE started.payload->>'capability'
                  WHEN 'agent' THEN NOT EXISTS (
                    SELECT 1 FROM sessions child
                     WHERE child.id = started.payload->>'child_session_id'
                       AND child.account_id = r.account_id
                       AND child.archived_at IS NULL)
                  WHEN 'invoke_workflow' THEN NOT EXISTS (
                    SELECT 1 FROM wf_runs child
                     WHERE child.id = started.payload->>'child_run_id'
                       AND child.account_id = r.account_id
                       AND child.archived_at IS NULL
                       AND child.status NOT IN ('completed','errored','cancelled'))
                  ELSE FALSE
                END) IS NOT TRUE)
        ON CONFLICT (run_id, call_key) DO NOTHING
        RETURNING run_id
        """,
        older_than_seconds,
        CANCEL_SIGNAL_CALL_KEY,
        json.dumps({"kind": "stale_suspended_run"}),
    )
    return [row["run_id"] for row in rows]


# ─── wf_run_events (the journal — single writer, gapless, idempotent) ─────────


async def append_run_event(
    conn: asyncpg.Connection[Any],
    *,
    account_id: str,
    run_id: str,
    type: WfRunEventType,
    payload: dict[str, Any],
    call_key: str | None = None,
) -> WfRunEvent | None:
    """Append a journal event with a gapless seq.

    Returns the inserted event, or ``None`` when nothing was inserted — either
    the run is terminal/archived (the WHERE filters it) or an idempotent conflict
    on the memo key ``(run_id, call_key, type)``. In both cases no seq is
    consumed, so the sequence stays gapless. The insert + the ``last_event_seq``
    bump are atomic (own savepoint when the caller is already in a transaction —
    e.g. the ``run_completed`` + ``set_run_terminal`` unit).

    The memo (``UNIQUE NULLS NOT DISTINCT (run_id, call_key, type)``) dedups
    *every* event type uniformly — including the ``run_started``/``run_completed``
    bookends, whose ``call_key IS NULL`` (``NULLS NOT DISTINCT`` makes those NULLs
    collide instead of counting as distinct). So a replayed append is idempotent
    by construction; the status guard above is the orthogonal "no writes to a
    terminal/archived run" filter.
    """
    new_id = make_id(WORKFLOW_EVENT)
    async with conn.transaction():
        row = await conn.fetchrow(
            """
            INSERT INTO wf_run_events (id, run_id, seq, type, call_key, payload)
            SELECT $1, r.id, r.last_event_seq + 1, $4, $5, $6::jsonb
            FROM wf_runs r
            WHERE r.id = $2 AND r.account_id = $3 AND r.archived_at IS NULL
              AND r.status NOT IN ('completed', 'errored', 'cancelled')
            ON CONFLICT (run_id, call_key, type) DO NOTHING
            RETURNING *
            """,
            new_id,
            run_id,
            account_id,
            type,
            call_key,
            json.dumps(payload),
        )
        if row is None:
            return None
        await conn.execute(
            "UPDATE wf_runs SET last_event_seq = $2, updated_at = now() WHERE id = $1",
            run_id,
            row["seq"],
        )
    # NOTIFY *after* the insert/bump txn (never inside it — a subscriber must not
    # see a payload for an uncommitted row). pg_notify is transactional, so when an
    # outer txn wraps this call (``_complete_run``'s run_completed + set_terminal
    # unit), delivery is deferred to that commit; in the common autocommit path it
    # fires immediately on the already-committed row. ``pg_notify`` function form,
    # not literal NOTIFY: run-event ids are mixed-case prefixed-ULIDs (Postgres
    # case-folds unquoted identifiers). Mirrors session ``append_event``. The
    # ``/runs/{id}/stream`` backfill + seq-dedup recovers any missed tick.
    await conn.execute("SELECT pg_notify($1, $2)", f"wf_run_events_{run_id}", row["id"])
    return _row_to_wf_run_event(row)


async def list_run_events(conn: asyncpg.Connection[Any], run_id: str) -> list[WfRunEvent]:
    """Unscoped, unpaginated journal read — the internal harvest path
    (``run_workflow_step``). For the public surface use :func:`list_run_events_scoped`."""
    rows = await conn.fetch("SELECT * FROM wf_run_events WHERE run_id = $1 ORDER BY seq", run_id)
    return [_row_to_wf_run_event(r) for r in rows]


async def list_run_events_scoped(
    conn: asyncpg.Connection[Any],
    run_id: str,
    *,
    account_id: str,
    after_seq: int = 0,
    limit: int = 200,
) -> list[WfRunEvent]:
    """Account-scoped, forward-only (``seq > after_seq``) journal page.

    ``wf_run_events`` has no ``account_id`` column, so scope via a join to
    ``wf_runs`` — defense in depth even though the router pre-checks the run with
    :func:`get_wf_run`. Ascending seq, like the session events read path."""
    rows = await conn.fetch(
        "SELECT e.* FROM wf_run_events e JOIN wf_runs r ON r.id = e.run_id "
        "WHERE e.run_id = $1 AND r.account_id = $2 AND e.seq > $3 "
        "ORDER BY e.seq ASC LIMIT $4",
        run_id,
        account_id,
        after_seq,
        limit,
    )
    return [_row_to_wf_run_event(r) for r in rows]


async def get_run_completed_event(conn: asyncpg.Connection[Any], run_id: str) -> WfRunEvent | None:
    """The run's terminal ``run_completed`` event, or ``None`` if it hasn't completed.

    Its payload carries the authoritative ``{output, is_error, error}`` completion detail —
    in particular ``error.kind``, which ``wf_runs`` does not store (the row keeps only
    ``status`` + ``output``). Unscoped by account: every caller pre-checks the
    run with :func:`get_wf_run`. Exactly one ``run_completed`` bookend exists per run (the
    ``UNIQUE NULLS NOT DISTINCT (run_id, call_key, type)`` memo), so a bare fetch is exact."""
    row = await conn.fetchrow(
        "SELECT * FROM wf_run_events WHERE run_id = $1 AND type = 'run_completed'", run_id
    )
    return _row_to_wf_run_event(row) if row is not None else None


async def resolve_run_error(conn: asyncpg.Connection[Any], run_id: str) -> dict[str, Any] | None:
    """Return durable structured error detail for an errored run.

    Rows created before ``terminal_summary`` was introduced retain their terminal
    facts in the ``run_completed`` event, so keep that compatibility path until a
    summary has actually been projected.
    """
    summary = await conn.fetchval("SELECT terminal_summary FROM wf_runs WHERE id = $1", run_id)
    if summary is not None:
        summary_error: dict[str, Any] | None = summary.get("error")
        return summary_error
    completed = await get_run_completed_event(conn, run_id)
    if completed is None:
        return None
    error: dict[str, Any] | None = completed.payload.get("error")
    return error


async def derive_run_response(
    conn: asyncpg.Connection[Any], run_id: str, *, account_id: str
) -> Outcome | None:
    """A run-servicer's **terminal outcome** for its inbound request, or ``None`` if pending.

    The run-kind branch of the kind-agnostic resolver (the dual of the session-side
    :func:`aios.db.queries.sessions.derive_response`). A run is **singly-inbound** — its
    terminal state *is* the answer to its one request — so the outcome reads off the run's
    terminal record, not a per-request event:

    * **terminal** (``wf_runs.status``): ``cancelled`` → a clean ``cancelled`` outcome (a
      cancelled run writes no success, and its caller must learn ``cancelled``, never the
      ``child_gone`` a missing response would imply); ``completed``/``errored`` → the
      ``run_completed`` bookend payload's ``{output, is_error, error}``;
    * else **gone** (missing, or archived before completing — so it can never answer) →
      a Failed ``child_gone`` outcome;
    * else → ``None`` (alive and unanswered — still pending).

    Row status + the ``run_completed`` payload are read in one snapshot. This replaces the
    former separate ``request_response`` journal event (§3.6): the run's terminal record
    already carries the answer, so a second per-request event was redundant — and folding
    the read here is what makes a cancelled sub-run resolve as ``cancelled`` (the old event
    was gated off for cancellation, leaving the liveness arm to mislabel it ``child_gone``).
    """
    row = await conn.fetchrow(
        "SELECT r.status, r.output, r.terminal_summary, "
        "       (r.archived_at IS NOT NULL) AS archived, "
        "       CASE WHEN r.terminal_summary IS NULL THEN ("
        "           SELECT e.payload FROM wf_run_events e "
        "            WHERE e.run_id = r.id AND e.type = 'run_completed' "
        "            ORDER BY e.seq DESC LIMIT 1"
        "       ) END AS legacy_completed "
        "FROM wf_runs r WHERE r.id = $1 AND r.account_id = $2",
        run_id,
        account_id,
    )
    if row is None:
        return Err(error={"kind": "child_gone"})
    status = row["status"]
    if status == "cancelled":
        return Err(error={"kind": "cancelled"})
    if status in ("completed", "errored"):
        summary = row["terminal_summary"]
        completed = summary if summary is not None else row["legacy_completed"] or {}
        if completed.get("is_error"):
            return Err(error=completed["error"])
        # Output remains on the run row for projected summaries. Legacy events
        # carry it themselves, including rows whose run output was never copied.
        result = row["output"] if summary is not None else completed.get("output", row["output"])
        return Ok(result=result)
    if row["archived"]:
        return Err(error={"kind": "child_gone"})
    return None


async def find_open_gate_call_key(
    conn: asyncpg.Connection[Any], run_id: str, *, gate_nonce: str
) -> str | None:
    """Resolve a gate's capability ``nonce`` to the ``call_key`` of its OPEN gate.

    A gate is open when its ``call_started`` has no matching ``call_result`` yet; an
    already-resolved nonce (or one that never existed) returns ``None``. The earliest
    such gate wins (``ORDER BY seq``), though a nonce is unique per run in practice.

    Unscoped — the caller (:func:`aios.services.workflows.resume_gate_by_nonce`)
    account-checks the run via :func:`get_wf_run` first. Pushing the predicate into
    SQL (vs. materializing the whole journal and scanning in Python) keeps the cost a
    single indexed row instead of growing with journal length — the gate resolver,
    like the session ``lookup_tool_name_by_call_id`` it mirrors, lives in the query
    layer.
    """
    call_key: str | None = await conn.fetchval(
        """
        SELECT e.call_key
        FROM wf_run_events e
        WHERE e.run_id = $1
          AND e.type = 'call_started'
          AND e.payload->>'capability' = 'gate'
          AND e.payload->>'gate_nonce' = $2
          AND e.call_key IS NOT NULL
          AND NOT EXISTS (
              SELECT 1 FROM wf_run_events r
              WHERE r.run_id = e.run_id
                AND r.type = 'call_result'
                AND r.call_key = e.call_key
          )
        ORDER BY e.seq ASC
        LIMIT 1
        """,
        run_id,
        gate_nonce,
    )
    return call_key


# ─── wf_run_signals (external-resume side markers — idempotent) ───────────────


async def insert_run_signal(
    conn: asyncpg.Connection[Any],
    *,
    run_id: str,
    call_key: str,
    kind: WfRunSignalKind,
    result: Any = None,
) -> WfRunSignal:
    """Idempotently record a resume/completion signal for ``(run_id, call_key)``.

    A second delivery (double-click, at-least-once webhook) returns the existing
    row rather than erroring — the journal harvest is what makes it durable.
    """
    # A no-op ``DO UPDATE`` (vs. ``DO NOTHING``) makes the conflicting row
    # "matched" so ``RETURNING`` yields it in a single round-trip — the existing
    # row's ``kind``/``result`` are left untouched (first delivery wins).
    row = await conn.fetchrow(
        """
        INSERT INTO wf_run_signals (run_id, call_key, kind, result)
        VALUES ($1, $2, $3, $4::jsonb)
        ON CONFLICT (run_id, call_key)
            DO UPDATE SET delivered_at = wf_run_signals.delivered_at
        RETURNING *
        """,
        run_id,
        call_key,
        kind,
        json.dumps(result) if result is not None else None,
    )
    assert row is not None
    return _row_to_wf_run_signal(row)


async def list_run_signals(conn: asyncpg.Connection[Any], run_id: str) -> list[WfRunSignal]:
    rows = await conn.fetch("SELECT * FROM wf_run_signals WHERE run_id = $1", run_id)
    return [_row_to_wf_run_signal(r) for r in rows]


async def read_run_signal(
    conn: asyncpg.Connection[Any], run_id: str, call_key: str
) -> WfRunSignal | None:
    """A fresh point-read of one signal — used to disambiguate the harvest's stale snapshot.

    A fire-and-forget tool task commits its ``tool_result`` signal **before** it pops the
    in-flight registry, and it runs outside the run lock; so when a step's signal *snapshot*
    shows nothing yet the task is no longer in-flight, the signal may have just landed. This
    point-read tells "crashed" (None → re-dispatch) from "just finished" (resolve) without
    re-dispatching a tool that already ran.
    """
    row = await conn.fetchrow(
        "SELECT * FROM wf_run_signals WHERE run_id = $1 AND call_key = $2", run_id, call_key
    )
    return _row_to_wf_run_signal(row) if row is not None else None


# The creation subtree of a run (#2151's creator edges): every session and run it,
# or one of its descendants, created. Creator edges are single-parented and never
# self-referential, so the walk is a tree; the depth guard bounds a corrupt cycle.
_SUB_RUN_TREE_SQL = """
WITH RECURSIVE tree(kind, id, parent_kind, parent_id, depth) AS (
    SELECT 'run'::text, $1::text, NULL::text, NULL::text, 0
    UNION ALL
    SELECT child.kind, child.id, t.kind, t.id, t.depth + 1
      FROM tree t
      JOIN LATERAL (
           SELECT 'session'::text AS kind, s.id
             FROM sessions s
            WHERE s.account_id = $2
              AND ((t.kind = 'session' AND s.creator_session_id = t.id)
                OR (t.kind = 'run' AND s.creator_run_id = t.id))
           UNION ALL
           SELECT 'run'::text, w.id
             FROM wf_runs w
            WHERE w.account_id = $2
              AND ((t.kind = 'session' AND w.creator_session_id = t.id)
                OR (t.kind = 'run' AND w.creator_run_id = t.id))
      ) child ON TRUE
     WHERE t.depth < 64
)
SELECT kind, id, parent_kind, parent_id FROM tree WHERE depth > 0 LIMIT $3
"""


async def call_started_labels(
    conn: asyncpg.Connection[Any], run_ids: list[str], *, account_id: str
) -> dict[str, str]:
    """Child id → the ``label`` its parent's ``agent()``/``invoke_workflow()`` call gave
    it, read from the ``call_started`` events of ``run_ids``. A pruned journal has no
    labels. ``wf_run_events`` carries no ``account_id``, so the runs are scoped by join.
    """
    rows = await conn.fetch(
        "SELECT COALESCE(e.payload->>'child_session_id', e.payload->>'child_run_id') AS child, "
        "e.payload->>'label' AS label FROM wf_run_events e "
        "JOIN wf_runs r ON r.id = e.run_id AND r.account_id = $2 "
        "WHERE e.run_id = ANY($1) AND e.type = 'call_started' AND e.payload ? 'label'",
        run_ids,
        account_id,
    )
    return {r["child"]: r["label"] for r in rows if r["child"] is not None}


async def request_ref_minted(
    conn: asyncpg.Connection[Any],
    run_id: str,
    ref: dict[str, str],
    *,
    account_id: str,
    minting_tools: list[str],
) -> bool:
    """Whether ``ref`` is an item's ``request_ref`` in the result of one of the run's own
    ``tool()`` calls to a tool in ``minting_tools`` (#2475). Keyed on the call that
    produced the value, never its shape: a ref-shaped value in a gate resume or any other
    call's result doesn't count. Reads this run's journal only."""
    minted: bool = await conn.fetchval(
        """
        SELECT EXISTS (
            SELECT 1
              FROM wf_runs w
              JOIN wf_run_events s ON s.run_id = w.id AND s.type = 'call_started'
              JOIN wf_run_events r
                ON r.run_id = s.run_id AND r.call_key = s.call_key AND r.type = 'call_result'
             CROSS JOIN LATERAL jsonb_array_elements(
                 CASE WHEN jsonb_typeof(r.payload->'result'->'items') = 'array'
                      THEN r.payload->'result'->'items' ELSE '[]'::jsonb END
             ) AS item
             WHERE w.id = $1 AND w.account_id = $2
               AND s.payload->>'capability' = 'tool'
               AND s.payload->>'tool_name' = ANY($3)
               AND item->'request_ref' = $4::jsonb
        )
        """,
        run_id,
        account_id,
        minting_tools,
        json.dumps(ref),
    )
    return minted


def _iso(value: Any) -> str | None:
    return None if value is None else value.isoformat()


async def sub_run_facts(
    conn: asyncpg.Connection[Any], run_id: str, *, account_id: str, max_nodes: int
) -> dict[str, Any]:
    """Facts about every session and run ``run_id`` created, directly or through its
    descendants: what each was, how it ended, when, and what it spent per model.

    Metadata only, never inputs, outputs or journals. ``nodes`` is in spawn order and
    capped at ``max_nodes``; ``truncated`` says the subtree had more. Each node's
    ``label`` is the one its parent run's ``agent()``/``invoke_workflow()`` call gave it
    (absent once the parent's journal is pruned). A run's ``duration_ms`` comes from its
    terminal summary (``None`` until it ends). ``usage`` is the node's own inference
    charges, one entry per model; ``model`` is ``None`` for charges recorded before the
    ledger carried it. All reads share one snapshot.
    """
    async with conn.transaction(isolation="repeatable_read", readonly=True):
        rows = await conn.fetch(_SUB_RUN_TREE_SQL, run_id, account_id, max_nodes + 1)
        truncated = len(rows) > max_nodes
        rows = rows[:max_nodes]
        run_ids = [r["id"] for r in rows if r["kind"] == "run"]
        session_ids = [r["id"] for r in rows if r["kind"] == "session"]
        runs = {
            r["id"]: r
            for r in await conn.fetch(
                "SELECT id, workflow_id, source_version, as_agent_id, as_agent_version, status, "
                "terminal_summary, created_at "
                "FROM wf_runs WHERE account_id = $1 AND id = ANY($2)",
                account_id,
                run_ids,
            )
        }
        sessions = {
            r["id"]: r
            for r in await conn.fetch(
                "SELECT id, agent_id, agent_version, model, stop_reason, archived_at, "
                "created_at, updated_at FROM sessions WHERE account_id = $1 AND id = ANY($2)",
                account_id,
                session_ids,
            )
        }
        labels = await call_started_labels(conn, [run_id, *run_ids], account_id=account_id)
        usage: dict[str, list[dict[str, Any]]] = {}
        for r in await conn.fetch(
            "SELECT COALESCE(session_id, run_id) AS node, model, "
            "SUM(input_tokens)::bigint AS input_tokens, "
            "SUM(output_tokens)::bigint AS output_tokens, "
            "SUM(cache_read_input_tokens)::bigint AS cache_read_input_tokens, "
            "SUM(cache_creation_input_tokens)::bigint AS cache_creation_input_tokens, "
            "SUM(cost_microusd)::bigint AS cost_microusd "
            "FROM inference_usage_ledger "
            "WHERE account_id = $1 AND (session_id = ANY($2) OR run_id = ANY($3)) "
            "GROUP BY 1, 2 ORDER BY 1, 2",
            account_id,
            session_ids,
            run_ids,
        ):
            usage.setdefault(r["node"], []).append(
                {
                    "model": r["model"],
                    "input_tokens": r["input_tokens"],
                    "output_tokens": r["output_tokens"],
                    "cache_read_input_tokens": r["cache_read_input_tokens"],
                    "cache_creation_input_tokens": r["cache_creation_input_tokens"],
                    "cost_microusd": r["cost_microusd"],
                }
            )

    def spawned(r: asyncpg.Record) -> tuple[Any, str]:
        meta = runs[r["id"]] if r["kind"] == "run" else sessions[r["id"]]
        return meta["created_at"], r["id"]

    nodes: list[dict[str, Any]] = []
    for r in sorted(rows, key=spawned):
        node: dict[str, Any] = {
            "kind": r["kind"],
            "id": r["id"],
            "parent": {"kind": r["parent_kind"], "id": r["parent_id"]},
            "label": labels.get(r["id"]),
            "usage": usage.get(r["id"], []),
        }
        if r["kind"] == "run":
            run = runs[r["id"]]
            summary = run["terminal_summary"]
            node |= {
                "workflow_id": run["workflow_id"],
                "workflow_version": run["source_version"],
                "as_agent": (
                    {"agent_id": run["as_agent_id"], "version": run["as_agent_version"]}
                    if run["as_agent_id"] is not None
                    else None
                ),
                "status": run["status"],
                "started_at": _iso(run["created_at"]),
                "duration_ms": summary.get("duration_ms") if summary is not None else None,
            }
        else:
            session = sessions[r["id"]]
            stop_reason = session["stop_reason"]
            node |= {
                "agent_id": session["agent_id"],
                "agent_version": session["agent_version"],
                "model": session["model"],
                "stop_reason": stop_reason.get("type") if isinstance(stop_reason, dict) else None,
                "archived": session["archived_at"] is not None,
                "started_at": _iso(session["created_at"]),
                "last_active_at": _iso(session["updated_at"]),
            }
        nodes.append(node)
    return {"nodes": nodes, "truncated": truncated}


# Bound on the runs one attestation lookup scans (#2614): the newest N completed
# runs of the pinned (workflow_id, script_sha) inside the window.
ATTESTATION_RUN_SCAN_LIMIT = 200


async def list_attested_shas(
    conn: asyncpg.Connection[Any],
    *,
    account_id: str,
    workflow_id: str,
    script_sha: str,
    window_days: int,
    shas: list[str],
) -> set[str]:
    """The subset of ``shas`` attested by a recent completed run of the pinned gate.

    A run attests a sha when it is a **registered** run of ``workflow_id`` (inline
    runs carry ``workflow_id IS NULL`` and can never match), in ``account_id``,
    ``status = 'completed'``, its ``script_sha`` equals the operator pin (an edited
    workflow's runs carry a new sha and so never match), created within
    ``window_days``, and among the newest :data:`ATTESTATION_RUN_SCAN_LIMIT` such
    runs; and its ``output.attestations`` array holds an object whose ``sha256``
    equals the sha (case-insensitively). Malformed output contributes nothing.
    Served by ``wf_runs_workflow_idx (workflow_id, created_at DESC)``.
    """
    if not shas:
        return set()
    rows = await conn.fetch(
        """
        WITH runs AS (
            SELECT output FROM wf_runs
             WHERE account_id = $1
               AND workflow_id = $2
               AND script_sha = $3
               AND status = 'completed'
               AND created_at > now() - make_interval(days => $4)
             ORDER BY created_at DESC
             LIMIT $6
        )
        SELECT DISTINCT lower(a->>'sha256') AS sha
          FROM runs,
               jsonb_array_elements(
                   CASE WHEN jsonb_typeof(runs.output) = 'object'
                         AND jsonb_typeof(runs.output->'attestations') = 'array'
                        THEN runs.output->'attestations'
                        ELSE '[]'::jsonb END
               ) AS a
         WHERE jsonb_typeof(a) = 'object'
           AND jsonb_typeof(a->'sha256') = 'string'
           AND lower(a->>'sha256') = ANY($5::text[])
        """,
        account_id,
        workflow_id,
        script_sha,
        window_days,
        [s.lower() for s in shas],
        ATTESTATION_RUN_SCAN_LIMIT,
    )
    return {r["sha"] for r in rows}
