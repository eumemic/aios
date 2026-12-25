"""The search_events tool — read-only SQL access to the session event log.

Gives agents the ability to search their own conversation history via SQL
queries against the ``events_search`` view. The view is scoped per-session
using ``SET LOCAL app.session_id``, so the agent can only see its own events.

Safety:
- Only SELECT queries are accepted (validated before execution).
- Queries run inside a READ ONLY transaction.
- A statement_timeout (``QUERY_TIMEOUT_MS``) prevents runaway queries.
- Results are capped at 200 rows.

Return shape: :class:`~aios.tools.registry.ToolResult` whose ``content`` is the
formatted text table as plain multi-line text (#2291) — not a JSON envelope, so a
spilled result stays line-oriented for ``grep``/``sed``/``wc -l``/``read``.
On an expected failure (empty query, SQL validation, timeout, query error) raises
:class:`~aios.tools.invoke.ToolBail` (one typed failure channel — #1680); the single
event writer stamps ``is_error``, which is what the ``WHERE is_error`` example queries
below actually filter on.
"""

from __future__ import annotations

from typing import Any

import asyncpg
import sqlglot
from sqlglot import exp

from aios.harness import runtime
from aios.logging import get_logger
from aios.tools.invoke import ToolBail
from aios.tools.registry import ToolResult, registry

log = get_logger(__name__)

MAX_ROWS = 200
# Long enough for a text search over the longest history in production (240,000
# messages: about 12 s of processor time plus 10 s of reading from a cold disk).
QUERY_TIMEOUT_MS = 30_000
UNKNOWN_COLUMN_HINT = (
    "Query search_views_help for the available columns: "
    "SELECT relation_name, column_name, data_type, semantics FROM search_views_help"
)

# The ONLY relations search_events may read: the per-session scoped view whose
# own WHERE clause enforces ``session_id = current_setting('app.session_id')``.
# The query runs on the privileged application pool with only ``app.session_id``
# set and no Postgres row-level-security backstop, so reading anything else
# returns other accounts' rows up to the row cap.  This is an ALLOWLIST, not a
# denylist: it is fail-closed by construction — a table added to the schema
# later is inaccessible by default, not accidentally exposed the way a
# hand-maintained denylist leaves it every time the schema grows.
#
# ``memories_search`` is deliberately NOT allowlisted: that per-session view is
# owned by the separate ``memory_search`` tool through a fixed parameterised
# query (no raw-SQL surface), so search_events has no business reading it.
#
# Kept honest by the drift guard in
# ``tests/unit/test_search_events_allowlist_drift.py``: every allowlisted name
# must be a migration-defined view scoped by ``app.session_id``.
_ALLOWED_RELATIONS = frozenset(
    {"events_search", "tool_calls_search", "spans_search", "lifecycle_search", "search_views_help"}
)

# Schemas a table reference may live in: unqualified, or explicitly ``public``
# (the search path's default, where ``events_search`` lives).  Anything else —
# ``pg_catalog``, ``information_schema`` — is a catalogue-introspection surface.
_ALLOWED_SCHEMAS = frozenset({"", "public"})

# Statement nodes that mean the query is not a pure read.  ``exp.Command`` is
# sqlglot's fallback for syntax it doesn't model as a first-class node —
# ``COPY``, ``CALL``, ``SET``, ``GRANT``, ``VACUUM`` and friends all land here —
# so rejecting it closes the whole long tail of non-SELECT statements in one
# check.
_WRITE_STATEMENTS = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Merge,
    exp.Drop,
    exp.Create,
    exp.Alter,
    exp.Command,
)


def _validate_sql(sql: str) -> str | None:
    """Validate SQL is a safe, read-only, single-relation SELECT.

    Returns an error string the model sees (and can act on), or ``None`` when
    the query is safe to run.

    A regex over SQL text is the wrong altitude for a tenant boundary: comma
    cross-joins, ``UNION``, in-string comment tricks, ``TABLE``-primary forms
    and ``pg_*`` functions in SELECT position all slip past a keyword/regex
    scan.  Instead we parse the query into an AST with sqlglot and walk it:

    * the root must be a read-only set-operation tree (SELECT / UNION /
      INTERSECT / EXCEPT), and no write/DDL/command node may appear anywhere;
    * **every** table reference (``exp.Table``) — in any join, subquery, CTE
      body or set-operation arm — must resolve to an allowlisted relation in an
      allowed schema.  CTE-defined names are legitimate local relations, so
      they are added to the allowed set; a table-valued function in FROM parses
      to a ``Table`` with an off name and is rejected (fail-closed);
    * ``pg_*`` functions (``pg_read_file`` &c.) and ``set_config`` (which could
      rewrite ``app.session_id`` even inside a read-only transaction) are
      rejected wherever they appear.

    The single per-session view remains the only real relation the model can
    read — now enforced structurally rather than by pattern-matching text.
    """
    stripped = sql.strip()
    if not stripped:
        return "Empty query"
    # A single statement only: a semicolon can only introduce a second one.
    if ";" in stripped:
        return "Multiple statements (semicolons) are not allowed"

    try:
        tree = sqlglot.parse_one(stripped, read="postgres")
    except Exception:
        return "Query could not be parsed as a single read-only PostgreSQL SELECT"

    # Read-only root: only set-operation trees over SELECT are allowed.
    if not isinstance(tree, exp.Select | exp.Union | exp.Intersect | exp.Except):
        return "Only SELECT queries are allowed"
    # …and no write/DDL/command node anywhere inside it (e.g. a data-modifying
    # CTE ``WITH x AS (DELETE ... RETURNING ...)``).
    if any(isinstance(node, _WRITE_STATEMENTS) for node in tree.walk()):
        return "Only SELECT queries are allowed"

    # CTE names are local relations defined by the query itself — allow them
    # (their bodies are still walked, so a CTE reading a forbidden table is
    # caught on that table, not on the CTE name).
    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    allowed = {name.lower() for name in _ALLOWED_RELATIONS} | cte_names

    for table in tree.find_all(exp.Table):
        schema = (table.db or "").lower()
        if schema not in _ALLOWED_SCHEMAS:
            redirect = (
                "; query search_views_help instead"
                if schema in {"information_schema", "pg_catalog"}
                else ""
            )
            return (
                f"Schema {schema!r} is not accessible; search_events may only read "
                f"{', '.join(sorted(_ALLOWED_RELATIONS))}{redirect}"
            )
        name = (table.name or "").lower()
        if name not in allowed:
            return (
                f"Relation {name!r} is not allowed; search_events may only read "
                f"{', '.join(sorted(_ALLOWED_RELATIONS))}"
            )

    for name in _function_names(tree):
        if name.startswith("pg_") or name == "set_config":
            return f"Function {name!r} is not allowed"

    return None


def _function_names(tree: exp.Expression) -> set[str]:
    """Lower-cased names of every function call in the AST.

    Both branches matter: unknown functions parse to ``exp.Anonymous`` (name on
    the node), while ones sqlglot models specially parse to an ``exp.Func``
    subclass (name via ``sql_name()``).
    """
    names: set[str] = set()
    for anon in tree.find_all(exp.Anonymous):
        names.add((anon.name or "").lower())
    for func in tree.find_all(exp.Func):
        sql_name = func.sql_name()
        if sql_name:
            names.add(sql_name.lower())
    return names


def _format_results(rows: list[asyncpg.Record], truncated: bool) -> str:
    """Format query result rows as a readable text table."""
    if not rows:
        return "No results."
    columns = list(rows[0].keys())
    header = " | ".join(columns)
    divider = "-" * len(header)
    data_lines = [
        " | ".join(str(v) if v is not None else "NULL" for v in row.values()) for row in rows
    ]
    lines = [header, divider, *data_lines]
    result = "\n".join(lines)
    if truncated:
        result += f"\n\n(Results truncated to {MAX_ROWS} rows)"
    return result


async def _execute_query(
    pool: asyncpg.Pool[Any],
    session_id: str,
    sql: str,
) -> tuple[list[asyncpg.Record], bool]:
    """Execute a read-only SQL query scoped to session_id.

    Returns (rows, truncated). Rows are capped at MAX_ROWS; truncated
    is True when the query produced more rows than the cap.
    """
    async with pool.acquire() as conn, conn.transaction(readonly=True):
        await conn.execute(f"SET LOCAL statement_timeout = '{QUERY_TIMEOUT_MS}ms'")
        # set_config() accepts session_id as a parameter, avoiding interpolation.
        await conn.execute("SELECT set_config('app.session_id', $1, true)", session_id)
        wrapped = f"SELECT * FROM ({sql}) _q LIMIT {MAX_ROWS + 1}"
        rows = await conn.fetch(wrapped)

    truncated = len(rows) > MAX_ROWS
    if truncated:
        rows = rows[:MAX_ROWS]
    return rows, truncated


SEARCH_EVENTS_DESCRIPTION = (
    "Query this session's event history using PostgreSQL SQL. Relations: events_search "
    "(one row/message), tool_calls_search (one row/emitted call with result), "
    "spans_search (one row/cost-redacted span), lifecycle_search (one row/allowlisted "
    "lifecycle event), and search_views_help (schema and executable examples). All are "
    f"session-scoped; results are capped at 200 rows with a {QUERY_TIMEOUT_MS // 1000}s timeout. Catalog "
    "introspection is blocked — search_views_help is your information_schema. "
    "Use cursor (seq,call_ordinal) for calls; join spans directly (not through a CTE) "
    "in a seq window; channels may drift, so use channel LIKE '%/<chat_id>'; only cast "
    "arguments with CASE WHEN args_len <= 16384 THEN arguments_text::jsonb END.\n"
    "search_views_help columns: (relation_name, column_name, data_type, semantics, "
    "example_sql).\n"
    "Rows with args_len > 16384 are hash-only manifest entries; chase the full content "
    "via the work artifact (a write/edit's content lands in a git commit) or the operator "
    "events API for forensics.\n\n"
    "Trigger capture health: lifecycle_search exposes trigger_enabled, trigger_disabled, "
    "and trigger_fired records with then-current spec snapshots. Correlate each fire by "
    "trigger_id and trun_id; result_id points from a workflow fire to the workflow launch. "
    "Fires are at-most-once, not exactly-once: a missing expected slot means "
    "cannot-determine, never 'did not run'. Workflow status 'ok' means launched, not "
    "completed; follow result_id for the workflow outcome.\n\n"
    "A composed reply is not a delivered reply. To verify a connector send, query "
    "tool_calls_search for the connector tool name and require both a paired successful "
    "result and the expected acknowledgement (for example, a message_id) in result_text. "
    "A call without result_seq is still pending; result_is_error IS TRUE is a failed send. "
    "Example:\n"
    "  SELECT seq, tool_name, result_seq, result_is_error, result_text\n"
    "  FROM tool_calls_search\n"
    "  WHERE tool_name = 'telegram_send'\n"
    "    AND result_seq IS NOT NULL AND result_is_error IS NOT TRUE\n"
    "  ORDER BY seq DESC, call_ordinal DESC LIMIT 1\n\n"
    "events_search "
    "sees every message event for the session — a superset of what's in your "
    "live context window — so use it to recover memory that has scrolled out "
    "or to filter across the session on dimensions your context doesn't "
    "surface directly.\n\n"
    "IMPORTANT — content_text is the RAW stored content, not the rendered "
    "form you see in live context. Channel headers, sender/timestamp lines, "
    "notification markers for non-focal channels, and recap fences are all "
    "applied by the render pipeline at context-build time — they are not in "
    "content_text. To filter by channel or sender, use the promoted columns "
    "below instead of ILIKE on content_text.\n\n"
    "Schema — events_search columns:\n"
    "- id (text)            unique event ID\n"
    "- seq (integer)        gapless sequence number (chronological order)\n"
    "- role (text)          'user', 'assistant', or 'tool'\n"
    "- channel (text)       which channel the event belongs to. For user\n"
    "                       events, the origin channel; for assistant, the\n"
    "                       focal channel when the turn was produced; for\n"
    "                       tool events, the parent assistant's focal\n"
    "                       channel. NULL for events outside any channel.\n"
    "- tool_name (text)     the tool involved. For role='tool' rows it's the\n"
    "                       name of the tool whose RESULT this is. For\n"
    "                       role='assistant' rows with tool_calls, it's the\n"
    "                       first tool_call's function name (multi-tool\n"
    "                       turns only expose the first — the full list\n"
    "                       isn't queryable from this view). NULL otherwise.\n"
    "- is_error (boolean)   TRUE when a tool-result event represents a\n"
    "                       failure; NULL otherwise (successful results omit\n"
    "                       the flag entirely — never FALSE).\n"
    "- sender_name (text)   display name of the human who sent a user\n"
    "                       message, when the connector stamped metadata.\n"
    "                       NULL for assistant/tool events and for legacy\n"
    "                       user events without metadata.\n"
    "- created_at (timestamptz)  when the event was appended\n"
    "- content_text (text)  the raw stored content (see IMPORTANT above)\n\n"
    "Known limitations: costs and token/model usage are intentionally redacted;\n"
    "events from other sessions and in-sandbox CLI tool-lane calls are not\n"
    "available. Rendered channel headers also are not stored in these views.\n\n"
    "Role semantics: role='tool' rows are tool RESULTS. Tool CALLS\n"
    "live on assistant rows and are discoverable via tool_name.\n\n"
    "Dialect: PostgreSQL. ILIKE, CTEs, window functions, JSON operators\n"
    "(->, ->>, @>) all work. Results capped at 200 rows. SELECT only.\n\n"
    "Examples:\n\n"
    "Messages on a specific channel, most recent first:\n"
    "  SELECT seq, role, sender_name, created_at,\n"
    "         substr(content_text, 1, 200) AS preview\n"
    "  FROM events_search\n"
    "  WHERE channel = 'slack:C0123ABCD'\n"
    "  ORDER BY seq DESC LIMIT 50\n\n"
    "My tool calls of a given kind:\n"
    "  SELECT seq, created_at, substr(content_text, 1, 120) AS preview\n"
    "  FROM events_search\n"
    "  WHERE role = 'assistant' AND tool_name = 'bash'\n"
    "  ORDER BY seq DESC LIMIT 20\n\n"
    "Recent tool failures:\n"
    "  SELECT seq, tool_name, created_at,\n"
    "         substr(content_text, 1, 300) AS error_preview\n"
    "  FROM events_search\n"
    "  WHERE is_error AND created_at > now() - interval '1 hour'\n"
    "  ORDER BY seq DESC\n\n"
    "What did a particular person say this week:\n"
    "  SELECT seq, channel, created_at,\n"
    "         substr(content_text, 1, 300) AS preview\n"
    "  FROM events_search\n"
    "  WHERE sender_name = 'Matt'\n"
    "    AND created_at > now() - interval '7 days'\n"
    "  ORDER BY seq DESC\n\n"
    "Errors by tool (cross-tab):\n"
    "  SELECT tool_name, count(*) AS errors\n"
    "  FROM events_search\n"
    "  WHERE is_error\n"
    "  GROUP BY tool_name\n"
    "  ORDER BY errors DESC\n\n"
    "Keyword search on body text. This reads the text of every message the\n"
    "other conditions leave, so on a long session add role, sender_name or a\n"
    "created_at range. Look for several words with ONE regular expression, not\n"
    "one ILIKE per word (every ILIKE reads all the text again):\n"
    "  SELECT seq, role, created_at, substr(content_text, 1, 200) AS preview\n"
    "  FROM events_search\n"
    "  WHERE role IN ('user', 'assistant')\n"
    "    AND created_at > now() - interval '30 days'\n"
    "    AND content_text ~* 'docker|podman'\n"
    "  ORDER BY seq DESC LIMIT 20\n\n"
    "Tips:\n"
    "- ORDER BY seq (or seq DESC) for chronological output — seq is the\n"
    "  canonical ordering, tighter than created_at.\n"
    "- Use substr(content_text, 1, N) in SELECT to keep output compact.\n"
    "- Filter by is_error (not `is_error = TRUE`) — it's a boolean; the NULL\n"
    "  case is implicitly excluded. is_error is stamped for every expected\n"
    "  tool failure going forward; some tool-result events recorded before\n"
    "  that stamp was made uniform may carry NULL and won't match this filter.\n"
    "- Prefer promoted columns (channel, tool_name, is_error, sender_name)\n"
    "  over ILIKE on content_text when they apply — they're indexed and\n"
    "  faster, and they match what you'd mentally ask."
)

SEARCH_EVENTS_PARAMETERS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": (
                "SQL SELECT query against the session-scoped events_search, "
                "tool_calls_search, spans_search, lifecycle_search, or search_views_help view. "
                "Verify a successful connector send (for example telegram_send) with "
                "tool_calls_search filters result_seq IS NOT NULL and "
                "result_is_error IS NOT TRUE, then inspect result_text for its acknowledgement.\n"
                "events_search columns: id (text), seq (integer), role (text), "
                "channel (text), tool_name (text), is_error (boolean), "
                "sender_name (text), created_at (timestamptz), "
                "content_text (text).\n\n"
                "Examples:\n"
                "  SELECT * FROM events_search "
                "WHERE channel = 'slack:C0123ABCD' ORDER BY seq DESC LIMIT 50\n"
                "  SELECT * FROM events_search "
                "WHERE role = 'assistant' AND tool_name = 'bash' "
                "ORDER BY seq DESC\n"
                "  SELECT tool_name, count(*) FROM events_search "
                "WHERE is_error GROUP BY tool_name"
            ),
        },
    },
    "required": ["query"],
    "additionalProperties": False,
}


async def search_events_handler(session_id: str, arguments: dict[str, Any]) -> ToolResult:
    """Handler for the search_events tool."""
    query = arguments.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ToolBail("search_events requires a non-empty 'query' string")

    err = _validate_sql(query)
    if err:
        raise ToolBail(f"SQL validation: {err}")

    pool = runtime.require_pool()

    try:
        rows, truncated = await _execute_query(pool, session_id, query)
    except asyncpg.exceptions.QueryCanceledError as exc:
        # Expected refusals (#1680): raise ToolBail so the single writer stamps
        # ``is_error`` — never let the raw asyncpg error escape and evict the sandbox.
        raise ToolBail(
            f"Query timed out after {QUERY_TIMEOUT_MS // 1000}s. A text search reads every message "
            "the other conditions leave: add role, sender_name or a created_at range, and look for "
            "several words with one regular expression (content_text ~* 'a|b') instead of one ILIKE each."
        ) from exc
    except asyncpg.exceptions.UndefinedColumnError as exc:
        # #1943: a guessed column name is a dead end unless the error names the
        # self-service recovery. No alias for guessed names — point at the help
        # view that enumerates every real column instead.
        log.warning("search_events.query_failed", error=str(exc))
        raise ToolBail(f"Query failed: {exc}. {UNKNOWN_COLUMN_HINT}") from exc
    except Exception as exc:
        log.warning("search_events.query_failed", error=str(exc))
        raise ToolBail(f"Query failed: {exc}") from exc

    # Plain-string ``ToolResult`` content, never ``{"result": text}`` (#2291):
    # ``_shape_tool_result`` passes str content through verbatim ONLY for a
    # ``ToolResult``; every other return type falls to its ``json.dumps`` arm, which
    # escapes each newline and collapses the table into one line. That makes a bare
    # ``str`` return silently wrong too — it is JSON-encoded into a quoted string
    # literal: still one line, now with extra quotes. ``ToolResult`` is the only
    # correct shape, and nothing type-checks this at the registry boundary.
    return ToolResult(content=_format_results(rows, truncated))


def _register() -> None:
    registry.register(
        name="search_events",
        description=SEARCH_EVENTS_DESCRIPTION,
        parameters_schema=SEARCH_EVENTS_PARAMETERS_SCHEMA,
        handler=search_events_handler,
        transport="both",
    )


_register()
