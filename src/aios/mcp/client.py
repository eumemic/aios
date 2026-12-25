"""MCP client — tool discovery, execution, and credential resolution.

In worker context the module uses the worker-scoped
:class:`~aios.mcp.pool.McpSessionPool` (stashed on
:mod:`aios.harness.runtime`) to reuse persistent ``ClientSession``
instances across calls. Outside a worker context (tests, API process)
the pool is ``None`` and a fresh connection is opened per call — the
original behaviour.

Tool names are namespaced as ``mcp__<server_name>__<tool_name>`` to
avoid collisions with built-in and custom tools. The model sees these
as regular function-calling tools.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import json
from contextlib import AsyncExitStack
from typing import Any, assert_never

import asyncpg
import httpx
import jsonschema
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.types import InitializeResult
from referencing import Registry, Resource
from referencing.exceptions import Unresolvable
from referencing.jsonschema import DRAFT202012

from aios.config import get_settings
from aios.crypto.vault import CryptoBox, EncryptedBlob
from aios.db import queries
from aios.logging import get_logger
from aios.mcp._constants import _MCP_HTTPX_TIMEOUT as _MCP_HTTPX_TIMEOUT_SHARED
from aios.mcp.pool import HttpErrorSink
from aios.mcp.schema import make_function_tool, qualify_mcp_tool_name
from aios.models.agents import McpServerSpec
from aios.models.vaults import AuthType
from aios.pinned_transport import PinnedTransport
from aios.services.vaults import is_expiring, refresh_credential

# NOTE: ``aios.tools.url_safety`` is imported lazily inside the two credential
# guards below — NOT at module top. This module is imported by
# ``aios.tools.http_request`` (via ``resolve_auth_for_target_url``), so a
# module-level ``from aios.tools...`` forces the ``aios.tools`` package
# ``__init__`` to run mid-import and re-enters this partially-initialized module
# (circular import). Deferring to call time keeps the import graph acyclic —
# the same precedent as ``pinned_transport``/``secret_egress_proxy``.

log = get_logger("aios.mcp.client")

# A fresh referencing registry has no retriever: any non-local URI raises
# NoSuchResource instead of performing jsonschema's legacy remote retrieval.
_NO_REMOTE_SCHEMA_REGISTRY: Registry[Any] = Registry()


def _check_local_schema_references(resource: Resource[Any], resolver: Any) -> None:
    """Reject references that the schema's self-contained resource tree cannot resolve."""
    contents = resource.contents
    if isinstance(contents, dict):
        for keyword in ("$ref", "$dynamicRef", "$recursiveRef"):
            reference = contents.get(keyword)
            if isinstance(reference, str):
                resolver.lookup(reference)
    for subresource in resource.subresources():
        _check_local_schema_references(subresource, resolver.in_subresource(subresource))


def _format_argument_validation_error(
    tool_name: str,
    arguments: dict[str, Any],
    errors: list[jsonschema.ValidationError],
) -> str:
    """Render JSON Schema failures with model-actionable property paths."""
    lines = [
        f"Arguments for MCP tool {tool_name!r} failed schema validation. "
        f"You sent: {json.dumps(arguments)}",
        "Errors:",
    ]
    for error in errors:
        base_path = [str(part) for part in error.absolute_path]
        if (
            error.validator == "required"
            and isinstance(error.instance, dict)
            and isinstance(error.validator_value, list)
        ):
            missing = [str(name) for name in error.validator_value if name not in error.instance]
            for name in missing:
                path = ".".join([*base_path, name])
                lines.append(f"  - at {path}: {name!r} is required")
            continue
        path = ".".join(base_path) or "<root>"
        lines.append(f"  - at {path}: {error.message}")
    lines.append("Review the tool's parameters schema and retry with valid arguments.")
    return "\n".join(lines)


def validate_mcp_arguments(
    tool_name: str,
    arguments: dict[str, Any],
    input_schema: dict[str, Any] | None,
) -> str | None:
    """Validate one MCP call, falling back only for an unusable third-party schema."""
    if input_schema is None:
        log.warning(
            "mcp.schema_validation_skipped",
            tool_name=tool_name,
            schema_validate=False,
            reason="input schema unavailable",
        )
        return None
    try:
        jsonschema.Draft202012Validator.check_schema(input_schema)
        root = DRAFT202012.create_resource(input_schema)
        _check_local_schema_references(
            root,
            _NO_REMOTE_SCHEMA_REGISTRY.resolver_with_root(root),
        )
    except (jsonschema.SchemaError, Unresolvable) as exc:
        log.warning(
            "mcp.schema_validation_skipped",
            tool_name=tool_name,
            schema_validate=False,
            reason=str(exc),
        )
        return None
    validator = jsonschema.Draft202012Validator(
        input_schema,
        registry=_NO_REMOTE_SCHEMA_REGISTRY,
    )
    try:
        errors = sorted(
            validator.iter_errors(arguments), key=lambda error: list(error.absolute_path)
        )
    except Unresolvable as exc:
        # Dynamic references may only become reachable while walking the
        # instance. The registry still refuses retrieval; keep the additive
        # advertised-only fallback for this unusable schema.
        log.warning(
            "mcp.schema_validation_skipped",
            tool_name=tool_name,
            schema_validate=False,
            reason=str(exc),
        )
        return None
    if not errors:
        return None
    return _format_argument_validation_error(tool_name, arguments, errors)


# Statuses that refuse the session itself. 404: the server no longer knows it, and MCP
# has the client open a new one. 401: it no longer accepts the token the session was
# opened with.
_SESSION_REFUSED = frozenset({401, 404})


class _McpHttpError(Exception):
    """A tool call hit an HTTP error response (e.g. 403) on the MCP transport.

    Carries the server's status + body so the caller can surface the real,
    actionable message instead of a generic timeout.
    """

    def __init__(self, sink: HttpErrorSink) -> None:
        self.status = sink.status
        self.body = sink.body
        # The server turned the session away before running anything.
        self.never_ran = sink.refused_call and sink.status in _SESSION_REFUSED
        super().__init__(f"HTTP {sink.status}")


async def _call_tool_fast(
    session: ClientSession,
    tool_name: str,
    arguments: dict[str, Any],
    meta: dict[str, Any] | None,
    sink: HttpErrorSink | None,
    timeout_s: float,
) -> Any:
    """Invoke a tool, but fail fast with the server's message if its transport
    reports an HTTP error.

    The streamable-http client traps an error response (e.g. a 403) inside a
    suspended task group, so ``call_tool`` would otherwise hang until
    ``timeout`` and surface a bare ``TimeoutError``. We race the call against
    the transport's :class:`HttpErrorSink` so a captured 4xx/5xx aborts the
    wait immediately and is re-raised as :class:`_McpHttpError`.
    """
    if sink is not None:
        sink.reset()
    call_task: asyncio.Task[Any] = asyncio.ensure_future(
        session.call_tool(tool_name, arguments, meta=meta)
    )
    waiters: set[asyncio.Future[Any]] = {call_task}
    err_task: asyncio.Task[bool] | None = None
    if sink is not None:
        err_task = asyncio.ensure_future(sink.event.wait())
        waiters.add(err_task)
    try:
        done, _pending = await asyncio.wait(
            waiters, timeout=timeout_s, return_when=asyncio.FIRST_COMPLETED
        )
    finally:
        if err_task is not None and not err_task.done():
            err_task.cancel()
    if call_task in done:
        return call_task.result()  # re-raises the underlying call error, if any
    # The call didn't finish: an HTTP error was captured, or we timed out.
    call_task.cancel()
    with contextlib.suppress(BaseException):
        await call_task
    if sink is not None and sink.event.is_set():
        raise _McpHttpError(sink)
    raise TimeoutError(f"tool call exceeded {timeout_s:.0f}s")


MAX_TOOLS_PER_SERVER = 128

# Per-call bound for ``session.call_tool``. The harness needs every external
# await to have a finite ceiling so the worker can't hang on a misbehaving
# MCP server. Mirrors the same intent as the LiteLLM call timeouts in
# ``harness/completion.py``.
_TOOL_CALL_TIMEOUT_S = 120.0

# Per-server bound for discovery ``list_tools()`` (#1391). Previously discovery
# had no ceiling but the httpx read timeout + the 960s step budget, so a single
# unresponsive server could starve the whole turn prelude until the step budget
# fired (then re-hang on retry). This caps each server's discovery so a slow one
# is skipped — degraded, not dead — rather than stalling every prelude. Tighter
# than ``_TOOL_CALL_TIMEOUT_S`` because discovery is a synchronous prelude leg the
# model didn't initiate, not real work.
_DISCOVERY_TIMEOUT_S = 30.0

# Backoff applied to a transport key whose discovery timed out / failed, so the
# next several preludes skip it fast via the pool circuit breaker instead of
# re-stalling each step (#1391).
_DISCOVERY_UNHEALTHY_BACKOFF_S = 60.0

# httpx client bounds for MCP transport — single definition in
# :mod:`aios.mcp._constants`, shared with the pool's pooled sessions
# (re-exported here so existing ``client._MCP_HTTPX_TIMEOUT`` references and
# their test patches keep resolving).
_MCP_HTTPX_TIMEOUT = _MCP_HTTPX_TIMEOUT_SHARED


async def _open_session(
    url: str, headers: dict[str, str], stack: AsyncExitStack
) -> tuple[ClientSession, InitializeResult]:
    """Open a fully initialized MCP session, registering all contexts on *stack*.

    Returns the session along with the ``InitializeResult`` so callers can
    read server-supplied metadata (notably ``instructions``).
    """
    # PinnedTransport resolves-validates-pins the connect IP per request: a
    # tenant-supplied MCP URL (or a later DNS rebind of it) that resolves to a
    # private/internal address is refused at the transport. The operator dev
    # bypass set is the same one the OAuth connect flow honors.
    http_client = await stack.enter_async_context(
        httpx.AsyncClient(
            headers=headers,
            timeout=_MCP_HTTPX_TIMEOUT,
            transport=PinnedTransport(allow_hosts=get_settings().oauth_allow_insecure_host_set),
        )
    )
    read_stream, write_stream, _ = await stack.enter_async_context(
        streamable_http_client(url, http_client=http_client)
    )
    session: ClientSession = await stack.enter_async_context(
        ClientSession(read_stream, write_stream)
    )
    init_result = await session.initialize()
    return session, init_result


def _auth_headers_from_payload(payload: dict[str, Any], auth_type: AuthType) -> dict[str, str]:
    """Render the auth header(s) the broker writes for ``auth_type``.

    Empty dict means "no headers to send" — caller treats the request
    as unauthenticated.  ``bearer_header`` and ``oauth2_refresh``
    produce ``Authorization: Bearer <token>``; ``basic`` produces
    ``Authorization: Basic <base64(user:pass)>``; ``custom_header``
    writes the operator-configured header name (e.g.
    ``X-Browser-Use-API-Key``) with the credential value.
    """
    if auth_type == "bearer_header":
        token = str(payload.get("token", ""))
        return {"Authorization": f"Bearer {token}"} if token else {}
    if auth_type == "oauth2_refresh":
        token = str(payload.get("access_token", ""))
        return {"Authorization": f"Bearer {token}"} if token else {}
    if auth_type == "basic":
        username = str(payload.get("username", ""))
        password = str(payload.get("password", ""))
        if not username and not password:
            return {}
        encoded = base64.b64encode(f"{username}:{password}".encode()).decode()
        return {"Authorization": f"Basic {encoded}"}
    if auth_type == "custom_header":
        header_name = str(payload.get("header_name", ""))
        header_value = str(payload.get("header_value", ""))
        if not header_name or not header_value:
            return {}
        return {header_name: header_value}
    if auth_type == "environment_variable":
        # environment_variable credentials are materialized into the sandbox
        # env, never rendered as outbound auth headers. They carry no
        # target_url, so the target_url-keyed resolvers cannot select them —
        # reaching here means a resolver returned a NULL-target_url row, an
        # invariant violation rather than a model-recoverable error.
        raise ValueError("environment_variable credentials are not rendered as auth headers")
    if auth_type == "ssh_key":
        # ssh_key credentials are consumed by the ssh tool (in-memory key +
        # host-key pin), never rendered as HTTP headers. Like
        # environment_variable they carry no target_url, so a target_url-keyed
        # resolver cannot select one — reaching here is an invariant violation.
        raise ValueError("ssh_key credentials are not rendered as auth headers")
    assert_never(auth_type)


_EMPTY_HEADERS_KEY = hashlib.sha256(b"{}").hexdigest()


def _headers_key(spec_headers: dict[str, str] | None) -> str:
    """Stable cache-key component for a spec's static headers.

    ``None`` and ``{}`` both canonicalize to the same hash so the
    no-headers case keys identically to today.  Hashes ONLY the spec's
    static config headers — never the merged auth headers — so OAuth
    token rotation (#459) does not change the pool key.
    """
    if not spec_headers:
        return _EMPTY_HEADERS_KEY
    canon = json.dumps(spec_headers, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def _merge_headers(
    spec_headers: dict[str, str] | None, auth_headers: dict[str, str]
) -> dict[str, str]:
    """Outbound httpx headers: spec headers first, auth headers win on collision.

    HTTP header names are case-insensitive, so collision detection must be too.
    A plain ``{**spec, **auth}`` merge only dedupes byte-identical keys: a spec
    header that is a case-variant of an auth header (e.g. spec ``authorization``
    vs auth ``Authorization``) survives, and httpx emits BOTH on the wire with
    the spec value first — defeating the auth-wins guarantee. Drop any spec
    header whose name case-folds to an auth header name.
    """
    if not spec_headers:
        return dict(auth_headers)
    auth_names = {name.lower() for name in auth_headers}
    merged = {name: value for name, value in spec_headers.items() if name.lower() not in auth_names}
    merged.update(auth_headers)
    return merged


class PinnedVaultUnavailable(Exception):
    """A vault-pinned MCP mount could not resolve an identity.

    Raised INSTEAD of the ``(None, {})`` "no auth to send" return, because for a
    pinned mount those two outcomes must not look alike.  ``(None, {})`` means
    "connect anonymously", which against a server that accepts unauthenticated
    sessions would silently proceed with no identity at all — the failure a pin
    exists to prevent.  Falling back to the rank scan would be worse still: it
    would let a mount reach an identity its pin excluded.  So both the
    not-bound and the no-usable-secret cases fail closed here.
    """

    def __init__(self, server_name: str, vault_id: str, reason: str) -> None:
        super().__init__(
            f"MCP server {server_name!r} is pinned to vault {vault_id}, "
            f"which has no usable credential: {reason}"
        )
        self.server_name = server_name
        self.vault_id = vault_id
        self.reason = reason


async def resolve_auth_for_target_url(
    pool: asyncpg.Pool[Any],
    crypto_box: CryptoBox,
    session_id: str,
    target_url: str,
    *,
    account_id: str,
) -> tuple[str | None, dict[str, str]]:
    """Resolve auth identity + headers for ``target_url`` via the
    session's bound vaults.

    Returns ``(vault_id, headers)`` on the success path, or
    ``(None, {})`` whenever there are no auth headers to send (no
    credential bound, or a credential whose secret material is empty
    / a refresh re-read missed). ``vault_id`` is the id of the vault
    holding the credential — stable across OAuth token rotation
    (``refresh_credential`` updates the row in place), so callers feed
    it to the pool as a stable cache key (see #459).

    This is the ``target_url``-keyed arm, used by ``http_servers``, whose
    ``base_url`` is unique per agent. MCP mounts go through
    :func:`resolve_auth_for_mcp_mount`, which can pin.

    For ``oauth2_refresh`` credentials whose ``expires_at`` falls within
    the refresh skew window, the access token is transparently refreshed
    (row-locked via ``refresh_credential`` to serialize concurrent
    refreshes of the same row) before returning.  OAuth refresh failures
    bubble up as :class:`OAuthRefreshError`; there is no silent fallback
    to the stale token.
    """
    async with pool.acquire() as conn:
        cred = await queries.resolve_session_credential(
            conn, session_id, target_url, account_id=account_id
        )
    if cred is None:
        return None, {}
    return await _auth_from_credential(pool, crypto_box, cred, target_url, account_id=account_id)


async def resolve_auth_for_mcp_mount(
    pool: asyncpg.Pool[Any],
    crypto_box: CryptoBox,
    session_id: str,
    spec: McpServerSpec,
    *,
    account_id: str,
) -> tuple[str | None, dict[str, str]]:
    """Resolve auth identity + headers for one MCP MOUNT.

    The mount-keyed sibling of :func:`resolve_auth_for_target_url`, split out
    rather than folded in behind a flag because the two have different failure
    CONTRACTS, not just different lookups — same reason the run arm
    (:func:`resolve_auth_for_target_url_run`) is its own function over the same
    ``_auth_from_credential`` engine.

    Unpinned, this is byte-identical to the url arm. Pinned
    (``spec.vault_id``, #2233), resolution narrows to that one vault so an agent
    can mount one MCP URL twice and have each mount authenticate as its own
    identity — and a pin that resolves nothing RAISES
    :class:`PinnedVaultUnavailable` instead of degrading to ``(None, {})``.
    Taking the whole spec is what lets the failure name the mount, which is the
    only handle an operator has on which of two same-url mounts is broken.
    """
    async with pool.acquire() as conn:
        cred = await queries.resolve_session_credential(
            conn, session_id, spec.url, account_id=account_id, vault_id=spec.vault_id
        )
    if cred is None:
        if spec.vault_id is not None:
            raise PinnedVaultUnavailable(
                spec.name,
                spec.vault_id,
                "the vault holds no active credential for this target, "
                "or is not bound to this session",
            )
        return None, {}
    vault_id, headers = await _auth_from_credential(
        pool, crypto_box, cred, spec.url, account_id=account_id
    )
    if spec.vault_id is not None and not headers:
        raise PinnedVaultUnavailable(
            spec.name,
            spec.vault_id,
            "the credential yielded no auth header (empty secret, or a refresh re-read missed)",
        )
    return vault_id, headers


async def resolve_auth_for_target_url_run(
    pool: asyncpg.Pool[Any],
    crypto_box: CryptoBox,
    run_id: str,
    target_url: str,
    *,
    account_id: str,
) -> tuple[str | None, dict[str, str]]:
    """Resolve auth identity + headers for ``target_url`` via a *run*'s bound vaults.

    The run analog of :func:`resolve_auth_for_target_url`: it differs only in the
    credential lookup (``wf_run_vaults`` instead of ``session_vaults``), reusing the
    same decrypt + OAuth-refresh + header-render engine — so a run resolves
    credentials exactly as a session does, scoped to the vaults bound at launch.
    """
    async with pool.acquire() as conn:
        cred = await queries.resolve_run_credential(conn, run_id, target_url, account_id=account_id)
        if cred is None:
            return None, {}
    return await _auth_from_credential(pool, crypto_box, cred, target_url, account_id=account_id)


async def _auth_from_credential(
    pool: asyncpg.Pool[Any],
    crypto_box: CryptoBox,
    cred: tuple[EncryptedBlob, AuthType, str],
    target_url: str,
    *,
    account_id: str,
) -> tuple[str | None, dict[str, str]]:
    """Decrypt → (OAuth-refresh) → render headers for an already-resolved credential.

    The owner-agnostic engine shared by the session and run resolvers: it keys off
    ``account_id`` + ``vault_id`` only, never the owner. Returns ``(vault_id, headers)``
    or ``(None, {})`` when there is no header to send (empty secret / missed refresh).
    """
    blob, auth_type, vault_id = cred
    subkey = crypto_box.derive_account_subkey(account_id)

    if auth_type == "oauth2_refresh":
        payload = json.loads(subkey.decrypt(blob))
        if is_expiring(payload):
            await refresh_credential(
                crypto_box,
                pool,
                vault_id=vault_id,
                target_url=target_url,
                account_id=account_id,
            )
            async with pool.acquire() as conn:
                refreshed = await queries.resolve_vault_credential(
                    conn, vault_id=vault_id, target_url=target_url, account_id=account_id
                )
            if refreshed is None:
                return None, {}
            blob = refreshed[0]
            payload = json.loads(subkey.decrypt(blob))
    else:
        payload = json.loads(subkey.decrypt(blob))

    headers = _auth_headers_from_payload(payload, auth_type)
    if not headers:
        return None, {}
    return vault_id, headers


async def _list_tools_timed(session: ClientSession) -> Any:
    """``session.list_tools()`` under a per-server discovery timeout (#1391).

    The discovery RPC previously had no finite ceiling other than the httpx read
    timeout and the outer 960s step budget, so a hung server starved the entire
    turn prelude. Wrapping it in ``asyncio.timeout`` mirrors the proven
    ``_call_tool_fast`` bound at call time and converts a stall into a prompt
    ``TimeoutError`` the caller can mark unhealthy + skip.
    """
    async with asyncio.timeout(_DISCOVERY_TIMEOUT_S):
        return await session.list_tools()


async def discover_mcp_tools(
    url: str,
    vault_id: str | None,
    headers: dict[str, str],
    server_name: str,
    *,
    spec_headers: dict[str, str] | None = None,
    binding_id: str | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Connect to an MCP server and discover available tools.

    Returns a ``(tools, instructions)`` pair:

    * ``tools`` — OpenAI-format tool dicts with namespaced names
      (``mcp__<server_name>__<tool_name>``).
    * ``instructions`` — the server's ``InitializeResult.instructions``
      string (per the MCP spec), or ``None`` if the server didn't supply
      any. Used by the harness to compose per-connector affordance prose
      into the system prompt.

    When ``binding_id`` is supplied and the worker pool is present, the
    ``(tools, instructions)`` result is cached on the pool keyed on the
    transport identity + ``binding_id`` (#1391). A cache hit skips the
    ``list_tools()`` RPC entirely, so the per-step prelude no longer re-polls a
    static tool set every turn; the cache is invalidated by a binding-identity
    bump (a fresh key misses) or the server's ``tools/list_changed``
    notification. ``binding_id`` is ``None`` for the API-process / test path
    (no caching).

    The discovery ``list_tools()`` is bounded by ``_DISCOVERY_TIMEOUT_S``; on a
    timeout / transport failure the transport key is marked unhealthy on the
    pool so subsequent preludes can skip it fast (circuit breaker) rather than
    re-stalling every step.

    Raises on transport / protocol / auth failure (including discovery
    timeout). Callers decide how to surface the error: the step prelude
    (``discover_session_mcp_tools``) logs at WARN and filters the failed server
    out of the tools and instructions it returns, since the model didn't
    consciously initiate that discovery. The broker HTTP handlers translate it
    into a 502 response because the sandboxed model DID initiate the call.
    """
    from aios.harness import runtime
    from aios.tools.url_safety import is_cleartext_credential_target  # lazy — see module note

    _pool = runtime.mcp_session_pool
    merged = _merge_headers(spec_headers, headers)
    hkey = _headers_key(spec_headers)

    if vault_id is not None and is_cleartext_credential_target(
        url, allow_hosts=get_settings().oauth_allow_insecure_host_set
    ):
        raise ValueError(
            f"refusing to send MCP credential over plaintext http: {url} — "
            "use https or add the host to AIOS_OAUTH_ALLOW_INSECURE_HOSTS"
        )

    if _pool is not None and binding_id is not None:
        cached = _pool.get_cached_tools(url, vault_id, hkey, binding_id, server_name=server_name)
        if cached is not None:
            return cached[0], cached[1]

    if _pool is not None:
        # Pool path: check out a session; on a transport/protocol error discard
        # it and retry once with a fresh one. Always release-or-discard so the
        # per-key cap slot is freed.
        #
        # The first ``acquire`` (immediately below) PRECEDES the ``try``: a
        # connect/init failure there arms the breaker inside ``acquire`` (via
        # ``_record_connect_failure``) and raises ``MCPUnavailable`` (an
        # Exception), which propagates to the caller — the connect leg is handled
        # by ``acquire`` itself, not here. The ``try`` covers only the
        # ``list_tools()`` RPC leg, which ``acquire`` never sees: on failure it
        # discards and retries once with a fresh session, and its first-attempt
        # handler is ``(Exception, BaseExceptionGroup)`` so a group-shaped failure
        # (the bare ``BaseExceptionGroup("unhandled errors in a TaskGroup", [...])``
        # anyio can raise) is caught for the retry rather than escaping through
        # the no-breaker ``except BaseException`` below. A second RPC failure then
        # feeds the shared per-key breaker counter (``note_discovery_failure``) and
        # forces the backoff window open (#1698 (b)/(d)).
        entry = await _pool.acquire(url, vault_id, hkey, merged)
        try:
            result = await _list_tools_timed(entry.session)
        except (Exception, BaseExceptionGroup):
            await asyncio.shield(_pool.discard(url, vault_id, hkey, entry))
            entry = await _pool.acquire(url, vault_id, hkey, merged)
            try:
                result = await _list_tools_timed(entry.session)
            except BaseException:
                await asyncio.shield(_pool.discard(url, vault_id, hkey, entry))
                # Feed the shared per-key breaker counter (#1698 (d)); it opens
                # after K consecutive failures. Also force the backoff window
                # open now so this prelude doesn't re-stall on the very next
                # step even before the counter reaches K.
                _pool.note_discovery_failure(url, vault_id, hkey)
                _pool.mark_unhealthy(url, vault_id, hkey, backoff_s=_DISCOVERY_UNHEALTHY_BACKOFF_S)
                raise
            else:
                await asyncio.shield(_pool.release(url, vault_id, hkey, entry))
        except BaseException:
            # CancelledError etc. — don't retry (a re-acquire mid-cancellation
            # would spawn an owner task that's never tracked, leaking it); just
            # discard the checked-out entry and propagate.
            await asyncio.shield(_pool.discard(url, vault_id, hkey, entry))
            raise
        else:
            await asyncio.shield(_pool.release(url, vault_id, hkey, entry))
        init_result = entry.init_result
        _pool.mark_healthy(url, vault_id, hkey)
    else:
        # Fallback: fresh connection per call (API process, tests).
        async with AsyncExitStack() as stack:
            session, init_result = await _open_session(url, merged, stack)
            result = await _list_tools_timed(session)

    if len(result.tools) > MAX_TOOLS_PER_SERVER:
        log.warning(
            "mcp.tools_truncated",
            server_name=server_name,
            total=len(result.tools),
            limit=MAX_TOOLS_PER_SERVER,
        )

    tools: list[dict[str, Any]] = []
    for tool in result.tools[:MAX_TOOLS_PER_SERVER]:
        advertised, origin_server, origin_tool = qualify_mcp_tool_name(server_name, tool.name)
        tools.append(
            make_function_tool(
                advertised, tool, origin_server=origin_server, origin_tool=origin_tool
            )
        )
    if _pool is not None and binding_id is not None:
        # Cache the freshly-discovered result so the next step (same binding
        # identity, no list_changed) serves it without a list_tools() RPC (#1391).
        _pool.set_cached_tools(
            url,
            vault_id,
            hkey,
            binding_id,
            tools,
            init_result.instructions,
            server_name=server_name,
        )
    return tools, init_result.instructions


def shape_call_result(result: Any) -> dict[str, Any]:
    """Project an MCP ``CallToolResult`` onto aios's ``{"content"|"error": str}`` envelope.

    Tool-level errors carry ``code="tool_error"`` so the API router can
    distinguish them from transport / not-ready / circuit-open
    failures (mapped to different HTTP statuses) without substring
    matching on the human-readable message.
    """
    parts: list[str] = []
    for item in result.content:
        if hasattr(item, "text"):
            parts.append(item.text)
        else:
            parts.append(f"[{item.type} content]")
    content = "\n".join(parts) if parts else ""
    # MCP 2025-06-18 makes the backward-compat serialized-JSON text block a
    # SHOULD, not a MUST: a spec-compliant server that declares an
    # ``outputSchema`` may return its payload **only** in ``structuredContent``
    # with an empty ``content`` list. Without this fallback such a result
    # collapses to an empty success and the entire payload is silently dropped
    # (the model can't detect the loss or retry). Serialize the structured
    # payload when ``content`` produced nothing usable. (#1493)
    if not content:
        structured = getattr(result, "structuredContent", None)
        if structured is not None:
            content = json.dumps(structured)
    if result.isError:
        return {"error": content, "code": "tool_error"}
    return {"content": content}


async def call_mcp_tool(
    url: str,
    vault_id: str | None,
    headers: dict[str, str],
    tool_name: str,
    arguments: dict[str, Any],
    *,
    input_schema: dict[str, Any] | None = None,
    meta: dict[str, Any] | None = None,
    spec_headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Connect to an MCP server and invoke a tool.

    ``tool_name`` is the raw MCP tool name (without the ``mcp__`` prefix).
    ``meta`` is an optional per-request metadata dict forwarded as the
    JSON-RPC request's ``_meta`` field — used by the focal-channel
    redesign to pass ``aios.focal_channel_path`` to connection-provided
    MCP servers without stuffing it into arguments.  ``spec_headers`` are
    the server's static config headers (``McpServerSpec.headers``); they
    are merged with the vault-derived auth ``headers`` (auth wins on
    collision) for the outbound request, and only the static headers
    contribute to the pool key.  Returns a result dict with either
    ``content`` (success) or ``error`` (failure).
    """
    schema_error = validate_mcp_arguments(tool_name, arguments, input_schema)
    if schema_error is not None:
        return {"error": schema_error, "code": "tool_error"}

    try:
        from aios.harness import runtime
        from aios.tools.url_safety import is_cleartext_credential_target  # lazy — see module note

        _pool = runtime.mcp_session_pool
        merged = _merge_headers(spec_headers, headers)
        hkey = _headers_key(spec_headers)

        if vault_id is not None and is_cleartext_credential_target(
            url, allow_hosts=get_settings().oauth_allow_insecure_host_set
        ):
            return {
                "error": (
                    f"refusing to send MCP credential over plaintext http: {url} — "
                    "use https or allow-list the host"
                ),
                "code": "transport_error",
            }

        if _pool is not None:
            # Circuit breaker (#1698 (d)): if this transport key is in a backoff
            # window (K consecutive connect/discovery failures), fast-return the
            # degraded error dict instead of re-stalling on another dead connect.
            # The model sees a typed, retriable ``transport_error`` (via #1680's
            # is_error channel) rather than the call hanging or the session
            # muting. The window auto-expires, so a later call re-probes.
            if _pool.is_unhealthy(url, vault_id, hkey):
                log.info("mcp.call_skipped_unhealthy", url=url, tool_name=tool_name)
                return {
                    "error": (
                        f"MCP server temporarily unavailable (circuit open): {url}. "
                        "The server failed repeatedly; it will be re-probed shortly."
                    ),
                    "code": "transport_error",
                }
            while True:
                entry = await _pool.acquire(url, vault_id, hkey, merged)
                try:
                    result = await _call_tool_fast(
                        entry.session,
                        tool_name,
                        arguments,
                        meta,
                        entry.error_sink,
                        _TOOL_CALL_TIMEOUT_S,
                    )
                except BaseException as err:
                    # The session may be broken, and after an HTTP error it is: the SDK
                    # ends the transport on one. Discard it so the next caller doesn't
                    # reuse it. shield so a second cancellation can't strand the entry
                    # checked out (leaking a per-key cap slot).
                    await asyncio.shield(_pool.discard(url, vault_id, hkey, entry))
                    if entry.reused and isinstance(err, _McpHttpError) and err.never_ran:
                        # The other pooled sessions may be refused too, so go on down to
                        # one opened just now.
                        continue
                    # Otherwise don't retry: by the time the error surfaces the request
                    # may already have reached the server (timeout mid-response-read,
                    # broken pipe, TCP reset, HTTP/2 GOAWAY), so a retry could duplicate
                    # a side effect — e.g. ``signal_send`` delivering the same message
                    # twice. Surface the error so the model can retry through the
                    # session log.
                    raise
                await asyncio.shield(_pool.release(url, vault_id, hkey, entry))
                break
        else:
            async with AsyncExitStack() as stack:
                session, _ = await _open_session(url, merged, stack)
                result = await _call_tool_fast(
                    session, tool_name, arguments, meta, None, _TOOL_CALL_TIMEOUT_S
                )

        return shape_call_result(result)

    except _McpHttpError as err:
        # The MCP server returned an HTTP error (e.g. 403 "API not enabled").
        # Surface its actual message so the model/operator can act on it,
        # rather than a generic timeout.
        log.warning("mcp.call_http_error", url=url, tool_name=tool_name, status=err.status)
        detail = err.body.strip() or f"HTTP {err.status}"
        return {
            "error": f"MCP server returned HTTP {err.status}: {detail}",
            "code": "transport_error",
        }
    except (Exception, BaseExceptionGroup) as err:
        # Broadened to catch a residual ``BaseExceptionGroup`` (#1698 (c)): a
        # group whose non-Exception leaf makes it slip past ``except Exception``
        # would otherwise escape ``call_mcp_tool`` unhandled and mute the
        # session. ``acquire`` already converts connect failures to
        # ``MCPUnavailable`` (an Exception), but this collapses any residual
        # group at the call/RPC leg into the typed ``transport_error`` envelope
        # — flowing through #1680's is_error channel as a model-visible tool
        # result, never a raise. A genuine ``CancelledError`` (a bare
        # ``BaseException``, not an ``ExceptionGroup``) still propagates.
        log.warning(
            "mcp.call_failed",
            url=url,
            tool_name=tool_name,
            exc_info=True,
        )
        return {
            "error": f"MCP server error: {type(err).__name__}: {err}",
            "code": "transport_error",
        }
