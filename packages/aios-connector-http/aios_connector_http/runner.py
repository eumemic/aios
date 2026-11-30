"""Base class for runtime-container connector authors.

One container, one ``connector`` *type* (e.g. ``"telegram"``), N
connections discovered at runtime via SSE.  Subclass
:class:`HttpConnector`, set ``connector``, decorate methods with
:func:`tool`, implement :meth:`serve_connection` if your platform pushes
inbound from each connection (e.g. signal/telegram polling)::

    class MyConnector(HttpConnector):
        connector = "myplatform"

        async def serve_connection(self, connection_id, secrets):
            async with platform.client(secrets["bot_token"]) as plat:
                async for inbound in plat.poll():
                    await self.emit_inbound(
                        connection_id=connection_id,
                        chat_id=inbound.chat_id,
                        sender={"display_name": inbound.sender},
                        content=inbound.text,
                    )

    if __name__ == "__main__":
        import asyncio
        asyncio.run(MyConnector().run())

The runner reads ``AIOS_URL`` and ``AIOS_RUNTIME_TOKEN`` from env, opens
an :class:`aios_sdk.Client`, publishes the tool catalog for the
connector type once, then races three jobs concurrently:

1. ``GET /v1/connectors/connections`` — discovery SSE.  Each ``added``
   triggers ``serve_connection(connection_id, secrets)`` in its own task.
   Each ``removed`` cancels the matching task.
2. ``GET /v1/connectors/runtime/calls`` — calls SSE.  Each event is
   dispatched to its ``@tool`` method; ``connection_id`` is one of the
   focal-injectable kwargs.
3. The per-connection ``serve_connection`` tasks themselves, supervised
   in a :class:`asyncio.TaskGroup` for clean shutdown.

The runner tracks answered ``tool_call_id``s in memory so SSE
reconnects (which replay the backfill) don't double-execute.  Each
answered id maps to its serialized tool-result payload (or ``None``):
the persist point sits *between* the side-effecting tool body and the
tool-result POST, so a POST that fails after a successful platform send
won't re-run the body on replay — the persisted result is simply
re-POSTed (the AIOS append is idempotent on ``(session_id,
tool_call_id)``).  For durability across container restart, override
:meth:`load_answered` / :meth:`save_answered` (a small SQLite spool
ships at ``spool.py``).
"""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import ctypes.util
import errno
import fcntl
import hashlib
import inspect
import json
import os
import shutil
import signal as _signal
import stat as _stat
import tempfile
import time
import types
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Literal, Union, get_args, get_origin, get_type_hints

import httpx
import structlog
from aios_sdk import (
    Client,
    stream_connection_discovery,
    stream_connector_calls,
    stream_management_calls,
)
from aios_sdk._generated.api.connectors.get_connector_runtime_secrets import (
    asyncio_detailed as _get_runtime_secrets,
)
from aios_sdk._generated.api.connectors.post_connector_runtime_management_call_result import (
    asyncio_detailed as _post_runtime_management_call_result,
)
from aios_sdk._generated.api.connectors.post_connector_runtime_tool_result import (
    asyncio_detailed as _post_runtime_tool_result,
)
from aios_sdk._generated.api.connectors.put_connector_tools_schema import (
    asyncio_detailed as _put_tools_schema,
)
from aios_sdk._generated.models.http_validation_error import HTTPValidationError
from aios_sdk._generated.models.runtime_management_call_result_request import (
    RuntimeManagementCallResultRequest,
)
from aios_sdk._generated.models.runtime_tool_result_request import (
    RuntimeToolResultRequest,
)
from aios_sdk._generated.models.runtime_tool_result_request_content_type_1_item import (
    RuntimeToolResultRequestContentType1Item,
)
from aios_sdk._generated.models.tools_schema_update import ToolsSchemaUpdate
from aios_sdk._generated.models.tools_schema_update_tools_item import (
    ToolsSchemaUpdateToolsItem,
)
from aios_sdk._generated.types import Unset
from ulid import ULID

from .healthcheck import heartbeat_max_age_seconds, resolve_heartbeat_path
from .sandbox import _SandboxPathMarker, resolve_sandbox_path
from .schema import derive_tool_spec

ToolFn = Callable[..., Awaitable[Any]]


def _link_unnamed_file(fd: int, destination: str | Path) -> None:
    """Publish an ``O_TMPFILE`` descriptor without a staging pathname."""
    # Resolve libc from the current process. ``find_library`` may invoke the
    # platform linker utility and delay the first heartbeat publication.
    libc = ctypes.CDLL(None, use_errno=True)
    linkat = getattr(libc, "linkat", None)
    if linkat is None:
        raise OSError("linkat is unavailable")
    linkat.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    linkat.restype = ctypes.c_int
    # AT_EMPTY_PATH requires capabilities that container runtimes commonly
    # remove. Following the procfs descriptor symlink asks linkat to link the
    # open inode and works without exposing a staging pathname.
    source = os.fsencode(f"/proc/self/fd/{fd}")
    if linkat(-100, source, -100, os.fsencode(destination), 0x400) != 0:  # AT_SYMLINK_FOLLOW
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), destination)


def _rename_exchange(source: str | Path, destination: str | Path) -> bool:
    """Atomically exchange pathnames while retaining both underlying inodes."""
    libc_name = ctypes.util.find_library("c")
    if libc_name is None:
        return False
    libc = ctypes.CDLL(libc_name, use_errno=True)
    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is None:
        return False
    renameat2.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    renameat2.restype = ctypes.c_int
    result: int = renameat2(
        -100,  # AT_FDCWD
        os.fsencode(source),
        -100,
        os.fsencode(destination),
        2,  # RENAME_EXCHANGE
    )
    return result == 0


def _stat_identity(path: str | Path) -> tuple[int, int] | None:
    """Return ``(st_dev, st_ino)`` for ``path`` or ``None`` when it is absent."""
    try:
        stat = os.stat(path)
    except FileNotFoundError:
        return None
    return (stat.st_dev, stat.st_ino)


def _reclaim_staging_inode(
    staging_path: Path,
    public_path: Path,
    owned: set[tuple[int, int]],
) -> None:
    """Clean up the staging name without ever destroying a foreign inode.

    ``owned`` is the set of ``(st_dev, st_ino)`` identities this process created
    or verified under lock (its claimant and, when applicable, the incumbent it
    displaced). The exchange primitive operates on a shared public pathname, so
    an operator (or racing peer) can replace ``public_path`` between our checks
    and our exchange; a ``RENAME_EXCHANGE`` then sweeps that INDEPENDENT
    replacement into ``staging_path``. A blind ``staging_path.unlink()`` would
    delete it -- the F2 defect.

    Property: never unlink any inode we did not create or verify under lock. If
    ``staging_path`` holds one of our OWN inodes we unlink it; if it holds a
    FOREIGN inode (an independent replacement the exchange swept in) we leave it
    intact. Restoring that foreign inode to the public path is the CALLER's job
    -- and only via a single guarded exchange -- because a restore here would be
    another exchange that a racing replacement could itself preempt. Refusing to
    unlink is the invariant that actually protects the operator's file; a leaked
    staging inode is harmless (the private staging dir is torn down separately),
    a destroyed operator file is not.
    """
    staged = _stat_identity(staging_path)
    if staged is None or staged not in owned:
        # Missing, or a foreign inode we must not destroy. Leave it.
        return
    with contextlib.suppress(FileNotFoundError):
        staging_path.unlink()


_HEARTBEAT_STAGING_NAME = "staging"
# O_TMPFILE refusals that mean "this filesystem or kernel cannot create unnamed
# inodes here", as opposed to a real failure of the directory itself. Overlayfs,
# the container root filesystem that holds /var/run in every prod connector,
# returns EOPNOTSUPP. Kernels older than 3.11 misread the flag and return EISDIR.
_TMPFILE_UNSUPPORTED = frozenset({errno.EOPNOTSUPP, errno.EISDIR, errno.EINVAL})


@dataclass(frozen=True)
class _NamedStaging:
    """A named staging inode that stands in for an unnamed ``O_TMPFILE`` inode."""

    directory: Path
    path: Path
    # A duplicate descriptor on the inode WE created. It is held until the
    # staging name is discarded, which keeps the inode alive so its
    # (st_dev, st_ino) cannot be recycled for another file while the
    # identity-guarded unlink compares against it.
    pin_fd: int


def _open_heartbeat_inode(directory: Path) -> tuple[int, _NamedStaging | None]:
    """Open an ``O_RDWR`` inode for heartbeat content that no reader can see.

    The preferred form is an unnamed ``O_TMPFILE`` inode. Where the filesystem
    refuses it (overlayfs returns ``EOPNOTSUPP``) or the platform lacks the
    constant, this falls back to a NAMED staging file that is just as invisible
    to the heartbeat's readers:

    * ``tempfile.mkdtemp`` creates a fresh directory next to the heartbeat. It
      has an unpredictable name, is made with ``mkdir`` (which fails if the name
      exists) and has mode 0700, so no other user can create, replace or rename
      anything inside it.
    * Inside that directory the file is created with
      ``O_CREAT|O_EXCL|O_NOFOLLOW``, so we never open a pre-planted file or
      symlink.

    The staging file lives on the heartbeat's own filesystem, so the usual
    ``linkat``/``RENAME_EXCHANGE`` publication works unchanged. It is never at
    the public path, so neither the probe nor a claim treats it as a heartbeat.
    The caller MUST pass the returned staging record to
    ``_discard_heartbeat_staging`` on every path. Raises ``OSError`` when
    neither form can be created.
    """
    tmpfile = getattr(os, "O_TMPFILE", 0)
    if tmpfile:
        try:
            return os.open(directory, os.O_RDWR | tmpfile, 0o666), None
        except OSError as exc:
            if exc.errno not in _TMPFILE_UNSUPPORTED:
                raise
    staging_dir = Path(tempfile.mkdtemp(prefix=".aios-hb-staging.", dir=directory))
    staging_path = staging_dir / _HEARTBEAT_STAGING_NAME
    flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(staging_path, flags, 0o666)
    except BaseException:
        with contextlib.suppress(OSError):
            staging_dir.rmdir()
        raise
    try:
        pin_fd = os.dup(fd)
    except BaseException:
        os.close(fd)
        # The descriptor that proves the staging name is ours is being
        # closed, so leave the name in place rather than unlink it blind. It
        # is inert debris and is never read as a heartbeat.
        raise
    return fd, _NamedStaging(staging_dir, staging_path, pin_fd)


def _discard_heartbeat_staging(staging: _NamedStaging | None) -> None:
    """Remove a named staging file and its private directory. Never raises.

    Unlinks the staging name only while it still names the inode we created
    (B1/F2: never destroy an inode we cannot prove is ours). It never touches
    the published heartbeat: once published, that inode has a second link at
    the public path, and removing the staging name only drops the extra link.
    ``rmdir`` removes the directory only when it is empty, so if a foreign file
    somehow ended up inside, it stays on disk.
    """
    if staging is None:
        return
    try:
        with contextlib.suppress(OSError):
            ours = os.fstat(staging.pin_fd)
            _reclaim_staging_inode(staging.path, staging.path, {(ours.st_dev, ours.st_ino)})
        with contextlib.suppress(OSError):
            staging.directory.rmdir()
    finally:
        with contextlib.suppress(OSError):
            os.close(staging.pin_fd)


_HEARTBEAT_OWNER_XATTR = "user.aios_hb_owner"


def _stamp_owner_nonce(fd: int) -> bytes | None:
    """Stamp a fresh, unguessable ownership generation onto ``fd``.

    Ownership of a heartbeat is tracked as ``(st_dev, st_ino, nonce)``. The inode
    NUMBER alone is not a stable ownership token: atomic publication (and stale
    reclaim) free the previous inode, and the filesystem can immediately recycle
    that same ``st_ino`` for the replacement. A paused former owner whose only
    check was ``(st_dev, st_ino)`` could then resume against a recycled number.
    The nonce is regenerated for every published inode, so a recycled number
    carries a DIFFERENT nonce and the stale owner is revoked.

    Returns the nonce, or ``None`` when the filesystem cannot store xattrs. In
    that degraded case callers fall back to ``(st_dev, st_ino)`` only -- no worse
    than before this hardening.
    """
    nonce = os.urandom(16)
    try:
        os.setxattr(fd, _HEARTBEAT_OWNER_XATTR, nonce)
    except OSError:
        return None
    return nonce


def _read_owner_nonce(fd: int) -> bytes | None:
    """Return the ownership nonce stamped on ``fd`` or ``None`` when absent."""
    try:
        return os.getxattr(fd, _HEARTBEAT_OWNER_XATTR)
    except OSError:
        return None


_HEARTBEAT_PAYLOAD_KEYS = frozenset({"healthy_connection_ids", "unhealthy_connection_ids"})
# A heartbeat payload is a short JSON document of connection ids. Anything
# larger than this cannot be one, so we never read an unbounded foreign file.
_HEARTBEAT_MAX_PAYLOAD_BYTES = 1 << 20


def _is_aios_heartbeat_inode(fd: int) -> bool:
    """Return True only when the open inode ``fd`` is provably an AIOS heartbeat.

    Stale reclaim DESTROYS the displaced incumbent, and being older than the
    max-age is not proof that AIOS created a file: a mis-set
    ``AIOS_CONNECTOR_HEARTBEAT_PATH`` can point at unrelated operator data. So
    an incumbent is only reclaimable when it carries positive evidence of AIOS
    authorship:

    * the ``user.aios_hb_owner`` ownership xattr that every AIOS publication
      stamps (``_stamp_owner_nonce``); or
    * on filesystems without xattr support (and for debris written by older
      AIOS versions), a payload that is structurally EXACTLY a heartbeat: a JSON
      object whose keys are precisely ``healthy_connection_ids`` and
      ``unhealthy_connection_ids``, each a list of strings.

    Anything else -- including an empty file, which carries no evidence at all
    -- is treated as foreign and must be left intact. Never raises.
    """
    if _read_owner_nonce(fd) is not None:
        return True
    try:
        size = os.fstat(fd).st_size
        if size <= 0 or size > _HEARTBEAT_MAX_PAYLOAD_BYTES:
            return False
        raw = os.pread(fd, size + 1, 0)
    except OSError:
        return False
    try:
        doc: object = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return False
    if not isinstance(doc, dict) or frozenset(doc) != _HEARTBEAT_PAYLOAD_KEYS:
        return False
    return all(
        isinstance(ids, list) and all(isinstance(i, str) for i in ids) for ids in doc.values()
    )


log: structlog.stdlib.BoundLogger = structlog.get_logger(__name__)

_TOOL_ATTR = "__aios_http_tool__"
_TOOL_DELIVERY_ATTR = "__aios_http_tool_delivery__"
_MGMT_ATTR = "__aios_http_management__"


class ManagementHandlerError(Exception):
    """Raised by a ``@management_handler`` to POST a structured ``is_error=true`` payload.

    Plain exceptions become ``{"error": str(exc)}``; raise this when the
    operator side needs to discriminate on a structured shape (e.g.
    captcha-required carrying a URL).
    """

    def __init__(self, payload: dict[str, Any]) -> None:
        super().__init__(json.dumps(payload))
        self.payload = payload


def _is_fatal_inbound_status(status_code: int) -> bool:
    """Raise only when runtime authentication is broken.

    A server error is logged and dropped per-message: allowing a transient
    API outage to escape would terminate the connector's inbound feed.
    """
    return status_code in (401, 403)


def tool(
    *,
    name: str | None = None,
    delivery: bool = False,
) -> Callable[[ToolFn], ToolFn]:
    """Decorate a method as a connector tool.

    The method's name becomes the published tool name (or the explicit
    ``name=`` override).  Arguments come from the model's tool_call
    arguments, parsed as JSON and passed as kwargs.  The method's
    return value is the tool result string the session log stores.

    The runner publishes a derived JSON Schema for every ``@tool`` once
    at startup via ``PUT /v1/connectors/{connector}/tools_schema``;
    individual connections inherit it from the type catalog.

    ``delivery`` declares the tool a *delivery* action — a message
    send or reaction whose only output is a ``{"sent_at_ms": N}`` ack.  It
    types a mid-dispatch failure as ``delivery_failed`` (#1722) so the model
    can tell "my send attempt itself errored" from an ordinary tool
    exception.  It no longer affects the wake decision: every tool result —
    including a delivery ack — is a stimulus the session wakes to react to,
    so the standard agentic loop (tool call → result → continue) holds for
    connector sends too (#1919).  Leave it ``False`` for ordinary
    list/create/get/edit/delete tools.
    """

    def _wrap(f: ToolFn) -> ToolFn:
        setattr(f, _TOOL_ATTR, name or f.__name__)
        setattr(f, _TOOL_DELIVERY_ATTR, delivery)
        return f

    return _wrap


@dataclass(frozen=True, slots=True)
class _ToolMeta:
    """Per-tool reflection cache populated once at construction."""

    fn: ToolFn
    focal_params: frozenset[str]
    # Subset of ``focal_params`` the signature requires (no default) — the
    # method literally cannot run without them. Used at dispatch time
    # (#1722) to detect an unresolvable focal channel BEFORE calling the
    # tool body: a required ``chat_id``/``external_account_id`` that
    # ``_inject_focal_kwargs`` couldn't fill (empty/malformed
    # ``focal_channel``, e.g. cleared mid-turn) fails loud with a typed
    # ``channel_unresolved`` error instead of the tool method raising an
    # opaque ``TypeError: missing required keyword-only argument``.
    required_focal_params: frozenset[str]
    sandbox_params: tuple[tuple[str, str], ...]  # (param_name, "scalar" | "list")
    delivery: bool = False


def management_handler(
    *,
    method: str | None = None,
) -> Callable[[ToolFn], ToolFn]:
    """Decorate a method as a management-call handler.

    Sibling of :func:`tool` for operator-initiated calls (not model-callable).
    The decorated method's name (or the explicit ``method=`` override) is
    the wire-level method the operator-facing route dispatches to.
    """

    def _wrap(f: ToolFn) -> ToolFn:
        setattr(f, _MGMT_ATTR, method or f.__name__)
        return f

    return _wrap


@dataclass(frozen=True, slots=True)
class _ManagementHandlerMeta:
    """Per-handler reflection cache."""

    fn: ToolFn


@dataclass
class _ConnectionState:
    """Per-connection runtime state.  One row per active connection."""

    connection_id: str
    external_account_id: str
    secrets: dict[str, str] = field(default_factory=dict)
    worker: asyncio.Task[None] | None = None
    serve_status: Literal["starting", "serving", "restarting", "stopped"] = "starting"
    last_serve_error: str | None = None
    serve_restart_count: int = 0


class HttpConnector:
    """Base class for runtime-container connectors.

    Set ``connector`` on the subclass to the platform type (e.g.
    ``"telegram"``).  Decorate methods with :func:`tool`.  Override
    :meth:`serve_connection` to do per-connection platform work.
    """

    # Subclasses MUST set this — the connector type the container serves.
    connector: str = ""

    # Docker HEALTHCHECK reads the file this loop maintains. The heartbeat is
    # deliberately withheld while any active (therefore operator-intended)
    # connection is restarting, so a live Python process cannot green-wash a
    # dead inbound transport.
    HEARTBEAT_INTERVAL = 5.0

    def __init__(
        self,
        *,
        base_url: str | None = None,
        token: str | None = None,
    ) -> None:
        if not self.connector:
            raise RuntimeError(
                f"{type(self).__name__} must set ``connector`` class attribute "
                "(e.g. ``connector = 'telegram'``)"
            )
        self._base_url = base_url or os.environ["AIOS_URL"]
        self._token = token or os.environ["AIOS_RUNTIME_TOKEN"]
        self._client: Client | None = None
        self._tools: dict[str, _ToolMeta] = self._collect_tools()
        self._management: dict[str, _ManagementHandlerMeta] = self._collect_management_handlers()
        # tool_call_id → serialized tool-result payload (or None when no
        # result is persisted, e.g. management calls).  Persisted between
        # the side-effecting tool body and the result POST so a failed POST
        # replays the persisted result instead of re-running the body.
        self._answered: dict[str, str | None] = {}
        self._connections: dict[str, _ConnectionState] = {}
        # Subclasses narrow the value type via a class-body annotation::
        #
        #     class SignalConnector(HttpConnector):
        #         state: dict[str, _SignalConnectionState]
        self.state: dict[str, Any] = {}
        self._ready_event: asyncio.Event = asyncio.Event()
        self._connection_served: dict[str, asyncio.Event] = {}
        # Counts how many of the three background loops (discovery, tool,
        # management) have completed their first successful SSE backfill and
        # entered their live-tail phase.  wait_ready() waits until this
        # reaches 3 — guaranteeing all loops are actively listening before
        # the caller proceeds.  Reset to 0 on teardown so re-runs work.
        self._loops_backfilled: int = 0
        self._all_loops_live: asyncio.Event = asyncio.Event()
        # In-memory discovery resume cursor: the highest ledger
        # ``change_seq`` this process has observed.  ``None`` means "no
        # complete view yet" → the next (re)subscribe uses the ``fresh``
        # arm (cursor event + full snapshot + sentinel).  Non-``None`` →
        # reconnects use ``tail(after_change_seq=cursor)`` so a restart
        # of the *stream* (not the container) replays O(Δ) ledger rows
        # instead of an O(N) snapshot.  A server ``reset`` (cursor below
        # the pruning horizon) clears it, forcing a fresh re-run — and
        # per §12.4 nothing may be retired on that pass, which holds
        # trivially here because the runner never acts on absence at all.
        # Durable (cross-restart) cursor persistence is the #1906
        # consumer's job; container restarts simply re-run ``fresh``.
        self._discovery_cursor: int | None = None
        # Set only when this process creates the heartbeat inode. Cleanup must
        # never remove an operator-selected file that predated startup.
        self._heartbeat_owned = False
        self._heartbeat_identity: tuple[int, int, bytes | None] | None = None
        # Optional test-only synchronization: an async callable invoked after
        # each heartbeat-loop iteration finishes publishing. None in production.
        self._heartbeat_iteration_hook: Callable[[], Awaitable[None]] | None = None

    # ── serve-restart tunables (overridable on subclasses) ────────────

    #
    # Bounds retries after ``serve_connection`` fails. The supervisor sleeps
    # ``RECONNECT_BACKOFF_INITIAL`` after the first failure and doubles each
    # subsequent delay up to ``RECONNECT_BACKOFF_MAX``.
    RECONNECT_BACKOFF_INITIAL: float = 1.0
    RECONNECT_BACKOFF_MAX: float = 60.0
    # After this many consecutive failures, tool calls report the connector as
    # down instead of presenting the missing subclass state as a startup race.
    RECONNECT_FAILURE_THRESHOLD: int = 3
    # Appservice-style connectors receive credentials via container env.
    uses_connection_secrets: bool = True

    # ─── helpers (subclasses use these) ──────────────────────────────

    def focal_channel(self, external_account_id: str, chat_id: str) -> str:
        """Return the canonical ``<connector>/<external_account_id>/<chat_id>`` string.

        Outbound tool methods write this to messages they edit/react to;
        the runtime parses it back into ``external_account_id`` /
        ``chat_id`` kwargs on the next call (see
        :func:`_inject_focal_kwargs`).
        """
        return f"{self.connector}/{external_account_id}/{chat_id}"

    # ─── lifecycle hooks (override as needed) ────────────────────────

    async def setup(self, tg: asyncio.TaskGroup) -> None:
        """Override: container-wide init before discovery + tool loops.

        Called once inside :meth:`run` after the SDK client opens and
        after :meth:`_publish_tools_schema`, immediately upon entering
        the TaskGroup that owns the discovery + tool loops.  Use this
        for per-container resources whose lifetime spans every
        connection (e.g. a shared signal-cli daemon serving multiple
        accounts) — spawn any long-running tasks via ``tg.create_task``
        so an unhandled crash propagates and tears the container down,
        rather than silently stalling inbound delivery.
        Default is a no-op.
        """
        del tg

    async def serve_connection(self, connection_id: str, secrets: dict[str, str]) -> None:
        """Override: per-connection long-running platform task.

        Spawned when the discovery SSE emits ``added`` for this
        ``connection_id``; cancelled when ``removed``.  The default
        is a no-op block — connectors that only respond to outbound
        tool calls (no inbound platform feed) leave it as-is.

        Implementations with an inbound transport must call
        :meth:`mark_transport_ready` only after that transport can receive.
        Until then the container heartbeat is withheld.  The default has no
        inbound transport, so it becomes ready immediately.

        ``secrets`` is the per-connection decrypted credentials dict.
        Cached at spawn time — if operators rotate secrets, the
        operator restarts the runtime container to pick them up.
        """
        del secrets
        self.mark_transport_ready(connection_id)
        await asyncio.Event().wait()  # block forever

    def mark_transport_ready(self, connection_id: str) -> None:
        """Confirm that a discovered connection's inbound transport can receive."""
        # Production always registers the discovery state before spawning the
        # serve task.  Keeping direct ``serve_connection`` calls harmless is
        # useful for connector-level tests and embedding without manufacturing
        # a health claim for an undiscovered connection.
        state = self._connections.get(connection_id)
        if state is not None:
            state.serve_status = "serving"

    async def teardown(self) -> None:
        """Override: cleanup before the runner exits."""

    # ── test-coordination primitives ──────────────────────────────────

    async def wait_ready(self, deadline: float = 30.0) -> None:
        """Block until all three background loops have opened their SSE streams.

        Specifically: each of the discovery, tool, and management-call loops has
        received the synthetic ``"_open"`` event the SDK's
        :func:`aios_sdk.streaming._stream_sse` yields right after
        ``response.raise_for_status()`` succeeds — i.e. the HTTP handshake
        returned 2xx headers.  Since the server-side ``listen_for_*`` setup
        runs in the route handler BEFORE ``EventSourceResponse`` is constructed
        (issue #376), 2xx headers imply the LISTEN connection is already
        established and any subsequent NOTIFY is queued.

        We deliberately do NOT depend on a server-emitted ``"connected"``
        event yielded before backfill, because yielding from an sse-starlette
        generator before any natural data chunk has surfaced an "ASGI callable
        returned without completing response" failure mode in CI (see aios#366
        commit-message archaeology).

        Caveat for test authors: in tests that use an in-process uvicorn
        fixture, watch for the cross-test ``sse_starlette.AppStatus.should_exit``
        contamination noted in :mod:`tests.conftest`
        (``_reset_sse_starlette_shutdown_state``); without that reset, every
        SSE handshake after the first fixture teardown can be cancelled
        immediately by the library's shutdown watcher.

        The default deadline is 30 s — comfortable headroom over worst-case
        healthy CI scheduling (LISTEN preflight is now a single asyncpg
        connect + add_listener inside the route handler, on the order of
        tens of milliseconds in steady state).

        Raises ``TimeoutError`` if the loops have not all reached the live
        phase within ``deadline`` seconds.  Intended for test coordination.
        """
        await asyncio.wait_for(self._all_loops_live.wait(), timeout=deadline)

    async def wait_connection_served(self, connection_id: str, deadline: float = 30.0) -> None:
        """Block until serve_connection has been spawned for connection_id.

        The discovery loop must receive and process the ``added`` event for
        ``connection_id`` before this returns.  Default deadline 30 s
        matches :meth:`wait_ready`'s so callers don't need to think about
        which is tighter; the SSE handshake itself is preflighted in the
        route handler now (#376) so the discovery loop sees backfill
        immediately after 2xx.

        Raises ``TimeoutError`` if the connection is not added within
        ``deadline`` seconds.  Intended for test coordination.
        """
        event = self._connection_served.setdefault(connection_id, asyncio.Event())
        await asyncio.wait_for(event.wait(), timeout=deadline)

    def _mark_loop_backfilled(self) -> None:
        """Called by each loop once it receives the SDK's ``"_open"`` marker.

        The marker is the SDK's synthetic SSE event yielded as soon as the
        underlying HTTP response returns 2xx headers (see
        :func:`aios_sdk.streaming._stream_sse`).  At that point the server-
        side SSE generator has begun executing and its ``listen_for_*``
        context manager is in the process of registering the LISTEN —
        within a single event-loop iteration any subsequent NOTIFY will be
        delivered.  When all three loops have called this,
        ``_all_loops_live`` is set so :meth:`wait_ready` can unblock.

        Using a plain int (not a Lock) is safe: asyncio is single-threaded
        so the increment is atomic within a single event-loop iteration.
        """
        self._loops_backfilled += 1
        if self._loops_backfilled >= 3:
            self._all_loops_live.set()

    async def load_answered(self) -> dict[str, str | None]:
        """Override: persisted tool_call_ids from a previous lifetime.

        Returns a map of ``tool_call_id`` → serialized tool-result payload
        (or ``None`` when no result was persisted).  Default ``{}``.
        """
        return {}

    async def save_answered(self, tool_call_id: str, result: str | None = None) -> None:
        """Override: persist a freshly-answered tool_call_id.

        ``result`` is the serialized platform-send result to persist
        alongside the id (``None`` when there is nothing to replay, e.g.
        management calls).  Default no-op.
        """

    async def _mark_answered(self, tool_call_id: str, result: str | None) -> None:
        """Record ``tool_call_id`` as answered and persist its result.

        Co-located with the side-effecting tool body so the persist lands
        *before* the result POST: a POST that fails after a successful
        platform send won't re-run the body on replay.
        """
        self._answered[tool_call_id] = result
        await self.save_answered(tool_call_id, result)

    async def _replay_tool_result(self, client: Client, call: dict[str, Any]) -> None:
        """Re-POST the persisted result for an already-answered call.

        Heals the send-succeeded/result-POST-failed window: the tool body
        already ran (and its side effect happened), so we only re-deliver
        the persisted result.  When no result was persisted (value is
        ``None``) there is nothing to replay and we skip.
        """
        tool_call_id = call.get("tool_call_id", "")
        result = self._answered.get(tool_call_id)
        if result is None:
            return
        await self._post_tool_result(
            client,
            connection_id=call.get("connection_id", ""),
            session_id=call.get("session_id", ""),
            tool_call_id=tool_call_id,
            content=result,
        )

    # ─── connector → aios glue ───────────────────────────────────────

    async def emit_inbound(
        self,
        *,
        connection_id: str,
        chat_id: str,
        sender: dict[str, Any],
        content: str,
        attachments: Sequence[tuple[str, bytes | BinaryIO, str]] | None = None,
        metadata: dict[str, Any] | None = None,
        timestamp: str | None = None,
        event_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Forward a platform inbound to aios for ``connection_id``.

        Idempotent on ``event_id``.  ``attachments`` is a list of
        ``(filename, payload, content_type)`` tuples that ride as
        multipart parts.  ``payload`` is either ``bytes`` or an open,
        seekable binary file handle (aios#2563): httpx streams a file
        handle in fixed-size chunks (re-``seek(0)``-ing it before each
        render), so a 50 MiB document is never held whole in connector
        memory.  The CALLER owns handle lifetime — this method never
        closes them; close them in a ``finally`` after it returns/raises.

        HTTP errors other than ``401`` / ``403`` drop the envelope and
        return ``None`` so one bad inbound or transient API outage cannot
        tear down the connection feed. Authentication failures still raise
        because the runtime token is globally revoked or misconfigured.
        Callers that need the bad-envelope to surface (e.g. integration-test tools
        that want loud validation failures) check for ``None`` and
        raise themselves.
        """
        client = self._require_client()
        eid = event_id or str(ULID())
        log.info(
            "connector.inbound",
            connector=self.connector,
            connection_id=connection_id,
            chat_id=chat_id,
            sender=sender,
            content_len=len(content),
            attachment_count=len(attachments or []),
            event_id=eid,
        )
        # Hand-rolled multipart: the generated body's ``attachments``
        # field shape ``list[str]`` from the openapi spec (FastAPI's
        # ``UploadFile`` parts don't survive the schema round-trip),
        # so we POST directly via the underlying httpx client.
        files: list[tuple[str, tuple[str | None, bytes | BinaryIO, str]]] = [
            ("connection_id", (None, connection_id.encode(), "text/plain")),
            ("event_id", (None, eid.encode(), "text/plain")),
            ("chat_id", (None, chat_id.encode(), "text/plain")),
            ("content", (None, content.encode(), "text/plain")),
            ("sender", (None, json.dumps(sender).encode(), "text/plain")),
        ]
        if metadata is not None:
            files.append(("metadata", (None, json.dumps(metadata).encode(), "text/plain")))
        if timestamp is not None:
            files.append(("timestamp", (None, timestamp.encode(), "text/plain")))
        for filename, blob, content_type in attachments or []:
            files.append(("attachments", (filename, blob, content_type)))

        response = await client.get_async_httpx_client().post(
            "/v1/connectors/runtime/inbound",
            files=files,
        )
        if response.is_error:
            # ``response.raise_for_status()`` discards the body, which is
            # exactly where FastAPI's validation diagnostics live for a 422
            # (and where our error envelope lives for everything else).  Log
            # the body verbatim so the operator has the field path /
            # message in the container log instead of just the bare status
            # + URL from ``httpx.HTTPStatusError``.
            sc = response.status_code
            log.warning(
                "connector.inbound.failed",
                status_code=sc,
                event_id=eid,
                connection_id=connection_id,
                body=response.text[:2000],
            )
            if _is_fatal_inbound_status(sc):
                response.raise_for_status()
            # A REFUSAL IS NOT A DELIVERY. Returning a bare ``None`` made an
            # admission refusal byte-identical to a transient API blip, so a
            # held-for-approval human's message vanished with nobody able to
            # act on it (the aios#2102 class). Parse the server's
            # machine-readable ``drop_reason`` out of the error envelope and
            # hand it to an overridable hook BEFORE dropping, so a connector
            # that can talk back to the sender has something to branch on.
            await self._dispatch_inbound_refused(
                connection_id=connection_id,
                chat_id=chat_id,
                event_id=eid,
                status_code=sc,
                body=response.text[:2000],
            )
            return None
        return dict(response.json())

    @staticmethod
    def _parse_drop_reason(body: str) -> str | None:
        """Pull ``error.detail.drop_reason`` out of an aios error envelope.

        Total by construction: a non-JSON / unexpected body yields ``None``
        rather than raising inside the drop path.
        """
        try:
            payload = json.loads(body)
        except (ValueError, TypeError):
            return None
        if not isinstance(payload, dict):
            return None
        error = payload.get("error")
        if not isinstance(error, dict):
            return None
        detail = error.get("detail")
        if not isinstance(detail, dict):
            return None
        reason = detail.get("drop_reason")
        return reason if isinstance(reason, str) else None

    async def _dispatch_inbound_refused(
        self,
        *,
        connection_id: str,
        chat_id: str,
        event_id: str,
        status_code: int,
        body: str,
    ) -> None:
        """Log the structured refusal, then invoke the subclass hook.

        The hook is best-effort: an exception raised by a subclass's
        :meth:`on_inbound_refused` must not escalate a routine per-envelope
        drop into a task-group teardown that kills sibling connections.
        """
        drop_reason = self._parse_drop_reason(body)
        log.warning(
            "connector.inbound.refused",
            connector=self.connector,
            connection_id=connection_id,
            chat_id=chat_id,
            event_id=event_id,
            status_code=status_code,
            drop_reason=drop_reason,
        )
        try:
            await self.on_inbound_refused(
                connection_id=connection_id,
                chat_id=chat_id,
                event_id=event_id,
                status_code=status_code,
                drop_reason=drop_reason,
            )
        except Exception:  # pragma: no cover - defensive
            log.exception(
                "connector.inbound.refused_hook_failed",
                connection_id=connection_id,
                chat_id=chat_id,
                event_id=event_id,
            )

    async def on_inbound_refused(
        self,
        *,
        connection_id: str,
        chat_id: str,
        event_id: str,
        status_code: int,
        drop_reason: str | None,
    ) -> None:
        """Called when aios REFUSED an inbound (non-fatal 4xx/5xx).

        Overridable seam so a refusal is distinguishable from a delivery at
        the connector. ``drop_reason`` is the server's machine-readable
        reason — notably ``"pending_approval"`` (the sender is held awaiting
        an operator's audited approval) versus ``"denied_by_policy"`` (a flat
        denial) versus ``None`` (a transient/unparseable failure).

        The default implementation does nothing beyond the structured
        ``connector.inbound.refused`` log emitted by the caller. Telling the
        HUMAN SENDER is deliberately NOT done here — an auto-reply to an
        unapproved stranger is an outbound side effect with its own
        abuse/spam-amplification and per-platform-consent questions, and is
        tracked separately (see eumemic/aios#2147).
        """
        return None

    async def emit_lifecycle(
        self,
        *,
        connection_id: str,
        event: str,
        reason: str | None = None,
        data: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Append a ``kind=lifecycle`` event onto each session bound to
        ``connection_id``.

        Use for connection-broken signals the model needs to see in its
        context (e.g. "whatsapp.connection.lost" with reason
        "daemon_crashed" or "peer_logout") so it doesn't silently send
        into the void.  Returns the appended-session-ids payload, or
        ``None`` when the API returned a non-fatal 4xx (matching
        :meth:`emit_inbound`'s drop-don't-raise stance).
        """
        client = self._require_client()
        log.info(
            "connector.lifecycle",
            connector=self.connector,
            connection_id=connection_id,
            lifecycle_event=event,
            reason=reason,
        )
        body: dict[str, Any] = {
            "connection_id": connection_id,
            "event": event,
        }
        if reason is not None:
            body["reason"] = reason
        if data is not None:
            body["data"] = data
        response = await client.get_async_httpx_client().post(
            "/v1/connectors/runtime/lifecycle",
            json=body,
        )
        if response.is_error:
            sc = response.status_code
            log.warning(
                "connector.lifecycle.failed",
                status_code=sc,
                connection_id=connection_id,
                lifecycle_event=event,
                body=response.text[:2000],
            )
            if _is_fatal_inbound_status(sc):
                response.raise_for_status()
            return None
        return dict(response.json())

    async def emit_session_lifecycle(
        self,
        *,
        connection_id: str,
        session_id: str,
        event: str,
        reason: str | None = None,
        data: dict[str, Any] | None = None,
        wake: bool = False,
    ) -> dict[str, Any] | None:
        """Append a ``kind=lifecycle`` event onto **one** session bound to
        ``connection_id`` (#1261), optionally waking it.

        The per-session-targeted sibling of :meth:`emit_lifecycle`: where that
        broadcasts a transport-down notice across every bound session, this
        targets a single ``session_id``. Used when a fact concerns one
        conversation, not the whole connection — e.g. a carrier-block /
        delivery failure that must reach the *originating* session
        (``event="connector_delivery_failed"``, ``wake=True``) rather than be
        broadcast.

        Set ``wake=True`` to make the failure wake the session (stimulus-
        bearing) instead of merely being visible on its next turn. Returns the
        appended-session payload, or ``None`` when the API returned a non-fatal
        4xx (matching :meth:`emit_inbound`/:meth:`emit_lifecycle`'s
        drop-don't-raise stance).
        """
        client = self._require_client()
        log.info(
            "connector.session_lifecycle",
            connector=self.connector,
            connection_id=connection_id,
            session_id=session_id,
            lifecycle_event=event,
            reason=reason,
            wake=wake,
        )
        body: dict[str, Any] = {
            "connection_id": connection_id,
            "session_id": session_id,
            "event": event,
            "wake": wake,
        }
        if reason is not None:
            body["reason"] = reason
        if data is not None:
            body["data"] = data
        response = await client.get_async_httpx_client().post(
            "/v1/connectors/runtime/session-lifecycle",
            json=body,
        )
        if response.is_error:
            sc = response.status_code
            log.warning(
                "connector.session_lifecycle.failed",
                status_code=sc,
                connection_id=connection_id,
                session_id=session_id,
                lifecycle_event=event,
                body=response.text[:2000],
            )
            if _is_fatal_inbound_status(sc):
                response.raise_for_status()
            return None
        return dict(response.json())

    async def emit_chat_lifecycle(
        self,
        *,
        connection_id: str,
        chat_id: str,
        event: str,
        reason: str | None = None,
        data: dict[str, Any] | None = None,
        wake: bool = False,
    ) -> dict[str, Any] | None:
        """Append a ``kind=lifecycle`` event onto the single session that
        ``chat_id`` resolves to on ``connection_id`` (#1260), optionally
        waking it.

        The routing-key sibling of :meth:`emit_session_lifecycle`: where that
        needs the resolved ``session_id``, this carries the connector's
        per-peer routing key (``chat_id``) and lets AIOS resolve it through
        the connection's per-chat binding. Use when a fact concerns one peer
        and the connector knows the routing key but not the session — e.g. a
        Twilio status callback that has the peer number (→ ``chat_id``) but
        not the AIOS ``session_id``.

        Set ``wake=True`` to make the failure wake the originating session
        (stimulus-bearing) instead of merely being visible on its next turn.
        Returns the appended-session payload (including the resolved
        ``session_id``), or ``None`` when the API returned a non-fatal 4xx —
        notably a ``404`` when the ``chat_id`` has no bound session on the
        connection (a correlation gap is dropped, not raised), matching
        :meth:`emit_inbound`/:meth:`emit_lifecycle`'s drop-don't-raise stance.
        """
        client = self._require_client()
        log.info(
            "connector.chat_lifecycle",
            connector=self.connector,
            connection_id=connection_id,
            chat_id=chat_id,
            lifecycle_event=event,
            reason=reason,
            wake=wake,
        )
        body: dict[str, Any] = {
            "connection_id": connection_id,
            "chat_id": chat_id,
            "event": event,
            "wake": wake,
        }
        if reason is not None:
            body["reason"] = reason
        if data is not None:
            body["data"] = data
        response = await client.get_async_httpx_client().post(
            "/v1/connectors/runtime/chat-lifecycle",
            json=body,
        )
        if response.is_error:
            sc = response.status_code
            log.warning(
                "connector.chat_lifecycle.failed",
                status_code=sc,
                connection_id=connection_id,
                chat_id=chat_id,
                lifecycle_event=event,
                body=response.text[:2000],
            )
            if _is_fatal_inbound_status(sc):
                response.raise_for_status()
            return None
        return dict(response.json())

    # ─── delivery / edit acks (#1341) ────────────────────────────────

    async def ack_delivered(
        self,
        *,
        connection_id: str,
        session_id: str,
        platform_message_id: str,
        tool_call_id: str | None = None,
        wake: bool = False,
    ) -> dict[str, Any] | None:
        """Tell the originating ``session_id`` that an outbound the model
        consciously sent was confirmed delivered by the platform (#1341).

        The success-path complement to a ``connector_delivery_failed`` emit: a
        thin wrapper over :meth:`emit_session_lifecycle` that supplies the
        reserved ``event="connector_message_delivered"`` and carries the
        platform correlation ids in ``data``. Informational by default
        (``wake=False``) — the model reads the ack on its next turn rather than
        being woken. Inherits the drop-don't-raise posture: a non-fatal 4xx →
        ``None``; a fatal status re-raises.
        """
        return await self.emit_session_lifecycle(
            connection_id=connection_id,
            session_id=session_id,
            event="connector_message_delivered",
            data={"platform_message_id": platform_message_id, "tool_call_id": tool_call_id},
            wake=wake,
        )

    async def ack_edited(
        self,
        *,
        connection_id: str,
        session_id: str,
        platform_message_id: str,
        tool_call_id: str | None = None,
        wake: bool = False,
    ) -> dict[str, Any] | None:
        """Tell the originating ``session_id`` that an edit the model made to a
        prior outbound landed on the platform (#1341).

        Identical to :meth:`ack_delivered` but supplies the reserved
        ``event="connector_message_edited"``. Informational by default
        (``wake=False``); the edit-FAILED case is expressed as
        ``connector_delivery_failed`` + ``wake=True`` (#1308), not here.
        """
        return await self.emit_session_lifecycle(
            connection_id=connection_id,
            session_id=session_id,
            event="connector_message_edited",
            data={"platform_message_id": platform_message_id, "tool_call_id": tool_call_id},
            wake=wake,
        )

    async def ack_delivered_chat(
        self,
        *,
        connection_id: str,
        chat_id: str,
        platform_message_id: str,
        tool_call_id: str | None = None,
        wake: bool = False,
    ) -> dict[str, Any] | None:
        """Routing-key (``chat_id``) variant of :meth:`ack_delivered` (#1341).

        A thin wrapper over :meth:`emit_chat_lifecycle` for connectors that
        know the per-peer routing key but not the resolved ``session_id`` (e.g.
        a Twilio status callback). A ``chat_id`` with no bound session 404s,
        dropped to ``None`` (drop-don't-raise).
        """
        return await self.emit_chat_lifecycle(
            connection_id=connection_id,
            chat_id=chat_id,
            event="connector_message_delivered",
            data={"platform_message_id": platform_message_id, "tool_call_id": tool_call_id},
            wake=wake,
        )

    async def ack_edited_chat(
        self,
        *,
        connection_id: str,
        chat_id: str,
        platform_message_id: str,
        tool_call_id: str | None = None,
        wake: bool = False,
    ) -> dict[str, Any] | None:
        """Routing-key (``chat_id``) variant of :meth:`ack_edited` (#1341)."""
        return await self.emit_chat_lifecycle(
            connection_id=connection_id,
            chat_id=chat_id,
            event="connector_message_edited",
            data={"platform_message_id": platform_message_id, "tool_call_id": tool_call_id},
            wake=wake,
        )

    # ─── runner ──────────────────────────────────────────────────────

    async def run_until_stopped(self, *, install_signal_handlers: bool = True) -> None:
        """Run the connector until SIGINT/SIGTERM (or cancelled).

        Wraps :meth:`run` with a process-level stop signal: a SIGTERM
        (the Docker stop signal) or SIGINT (Ctrl-C) cancels the run
        task cleanly so :meth:`teardown` fires.  ``asyncio.run`` traps
        SIGINT by default but **not** SIGTERM — without this handler,
        ``docker stop`` would kill Python before subclasses get a
        chance to clean up subprocesses, sockets, etc.  Pass
        ``install_signal_handlers=False`` from tests that drive
        cancellation directly.
        """
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        signals = (_signal.SIGINT, _signal.SIGTERM) if install_signal_handlers else ()
        for sig in signals:
            loop.add_signal_handler(sig, stop.set)
        run_task = asyncio.create_task(self.run(), name=f"aios-{self.connector}-run")
        stop_task = asyncio.create_task(stop.wait(), name=f"aios-{self.connector}-stop-wait")
        try:
            await asyncio.wait({run_task, stop_task}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            # Removing handlers in the finally lets embedded callers
            # invoke ``run_until_stopped`` multiple times without the
            # previous ``stop.set`` target outliving its Event.
            for sig in signals:
                with contextlib.suppress(NotImplementedError, ValueError):
                    loop.remove_signal_handler(sig)
            stop_task.cancel()
            if not run_task.done():
                run_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await run_task

    async def run(self) -> None:
        """Open the client, publish tools, race discovery + tool loops."""
        async with Client(base_url=self._base_url, token=self._token) as client:
            self._client = client
            self._answered = await self.load_answered()
            await self._publish_tools_schema()
            heartbeat_path = resolve_heartbeat_path()
            heartbeat_task = asyncio.create_task(
                self._heartbeat_loop(heartbeat_path), name="aios-connector-heartbeat"
            )
            try:
                async with asyncio.TaskGroup() as tg:
                    # ``setup()`` registers any container-wide long-running
                    # tasks under this TG so their crashes propagate and
                    # tear the container down, rather than silently
                    # stalling inbound delivery.
                    await self.setup(tg)
                    tg.create_task(self._discovery_loop(tg), name="aios-discovery")
                    tg.create_task(self._tool_loop(), name="aios-tool-loop")
                    tg.create_task(self._management_call_loop(), name="aios-management-loop")
                    self._ready_event.set()  # all background loops scheduled
            finally:
                heartbeat_task.cancel()
                # The loop supervises its own iterations, but a heartbeat failure
                # must NEVER skip the shutdown sequence below (stale-dating,
                # lifecycle resets, teardown). Log any non-cancellation error
                # instead of letting it escape this finally block.
                try:
                    await heartbeat_task
                except asyncio.CancelledError:
                    pass
                except Exception:
                    log.exception("connector.heartbeat.task_failed", path=str(heartbeat_path))
                # Back-date our own heartbeat inode to STALE (never unlink it,
                # which could race an operator replacement) so the container
                # probe fails immediately and a successor process can reclaim the
                # now-stale inode instead of inheriting our fresh "all healthy"
                # snapshot. See _remove_owned_heartbeat / F1.
                await self._remove_owned_heartbeat(heartbeat_path)
                self._ready_event.clear()
                self._all_loops_live.clear()
                self._loops_backfilled = 0
                # Reset each event rather than replacing the dict, so callers
                # holding existing Event references are not orphaned on re-run.
                for event in self._connection_served.values():
                    event.clear()
                await self.teardown()

    @staticmethod
    def _claim_heartbeat(
        path: Path, payload: bytes = b"", touch_mtime: bool = True
    ) -> tuple[int, int, bytes | None] | None:
        """Create or safely recover a stale heartbeat.

        Payload claims are prepared in an unnamed ``O_TMPFILE`` inode (or, on
        filesystems that refuse it such as overlayfs, a named staging file in a
        private directory) and linked into place only when complete. Recovery
        atomically exchanges that claimant with the locked stale inode, revoking
        the former ownership generation.
        """
        if not payload:
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
            try:
                fd = os.open(path, flags, 0o666)
            except FileExistsError:
                return None
            try:
                nonce = _stamp_owner_nonce(fd)
                stat = os.fstat(fd)
                if touch_mtime:
                    os.utime(fd, None)
                else:
                    stale = time.time() - heartbeat_max_age_seconds() - 1
                    os.utime(fd, (stale, stale))
                identity = (stat.st_dev, stat.st_ino, nonce)
                # The claim is only valid if the public pathname still resolves
                # to the inode we just created. An operator (or a racing peer)
                # can unlink our name and drop a replacement inode in its place
                # after O_CREAT|O_EXCL succeeds; returning here anyway would
                # record ownership of an inode no longer reachable through the
                # heartbeat path, so every later refresh would silently target a
                # file no consumer reads. Treat a missing or replaced pathname as
                # claim failure and relinquish it.
                try:
                    published = os.stat(path)
                except FileNotFoundError:
                    return None
                if (published.st_dev, published.st_ino) != identity[:2]:
                    return None
                return identity
            finally:
                os.close(fd)

        try:
            fd, staging = _open_heartbeat_inode(path.parent)
        except OSError:
            # Neither an unnamed inode nor a private named staging file can be
            # created here. Refuse the claim rather than expose partial content.
            return None
        try:
            return HttpConnector._claim_prepared_heartbeat(path, fd, payload, touch_mtime)
        finally:
            # The published inode (if any) keeps its public link; this only
            # drops the private staging name, on success and failure alike.
            _discard_heartbeat_staging(staging)

    @staticmethod
    def _claim_prepared_heartbeat(
        path: Path, fd: int, payload: bytes, touch_mtime: bool
    ) -> tuple[int, int, bytes | None] | None:
        """Publish ``fd`` (an unpublished heartbeat inode) at ``path``. Closes ``fd``.

        ``fd`` names no public path. It is either an unnamed ``O_TMPFILE``
        inode or a named staging file in a private directory. Publication links
        the inode behind the DESCRIPTOR (through ``/proc/self/fd``), never a
        pathname, so both forms publish exactly the complete inode we wrote.
        """
        try:
            os.write(fd, payload)
            os.fsync(fd)
            nonce = _stamp_owner_nonce(fd)
            if not touch_mtime:
                stale = time.time() - heartbeat_max_age_seconds() - 1
                os.utime(fd, (stale, stale))
            try:
                _link_unnamed_file(fd, path)
            except FileExistsError:
                claimant_fd = os.dup(fd)
            except OSError:
                return None
            else:
                stat = os.fstat(fd)
                return (stat.st_dev, stat.st_ino, nonce)
        finally:
            os.close(fd)

        # The public name already exists. Lock its inode while deciding whether
        # it is stale, then atomically exchange it for the fully prepared claimant.
        # Replacing the inode establishes a new ownership generation: a paused old
        # owner can no longer satisfy _refresh_heartbeat's identity check.
        staging_path: Path | None = None
        staging_dir: Path | None = None
        try:
            flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
            try:
                existing_fd = os.open(path, flags)
            except OSError:
                return None
            try:
                fcntl.flock(existing_fd, fcntl.LOCK_EX)
                stat = os.fstat(existing_fd)
                incumbent_identity = (stat.st_dev, stat.st_ino)
                if time.time() - stat.st_mtime <= heartbeat_max_age_seconds():
                    return None
                # Age alone never proves AIOS owns the incumbent. A regular file
                # we cannot positively identify as an AIOS heartbeat is foreign
                # (e.g. operator data at a mis-set path): refuse the claim and
                # leave it byte-for-byte intact at the public path, since the
                # stale-reclaim below would otherwise unlink it.
                if not _stat.S_ISREG(stat.st_mode) or not _is_aios_heartbeat_inode(existing_fd):
                    return None
                try:
                    published = os.stat(path)
                except FileNotFoundError:
                    return None
                if (published.st_dev, published.st_ino) != incumbent_identity:
                    return None

                # This test checkpoint occurs before publication and only touches
                # the claimant. Re-check the incumbent afterwards so a peer which
                # refreshed it while it was considered stale wins the race.
                os.ftruncate(claimant_fd, os.fstat(claimant_fd).st_size)
                claimant_nonce = _stamp_owner_nonce(claimant_fd)
                if not touch_mtime:
                    stale = time.time() - heartbeat_max_age_seconds() - 1
                    os.utime(claimant_fd, (stale, stale))
                guarded = os.fstat(existing_fd)
                if time.time() - guarded.st_mtime <= heartbeat_max_age_seconds():
                    return None
                # Re-verify authorship at the final checkpoint: an in-place
                # rewrite by a non-AIOS writer must not be reclaimed either.
                if not _is_aios_heartbeat_inode(existing_fd):
                    return None
                try:
                    current = os.stat(path)
                except FileNotFoundError:
                    return None
                if (current.st_dev, current.st_ino) != incumbent_identity:
                    return None

                # renameat2 cannot exchange an unnamed inode directly. Put its
                # temporary link in a private directory rather than directly in
                # the shared heartbeat directory. The private namespace gives us
                # exclusive control of the exchanged name, so the displaced inode
                # can be reclaimed without a stat-to-unlink race.
                try:
                    staging_dir = Path(tempfile.mkdtemp(prefix=f".{path.name}.", dir=path.parent))
                    staging_path = staging_dir / "claimant"
                    _link_unnamed_file(claimant_fd, staging_path)
                except OSError:
                    return None
                if not _rename_exchange(staging_path, path):
                    return None

                claimant_stat = os.fstat(claimant_fd)
                claimant_identity = (claimant_stat.st_dev, claimant_stat.st_ino)
                try:
                    displaced = os.stat(staging_path)
                    public = os.stat(path)
                except FileNotFoundError:
                    return None
                displaced_identity = (displaced.st_dev, displaced.st_ino)
                public_identity = (public.st_dev, public.st_ino)
                if (
                    public_identity != claimant_identity
                    or displaced_identity != incumbent_identity
                    or time.time() - displaced.st_mtime <= heartbeat_max_age_seconds()
                ):
                    # The pathname was replaced or the incumbent refreshed at the
                    # exchange boundary. When an independent replacement was swept
                    # into staging AND our claimant is still published, swap it
                    # back so the operator's file returns to the public path; our
                    # claimant then lands in staging where the identity-guarded
                    # reclaim unlinks it. Never overwrite a replacement that
                    # already won the path.
                    if (
                        public_identity == claimant_identity
                        and displaced_identity != incumbent_identity
                    ):
                        _rename_exchange(staging_path, path)
                    return None
                return (claimant_stat.st_dev, claimant_stat.st_ino, claimant_nonce)
            finally:
                os.close(existing_fd)
        finally:
            # Only our own inodes -- the claimant and the stale incumbent we
            # displaced -- may be unlinked. A foreign inode that a racing
            # replacement swept into staging is restored to the public path,
            # never destroyed. incumbent_identity is always defined here; the
            # claimant identity is read from its still-open descriptor.
            if staging_path is not None:
                claimant_now = os.fstat(claimant_fd)
                _reclaim_staging_inode(
                    staging_path,
                    path,
                    {(claimant_now.st_dev, claimant_now.st_ino), incumbent_identity},
                )
            if staging_dir is not None:
                with contextlib.suppress(FileNotFoundError, OSError):
                    staging_dir.rmdir()
            os.close(claimant_fd)

    @staticmethod
    def _refresh_heartbeat(
        path: Path,
        identity: tuple[int, int, bytes | None],
        payload: bytes = b"",
        touch_mtime: bool = True,
    ) -> tuple[int, int, bytes | None] | None:
        """Refresh only the inode previously claimed by this process.

        Returns the identity of the inode now published at ``path`` (the same
        one when the refresh was a no-op, or the NEW inode when the content was
        replaced), or ``None`` when the pathname no longer safely identifies our
        inode and ownership must be relinquished.

        ``touch_mtime`` separates the two signals the heartbeat carries: the
        file CONTENT (which connections are healthy) and its FRESHNESS (mtime,
        which the container probe ages out). During a whole-runtime outage the
        current content must still be written — so the out-of-container
        connector-liveness detector reads the true all-unhealthy state instead
        of a frozen all-healthy payload — while the mtime is deliberately left
        stale so Docker's own HEALTHCHECK ages the file out and marks the
        runtime unhealthy.

        When ``touch_mtime`` is False the content is written at most once per
        change: if the on-disk bytes already equal ``payload`` the file is left
        entirely untouched, so repeated fail-closed iterations neither rewrite
        nor perturb the frozen mtime. When a write is required the prior
        timestamps are carried onto the replacement so the freshness signal
        keeps aging.

        Publication is ATOMIC: a fully populated ``O_TMPFILE`` inode is exchanged
        into ``path`` with ``RENAME_EXCHANGE`` rather than truncating the live
        inode in place. The healthcheck reader does not (and portably cannot be
        made to) acquire the writer ``flock``, so an in-place ``ftruncate`` +
        ``os.write`` made a fresh but EMPTY/partial heartbeat externally visible
        during every refresh. Exchanging a complete inode means a concurrent
        unlocked reader observes only the prior complete snapshot or the new
        complete snapshot -- never a torn one.
        """
        # The refresh path no longer truncates in place, so it only needs to
        # stat and (for the fail-closed idempotency check) read the incumbent.
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(path, flags)
        except OSError:
            # Missing paths and safe-open refusals (for example O_NOFOLLOW
            # rejecting a symlink replacement with ELOOP) mean the pathname no
            # longer safely identifies our inode. Relinquish it and retry later
            # without following or mutating the replacement.
            return None
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            stat = os.fstat(fd)
            # Identity is (st_dev, st_ino, nonce). The inode number alone is not
            # a stable ownership token because atomic publication frees the old
            # inode and the filesystem can recycle its number; the nonce, stamped
            # afresh onto every published inode, revokes a paused former owner
            # whose recycled number would otherwise match.
            if (stat.st_dev, stat.st_ino) != identity[:2]:
                return None
            if _read_owner_nonce(fd) != identity[2]:
                return None
            try:
                published = os.stat(path)
            except FileNotFoundError:
                return None
            if (published.st_dev, published.st_ino) != identity[:2]:
                return None
            if not touch_mtime:
                # Idempotent content correction: only write (and only disturb
                # the file at all) when the current bytes differ. This keeps the
                # mtime genuinely frozen across repeated fail-closed iterations
                # instead of rewriting-and-restoring on every pass.
                current = os.read(fd, len(payload) + 1)
                if current == payload:
                    return identity
            prior = (stat.st_atime_ns, stat.st_mtime_ns)
            return HttpConnector._publish_heartbeat_replacement(
                path, identity, payload, touch_mtime, prior
            )
        except OSError:
            # Any failing filesystem step (flock, read, write, fsync, utime,
            # linkat, ...) means the refresh was NOT published. Report that
            # instead of raising, so the heartbeat loop keeps running and tries
            # again on the next interval.
            return None
        finally:
            with contextlib.suppress(OSError):
                os.close(fd)

    @staticmethod
    def _publish_heartbeat_replacement(
        path: Path,
        identity: tuple[int, int, bytes | None],
        payload: bytes,
        touch_mtime: bool,
        prior: tuple[int, int],
    ) -> tuple[int, int, bytes | None] | None:
        """Atomically replace the owned heartbeat inode with a complete snapshot.

        The caller holds ``flock`` on the incumbent inode and has verified it is
        still the one published at ``path``. Prepare the new content in an
        unnamed ``O_TMPFILE`` inode (or, where the filesystem refuses that, a
        named staging file in a private directory; see
        ``_open_heartbeat_inode``), link it into a private staging directory,
        and ``RENAME_EXCHANGE`` it into ``path`` so an unlocked reader can only
        ever observe one whole inode. Returns the new inode identity, or ``None``
        when atomic publication is unavailable or the pathname was replaced.
        """
        try:
            new_fd, prestaged = _open_heartbeat_inode(path.parent)
        except OSError:
            # No atomic-publication primitive on this filesystem. Refuse rather
            # than fall back to an in-place truncate that exposes torn content.
            return None
        try:
            return HttpConnector._exchange_prepared_heartbeat(
                path, identity, payload, touch_mtime, prior, new_fd
            )
        finally:
            _discard_heartbeat_staging(prestaged)

    @staticmethod
    def _exchange_prepared_heartbeat(
        path: Path,
        identity: tuple[int, int, bytes | None],
        payload: bytes,
        touch_mtime: bool,
        prior: tuple[int, int],
        new_fd: int,
    ) -> tuple[int, int, bytes | None] | None:
        """Fill ``new_fd`` and exchange it into ``path``. Closes ``new_fd``."""
        staging_dir: Path | None = None
        staging_path: Path | None = None
        # Bound before the try so the cleanup in ``finally`` never references an
        # unassigned local when an early filesystem step (write, fsync, utime,
        # mkdtemp, linkat) fails. An UnboundLocalError there escaped the refresh
        # and killed the detached heartbeat task for good.
        new_identity: tuple[int, int] | None = None
        try:
            if payload:
                os.write(new_fd, payload)
            os.fsync(new_fd)
            if touch_mtime:
                os.utime(new_fd, None)
            else:
                # Carry the incumbent's aging timestamps onto the replacement so
                # the freshness signal keeps advancing toward stale.
                os.utime(new_fd, ns=prior)
            try:
                staging_dir = Path(tempfile.mkdtemp(prefix=f".{path.name}.", dir=path.parent))
                staging_path = staging_dir / "claimant"
                _link_unnamed_file(new_fd, staging_path)
            except OSError:
                return None
            new_nonce = _stamp_owner_nonce(new_fd)
            new_stat = os.fstat(new_fd)
            new_identity = (new_stat.st_dev, new_stat.st_ino)
            # Re-check that the incumbent is still exactly the inode we own right
            # before the exchange; never displace an independent replacement. The
            # caller already verified the ownership nonce under flock, so a
            # dev/ino match here is the inode we still hold locked.
            try:
                current = os.stat(path)
            except FileNotFoundError:
                return None
            if (current.st_dev, current.st_ino) != identity[:2]:
                return None
            if not _rename_exchange(staging_path, path):
                return None
            try:
                public = os.stat(path)
                displaced = os.stat(staging_path)
            except FileNotFoundError:
                return None
            if (public.st_dev, public.st_ino) != new_identity or (
                displaced.st_dev,
                displaced.st_ino,
            ) != identity[:2]:
                # The pathname was replaced at the exchange boundary, or we
                # exchanged with something other than the inode we owned. When an
                # independent replacement was swept into staging AND our claimant
                # is still the published inode, swap it back so the operator's
                # file returns to the public path; our claimant then lands in
                # staging where the identity-guarded reclaim unlinks it. Never
                # overwrite an independent replacement that already won the path.
                if (public.st_dev, public.st_ino) == new_identity and (
                    displaced.st_dev,
                    displaced.st_ino,
                ) != identity[:2]:
                    _rename_exchange(staging_path, path)
                return None
            return (new_stat.st_dev, new_stat.st_ino, new_nonce)
        finally:
            # Only our own inodes -- the claimant and the incumbent we displaced
            # -- may be unlinked. A foreign inode that a racing replacement swept
            # into staging is restored to the public path, never destroyed.
            # The claimant identity comes from the still-open descriptor, so it
            # is known even when the failure happened before ``new_identity``
            # was assigned. Cleanup is best-effort: a cleanup failure must never
            # turn a "not published" result into an exception.
            if staging_path is not None:
                owned: set[tuple[int, int]] = {identity[:2]}
                if new_identity is not None:
                    owned.add(new_identity)
                with contextlib.suppress(OSError):
                    claimant_now = os.fstat(new_fd)
                    owned.add((claimant_now.st_dev, claimant_now.st_ino))
                with contextlib.suppress(OSError):
                    _reclaim_staging_inode(staging_path, path, owned)
            if staging_dir is not None:
                with contextlib.suppress(FileNotFoundError, OSError):
                    staging_dir.rmdir()
            with contextlib.suppress(OSError):
                os.close(new_fd)

    async def _remove_owned_heartbeat(self, path: Path) -> None:
        """Relinquish ownership, back-dating our own inode so it reads STALE.

        There is no portable pathname-based unlink operation that can atomically
        require an expected inode, so we do not unlink -- a final stat-to-unlink
        race could delete an operator replacement (see
        ``test_cleanup_refuses_to_unlink_replacement_inode``).

        But merely dropping in-memory ownership and leaving the file untouched is
        the F1 defect: the inode keeps its FRESH mtime and its last (typically
        all-healthy) content, so a successor process that shares the container
        path -- whose own transports are still ``starting`` -- cannot reclaim it
        (``_claim_heartbeat`` refuses a fresh incumbent) and the container probe
        keeps reading the PREDECESSOR's fresh "all healthy" snapshot. A heartbeat
        authored by an earlier process must never count as the current process's
        health.

        So before relinquishing we back-date the mtime of the inode WE STILL OWN
        to stale, under ``flock`` and the same ``(st_dev, st_ino, nonce)``
        identity check the refresh path uses. This (a) makes Docker's freshness
        probe fail immediately and (b) lets the successor reclaim the now-stale
        inode through the identity-checked stale-reclaim path and publish its own
        current state. If the pathname was replaced out from under us (identity
        or nonce mismatch, missing, or a symlink), we touch NOTHING -- an
        independent replacement is never mutated -- and simply relinquish.
        """
        identity = self._heartbeat_identity
        if self._heartbeat_owned and identity is not None:
            await asyncio.to_thread(self._stale_date_owned_heartbeat, path, identity)
        self._heartbeat_owned = False
        self._heartbeat_identity = None

    @staticmethod
    def _still_owns_heartbeat(path: Path, identity: tuple[int, int, bytes | None]) -> bool:
        """Return True when ``path`` still names exactly our owned inode.

        Read-only: checks ``(st_dev, st_ino)`` and the ownership nonce without
        following symlinks. Any error reads as "not owned". Never raises.
        """
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(path, flags)
        except OSError:
            return False
        try:
            stat = os.fstat(fd)
            if (stat.st_dev, stat.st_ino) != identity[:2]:
                return False
            if _read_owner_nonce(fd) != identity[2]:
                return False
            published = os.stat(path)
            return (published.st_dev, published.st_ino) == identity[:2]
        except OSError:
            return False
        finally:
            with contextlib.suppress(OSError):
                os.close(fd)

    @staticmethod
    def _stale_date_owned_heartbeat(path: Path, identity: tuple[int, int, bytes | None]) -> None:
        """Back-date the mtime of an owned heartbeat inode to stale, safely.

        Verifies under ``flock`` that ``path`` still resolves to exactly the
        inode this process published (dev/ino AND ownership nonce) before
        touching it, so a replacement placed at ``path`` is never mutated.
        """
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(path, flags)
        except OSError:
            # Missing, or a symlink replacement rejected by O_NOFOLLOW. The
            # pathname no longer safely names our inode; leave it untouched.
            return
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            stat = os.fstat(fd)
            if (stat.st_dev, stat.st_ino) != identity[:2]:
                return
            if _read_owner_nonce(fd) != identity[2]:
                return
            try:
                published = os.stat(path)
            except FileNotFoundError:
                return
            if (published.st_dev, published.st_ino) != identity[:2]:
                return
            stale = time.time() - heartbeat_max_age_seconds() - 1
            os.utime(fd, (stale, stale))
        finally:
            os.close(fd)

    def _adopt_claimed_identity(self, identity: tuple[int, int, bytes | None] | None) -> None:
        if identity is not None:
            self._heartbeat_owned = True
            self._heartbeat_identity = identity

    def _adopt_refreshed_identity(self, identity: tuple[int, int, bytes | None] | None) -> None:
        # Only a successful publication changes which inode we own. A ``None``
        # result is resolved by the loop's still-owns check; on the shutdown
        # path the old identity is kept and stale-dating re-verifies it anyway.
        if identity is not None:
            self._heartbeat_identity = identity

    async def _publish_heartbeat_in_thread(
        self,
        adopt: Callable[[tuple[int, int, bytes | None] | None], None],
        fn: Callable[..., tuple[int, int, bytes | None] | None],
        *args: object,
    ) -> tuple[int, int, bytes | None] | None:
        """Run a claim/refresh publication in a worker thread, cancel-safely.

        Cancelling the awaiting coroutine does NOT stop the worker thread: a
        publication already in flight still links / RENAME_EXCHANGEs a freshly
        mtimed inode into ``path`` after we return. If shutdown then stale-dated
        only the identity recorded before that publication, the orphaned thread
        would leave the exiting process's fresh "all healthy" snapshot at the
        path for a successor to inherit (F1-regress).

        So on cancellation we keep waiting (shielded, tolerating repeated
        cancels) until the thread has finished, ADOPT whatever identity it
        published via ``adopt`` so ``_remove_owned_heartbeat`` stale-dates the
        inode that is actually at the path, and only then re-raise.
        """
        future = asyncio.ensure_future(asyncio.to_thread(fn, *args))
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            while not future.done():
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.shield(future)
            if not future.cancelled() and future.exception() is None:
                adopt(future.result())
            raise

    async def _heartbeat_loop(self, path: Path) -> None:
        """Publish connector transport health for the container probe.

        An active connection in restart backoff is an unhealthy transport. A
        connector with no active connections remains healthy: archiving is the
        structural declaration that a retired channel is no longer expected to
        carry traffic.
        """
        while True:
            # Supervise every iteration: a failure in heartbeat publication
            # (e.g. the heartbeat directory cannot be created, or an unexpected
            # filesystem error) must neither kill this task silently -- leaving
            # the heartbeat permanently stopped while the connector keeps
            # serving -- nor escape into run()'s shutdown path. Log it (so it is
            # observable while running) and retry on the next interval.
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                # Empty is healthy only after discovery's authoritative fresh
                # snapshot completed. Before that, absence means unknown.
                if self._discovery_cursor is not None:
                    healthy_ids = sorted(
                        connection_id
                        for connection_id, state in self._connections.items()
                        if state.serve_status == "serving"
                    )
                    unhealthy_ids = sorted(set(self._connections) - set(healthy_ids))
                    payload = json.dumps(
                        {
                            "healthy_connection_ids": healthy_ids,
                            "unhealthy_connection_ids": unhealthy_ids,
                        },
                        sort_keys=True,
                    ).encode()
                    # Fail-closed when every active transport is down: the
                    # container probe must go stale so Docker turns the runtime
                    # unhealthy. But withholding the write also leaves the file's
                    # CONTENT frozen at the last (all-healthy) payload, which the
                    # out-of-container connector-liveness detector reads and trusts
                    # — green-washing a whole-runtime outage. So we still write the
                    # current correlated content (neither ID healthy) and only
                    # withhold the freshness signal (mtime) via touch_mtime=False.
                    # A mixed state publishes normally so the healthy sibling stays
                    # visible and the heartbeat stays fresh.
                    fail_closed = bool(unhealthy_ids) and not healthy_ids
                    if self._heartbeat_owned and self._heartbeat_identity is not None:
                        refreshed = await self._publish_heartbeat_in_thread(
                            self._adopt_refreshed_identity,
                            self._refresh_heartbeat,
                            path,
                            self._heartbeat_identity,
                            payload,
                            not fail_closed,
                        )
                        if refreshed is None and await asyncio.to_thread(
                            self._still_owns_heartbeat, path, self._heartbeat_identity
                        ):
                            # Publication failed (e.g. a transient linkat/fsync
                            # error) but the pathname still names exactly our inode.
                            # Keep ownership and retry on the next interval rather
                            # than relinquishing a heartbeat we still hold.
                            pass
                        elif refreshed is None:
                            # The path was replaced after our claim. Relinquish it;
                            # never mutate or later unlink the replacement.
                            self._heartbeat_owned = False
                            self._heartbeat_identity = None
                        else:
                            # Atomic publication swaps in a fresh inode, so adopt the
                            # identity now published at the path (unchanged on a
                            # no-op refresh) for the next identity-checked refresh.
                            self._heartbeat_identity = refreshed
                    elif fail_closed:
                        # No claim yet and every transport is down (e.g. all
                        # connections still `starting` after process launch). We must
                        # NOT manufacture a FRESH heartbeat -- that would tell Docker
                        # the runtime is alive. But withholding the file entirely
                        # leaves the external connector-liveness detector unable to
                        # correlate WHICH connections are unhealthy, so it suppresses
                        # a multi-connection connector's alarm as an ambiguous
                        # sibling failure. So we claim the inode, write the current
                        # all-unhealthy content, and BACKDATE its mtime so Docker's
                        # freshness probe still fails (touch_mtime=False). Freshness
                        # stays stale; attribution is published.
                        try:
                            identity = await self._publish_heartbeat_in_thread(
                                self._adopt_claimed_identity,
                                self._claim_heartbeat,
                                path,
                                payload,
                                False,
                            )
                        except FileNotFoundError:
                            identity = None
                        if identity is not None:
                            self._heartbeat_owned = True
                            self._heartbeat_identity = identity
                    else:
                        try:
                            identity = await self._publish_heartbeat_in_thread(
                                self._adopt_claimed_identity,
                                self._claim_heartbeat,
                                path,
                                payload,
                                True,
                            )
                        except FileNotFoundError:
                            # The path vanished between O_EXCL and opening it. Retry
                            # on the next short heartbeat interval.
                            identity = None
                        if identity is not None:
                            self._heartbeat_owned = True
                            self._heartbeat_identity = identity
            except Exception:
                log.exception("connector.heartbeat.iteration_failed", path=str(path))
            # Optional deterministic synchronization for tests: a hook invoked
            # AFTER each iteration has published (or withheld) the heartbeat and
            # BEFORE the next sleep. Tests set state, await one iteration's
            # completion, then sample -- eliminating the wall-clock race where a
            # scheduled healthy iteration refreshes mtime between a pre-sampled
            # value and the state transition. Production leaves it None.
            if self._heartbeat_iteration_hook is not None:
                await self._heartbeat_iteration_hook()
            await asyncio.sleep(self.HEARTBEAT_INTERVAL)

    async def _publish_tools_schema(self) -> None:
        """Derive a ToolSpec from each ``@tool`` method and PUT the catalog.

        Replaces ``connectors.tools_schema`` for this type wholesale on
        every startup when the runtime token is root-scoped.

        Schema publication is a root-plane write (``PUT
        /v1/connectors/{connector}/tools_schema`` is reserved for the
        root account): a tenant-authed runtime container is *expected*
        to be refused, tolerates the 403, and serves under the stored
        catalog — IaC owns schema updates.  Raising here instead would
        couple container boot to a root-only write and brick every
        connector on a non-root account (the 2026-08-17/18 fleet-wide
        connector outage: migration 0154 re-homed the fleet off root and
        every subsequent connector start died at this call).

        Any other ≥400 still raises: 401 means runtime auth is broken
        and serving would be futile; 5xx crashloops until the api is
        healthy, which is the desired dependency-wait behavior.
        """
        client = self._require_client()
        specs = [derive_tool_spec(name, meta.fn) for name, meta in self._tools.items()]
        body = ToolsSchemaUpdate(
            tools=[ToolsSchemaUpdateToolsItem.from_dict(spec) for spec in specs]
        )
        response = await _put_tools_schema(client=client, connector=self.connector, body=body)
        if response.status_code == 403:
            # Log the derived catalog's identity (hash + names, never the
            # full spec bodies) so an operator can diff it against the
            # stored ``connectors.tools_schema`` when reconciling drift.
            derived_sha256 = hashlib.sha256(
                json.dumps(specs, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            log.warning(
                "connector.tools.publish_forbidden",
                connector=self.connector,
                status_code=response.status_code,
                tool_count=len(specs),
                tool_names=sorted(self._tools.keys()),
                derived_sha256=derived_sha256,
                body=response.content.decode(errors="replace")[:2000],
            )
            return
        if response.status_code >= 400:
            raise RuntimeError(
                f"failed to publish tools schema: {response.status_code} {response.content!r}"
            )
        log.info(
            "connector.tools.published",
            connector=self.connector,
            tool_count=len(specs),
            tool_names=sorted(self._tools.keys()),
        )

    async def _discovery_loop(self, tg: asyncio.TaskGroup) -> None:
        """Tail the connection-discovery SSE; spawn / cancel workers."""
        client = self._require_client()
        backoff = 1.0
        _signalled_ready = False
        while True:
            if self._discovery_cursor is None:
                arm: str | None = "fresh"
                after_change_seq: int | None = None
            else:
                arm = "tail"
                after_change_seq = self._discovery_cursor
            got_reset = False
            # ``fresh`` watermark S₀, buffered until ``snapshot_complete``.
            # Committing it to ``_discovery_cursor`` early would be a loss
            # bug: a mid-snapshot disconnect would resume as
            # ``tail(S₀)`` and permanently skip the snapshot rows that
            # were never streamed.  Only a *complete* view is a valid
            # resume point.
            pending_watermark: int | None = None
            try:
                async for msg in stream_connection_discovery(
                    client.get_async_httpx_client(),
                    self.connector,
                    arm=arm,
                    after_change_seq=after_change_seq,
                ):
                    if msg.event == "_open":
                        # SDK-synthetic marker: the SSE handshake succeeded
                        # (2xx headers received).  The server-side generator
                        # has begun executing; its ``listen_for_*`` context
                        # manager will register LISTEN within microseconds
                        # of the response body's first iteration.  Signal
                        # readiness once on the first successful connection.
                        #
                        # Note: we deliberately do NOT reset ``backoff`` on
                        # ``_open`` — the synthetic event fires before any
                        # server-side state is established, so a 2xx-then-
                        # immediate-disconnect loop should still back off
                        # exponentially.  Resetting only on real messages
                        # ensures CI-side flapping doesn't pin us at 1 s.
                        continue
                    backoff = 1.0
                    if msg.event != "connection":
                        continue
                    payload = json.loads(msg.data)
                    event = payload.get("event")
                    if event == "reset":
                        # Our tail cursor fell below the server's durable
                        # pruning horizon: rows we never saw may already be
                        # deleted, so replay cannot be proven complete.  Drop
                        # the cursor and immediately re-subscribe ``fresh``
                        # (cursor → snapshot → sentinel); the per-connection
                        # idempotence check in ``_on_connection_added`` makes
                        # the replayed snapshot ``added``s no-ops for workers
                        # that are already running.  Nothing is torn down on
                        # this pass — absence in a post-reset view means
                        # "unknown", never "removed" (§12.4).
                        log.warning(
                            "connector.discovery.reset",
                            connector=self.connector,
                            stale_cursor=self._discovery_cursor,
                        )
                        self._discovery_cursor = None
                        got_reset = True
                        break
                    if event == "cursor":
                        pending_watermark = int(payload["change_seq"])
                        continue
                    if event == "snapshot_complete":
                        if pending_watermark is not None:
                            # The fresh view is now complete: S₀ becomes the
                            # resume cursor (everything after the sentinel
                            # has seq > S₀ and advances it further).
                            self._discovery_cursor = pending_watermark
                            pending_watermark = None
                        if not _signalled_ready:
                            _signalled_ready = True
                            self._mark_loop_backfilled()
                        continue
                    connection_id = payload.get("connection_id", "")
                    external_account_id = payload.get("external_account_id", "")
                    if event == "added":
                        await self._on_connection_added(tg, connection_id, external_account_id)
                    elif event == "removed":
                        await self._on_connection_removed(connection_id)
                    if (seq := payload.get("change_seq")) is not None:
                        # Advance the resume cursor only AFTER the event is
                        # fully handled, so a crash between receive and
                        # handle replays (at-least-once) rather than skips.
                        self._discovery_cursor = int(seq)
            # Only retry on transport-level errors (timeouts, dropped
            # connections, server restarts). Application-level exceptions
            # — including secrets-fetch failures from
            # :meth:`_on_connection_added` and programmer bugs — propagate
            # to the TaskGroup so the operator sees the failure.
            except httpx.HTTPError as exc:
                log.warning(
                    "connector.discovery.stream_error",
                    error=str(exc),
                    backoff=backoff,
                )
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60.0)
                continue
            if got_reset:
                # Reset is a server-directed recovery, not a failure: the
                # stream ended cleanly and the very next subscribe (fresh)
                # is what restores a complete view.  Skip the backoff so
                # the incomplete-view window stays as small as possible.
                continue
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 60.0)

    async def _on_connection_added(
        self, tg: asyncio.TaskGroup, connection_id: str, external_account_id: str
    ) -> None:
        """Fetch secrets, then spawn ``serve_connection`` in its own task.

        Transient 5xx raises :class:`httpx.HTTPStatusError` so the
        discovery loop's ``except httpx.HTTPError`` retries with
        backoff; a permanent 4xx or malformed body raises
        :class:`RuntimeError` so the container crashes and the operator
        sees the bug.
        """
        if connection_id in self._connections:
            # Replay from backfill after reconnect — already running.
            return
        secrets_map = await self._fetch_runtime_secrets(connection_id)
        state = _ConnectionState(
            connection_id=connection_id,
            external_account_id=external_account_id,
            secrets=secrets_map,
        )
        state.worker = tg.create_task(
            self._isolated_serve_connection(connection_id, secrets_map),
            name=f"aios-conn-{connection_id}",
        )
        self._connection_served.setdefault(connection_id, asyncio.Event()).set()
        self._connections[connection_id] = state
        log.info(
            "connector.connection.added",
            connector=self.connector,
            connection_id=connection_id,
            external_account_id=external_account_id,
        )

    async def _fetch_runtime_secrets(self, connection_id: str) -> dict[str, str]:
        """Fetch and validate the latest runtime secrets for a connection."""
        client = self._require_client()
        if not self.uses_connection_secrets:
            return {}
        response = await _get_runtime_secrets(client=client, connection_id=connection_id)
        if response.status_code >= 500:
            raise httpx.HTTPStatusError(
                f"secrets fetch 5xx for connection {connection_id!r}: "
                f"{response.status_code} {response.content!r}",
                request=httpx.Request("GET", "/v1/connectors/runtime/secrets"),
                response=httpx.Response(response.status_code, content=response.content),
            )
        if response.status_code >= 400:
            raise RuntimeError(
                f"secrets fetch 4xx for connection {connection_id!r}: "
                f"{response.status_code} {response.content!r}"
            )
        body = response.parsed
        if body is None or isinstance(body, HTTPValidationError):
            raise RuntimeError(f"unparseable secrets response for connection {connection_id!r}")
        raw_secrets = body.secrets
        if isinstance(raw_secrets, Unset):
            return {}
        return {str(k): str(v) for k, v in raw_secrets.additional_properties.items()}

    async def _isolated_serve_connection(self, connection_id: str, secrets: dict[str, str]) -> None:
        """Supervise one connection, restarting failed serves with capped backoff.

        A clean return ends serving. Cancellation propagates immediately. Other
        exceptions are isolated from sibling connections and retried in-task,
        so recovery does not depend on discovery replaying an ``added`` event.
        """
        backoff = self.RECONNECT_BACKOFF_INITIAL
        retrying = False
        try:
            while True:
                try:
                    state = self._connections.get(connection_id)
                    if retrying:
                        log.info(
                            "connector.connection.reconnect_attempt",
                            connector=self.connector,
                            connection_id=connection_id,
                            attempt=state.serve_restart_count if state is not None else None,
                        )
                        if state is not None:
                            # Credentials can be corrected while this worker is backing
                            # off. Never pin a failed worker to its original snapshot.
                            secrets = await self._fetch_runtime_secrets(connection_id)
                            state.secrets = secrets
                    # A reconnect attempt is not evidence that the connector is
                    # ready to serve this connection.  Keep the degraded status
                    # until the serve exits cleanly; long-running serves restore
                    # their per-connection state before handling tool calls.
                    if state is not None and not retrying:
                        state.serve_status = "starting"
                    await self.serve_connection(connection_id, secrets)
                    state = self._connections.get(connection_id)
                    if state is not None:
                        state.serve_status = "stopped"
                    break
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    log.exception(
                        "connector.connection.serve_failed",
                        connector=self.connector,
                        connection_id=connection_id,
                        error=type(exc).__name__,
                    )
                    state = self._connections.get(connection_id)
                    if state is not None:
                        state.serve_status = "restarting"
                        state.last_serve_error = f"{type(exc).__name__}: {exc}"
                        state.serve_restart_count += 1
                    try:
                        await self.emit_lifecycle(
                            connection_id=connection_id,
                            event="connector.connection.serve_interrupted",
                            reason=type(exc).__name__,
                            data={"error": str(exc)},
                        )
                    except Exception:
                        log.exception(
                            "connector.connection.serve_interrupted_emit_failed",
                            connector=self.connector,
                            connection_id=connection_id,
                        )
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2, self.RECONNECT_BACKOFF_MAX)
                    retrying = True
        finally:
            # Subclass state belongs to the whole serve lifetime; do not pop it
            # between attempts while concurrent outbound calls may still read it.
            self.state.pop(connection_id, None)

    async def _on_connection_removed(self, connection_id: str) -> None:
        """Cancel the worker task for a vanished connection."""
        state = self._connections.pop(connection_id, None)
        if event := self._connection_served.get(connection_id):
            event.clear()
        if state is None or state.worker is None:
            return
        state.worker.cancel()
        log.info(
            "connector.connection.removed",
            connector=self.connector,
            connection_id=connection_id,
        )

    async def _tool_loop(self) -> None:
        """Tail the per-type calls SSE and dispatch each call."""
        client = self._require_client()
        backoff = 1.0
        _signalled_ready = False
        while True:
            try:
                async for msg in stream_connector_calls(
                    client.get_async_httpx_client(), self.connector
                ):
                    if msg.event == "_open":
                        # See ``_discovery_loop`` for the readiness +
                        # don't-reset-backoff rationale.
                        if not _signalled_ready:
                            _signalled_ready = True
                            self._mark_loop_backfilled()
                        continue
                    backoff = 1.0
                    if msg.event != "call":
                        continue
                    call = json.loads(msg.data)
                    tool_call_id = call.get("tool_call_id", "")
                    if not tool_call_id:
                        continue
                    if tool_call_id in self._answered:
                        # Already executed in a prior lifetime/connection.
                        # The side effect already happened, so re-POST the
                        # persisted result (healing a result-POST that failed
                        # after a successful platform send) instead of
                        # re-running the body.  No-op when nothing persisted.
                        await self._replay_tool_result(client, call)
                        continue
                    # ``dispatch_call`` marks the call answered (via
                    # ``_mark_answered``) *between* the side-effecting tool
                    # body and the result POST, so a POST failure can't
                    # re-run the body on replay.
                    await self.dispatch_call(call)
            # Same retry posture as ``_discovery_loop`` — only catch transport
            # errors; let ``_post_tool_result`` RuntimeErrors and other
            # application bugs propagate. A persistent 4xx/5xx on tool-result
            # POST would otherwise loop forever; but because the call is
            # marked answered *before* the POST, a reconnect replays via
            # ``_replay_tool_result`` (re-POST only) rather than re-running
            # the side-effecting body.
            except httpx.HTTPError as exc:
                log.warning(
                    "connector.tool_loop.stream_error",
                    error=str(exc),
                    backoff=backoff,
                )
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60.0)
                continue
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 60.0)

    async def dispatch_call(self, call: dict[str, Any]) -> None:
        """Run the tool method for ``call`` and POST the result.

        Tool method signatures may accept any subset of the
        focal-injectable kwargs: ``connection_id``,
        ``external_account_id``, ``chat_id``.  ``connection_id`` comes
        from the call payload; ``external_account_id`` and ``chat_id``
        are parsed out of ``focal_channel``
        (``<connector>/<external_account_id>/<chat_id>``).

        A REQUIRED focal kwarg (no default) that stays unfilled after
        injection — e.g. ``chat_id`` on a send tool when the session's
        focal channel is empty/malformed/cleared mid-turn — fails loud
        with a typed ``{"code": "channel_unresolved"}`` error result
        instead of running the tool body against garbage state or
        letting it crash with an opaque exception (#1722).  A
        delivery tool (send/react) whose body then raises for
        any other reason is reported as ``{"code": "delivery_failed"}``
        so the model can distinguish a failed send from an ordinary
        tool bug and retry/re-target — never silently dropped.

        ``SandboxPath``-annotated params get their in-sandbox path
        strings resolved to host :class:`Path`s before the body runs.

        Public surface so tests can drive dispatch without going
        through SSE — the production path is :meth:`_tool_loop`.
        """
        client = self._require_client()
        name = call.get("name", "")
        tool_call_id = call.get("tool_call_id", "")
        session_id = call.get("session_id", "")
        connection_id = call.get("connection_id", "")
        # ``workspace_path`` must be an absolute string — anything else
        # (empty, whitespace, relative, wrong type) is treated as absent
        # and routed through the fail-closed branch below.  An absolute
        # path is the only shape the worker writes via ``insert_session``.
        raw_workspace_path = call.get("workspace_path")
        workspace_path: Path | None
        if isinstance(raw_workspace_path, str) and raw_workspace_path.startswith("/"):
            workspace_path = Path(raw_workspace_path)
        else:
            workspace_path = None
        log.info(
            "connector.tool_call.dispatched",
            name=name,
            tool_call_id=tool_call_id,
            session_id=session_id,
            connection_id=connection_id,
            workspace_path=str(workspace_path) if workspace_path else None,
        )
        meta = self._tools.get(name)
        if meta is None:
            log.warning(
                "connector.tool_call.failed",
                name=name,
                tool_call_id=tool_call_id,
                session_id=session_id,
                reason="unknown_tool",
            )
            error_content = json.dumps({"error": f"unknown tool {name!r}"})
            await self._mark_answered(tool_call_id, error_content)
            await self._post_tool_result(
                client,
                connection_id=connection_id,
                session_id=session_id,
                tool_call_id=tool_call_id,
                content=error_content,
                is_error=True,
            )
            return
        try:
            args = json.loads(call.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {}
        focal_channel = call.get("focal_channel") or ""
        args = _inject_focal_kwargs(
            meta, args, focal_channel, connection_id, tool_call_id=tool_call_id
        )
        # #1722: a send (or any focal-required tool) whose channel can't be
        # resolved must fail loud, not silently no-op. ``_inject_focal_kwargs``
        # fills a required param only when it has a source (``connection_id``
        # from the call payload; ``chat_id``/``external_account_id`` parsed out
        # of ``focal_channel``) — a still-missing required focal param here
        # means the session's focal channel was empty/malformed/cleared
        # mid-turn (or ``connection_id`` itself was blank), and the model
        # never explicitly supplied it either. Without this check the tool
        # body would either KeyError on an empty ``self.state[""]`` lookup or
        # (worse) run with a garbage chat_id, both surfacing as opaque errors
        # at best and a vanished send at worst. Detect it BEFORE the body
        # runs and return a typed, retriable error instead.
        missing_focal = sorted(
            p for p in meta.required_focal_params if p not in args or not args[p]
        )
        if missing_focal:
            log.warning(
                "connector.tool_call.failed",
                name=name,
                tool_call_id=tool_call_id,
                session_id=session_id,
                reason="channel_unresolved",
                missing=missing_focal,
            )
            error_content = json.dumps(
                {
                    "error": (
                        "focal channel could not be resolved "
                        f"(missing: {', '.join(missing_focal)}) — the session's "
                        "focal channel may have been cleared or changed mid-turn; "
                        "switch_channel to a valid channel and retry"
                    ),
                    "code": "channel_unresolved",
                }
            )
            await self._mark_answered(tool_call_id, error_content)
            await self._post_tool_result(
                client,
                connection_id=connection_id,
                session_id=session_id,
                tool_call_id=tool_call_id,
                content=error_content,
                is_error=True,
            )
            return
        try:
            args = _resolve_sandbox_paths(
                meta, args, session_id=session_id, workspace_path=workspace_path
            )
        except SandboxPathError as exc:
            log.warning(
                "connector.tool_call.failed",
                name=name,
                tool_call_id=tool_call_id,
                session_id=session_id,
                reason="sandbox_path",
                error=str(exc),
            )
            error_content = json.dumps({"error": str(exc)})
            await self._mark_answered(tool_call_id, error_content)
            await self._post_tool_result(
                client,
                connection_id=connection_id,
                session_id=session_id,
                tool_call_id=tool_call_id,
                content=error_content,
                is_error=True,
            )
            return
        try:
            args, staging_dir = await self._apply_outbound_attachment_gate(
                client, meta, args, session_id=session_id, connection_id=connection_id
            )
        except _OutgateError as exc:
            log.warning(
                "connector.tool_call.failed",
                name=name,
                tool_call_id=tool_call_id,
                session_id=session_id,
                reason="outbound_attachment_gate",
                error=str(exc),
            )
            error_content = json.dumps({"error": str(exc), "code": "outbound_attachment_gate"})
            await self._mark_answered(tool_call_id, error_content)
            await self._post_tool_result(
                client,
                connection_id=connection_id,
                session_id=session_id,
                tool_call_id=tool_call_id,
                content=error_content,
                is_error=True,
            )
            return
        try:
            result = await _invoke_with_staging(meta.fn, args, staging_dir)
        except Exception as exc:
            # Tool-call SSE backfill can deliver a call for ``connection_id``
            # before the connection-discovery SSE has finished registering
            # the connection's state in the connector's ``state`` dict
            # (the two streams are independent).  The tool method's
            # ``self.state[connection_id]`` lookup KeyErrors and the
            # raw ``str(KeyError("'conn_01...'"))`` reaches the model as an
            # opaque quoted ID with no indication that the connection just
            # wasn't ready yet.  Detect that shape and produce an
            # interpretable error so the model retries sensibly instead of
            # guessing at "is `'conn_01...'` an arg I should pass?".
            error_payload: dict[str, Any]
            if (
                isinstance(exc, KeyError)
                and len(exc.args) == 1
                and isinstance(exc.args[0], str)
                and exc.args[0] == connection_id
            ):
                connection = self._connections.get(connection_id)
                if (
                    connection is not None
                    and connection.serve_status == "restarting"
                    and connection.serve_restart_count >= self.RECONNECT_FAILURE_THRESHOLD
                ):
                    error_payload = {
                        "error": "connector is down; operator intervention required",
                        "code": "connector_down",
                        "connection_id": connection_id,
                        "reconnect_attempts": connection.serve_restart_count,
                    }
                    reason = "connector_down"
                else:
                    error_payload = {
                        "error": "connection not yet active; retry shortly",
                        "connection_id": connection_id,
                    }
                    reason = "connection_state_race"
            elif meta.delivery:
                # #1722: a delivery tool (a send/react — the turn is
                # "over" once it runs) that raises mid-dispatch is a connector-side
                # delivery failure, not a generic tool bug: the model believed
                # (or was about to believe) the message was on its way. Typed
                # ``delivery_failed`` so the model can distinguish "my send
                # attempt itself errored" from an ordinary tool exception and
                # decide whether to retry or re-target — this exception branch
                # always sets ``is_error=True`` below, so a failed send is a
                # clear, typed result the session wakes to react to.
                error_payload = {"error": str(exc), "code": "delivery_failed"}
                reason = "delivery_failed"
            else:
                error_payload = {"error": str(exc)}
                reason = "tool_exception"
            log.warning(
                "connector.tool_call.failed",
                name=name,
                tool_call_id=tool_call_id,
                session_id=session_id,
                reason=reason,
                error=str(exc),
            )
            error_content = json.dumps(error_payload)
            await self._mark_answered(tool_call_id, error_content)
            await self._post_tool_result(
                client,
                connection_id=connection_id,
                session_id=session_id,
                tool_call_id=tool_call_id,
                content=error_content,
                is_error=True,
            )
            return
        if not isinstance(result, str | list):
            result = json.dumps(result)
        # Persist the (side-effecting) tool result BEFORE the result POST.
        # A list result is serialized to JSON for persistence; it is still
        # POSTed in its native list shape below.
        serialized_result = result if isinstance(result, str) else json.dumps(result)
        await self._mark_answered(tool_call_id, serialized_result)
        # Every tool result is a stimulus (#1919): POST the successful result and
        # let aios wake the session to react to the completion — including a bare
        # delivery ack, which the model may simply acknowledge and end the turn.
        await self._post_tool_result(
            client,
            connection_id=connection_id,
            session_id=session_id,
            tool_call_id=tool_call_id,
            content=result,
        )
        log.info(
            "connector.tool_call.completed",
            name=name,
            tool_call_id=tool_call_id,
            session_id=session_id,
            is_error=False,
        )

    async def _management_call_loop(self) -> None:
        """Tail the per-type management-calls SSE and dispatch each call.

        Shares ``self._answered`` with :meth:`_tool_loop`; ``mgmt_*`` and
        ``call_*`` ULIDs are namespace-disjoint.

        Unlike :meth:`_tool_loop`, a post-result POST failure does NOT
        propagate.  Management handlers have real side effects (signal-cli's
        ``register`` dispatches an SMS); a wedge-and-restart loop would
        amplify those side effects on every SSE backfill replay.  We mark
        the call answered regardless of POST outcome and continue; the
        audit row stays ``pending`` and the operator times out — visible
        failure beats silent SMS-storm.
        """
        client = self._require_client()
        backoff = 1.0
        _signalled_ready = False
        while True:
            try:
                async for msg in stream_management_calls(
                    client.get_async_httpx_client(), self.connector
                ):
                    if msg.event == "_open":
                        # See ``_discovery_loop`` for the readiness +
                        # don't-reset-backoff rationale.
                        if not _signalled_ready:
                            _signalled_ready = True
                            self._mark_loop_backfilled()
                        continue
                    backoff = 1.0
                    if msg.event != "call":
                        continue
                    call = json.loads(msg.data)
                    call_id = call.get("call_id", "")
                    if not call_id or call_id in self._answered:
                        continue
                    try:
                        await self.dispatch_management_call(call)
                    except Exception:
                        log.exception(
                            "connector.management_call.dispatch_failed",
                            call_id=call_id,
                        )
                    # Management calls persist no replayable result; ``None``
                    # keeps the existing skip-on-replay semantics.
                    await self._mark_answered(call_id, None)
            except httpx.HTTPError as exc:
                log.warning(
                    "connector.management_loop.stream_error",
                    error=str(exc),
                    backoff=backoff,
                )
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60.0)
                continue
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 60.0)

    async def dispatch_management_call(self, call: dict[str, Any]) -> None:
        """Run the management handler for ``call`` and POST the result.

        Public so tests can drive dispatch without SSE.
        """
        client = self._require_client()
        call_id = call.get("call_id", "")
        method = call.get("method", "")
        log.info(
            "connector.management_call.dispatched",
            connector=self.connector,
            method=method,
            call_id=call_id,
        )
        meta = self._management.get(method)
        if meta is None:
            log.warning(
                "connector.management_call.failed",
                connector=self.connector,
                method=method,
                call_id=call_id,
                reason="unknown_method",
            )
            await self._post_management_call_result(
                client,
                call_id=call_id,
                result={"error": f"unknown management method {method!r}"},
                is_error=True,
            )
            return
        params = call.get("params") or {}
        try:
            result = await meta.fn(**params)
        except ManagementHandlerError as exc:
            log.info(
                "connector.management_call.structured_error",
                connector=self.connector,
                method=method,
                call_id=call_id,
                payload=exc.payload,
            )
            await self._post_management_call_result(
                client, call_id=call_id, result=exc.payload, is_error=True
            )
            return
        except Exception as exc:
            log.warning(
                "connector.management_call.failed",
                connector=self.connector,
                method=method,
                call_id=call_id,
                reason="handler_exception",
                error=str(exc),
            )
            await self._post_management_call_result(
                client,
                call_id=call_id,
                result={"error": str(exc)},
                is_error=True,
            )
            return
        await self._post_management_call_result(
            client, call_id=call_id, result=result, is_error=False
        )
        log.info(
            "connector.management_call.completed",
            connector=self.connector,
            method=method,
            call_id=call_id,
        )

    @staticmethod
    async def _post_management_call_result(
        client: Client,
        *,
        call_id: str,
        result: Any,
        is_error: bool,
    ) -> None:
        body = RuntimeManagementCallResultRequest(
            call_id=call_id,
            result=result,
            is_error=is_error,
        )
        response = await _post_runtime_management_call_result(client=client, body=body)
        if response.status_code >= 400:
            raise RuntimeError(
                f"management-call result POST failed: {response.status_code} {response.content!r}"
            )

    @staticmethod
    async def _post_tool_result(
        client: Client,
        *,
        connection_id: str,
        session_id: str,
        tool_call_id: str,
        content: str | list[dict[str, Any]],
        is_error: bool = False,
    ) -> None:
        """POST one tool result via the generated runtime op."""
        # The generated model's list branch is typed as
        # ``list[RuntimeToolResultRequestContentType1Item]``; that item type is
        # a thin ``additional_properties`` bag whose ``from_dict``/``to_dict``
        # round-trips a plain dict unchanged, so adapting our ``list[dict]``
        # here keeps the wire payload byte-identical while satisfying the type.
        body_content: list[RuntimeToolResultRequestContentType1Item] | str = (
            [RuntimeToolResultRequestContentType1Item.from_dict(item) for item in content]
            if isinstance(content, list)
            else content
        )
        body = RuntimeToolResultRequest(
            connection_id=connection_id,
            session_id=session_id,
            tool_call_id=tool_call_id,
            content=body_content,
            is_error=is_error,
        )
        response = await _post_runtime_tool_result(client=client, body=body)
        if response.status_code >= 400:
            raise RuntimeError(
                f"tool result POST failed: {response.status_code} {response.content!r}"
            )

    async def _apply_outbound_attachment_gate(
        self,
        client: Client,
        meta: _ToolMeta,
        args: dict[str, Any],
        *,
        session_id: str,
        connection_id: str,
    ) -> tuple[dict[str, Any], str | None]:
        """Outbound-attachment gate (#2614): enforce the session agent's
        ``outbound_attachment_policy`` on every resolved ``SandboxPath``.

        Returns ``(args, staging_dir)``.  With no attachments, or no policy
        (``{"policy": null}`` / a 404 from a server that predates the verify
        endpoint, where no policy can exist), ``args`` is returned unchanged
        and ``staging_dir`` is ``None`` — zero behaviour change for agents
        that did not opt in.

        Under a policy each resolved file is copied ONCE (opened
        ``O_NOFOLLOW``) into a private per-call ``tempfile.mkdtemp()``; the
        copies are hashed, the shas verified server-side against completed
        runs of the operator-pinned gate workflow, and ``args`` rewritten to
        the copies so the bytes checked are exactly the bytes sent (the
        agent-writable original can change afterwards without effect).  The
        caller deletes ``staging_dir`` after ``meta.fn`` returns.  Any error
        raises :class:`_OutgateError` — the call is refused, fail closed.
        """
        located = _attachment_locations(meta, args)
        if not located:
            return args, None
        probe = await self._verify_attestations(
            client, session_id=session_id, connection_id=connection_id, shas=[]
        )
        if probe is None:
            return args, None
        staging = tempfile.mkdtemp(prefix="aios-outgate-")
        try:
            out = {k: (list(v) if isinstance(v, list) else v) for k, v in args.items()}
            hashed: list[tuple[str, str]] = []  # (basename, sha)
            for i, (param, index, src) in enumerate(located):
                dest_dir = Path(staging) / str(i)
                dest_dir.mkdir()
                dest = dest_dir / src.name
                sha = await asyncio.to_thread(
                    _copy_and_hash, src, dest, max_bytes=_OUTGATE_MAX_FILE_BYTES
                )
                hashed.append((src.name, sha))
                if index is None:
                    out[param] = dest
                else:
                    out[param][index] = dest
            requested = sorted({sha for _, sha in hashed})
            verdict = await self._verify_attestations(
                client, session_id=session_id, connection_id=connection_id, shas=requested
            )
            if verdict is None:
                # The probe saw a policy; a policy-less answer now is a
                # contradiction (or a server rollback mid-call) — fail closed.
                raise _OutgateError("attachment gate: inconsistent verify response; send refused")
            workflow, verified = verdict
            if set(verified) != set(requested):
                missing = [(n, s) for n, s in hashed if s not in set(verified)]
                raise _OutgateError(
                    "; ".join(
                        f"attachment {n} (sha256 {s}) has no gate attestation: "
                        f"run {workflow} and send its output unchanged"
                        for n, s in missing
                    )
                )
            return out, staging
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise

    async def _verify_attestations(
        self,
        client: Client,
        *,
        session_id: str,
        connection_id: str,
        shas: list[str],
    ) -> tuple[str, list[str]] | None:
        """POST ``/runtime/attestations/verify``.

        ``None`` means "no policy applies" (``{"policy": null}``, or a 404
        from a server without the endpoint).  Otherwise returns
        ``(workflow_id, verified_shas)``.  Anything else — transport error,
        non-200, malformed body — raises :class:`_OutgateError`.
        """
        try:
            response = await client.get_async_httpx_client().post(
                "/v1/connectors/runtime/attestations/verify",
                json={"session_id": session_id, "connection_id": connection_id, "shas": shas},
                timeout=_OUTGATE_VERIFY_TIMEOUT_S,
            )
        except httpx.HTTPError as exc:
            raise _OutgateError(
                f"attachment gate: attestation verify unreachable ({type(exc).__name__}); "
                "send refused"
            ) from exc
        if response.status_code == 404:
            return None
        if response.status_code != 200:
            raise _OutgateError(
                f"attachment gate: attestation verify failed (HTTP {response.status_code}); "
                "send refused"
            )
        try:
            body = response.json()
        except ValueError as exc:
            raise _OutgateError("attachment gate: malformed verify response; send refused") from exc
        if not isinstance(body, dict) or "policy" not in body:
            raise _OutgateError("attachment gate: malformed verify response; send refused")
        policy = body["policy"]
        if policy is None:
            return None
        verified = body.get("verified")
        missing = body.get("missing")
        if (
            not isinstance(policy, dict)
            or not isinstance(policy.get("workflow_id"), str)
            or not isinstance(verified, list)
            or not isinstance(missing, list)
            or not all(isinstance(v, str) for v in verified)
            or not set(verified) <= set(shas)
        ):
            raise _OutgateError("attachment gate: malformed verify response; send refused")
        return policy["workflow_id"], verified

    def _require_client(self) -> Client:
        if self._client is None:
            raise RuntimeError("connector client not opened — call run() first")
        return self._client

    def _collect_tools(self) -> dict[str, _ToolMeta]:
        """Walk ``self``, pick up every method tagged with @tool."""
        out: dict[str, _ToolMeta] = {}
        for _, member in inspect.getmembers(self):
            if not (callable(member) and hasattr(member, _TOOL_ATTR)):
                continue
            if hasattr(member, _MGMT_ATTR):
                raise RuntimeError(
                    f"method {member.__qualname__!r} carries both @tool and "
                    "@management_handler; pick one — tools are model-callable, "
                    "management handlers are operator-callable"
                )
            tool_name: str = getattr(member, _TOOL_ATTR)
            out[tool_name] = _build_tool_meta(member)
        return out

    def _collect_management_handlers(self) -> dict[str, _ManagementHandlerMeta]:
        """Walk ``self``, pick up every method tagged with @management_handler."""
        out: dict[str, _ManagementHandlerMeta] = {}
        for _, member in inspect.getmembers(self):
            if not (callable(member) and hasattr(member, _MGMT_ATTR)):
                continue
            method_name: str = getattr(member, _MGMT_ATTR)
            out[method_name] = _ManagementHandlerMeta(fn=member)
        return out


_FOCAL_INJECTABLE: frozenset[str] = frozenset(
    {"connection_id", "external_account_id", "chat_id", "tool_call_id"}
)


def _build_tool_meta(fn: ToolFn) -> _ToolMeta:
    """Inspect ``fn`` once and freeze the dispatch-time metadata."""
    sig = inspect.signature(fn)
    focal = frozenset(set(sig.parameters) & _FOCAL_INJECTABLE)
    required_focal = frozenset(
        name for name in focal if sig.parameters[name].default is inspect.Parameter.empty
    )
    try:
        hints = get_type_hints(fn, include_extras=True)
    except Exception:
        hints = {}
    sandbox: list[tuple[str, str]] = []
    for param_name, hint in hints.items():
        kind = _sandbox_path_kind(hint)
        if kind is not None:
            sandbox.append((param_name, kind))
    delivery = bool(getattr(fn, _TOOL_DELIVERY_ATTR, False))
    return _ToolMeta(
        fn=fn,
        focal_params=focal,
        required_focal_params=required_focal,
        sandbox_params=tuple(sandbox),
        delivery=delivery,
    )


# Outbound-attachment gate (#2614).
_OUTGATE_MAX_FILE_BYTES = 100 * 1024 * 1024
_OUTGATE_VERIFY_TIMEOUT_S = 10.0
_OUTGATE_CHUNK = 1 << 20


class _OutgateError(Exception):
    """An attachment send refused by the outbound-attachment gate (#2614).

    Surfaces to the model as an ``is_error`` tool result; nothing is sent.
    """


def _attachment_locations(
    meta: _ToolMeta, args: dict[str, Any]
) -> list[tuple[str, int | None, Path]]:
    """Every resolved ``SandboxPath`` in ``args`` as ``(param, list_index, path)``.

    Walks exactly the shapes :func:`_resolve_sandbox_paths` produces.
    """
    out: list[tuple[str, int | None, Path]] = []
    for param_name, kind in meta.sandbox_params:
        value = args.get(param_name)
        if kind == "scalar":
            if isinstance(value, Path):
                out.append((param_name, None, value))
        elif isinstance(value, list):
            out.extend((param_name, i, v) for i, v in enumerate(value) if isinstance(v, Path))
    return out


def _copy_and_hash(src: Path, dest: Path, *, max_bytes: int) -> str:
    """Copy ``src`` to ``dest`` once, returning the sha256 of the bytes written.

    ``src`` is opened ``O_NOFOLLOW`` (a symlink swapped in after resolution
    is refused) and must be a regular file no larger than ``max_bytes``.
    The hash covers exactly the private copy that will be sent.
    """
    try:
        fd = os.open(src, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK)
    except OSError as exc:
        raise _OutgateError(
            f"attachment {src.name} could not be opened for the gate "
            f"({errno.errorcode.get(exc.errno or 0, exc.errno)}); "
            "it must be a regular file, not a symlink; send refused"
        ) from exc
    try:
        st = os.fstat(fd)
        if not _stat.S_ISREG(st.st_mode):
            raise _OutgateError(f"attachment {src.name} is not a regular file; send refused")
        if st.st_size > max_bytes:
            raise _OutgateError(
                f"attachment {src.name} exceeds the gate limit of {max_bytes} bytes; send refused"
            )
        os.set_blocking(fd, True)
        digest = hashlib.sha256()
        total = 0
        try:
            with open(dest, "xb") as out:
                while chunk := os.read(fd, _OUTGATE_CHUNK):
                    total += len(chunk)
                    if total > max_bytes:
                        raise _OutgateError(
                            f"attachment {src.name} exceeds the gate limit of {max_bytes} bytes; "
                            "send refused"
                        )
                    digest.update(chunk)
                    out.write(chunk)
        except OSError as exc:
            raise _OutgateError(
                f"attachment {src.name}: gate copy failed "
                f"({errno.errorcode.get(exc.errno or 0, exc.errno)}); send refused"
            ) from exc
        return digest.hexdigest()
    finally:
        os.close(fd)


async def _invoke_with_staging(fn: ToolFn, args: dict[str, Any], staging_dir: str | None) -> Any:
    """Call the tool body, then delete the gate's private copies (if any)."""
    try:
        return await fn(**args)
    finally:
        if staging_dir is not None:
            shutil.rmtree(staging_dir, ignore_errors=True)


class SandboxPathError(ValueError):
    """Raised by the dispatcher when a SandboxPath argument escapes
    ``/workspace/`` or ``/mnt/attachments/``.

    Surfaces to the model as a tool error result so it can self-correct
    on the next turn (e.g. retry with a path inside ``/workspace/``).
    """


def _resolve_sandbox_paths(
    meta: _ToolMeta,
    args: dict[str, Any],
    *,
    session_id: str,
    workspace_path: Path | None,
) -> dict[str, Any]:
    """Translate ``SandboxPath`` argument strings into host :class:`Path`s."""
    if not meta.sandbox_params or not session_id:
        return args
    out = dict(args)
    for param_name, kind in meta.sandbox_params:
        if param_name not in out:
            continue
        value = out[param_name]
        if kind == "scalar":
            out[param_name] = _resolve_one(
                value, session_id=session_id, workspace_path=workspace_path, name=param_name
            )
        else:
            if not isinstance(value, list):
                raise SandboxPathError(f"{param_name!r} must be a list of in-sandbox paths")
            out[param_name] = [
                _resolve_one(
                    v, session_id=session_id, workspace_path=workspace_path, name=param_name
                )
                for v in value
            ]
    return out


def _resolve_one(value: Any, *, session_id: str, workspace_path: Path | None, name: str) -> Path:
    if not isinstance(value, str):
        raise SandboxPathError(f"{name!r} must be an in-sandbox path string; got {value!r}")
    resolved = resolve_sandbox_path(
        session_id=session_id, sandbox_path=value, workspace_path=workspace_path
    )
    if resolved is None:
        # The resolver returns None for two distinct reasons: the path
        # really is outside the bind-mounted prefixes (model picked a
        # wrong prefix — model-actionable), or the path is under
        # ``/workspace`` but the runtime didn't supply a
        # ``workspace_path`` (operator/transport bug — not
        # model-actionable).  Disambiguate so the model isn't told its
        # prefix is wrong when the real issue is upstream.
        if workspace_path is None and (value == "/workspace" or value.startswith("/workspace/")):
            log.error(
                "connector.tool_call.missing_workspace_path",
                name=name,
                value=value,
                session_id=session_id,
            )
            raise SandboxPathError(f"{name!r}: workspace bind-mount unavailable for this call")
        raise SandboxPathError(
            f"{name!r}: path {value!r} is outside the connector-readable mounts. "
            f"The connector can only read files under /workspace/ or /mnt/attachments/; "
            f"files written elsewhere in the sandbox (e.g. /tmp) are invisible to it. "
            f"Copy the file into /workspace/ and resend with that /workspace/ path."
        )
    return resolved


def _sandbox_path_kind(hint: Any) -> str | None:
    """Return ``'scalar'`` / ``'list'`` / ``None`` for a type hint."""
    inner = _strip_optional(hint)
    if _is_sandbox_path(inner):
        return "scalar"
    origin = get_origin(inner)
    if origin in (list, tuple):
        elems = get_args(inner)
        if elems and _is_sandbox_path(elems[0]):
            return "list"
    return None


def _strip_optional(hint: Any) -> Any:
    """``T | None`` → ``T``; everything else passes through unchanged."""
    origin = get_origin(hint)
    if origin not in (Union, types.UnionType):
        return hint
    args = [a for a in get_args(hint) if a is not type(None)]
    return args[0] if len(args) == 1 else hint


def _is_sandbox_path(hint: Any) -> bool:
    """Detect ``Annotated[Path, SANDBOX_PATH_MARKER]`` regardless of nesting."""
    return any(isinstance(meta, _SandboxPathMarker) for meta in getattr(hint, "__metadata__", ()))


def _inject_focal_kwargs(
    meta: _ToolMeta,
    args: dict[str, Any],
    focal_channel: str,
    connection_id: str,
    *,
    tool_call_id: str = "",
) -> dict[str, Any]:
    """Inject dispatch- and focal-derived kwargs.

    The runtime SSE payload includes ``connection_id`` directly;
    ``external_account_id`` and ``chat_id`` are parsed out of
    ``focal_channel`` (``<connector>/<external_account_id>/<chat_id>``).
    Each is injected only when the tool's signature accepts it AND the
    caller didn't already pass it explicitly.
    """
    out = dict(args)
    if tool_call_id and "tool_call_id" in meta.focal_params and "tool_call_id" not in out:
        out["tool_call_id"] = tool_call_id
    if connection_id and "connection_id" in meta.focal_params and "connection_id" not in out:
        out["connection_id"] = connection_id
    if focal_channel and meta.focal_params & {"external_account_id", "chat_id"}:
        parts = focal_channel.split("/", 2)
        if len(parts) >= 3:
            _connector, external_account_id, chat_id = parts
            if "external_account_id" in meta.focal_params and "external_account_id" not in out:
                out["external_account_id"] = external_account_id
            if "chat_id" in meta.focal_params and "chat_id" not in out:
                out["chat_id"] = chat_id
    return out
