"""Per-worker in-memory registry of live session sandboxes.

The registry makes sandbox provisioning lazy: a tool handler asks for
a session's :class:`SandboxHandle`; the registry either returns the
cached handle or builds a :class:`ProvisioningPlan` (DB queries +
GitProxy + clone materialization) and asks its :class:`SandboxBackend`
to bring a sandbox up.

One registry instance per worker process, stashed on
:mod:`aios.harness.runtime`. The procrastinate ``lock`` parameter
ensures only one step runs per session at a time; the registry's own
per-session ``asyncio.Lock`` serializes provisioning against drift
detection so the registry never returns a handle that's about to be
torn down.

Sandbox lifecycle is decoupled from step lifecycle via an idle-TTL
reaper. Sandboxes stay alive across consecutive steps for the same
session and are released when idle for longer than
``container_idle_timeout_seconds`` (which now snapshots the rootfs before
removing — durable session sandboxes). Worker shutdown calls
:meth:`stop_all`, which STOPS every container (leaving its filesystem in a
stopped corpse for the next worker's GC tick to salvage) rather than
destroying them.

The registry owns the per-session :class:`GitProxy`, not the handle —
the proxy is a host-side process whose lifetime tracks the session, not
the sandbox container. Releasing a session stops its proxy (if any) in
addition to destroying the sandbox.
"""

from __future__ import annotations

import asyncio
import dataclasses
import os
import re
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Literal, assert_never

from aios import ids
from aios.config import get_settings
from aios.db import queries
from aios.errors import NotFoundError
from aios.harness.production_watchdogs import (
    GC_STALLED_AFTER_FAILURES,
    SNAPSHOT_GC_HEALTH,
    SnapshotGcHealth,
)
from aios.ids import sandbox_owner_kind
from aios.logging import get_logger
from aios.sandbox.backends.base import (
    BASE_IMAGE_ID_LABEL_KEY,
    BASE_IMAGE_LABEL_KEY,
    ENV_KEYS_LABEL_KEY,
    FLATTENED_LABEL_KEY,
    FLATTENED_LABEL_VALUE,
    INSTANCE_LABEL_KEY,
    MANAGED_LABEL_KEY,
    MANAGED_LABEL_VALUE,
    PREWARM_LABEL_KEY,
    SESSION_LABEL_KEY,
    VAULT_PLACEHOLDER_KEYS_LABEL_KEY,
    CommandResult,
    ImageDiskCost,
    ManagedImage,
    SandboxBackend,
    SandboxBackendError,
    SandboxCapacityError,
    SandboxHandle,
    SandboxSnapshotTimeoutError,
    SandboxSpec,
    SandboxTornDownError,
    base_relative_disk_bytes,
    split_label_list,
)
from aios.sandbox.git_proxy import GitProxy
from aios.sandbox.network import WORKER_NETWORK_ALIAS, resolve_host_gateway
from aios.sandbox.setup import (
    NO_OPERATOR_HOSTS,
    PACKAGE_REGISTRY_HOSTS,
    EgressProvisionResult,
    ResolveScope,
    apply_browser_deny_internal,
    apply_network_lockdown,
    apply_secret_egress_dnat,
    build_egress_dump_script,
    build_egress_refresh_script,
    build_egress_resolve_script,
    egress_unread_hosts,
    install_egress_ca,
    install_packages,
)
from aios.sandbox.snapshot_store import LocalDaemonStore, SnapshotStore, TarballStore
from aios.sandbox.spec import (
    BrowserRuntimeUnsupportedError,
    ProvisioningPlan,
    build_spec_from_browser,
    build_spec_from_run,
    build_spec_from_session,
    cleanup_session_secret_file,
    mount_snapshot_from_echoes,
    snapshot_tag,
)

if TYPE_CHECKING:
    import asyncpg

    from aios.db.queries import EnvVarCredentialEcho
    from aios.models.github_repositories import GithubRepositoryResourceEcho
    from aios.models.memory_stores import MemoryStoreResourceEcho

    # Type-only: a runtime top-level import would pull in ``aios.tools`` (via
    # ``secret_egress_proxy`` → ``url_safety``), whose package ``__init__``
    # imports ``bash`` → back into ``aios.sandbox.spec`` — a cycle. The
    # registry only ever annotates with this type (it constructs the proxy in
    # ``spec.build_spec_from_session`` and receives it on the plan), so a
    # TYPE_CHECKING import is sufficient.
    from aios.sandbox.secret_egress_proxy import SecretEgressProxy
    from aios.services.vaults import ResolvedEnvVarCredential

log = get_logger("aios.sandbox.registry")

# Model-visible FS-loss lifecycle events (durable session sandboxes, §5.9).
# Appended append-only and NON-stimulus-bearing (a GC append never wakes a
# session); rendered by ``harness.context`` as bracketed user-role notices.
SANDBOX_FS_RESET_EVENT = "sandbox_fs_reset"
SANDBOX_FS_EXPIRED_EVENT = "sandbox_fs_expired"
SANDBOX_FS_OVER_LIMIT_EVENT = "sandbox_fs_over_limit"

# Overall deadline for the worker-shutdown ``stop_all`` (durable session
# sandboxes, §5.4): a hung daemon must not eat the SIGTERM grace.
_STOP_ALL_TIMEOUT_S = 8.0

# GC reconciler tick interval (durable session sandboxes, §5.5): hourly, with
# an immediate first tick at boot (replacing the old boot-time orphan reap).
_GC_INTERVAL_SECONDS = 3600.0

# Recency floor for reconcile-by-absence (§5.5 pass 2). A pointer written
# within this window is the likeliest to be racing the enumeration that would
# clear it, and the GC re-runs hourly — so deferring a young pointer costs at
# most one tick and never permanently withholds collection.
_ABSENCE_RECONCILE_MIN_AGE = timedelta(minutes=15)

# Consecutive aborted GC ticks before the failure is logged at exception level
# (with traceback) rather than warning. One aborted tick is a hiccup -- Docker
# restarts, a DB failover. A run of them means no disk has been reclaimed for
# hours AND the cold-provision admission gate is frozen on an increasingly
# stale pressure figure, which is an operator-actionable outage.
_GC_FAILURE_ALARM_TICKS = 3
_EGRESS_REFRESH_INTERVAL_SECONDS = 30.0
_EGRESS_EVICT_AFTER_SUCCESSES = 3


@dataclass(slots=True)
class EgressRefreshState:
    """Provision-stamped inputs and bounded keep-last-good DNS state."""

    credential_hosts: frozenset[str]
    limited_hosts: frozenset[str]
    proxy_port: int
    proxy_ip: str
    runtime: str | None
    pinned: dict[str, dict[str, int]]
    # The operator-supplied name table stamped at provision, carried so the
    # refresh tick can resolve WITHOUT the tenant-writable hosts file it
    # deliberately stops reading (``ResolveScope.REFRESH``).
    operator_hosts: Mapping[str, str] = NO_OPERATOR_HOSTS


# Parses one ``iptables -S OUTPUT`` rule line into the fields the refresh
# subsystem owns. Matches ONLY the per-host shapes this subsystem installs and
# refreshes — a single ``-d <ip>`` (iptables normalizes to ``/32``), tcp, and
# an ACCEPT (filter allow, dport 80/443) or DNAT (nat swap, dport 443 with a
# ``--to-destination``) verdict. Loopback/conntrack/DNS/policy lines and the
# extra-host-port proxy ACCEPTs (non-80/443 dports) don't match.
_EGRESS_RULE_RE = re.compile(
    r"^-A OUTPUT -d (?P<ip>\d{1,3}(?:\.\d{1,3}){3})(?:/32)? -p tcp(?: -m tcp)? "
    r"--dport (?P<port>\d+) -j (?P<verdict>ACCEPT|DNAT)"
    r"(?: --to-destination (?P<target_ip>\d{1,3}(?:\.\d{1,3}){3}):(?P<target_port>\d+))?\s*$"
)


@dataclass(frozen=True, slots=True)
class SessionSnapshotState:
    """The GC's per-session decision inputs (one existing session row).

    A session *absent* from the GC's state map is **deleted** — its snapshot
    is collectible without an event (the model is gone). Canonical filesystem
    state for an existing session is protected until the session is archived.
    ``last_event_at`` remains in the query shape for accounting compatibility; it is not a lifecycle gate.
    """

    session_id: str
    account_id: str
    archived_at: datetime | None
    last_event_at: datetime | None
    snapshot_ref: str | None
    snapshot_host: str | None
    snapshot_bytes: int | None


_GcVerdict = Literal["retain", "remove"]
_GcReason = Literal["protected_live", "archived", "deleted", "residue"]


@dataclass(frozen=True, slots=True)
class GcImageVerdict:
    """A classified managed image and what the GC should do with it."""

    image: ManagedImage
    session_id: str | None
    is_canonical: bool
    removal_ref: str  # the tag for a canonical image (cascade-deletes the chain), else the image id
    verdict: _GcVerdict
    reason: _GcReason


@dataclass(frozen=True, slots=True)
class GcPressureResult:
    """Capacity pressure observed without widening lifecycle deletion rules."""

    pool_used_bytes: int = 0
    pool_budget_bytes: int | None = None
    pressured_accounts: frozenset[str] = frozenset()

    @property
    def pressured(self) -> bool:
        return (
            self.pool_budget_bytes is not None and self.pool_used_bytes > self.pool_budget_bytes
        ) or bool(self.pressured_accounts)


PressureCallback = Callable[[GcPressureResult], Awaitable[None] | None]


def _archive_eligible(state: SessionSnapshotState, now: datetime, grace_seconds: int) -> bool:
    """Return whether an archived session has passed its retention grace."""
    archived_at = state.archived_at
    if archived_at is None:
        return False
    return (now - archived_at).total_seconds() >= grace_seconds


def _classify_images(
    images: list[ManagedImage],
    states: dict[str, SessionSnapshotState],
    *,
    this_host: str,
) -> list[GcImageVerdict]:
    """Classify canonical state by archive lifecycle; residue stays collectible."""
    parent_ids = {img.parent_id for img in images if img.parent_id}
    verdicts: list[GcImageVerdict] = []
    for img in images:
        if img.image_id in parent_ids:
            continue
        sid = img.labels.get(SESSION_LABEL_KEY)
        canonical_tag = snapshot_tag(this_host, sid) if sid else None
        is_canonical = canonical_tag is not None and canonical_tag in img.repo_tags
        removal_ref = canonical_tag if (is_canonical and canonical_tag) else img.image_id
        state = states.get(sid) if sid else None
        if is_canonical and state is not None:
            if state.archived_at is None:
                verdict: _GcVerdict = "retain"
                reason: _GcReason = "protected_live"
            else:
                verdict, reason = "remove", "archived"
        elif is_canonical:
            verdict, reason = "remove", "deleted"
        else:
            verdict, reason = "remove", "residue"
        verdicts.append(GcImageVerdict(img, sid, is_canonical, removal_ref, verdict, reason))
    return verdicts


# aios#2594: live-handle residue reclaim bounds. The age floor guards an image
# still being created (a flatten finishes in minutes); it is not retention.
_LIVE_RESIDUE_MIN_AGE = timedelta(minutes=30)
_LIVE_RESIDUE_RECLAIMS_PER_TICK = 2


def _normalize_image_id(ref: str) -> str:
    return ref.strip().lower().removeprefix("sha256:")


def _same_image_id(a: str, b: str) -> bool:
    """Whether two refs name the same image id (``sha256:`` optional; a
    >= 12-hex short id matches its full id). Non-hex refs never match."""
    na, nb = _normalize_image_id(a), _normalize_image_id(b)
    if not na or not nb or any(c not in "0123456789abcdef" for c in na + nb):
        return False
    short, full = sorted((na, nb), key=len)
    return short == full if len(short) < 12 else full.startswith(short)


_SALVAGE_BREAKER_COOLDOWN_S = 300.0

# In-band recovery lever for an escalated (deterministic) salvage breaker.
#
# The escalated state must name an action the operator/agent can actually
# take **in this build**. The session-scoped self-recycle route
# (``POST /v1/sessions/{id}/sandbox/recycle``, #2022) lands separately in
# #2031; naming it unconditionally would hand a wedged caller a 404 — a
# confidently wrong instruction is worse than a vague one, because it looks
# actionable. So the hint is *probed*, not assumed: we name the endpoint only
# when it is actually registered on the sessions router in this revision, and
# otherwise fall back to the recovery that is always available (removing the
# corpse, which self-clears the in-memory breaker on the next provision —
# exactly the manual fix used to end the 22 h outage).
_recycle_route_available: bool | None = None


def _recycle_route_registered() -> bool:
    """Is the self-recycle route actually served by this build?

    Probed once from the sessions router's own route table (the source of
    truth FastAPI serves from), then cached. Any import/introspection problem
    is treated as "not available" so the surfaced guidance degrades to the
    always-true fallback rather than to a 404.
    """
    global _recycle_route_available
    if _recycle_route_available is None:
        try:
            from aios.api.routers.sessions import router as sessions_router

            _recycle_route_available = any(
                getattr(route, "path", "").endswith("/sandbox/recycle")
                for route in sessions_router.routes
            )
        except Exception:  # pragma: no cover - defensive: never fail salvage on a probe
            _recycle_route_available = False
    return _recycle_route_available


def _salvage_recovery_hint(session_id: str) -> str:
    """The in-band recovery action to advertise, guaranteed to exist here."""
    if _recycle_route_registered():
        return (
            f"recover in-band via POST /v1/sessions/{session_id}/sandbox/recycle "
            'with body {"discard_unsalvaged": true} (self-recycle, #2022) — durable '
            "workspace, repositories, memory stores and uploads are bind mounts and survive"
        )
    return (
        "this build exposes no in-band recycle route, so recovery is out-of-band: remove the "
        "corpse (``docker rm -f <corpse_id>``) — the breaker state is in-memory and keyed on "
        "the corpse, so it self-clears on the next provision. Durable workspace, repositories, "
        "memory stores and uploads are bind mounts and survive; only writable-layer packages, "
        "caches and dotfiles are lost"
    )


class SandboxRegistry:
    """Maps session_id to a live :class:`SandboxHandle` with idle-TTL.

    Construct with the chosen :class:`SandboxBackend`; the registry holds
    it for the worker's lifetime and dispatches all provision/exec/destroy
    calls through it. Backend swaps require restarting the worker (the
    registry doesn't re-discover existing sandboxes from a different
    backend).
    """

    def __init__(self, backend: SandboxBackend) -> None:
        self._backend = backend
        # Snapshot transport seam (durable session sandboxes). v1 is the
        # identity store over the local daemon; multi-host is a drop-in
        # replacement here with no lifecycle changes.
        store_root = get_settings().sandbox_snapshot_store_root
        self._store: SnapshotStore = (
            TarballStore(backend, store_root)
            if store_root is not None
            else LocalDaemonStore(backend)
        )
        self._handles: dict[str, SandboxHandle] = {}
        self._git_proxies: dict[str, GitProxy] = {}
        self._secret_proxies: dict[str, SecretEgressProxy] = {}
        self._last_used: dict[str, float] = {}
        # A command may outlive idle TTL; the reaper must not tear down its container.
        self._active_execs: dict[str, int] = {}
        # Owners the idle reaper has committed to tearing down. Set in the same
        # synchronous step as the reaper's ``_active_execs`` re-check, and read
        # by ``exec`` in the same synchronous step as its counter increment, so
        # exec admission and idle teardown are mutually exclusive: either the
        # exec is counted first (reaper skips) or teardown is reserved first
        # (exec is refused, never started on a container about to be destroyed).
        self._idle_teardown: set[str] = set()
        self._locks: dict[str, asyncio.Lock] = {}
        self._reaper_task: asyncio.Task[None] | None = None
        self._gc_task: asyncio.Task[None] | None = None
        self._egress_refresh_task: asyncio.Task[None] | None = None
        self._egress_provision_results: dict[str, EgressProvisionResult] = {}
        self._egress_states: dict[str, EgressRefreshState] = {}
        self._provisioning_pressure = GcPressureResult()
        # GC liveness published to the worker production-watchdog state
        # (aios#2343) so a dead reclaimer alarms without reading logs.
        self._gc_health: SnapshotGcHealth = SNAPSHOT_GC_HEALTH
        # Consecutive salvage failures keyed by full corpse id. The value is
        # ``(owning_session_id, failures, alarmed)`` — the owning session is
        # stored so a salvage pass for one session only reconciles/clears its
        # OWN entries (``list_managed`` is session-filtered, so a session-A
        # pass must never GC session-B's open-breaker entry). ``alarmed``
        # records whether the one-shot operator wake has been emitted.
        self._salvage_failures: dict[str, tuple[str, int, bool]] = {}
        self._snapshot_timeout_failures: dict[str, int] = {}
        self._snapshot_timeout_alarmed: set[str] = set()
        # Process-local mirror of the DB outbox. The DB marker provides restart
        # recovery; this mirror also retries immediately when a test seam or a
        # transient writer failure keeps this registry alive between ticks.
        self._pending_snapshot_reset_notices: dict[str, str] = {}
        # Exact failure text and its consecutive repetition count. Once one
        # cause alone reaches the breaker threshold, cooldown cannot make the
        # identical operation transient; it remains escalated until recovery.
        self._salvage_failure_causes: dict[str, tuple[str, int]] = {}
        self._last_snapshot_failure: dict[str, str] = {}
        self._salvage_breaker_opened_at: dict[str, float] = {}
        # Strong refs for evict()'s fire-and-forget proxy-stop tasks.
        # asyncio only weak-refs tasks, so without this the task can be
        # GC'd before stop() unwinds the proxy's uvicorn server, httpx
        # client and bound TCP port.
        self._evict_proxy_stop_tasks: set[asyncio.Task[None]] = set()
        # Strong refs for release_if_mounts_changed's background salvages.
        # Kept apart from the set above because stop_all cancels these
        # instead of awaiting them: a salvage is a snapshot that can take
        # minutes, and a cancelled one leaves the corpse to the next salvage.
        self._mount_salvage_tasks: set[asyncio.Task[None]] = set()

    def set_provisioning_pressure(self, pressure: GcPressureResult) -> None:
        """Install the worker's latest GC-derived cold-provision admission state."""
        self._provisioning_pressure = pressure

    def _admit_capacity_provision(
        self, owner_id: str, *, account_id: str | None, durable: bool = True
    ) -> None:
        """Reject only provisions affected by the latest capacity pressure.

        Host-pool pressure applies to every cold provision. Account pressure is
        scoped to durable session sandboxes owned by that account; ephemeral run
        sandboxes never add snapshots and therefore do not consume account cap.
        """
        pressure = self._provisioning_pressure
        host_pressured = (
            pressure.pool_budget_bytes is not None
            and pressure.pool_used_bytes > pressure.pool_budget_bytes
        )
        account_pressured = (
            durable and account_id is not None and account_id in pressure.pressured_accounts
        )
        if not (host_pressured or account_pressured):
            return
        log.error(
            "sandbox.provisioning_pressure_alarm",
            owner_id=owner_id,
            account_id=account_id,
            pool_used_bytes=pressure.pool_used_bytes,
            pool_budget_bytes=pressure.pool_budget_bytes,
            pressured_accounts=sorted(pressure.pressured_accounts),
        )
        raise SandboxCapacityError(
            "sandbox provisioning temporarily unavailable: snapshot capacity pressure"
        )

    def _lock_for(self, session_id: str) -> asyncio.Lock:
        lock = self._locks.get(session_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[session_id] = lock
        return lock

    def owner_lock(self, owner_id: str) -> asyncio.Lock:
        """The per-owner provisioning lock, exposed for callers that must
        serialize an out-of-band mutation of an owner's durable state against a
        concurrent (re)provision — e.g. the browser control plane's
        ``clear_state``, which destroys the container and wipes the plane and
        must not race a cold provision that would re-mount it (jarbot#106).
        It is the SAME lock the internal provision/release paths take, so
        ``async with registry.owner_lock(id)`` genuinely excludes them."""
        return self._lock_for(owner_id)

    async def get_or_provision(
        self,
        session_id: str,
        *,
        pool: asyncpg.Pool[Any] | None = None,
    ) -> SandboxHandle:
        """Return the cached handle, or provision a new sandbox.

        Passing ``pool`` emits a ``sandbox_provision_*`` span pair on
        the cold-start path only (issue #78).

        Every warm hit probes ``backend.is_alive(handle)`` before
        returning. Issue #691: ``--rm`` containers that died between
        provisions (entrypoint exit, OOM kill, daemon-side cleanup)
        leave the cached handle dangling — the registry can't observe
        the loss until the next backend call fails. The probe costs one
        round-trip per warm hit and closes the common case: a not-alive
        answer is treated as a cache miss; the dead container's host-side
        resources are recycled and a fresh sandbox provisioned under the
        per-session lock.

        A second warm-hit probe re-reads ``sessions.spec_version`` and
        recycles the (still-alive) sandbox when it has drifted past the
        snapshot stamped on the handle (issue #713). A memory store or
        github repo attached/detached between steps bumps ``spec_version``
        via a Postgres trigger; the next step would otherwise reuse a
        sandbox whose mounts no longer match
        :func:`build_spec_from_session`. The version probe only runs when
        a ``pool`` is supplied (the cold-start span path already passes
        one) and is best-effort — a transient DB error returns the live
        handle rather than churning a healthy sandbox. A drifted version
        triggers a recycle: the alive container is SNAPSHOT then removed
        via ``_snapshot_and_remove`` before re-provisioning (durable session
        sandboxes — the FS survives the recycle so the immediately-following
        provision resolves the just-written tag, an FS-preserving reboot onto
        the current mounts).

        Best-effort, not a hard guarantee. The probe runs lock-free, so a
        container can still die between the probe and the caller's use,
        and a concurrent ``release``/reaper (which DO hold the per-session
        lock) can tear down a handle this warm probe just validated. Those
        callers cold-fail one backend call and self-correct on the next
        step — same as before this fix. The probe removes the *steady-
        state* staleness (a container that died turns sweeps earlier),
        not every TOCTOU window.
        """
        handle = self._handles.get(session_id)
        spec_version_drifted = False
        if handle is not None and await self._backend.is_alive(handle):
            if pool is None or not await self._spec_version_changed(session_id, handle, pool):
                self._last_used[session_id] = time.monotonic()
                return handle
            spec_version_drifted = True
            log.info(
                "sandbox.spec_version_drift_recycling",
                session_id=session_id,
                container_id=handle.sandbox_id[:12],
                handle_spec_version=handle.spec_version,
            )

        # ``handle`` is the dead or spec-version-drifted reference we just
        # probed (or None on a cold miss). Capture it: under the lock, a
        # *different* cached handle means a concurrent caller already
        # recycled+reprovisioned while we waited, and we trust theirs without
        # a second probe (they validated it micro-seconds ago via
        # backend.create). Only when the cached handle is still the same one
        # do we recycle it.
        stale = handle
        async with self._lock_for(session_id):
            current = self._handles.get(session_id)
            if current is not None and current is not stale:
                self._last_used[session_id] = time.monotonic()
                return current
            if current is not None:
                if spec_version_drifted:
                    # Container is still alive — SNAPSHOT then remove (durable
                    # session sandboxes, §5.4): the FS must survive the recycle
                    # so the immediately-following provision resolves the
                    # just-written snapshot tag — an FS-preserving reboot onto
                    # the current mounts. ``evict`` drops the cache/proxy/secret
                    # (the snapshot reads the container's labels, not the cache);
                    # ``_snapshot_and_remove`` stops + commits + writes the
                    # pointer + removes. On snapshot failure the corpse is
                    # retained and the following provision's salvage preamble
                    # recovers it.
                    self.evict(session_id, unload_session_caches=False)
                    await self._snapshot_and_remove(session_id, current)
                else:
                    log.warning(
                        "sandbox.stale_handle_recycling",
                        session_id=session_id,
                        container_id=current.sandbox_id[:12],
                    )
                    # Recycle the dead container's host-side resources (proxy,
                    # broker secret) but DELIBERATELY keep the session-level
                    # runtime caches: we're mid-step and about to hand a fresh
                    # sandbox back to the same step. ``_session_memory_mounts``
                    # in particular is consumed by the bash memory-reconcile
                    # that runs right after this returns (bash.py snapshots it
                    # *after* get_or_provision); clearing it here would make
                    # the before/after diff empty and silently drop the step's
                    # memory writes.
                    self.evict(session_id, unload_session_caches=False)
            account_id: str | None = None
            if pool is not None:
                from aios.services import sessions as sessions_service

                account_id = await sessions_service.load_session_account_id(pool, session_id)
            self._admit_capacity_provision(session_id, account_id=account_id)
            handle = await self._provision_with_span(session_id, pool=pool, account_id=account_id)
            self._handles[session_id] = handle
            self._last_used[session_id] = time.monotonic()
            return handle

    async def _spec_version_changed(
        self, session_id: str, handle: SandboxHandle, pool: asyncpg.Pool[Any]
    ) -> bool:
        """Return True iff ``sessions.spec_version`` drifted past the handle's
        snapshot (issue #713).

        Best-effort: any exception (transient DB error, session vanished)
        returns ``False`` so a healthy sandbox isn't recycled over a blip.
        One unscoped round-trip — this runs on every warm hit (every tool
        call reusing a live sandbox), so it must stay a single query.
        """
        try:
            async with pool.acquire() as conn:
                current = await queries.unscoped_get_session_spec_version(conn, session_id)
        except Exception as err:
            log.warning(
                "sandbox.spec_version_probe_failed",
                session_id=session_id,
                error=str(err),
            )
            return False
        return current != handle.spec_version

    async def _provision_with_span(
        self,
        session_id: str,
        *,
        pool: asyncpg.Pool[Any] | None,
        account_id: str | None = None,
    ) -> SandboxHandle:
        if pool is None:
            provisioned = await self._provision(session_id)
            self._egress_provision_results.pop(session_id)
            return provisioned

        from aios.services import sessions as sessions_service

        if account_id is None:
            account_id = await sessions_service.load_session_account_id(pool, session_id)
        span_start = await sessions_service.append_event(
            pool, session_id, "span", {"event": "sandbox_provision_start"}, account_id=account_id
        )
        is_error = False
        handle: SandboxHandle | None = None
        try:
            handle = await self._provision(session_id)
            outcome = self._egress_provision_results.pop(session_id)
            await sessions_service.append_event(
                pool,
                session_id,
                "lifecycle",
                {
                    "event": "egress_provisioned",
                    "hosts_installed": list(outcome.hosts_installed),
                    "hosts_skipped": [
                        {"host": item.host, "reason": item.reason} for item in outcome.hosts_skipped
                    ],
                },
                account_id=account_id,
            )
            return handle
        except Exception as err:
            is_error = True
            self._egress_provision_results.pop(session_id, None)
            if handle is not None:
                await self._destroy_quietly(handle, session_id)
            await sessions_service.append_event(
                pool,
                session_id,
                "lifecycle",
                {"event": "egress_provision_failed", "reason": str(err)},
                account_id=account_id,
            )
            raise
        finally:
            end_payload: dict[str, Any] = {
                "event": "sandbox_provision_end",
                "sandbox_provision_start_id": span_start.id,
                "is_error": is_error,
            }
            if handle is not None:
                end_payload["container_id"] = handle.sandbox_id[:12]
            await sessions_service.append_event(
                pool, session_id, "span", end_payload, account_id=account_id
            )

    async def _prewarmed_setup_satisfied(self, spec: SandboxSpec) -> bool:
        """True iff the image the container ran from is a prewarm bake of the
        CURRENT base — then ``install_egress_ca`` / ``install_packages`` are
        redundant and skippable (#1348).

        Fails toward False (do the work) on any mismatch/absence. Reading off
        ``run_image`` (``spec.snapshot_image or spec.image``, mirroring
        ``docker.py:217``) is load-bearing:

        - On a **resume** ``run_image`` is a tenant snapshot tag whose
          ``PREWARM_LABEL_KEY`` is absent ⇒ False ⇒ the (cheap, idempotent)
          CA/package execs still run (a resumed rootfs may post-date the bake).
        - On a **cold start** ``run_image == spec.image``; the gate is True only
          when that base was itself prewarmed against the CURRENT base ref, so a
          base change (``PREWARM_LABEL_KEY != spec.image``) disables the skip,
          identical to the #916 drift gate.
        """
        run_image = spec.snapshot_image or spec.image  # mirror docker.py:217
        labels = await self._backend.image_labels(run_image)
        return labels is not None and labels.get(PREWARM_LABEL_KEY) == spec.image

    async def _provision(self, session_id: str) -> SandboxHandle:
        """Salvage corpses, resolve the snapshot, create the sandbox, run setup.

        Runs under the per-session lock (held by :meth:`get_or_provision`), so
        the salvage preamble's stop/commit/remove is serialized against
        release and the idle reaper.
        """
        # Provision preamble (durable session sandboxes, §5.4): salvage any
        # crash corpse for this session BEFORE provisioning — container death
        # no longer loses data. Salvage failure fails the provision loud (raw
        # error into the tool result, model-actionable); never a silent resume
        # from a stale tag.
        await self._salvage_session_corpses(session_id)
        # First-commit crash heal (§5.3): a commit that succeeded but whose
        # pointer write crashed leaves a canonical tag with a NULL pointer.
        # Reconcile it from local truth so resolution below can't miss a local
        # snapshot (the GC tick covers the same case out-of-band).
        await self._reconcile_pointer_from_local(session_id)

        plan = await build_spec_from_session(session_id)
        # Record the proxies before anything else fallible runs: once
        # build_spec_from_session returns, its proxies are RUNNING and the
        # broker secret is REGISTERED, so a raise from _resolve_snapshot (below)
        # would otherwise escape with the proxies absent from these dicts —
        # release/evict/stop_all could never find them. Storing here keeps the
        # whole span through backend.create leak-safe via the cleanup below.
        if plan.git_proxy is not None:
            self._git_proxies[session_id] = plan.git_proxy
        if plan.secret_proxy is not None:
            self._secret_proxies[session_id] = plan.secret_proxy

        try:
            # Resolve the snapshot pointer through the store: verified-negative
            # existence, base-image drift, missing-snapshot detection. Returns
            # the spec to run from — snapshot tag resolved to a local image, or
            # cleared to None (cold start) on a detected reset.
            spec = await self._resolve_snapshot(session_id, plan.spec)
            handle = await self._backend.create(spec)
        except BaseException:
            # Spec was built (proxies are running, broker secret is registered)
            # but resolution or backend.create failed before the sandbox
            # exists. Drop all so their ports + token/secret maps don't leak.
            # No backend.destroy here — there is no sandbox yet.
            self._git_proxies.pop(session_id, None)
            if plan.git_proxy is not None:
                await self._stop_proxy_silently(plan.git_proxy, session_id, kind="git_proxy")
            self._secret_proxies.pop(session_id, None)
            if plan.secret_proxy is not None:
                await self._stop_proxy_silently(plan.secret_proxy, session_id, kind="secret_proxy")
            self._release_tool_broker_secret(session_id)
            raise

        # Setup steps after create. If any of these raise, tear the
        # sandbox down so we don't leak an empty container alongside
        # the proxy.
        try:
            # Cold-start latency optimization (#1348): skip the idempotent CA /
            # package execs when the image the container ran from is a prewarm
            # bake of the CURRENT base. NEVER skip ``_apply_egress_rules`` — the
            # iptables lockdown is never baked (§5.8 netns-lockdown-not-in-FS).
            if not await self._prewarmed_setup_satisfied(spec):
                await install_egress_ca(self._backend, handle)
                await install_packages(self._backend, handle, plan.env_config)
            self._egress_provision_results[session_id] = await self._apply_egress_rules(
                handle, plan
            )
        except BaseException:
            await self._destroy_quietly(handle, session_id)
            raise

        log.info(
            "sandbox.provisioned",
            session_id=session_id,
            container_id=handle.sandbox_id[:12],
            workspace_path=str(handle.workspace_path),
            backend=self._backend.name,
            networking=(
                plan.spec.network_policy.type if plan.spec.network_policy else "unrestricted"
            ),
            # Whether this was a snapshot resume or a cold start — so
            # "why did this session cold-start" is answerable after the fact
            # (consecutive provisions flipping snapshot→base expose even
            # operator-caused wipes). §5.9.
            resumed_from_snapshot=handle.snapshot_image is not None,
        )
        return handle

    # ── workflow-run sandboxes (#988) ────────────────────────────────────────

    async def get_or_provision_run(self, run_id: str) -> SandboxHandle:
        """Return the cached run sandbox handle, or provision a fresh one.

        The run-side analog of :meth:`get_or_provision`, owner-keyed on ``run_id``
        against the SAME ``_handles``/``_last_used``/``_lock_for`` maps (a run id is
        ``wfr_…``, a session id ``sess_…`` — disjoint namespaces, so one map holds
        both without collision). It is deliberately leaner than the session path:

        - **Warm hit = liveness probe ONLY.** No ``_spec_version_changed`` and no
          mount-drift check — both read ``sessions.*``, which a run has no row in.
          A run's surface is pinned at launch and its sandbox is ephemeral scratch,
          so there is nothing to drift against between calls.
        - **Cold path is snapshot-free.** :meth:`_provision_run` cold-starts from
          the env image every time (no salvage preamble, no snapshot resume) — the
          run sandbox carries no durable rootfs.

        Unlike the session path it takes no ``pool``: the run path reads no
        ``sessions.*`` row on either the warm probe or the cold provision and
        emits no provision span, so there is nothing to hand a connection to.
        """
        handle = self._handles.get(run_id)
        if handle is not None and await self._backend.is_alive(handle):
            self._last_used[run_id] = time.monotonic()
            return handle

        # Dead or cold: recycle under the per-owner lock. Capture the probed handle
        # so a concurrent caller that already reprovisioned (different cached
        # handle) is trusted without a second probe — same TOCTOU discipline as the
        # session path.
        stale = handle
        async with self._lock_for(run_id):
            current = self._handles.get(run_id)
            if current is not None and current is not stale:
                self._last_used[run_id] = time.monotonic()
                return current
            if current is not None:
                # The cached container is dead — drop it from the cache (no
                # snapshot: a run sandbox has no durable rootfs to preserve) and
                # cold-reprovision.
                await self._destroy_run_quietly(run_id, current)
            self._admit_capacity_provision(run_id, account_id=None, durable=False)
            handle = await self._provision_run(run_id)
            self._handles[run_id] = handle
            self._last_used[run_id] = time.monotonic()
            return handle

    async def _provision_run(self, run_id: str) -> SandboxHandle:
        """Cold-start a run's ephemeral sandbox: build the plan, create, run the
        non-session-specific setup (egress CA, packages, network lockdown).

        No salvage preamble, no snapshot resolution — the run sandbox is scratch
        with no durable rootfs. The run plan carries ``git_proxy=None``, so the
        lockdown (if the env is Limited) opens only the tool-broker port. Setup
        failure tears the sandbox down (so no empty container leaks) and drops the
        broker secret, then re-raises.
        """
        plan = await build_spec_from_run(run_id)
        if plan.secret_proxy is not None:
            self._secret_proxies[run_id] = plan.secret_proxy
        try:
            handle = await self._backend.create(plan.spec)
        except BaseException:
            # Spec was built (broker secret/proxy registered) but create failed before a
            # sandbox exists — drop worker-side state. No backend destroy: there is no
            # sandbox yet.
            self._secret_proxies.pop(run_id, None)
            if plan.secret_proxy is not None:
                await self._stop_proxy_silently(plan.secret_proxy, run_id, kind="secret_proxy")
            self._release_tool_broker_secret(run_id)
            raise

        try:
            # Same cold-start skip as the session path (#1348). A run never
            # resolves a snapshot (``plan.spec.snapshot_image is None``), so
            # ``run_image == plan.spec.image`` and the gate fires only when the
            # base is itself a prewarm of the current base. Lockdown still runs.
            if not await self._prewarmed_setup_satisfied(plan.spec):
                await install_egress_ca(self._backend, handle)
                await install_packages(self._backend, handle, plan.env_config)
            await self._apply_egress_rules(handle, plan)
        except BaseException:
            await self._destroy_run_quietly(run_id, handle)
            raise

        log.info(
            "sandbox.run_provisioned",
            run_id=run_id,
            container_id=handle.sandbox_id[:12],
            workspace_path=str(handle.workspace_path),
            backend=self._backend.name,
            networking=(
                plan.spec.network_policy.type if plan.spec.network_policy else "unrestricted"
            ),
        )
        return handle

    async def _destroy_run_quietly(self, run_id: str, handle: SandboxHandle) -> None:
        """Best-effort destroy of a run sandbox + drop its broker secret/proxy.

        Used by the partial-failure cleanup and the dead-handle recycle. Destroy
        errors are warnings (a teardown hiccup must never mask a primary error or
        block a recycle)."""
        # The run's netns (and its rules) dies with the container — drop the
        # egress-refresh stamp too, or the 30s sweep lock-cycles a ghost entry
        # forever and the dict grows unbounded under run churn.
        self._egress_states.pop(run_id, None)
        secret_proxy = self._secret_proxies.pop(run_id, None)
        if secret_proxy is not None:
            await self._stop_proxy_silently(secret_proxy, run_id, kind="secret_proxy")
        try:
            await self._backend.destroy(handle)
        except Exception as err:
            log.warning(
                "sandbox.run_destroy_failed",
                run_id=run_id,
                container_id=handle.sandbox_id[:12],
                error=str(err),
            )
        self._release_tool_broker_secret(run_id)

    async def release_run(self, run_id: str) -> None:
        """Tear down one run's ephemeral sandbox. No-op if not cached.

        The run-side analog of :meth:`release`, snapshot-free: a run sandbox has no
        durable rootfs, no proxies, and no pointer — so this is a bare
        ``backend.destroy`` + cache eviction + broker-secret drop, none of the
        session snapshot/pointer/proxy machinery. Pops
        ``_handles``/``_last_used``/``_egress_states`` but (like ``release``)
        NOT ``_locks`` — a concurrent
        :meth:`get_or_provision_run` holding the per-owner lock must keep finding it
        in the dict; the bounded one-lock-per-owner leak clears on worker restart.
        """
        handle = self._handles.pop(run_id, None)
        self._last_used.pop(run_id, None)
        self._egress_states.pop(run_id, None)
        if handle is None:
            secret_proxy = self._secret_proxies.pop(run_id, None)
            if secret_proxy is not None:
                await self._stop_proxy_silently(secret_proxy, run_id, kind="secret_proxy")
            self._release_tool_broker_secret(run_id)
            return
        await self._destroy_run_quietly(run_id, handle)

    # ── account browser sandboxes ("the computer", jarbot#106) ──────────────

    async def get_or_provision_browser(self, account_id: str) -> SandboxHandle:
        """Return the account's shared browser container handle, provisioning cold.

        The third owner kind in the SAME ``_handles``/``_last_used``/``_lock_for``
        maps — owner-keyed on the ``acc_…`` account id itself, so "one computer
        per account, deployment-wide" holds by construction (the worker is a
        singleton and the map is per-worker). Leaner even than the run path:

        - **Warm hit = liveness probe only** — no spec-version, no mount drift
          (nothing in ``sessions.*`` describes the browser).
        - **Cold path is snapshot-free and near-setup-free** — no salvage, no
          egress CA, no packages. Its ONE setup step is the L3 deny-internal
          egress sidecar (metadata/RFC1918/CGNAT dropped, public web open); the
          container is otherwise exec-only on the ICC-off browser bridge, and
          its durable state (the Chromium profile) lives on the plane bind
          mount, not the rootfs.

        Raises :class:`~aios.sandbox.spec.BrowserImageUnconfiguredError` before
        any Docker call when the deployment has no browser image configured.
        """
        handle = self._handles.get(account_id)
        if handle is not None and await self._backend.is_alive(handle):
            self._last_used[account_id] = time.monotonic()
            return handle

        stale = handle
        async with self._lock_for(account_id):
            current = self._handles.get(account_id)
            if current is not None and current is not stale:
                self._last_used[account_id] = time.monotonic()
                return current
            if current is not None:
                # Dead container: bare-destroy and cold-reprovision. Page state
                # is gone (the model learns via its next action's fresh boot id);
                # the profile survives on the plane mount.
                await self._destroy_browser_quietly(account_id, current)
            self._admit_capacity_provision(account_id, account_id=account_id, durable=False)
            handle = await self._provision_browser(account_id)
            self._handles[account_id] = handle
            self._last_used[account_id] = time.monotonic()
            return handle

    async def _provision_browser(self, account_id: str) -> SandboxHandle:
        """Cold-start the account's browser container: create, then lock egress.

        No proxies, no broker secret, no snapshot. The one setup step is the L3
        deny-internal egress sidecar (:func:`apply_browser_deny_internal`): the
        browser renders untrusted web content, so metadata/RFC1918/CGNAT egress
        is dropped while the public web stays open. A lockdown failure fails the
        provision — the just-created container is torn down and the error
        propagates — rather than handing back a browser that can reach internal
        services.

        A configured custom browser runtime is rejected UP FRONT: the egress
        sidecar installs iptables in the container's netns, which does not
        initialize under a non-default runtime (runsc's netstack), so a
        custom-runtime browser would fail closed mid-provision with an opaque
        iptables error. The guard makes that a clean, model-visible refusal.
        """
        # Reject a configured custom browser runtime up front. This checks the
        # SETTING; the supported posture is the default runtime, which must be
        # runc. (On a host whose Docker daemon default-runtime is itself a
        # custom runtime, a browser with the setting unset would inherit it and
        # fail closed at the egress sidecar below instead — never a bypass.)
        runtime = get_settings().sandbox_browser_runtime
        if runtime is not None:
            log.warning(
                "sandbox.browser_runtime_unsupported",
                account_id=account_id,
                runtime=runtime,
            )
            raise BrowserRuntimeUnsupportedError(
                "browser egress isolation requires the default container runtime; "
                "a custom browser runtime is not supported (its network namespace "
                "cannot carry the egress rules)"
            )
        spec = build_spec_from_browser(account_id)
        handle = await self._backend.create(spec)
        try:
            await apply_browser_deny_internal(self._backend, handle)
        except BaseException:
            # Fail closed: never hand back a browser whose untrusted web content
            # can reach internal/metadata endpoints because its egress lockdown
            # didn't land. ``BaseException`` (not ``Exception``) so a provision
            # cancellation/timeout still tears the container down, matching the
            # session-provision teardown. Nothing else was registered, so a bare
            # destroy suffices.
            await self._destroy_browser_quietly(account_id, handle)
            raise
        log.info(
            "sandbox.browser_provisioned",
            account_id=account_id,
            container_id=handle.sandbox_id[:12],
            backend=self._backend.name,
        )
        return handle

    async def _destroy_browser_quietly(self, account_id: str, handle: SandboxHandle) -> None:
        """Best-effort destroy of a browser container (warn, never raise)."""
        try:
            await self._backend.destroy(handle)
        except Exception as err:
            log.warning(
                "sandbox.browser_destroy_failed",
                account_id=account_id,
                container_id=handle.sandbox_id[:12],
                error=str(err),
            )

    async def release_browser(self, account_id: str) -> None:
        """Tear down the account's browser container. No-op if not cached.

        A bare destroy + cache eviction: no snapshot (durable state lives on
        the plane bind mount), no pointer, no proxies, no broker secret. Pops
        ``_handles``/``_last_used`` but (like the other release arms) NOT
        ``_locks``.
        """
        handle = self._handles.pop(account_id, None)
        self._last_used.pop(account_id, None)
        if handle is None:
            return
        await self._destroy_browser_quietly(account_id, handle)

    def touch_browser(self, account_id: str) -> None:
        """Bump the browser container's idle-reaper keepalive iff cached.

        The takeover grant reaper calls this for every account holding a
        fresh-heartbeat open grant (jarbot#106 §4.4): a >30-minute human
        session must not lose Chromium to the idle reaper. Deliberately does
        NOT provision — a missing container stays missing until the next
        genuine browser action.
        """
        if account_id in self._handles:
            self._last_used[account_id] = time.monotonic()

    @staticmethod
    def _secret_dnat(plan: ProvisioningPlan) -> tuple[list[str], tuple[str, int] | None]:
        """Build the ``(dnat_hosts, dnat_target)`` pair for the secret-egress swap.

        Shared by the Limited lockdown branch and the Unrestricted DNAT-only
        branch (#1153) so the credential-host extraction lives in one place.
        Returns ``([], None)`` when the plan carries no secret proxy (no env-var
        credentials), so the caller can cleanly skip DNAT wiring.

        The host list no longer generates per-address rules (#2042) — the netns
        chokepoint is keyed on the sentinel that the worker-controlled resolver
        returns for these NAMES. It still drives the interception's presence,
        the resolver's host set, and the refresh state.

        Each credential's ``allowed_hosts`` holds canonical entries (a bare host
        or a ``host/path-prefix``); the DNAT keys on the bare host only, de-dup'd.
        """
        from aios.models.vaults import parse_allowed_host_entry

        if plan.secret_proxy is None:
            return [], None
        dnat_target = (WORKER_NETWORK_ALIAS, plan.secret_proxy.port)
        dnat_hosts: list[str] = []
        seen: set[str] = set()
        for cred in plan.env_var_credentials:
            for entry in cred.allowed_hosts:
                host, _prefix = parse_allowed_host_entry(entry)
                if host not in seen:
                    seen.add(host)
                    dnat_hosts.append(host)
        return dnat_hosts, dnat_target

    async def _apply_egress_rules(
        self, handle: SandboxHandle, plan: ProvisioningPlan
    ) -> EgressProvisionResult:
        """Wire the sandbox's egress rules from the provisioning plan.

        Three cases (#1153):

        - **Limited** networking → full iptables lockdown (``-P OUTPUT DROP`` +
          per-host ACCEPTs), plus the name-based credential chokepoint when the
          plan carries env-var credentials.
        - **Unrestricted / no-networking-config WITH env-var credentials** →
          chokepoint only: intercept credential-host egress while leaving
          general egress open (no DROP). The secret swap fires; the env
          allowlist is not the containment boundary (the operator's CMA-faithful
          choice).

        In BOTH cases the chokepoint is keyed on the credential NAMES, not on
        sampled addresses (#2042): sandbox ``:53`` is redirected to this
        session's worker-controlled resolver, which answers those names with a
        non-routable sentinel whose only route out is the DNAT to the
        secret-egress proxy.
        - **Unrestricted / no config WITHOUT credentials** → nothing (today's
          early return: no proxy, no DNAT).
        """
        from aios.harness import runtime
        from aios.models.environments import LimitedNetworking

        networking = plan.env_config.networking if plan.env_config else None
        dnat_hosts, dnat_target = self._secret_dnat(plan)
        # The credential resolver is owned by the secret proxy and started as
        # part of its ``start()``, so a running proxy always has a port here
        # (#2042). ``dnat_target is not None`` ⟺ ``plan.secret_proxy is not
        # None``, so the two are read together.
        dns_port = plan.secret_proxy.dns_port if plan.secret_proxy is not None else None

        if dnat_target is not None and dns_port is None:
            # Unreachable via the plan builder (the proxy owns the resolver), so
            # this is the fail-closed backstop for a future caller that wires a
            # DNAT target without a resolver: refuse rather than fall back to
            # any address-keyed shape.
            raise SandboxBackendError(
                f"credential resolver port missing for session {handle.owner_id}; "
                "refusing to run an env-var-credentialed sandbox without "
                "name-based credential-host interception (#2042)"
            )

        operator_hosts = await self._operator_hosts(plan)

        if isinstance(networking, LimitedNetworking):
            extra_host_ports: list[tuple[str, int]] = [
                (WORKER_NETWORK_ALIAS, runtime.require_tool_broker().port),
            ]
            if plan.git_proxy is not None:
                extra_host_ports.append((WORKER_NETWORK_ALIAS, plan.git_proxy.port))
            if dnat_target is not None:
                # Open the filter OUTPUT for the rewritten (post-DNAT) flow to
                # the proxy endpoint — mirrors the git_proxy precedent. (#878)
                extra_host_ports.append((WORKER_NETWORK_ALIAS, dnat_target[1]))
            outcome = await apply_network_lockdown(
                self._backend,
                handle,
                networking,
                extra_host_ports=extra_host_ports,
                dnat_hosts=dnat_hosts,
                dnat_target=dnat_target,
                # Port of this session's worker-controlled credential resolver
                # (#2042): ALL sandbox :53 is DNATed here so credential names
                # resolve to the sentinel and never to a real pool address.
                dns_port=dns_port,
                # The worker-resolved ``--add-host`` table (#2410): makes the
                # ``$PROXY_IP`` lookup land on the runsc shape, whose operator
                # chroot cannot see the sandbox's hosts file at all.
                operator_hosts=operator_hosts,
                # Pin the lockdown sidecar to the same container runtime as the
                # sandbox it locks down (#1014) — sourced from the sandbox's own
                # provisioning spec, never ambient config.
                runtime=plan.spec.runtime,
            )
        elif dnat_target is not None:
            # Unrestricted (or no networking config) WITH env-var credentials:
            # install the DNAT-only swap chokepoint, leaving general egress
            # open. This is the #2042 path: with interception keyed on the
            # NAME, the open filter policy can no longer let an unsampled
            # address out.
            assert dns_port is not None  # guarded above; re-stated for the checker
            outcome = await apply_secret_egress_dnat(
                self._backend,
                handle,
                dnat_hosts=dnat_hosts,
                dnat_target=dnat_target,
                dns_port=dns_port,
                operator_hosts=operator_hosts,
                runtime=plan.spec.runtime,
            )
        else:
            outcome = EgressProvisionResult()
        # else: Unrestricted, no credentials → no network-rule work.
        if dnat_target is None:
            # A successful credential-free reprovision supersedes any persisted
            # intercept set from the previous sandbox generation — but it is NOT
            # an observation. No rules were installed and none were read back, so
            # publishing ``[]`` here would be an affirmative "nothing is
            # intercepted" derived purely from configuration: precisely the
            # config-reported-as-observed error this endpoint exists to expose,
            # and the one rule this subsystem must not break itself. Invalidate
            # instead — the tombstone says "not observable", which is true.
            await self._invalidate_session_egress_by_id(handle.owner_id, reason="no_credentials")
        else:
            limited_hosts: set[str] = set()
            if isinstance(networking, LimitedNetworking):
                limited_hosts.update(networking.allowed_hosts)
                if networking.allow_package_managers:
                    limited_hosts.update(PACKAGE_REGISTRY_HOSTS)
            await self._stamp_egress_state(
                handle,
                credential_hosts=frozenset(dnat_hosts),
                limited_hosts=frozenset(limited_hosts),
                fallback_proxy_port=dnat_target[1],
                operator_hosts=operator_hosts,
                runtime=plan.spec.runtime,
                credentials=plan.env_var_credentials,
            )
        return outcome

    async def _operator_hosts(self, plan: ProvisioningPlan) -> Mapping[str, str]:
        """The operator-supplied name table baked into this sandbox's egress scripts.

        Exactly the ``--add-host`` entries :meth:`SandboxBackend.create` passes
        for this spec, resolved to addresses HERE, on the worker, so that the
        generated scripts never have to look an operator-supplied name up
        through anything the tenant can write
        (:class:`aios.sandbox.setup.ResolveScope`) or through a netns view the
        runsc operator chroot does not have.

        ``host_gateway_alias is None`` is the worker-in-container shape: Docker's
        embedded DNS already knows every name these scripts resolve — so the
        table is empty and the resolver falls straight through to it. (A runsc
        sandbox in that shape gets one ``--add-host`` for the worker alias so
        the TENANT can reach the broker without the embedded DNS its Sentry
        cannot see; it is deliberately not mirrored here, because under runsc
        these scripts read the operator image's hosts file rather than the
        sandbox's. The embedded DNS is equally invisible to them, so Limited
        networking in the runsc + worker-in-container shape still has no name
        source (#923).)
        """
        alias = plan.spec.host_gateway_alias
        if alias is None:
            return NO_OPERATOR_HOSTS
        return {alias: await resolve_host_gateway()}

    async def _stamp_egress_state(
        self,
        handle: SandboxHandle,
        *,
        credential_hosts: frozenset[str],
        limited_hosts: frozenset[str],
        fallback_proxy_port: int,
        operator_hosts: Mapping[str, str] = NO_OPERATOR_HOSTS,
        runtime: str | None,
        credentials: tuple[ResolvedEnvVarCredential, ...] = (),
    ) -> None:
        """Seed the refresh state from the egress rules ACTUALLY installed.

        The apply scripts resolve their hosts in-script (``resolve_ipv4``), so
        a second stamp-time resolve can diverge from the installed rules under
        short-TTL/round-robin DNS — leaving ``pinned`` disagreeing with the
        table: an installed-but-untracked rule that eviction can never remove.
        So the stamp reads the live rules back (``iptables -S`` / ``-t nat
        -S``) and seeds ``pinned`` — and the DNAT ``--to-destination`` used
        for future deletes — from them. A fresh resolve is still taken, but
        only to ATTRIBUTE installed IPs to hosts; IPs it returns that have no
        installed rule are NOT seeded (the first sweep tick installs them
        through the refresh script instead).

        Fail-closed: if the rules can't be read back (or the DNAT target is
        ambiguous), the session is left UNSWEPT and a warning names it —
        never a state stamped from unverified data.

        Every one of those unswept returns ALSO invalidates the persisted
        intercept set (``_invalidate_session_egress_by_id``). The published state
        must never outlive the provisioning it describes: this provision
        succeeded, so the previous generation's row now describes a sandbox
        that is gone. Leaving it would make GET answer "is this host
        intercepted?" from a dead sandbox's configuration. Invalidation is a
        DELETE, not an empty stamp — an empty host list is an affirmative
        "nothing is intercepted", which is the false all-clear this endpoint
        exists to prevent, whereas an absent row reports "I could not observe
        it" via the same ``NotFoundError`` contract as unreadable state.
        """
        # PROVISION scope: this resolve must see exactly what the apply script
        # saw (``--add-host`` alias included) or ``pinned`` disagrees with the
        # rules it is attributing. It runs in the same pre-tenant window, so the
        # netns hosts file is still operator input. The refresh tick that comes
        # later does NOT get that arm — see ``_refresh_egress_once``.
        resolved = await self._resolve_egress_hosts(
            handle,
            set(credential_hosts) | set(limited_hosts),
            runtime,
            scope=ResolveScope.PROVISION,
            operator_hosts=operator_hosts,
        )
        installed = await self._read_installed_egress_rules(handle, runtime)
        if installed is None:
            log.warning(
                "sandbox.egress_refresh_unswept",
                owner_id=handle.owner_id,
                reason="rule_readback_failed",
            )
            await self._invalidate_session_egress_by_id(
                handle.owner_id, reason="rule_readback_failed"
            )
            return
        dnat_ips, accept_ips, proxy_targets = installed
        if len(proxy_targets) == 1:
            proxy_ip, proxy_port = next(iter(proxy_targets))
        elif proxy_targets:
            # Multiple distinct --to-destination targets: the refresh deletes
            # could only ever match one of them. Refuse to stamp (loudly)
            # rather than track rules we cannot evict.
            log.warning(
                "sandbox.egress_refresh_unswept",
                owner_id=handle.owner_id,
                reason="ambiguous_dnat_target",
                targets=sorted(f"{ip}:{port}" for ip, port in proxy_targets),
            )
            await self._invalidate_session_egress_by_id(
                handle.owner_id, reason="ambiguous_dnat_target"
            )
            return
        elif credential_hosts:
            # Credential hosts but no installed DNAT rule: the provision
            # verify (#984) should have failed before we got here. Leave the
            # session unswept rather than stamp a proxy target we never saw.
            log.warning(
                "sandbox.egress_refresh_unswept",
                owner_id=handle.owner_id,
                reason="no_installed_dnat",
            )
            await self._invalidate_session_egress_by_id(handle.owner_id, reason="no_installed_dnat")
            return
        else:
            # No credential hosts → no DNAT rules to read the proxy from (and
            # none to refresh). Resolve the alias so limited-host ACCEPT
            # refresh still runs; on a miss, leave the session unswept.
            proxy_ips = await self._resolve_egress_hosts(
                handle,
                {WORKER_NETWORK_ALIAS},
                runtime,
                scope=ResolveScope.PROVISION,
                operator_hosts=operator_hosts,
            )
            if not proxy_ips.get(WORKER_NETWORK_ALIAS):
                log.warning(
                    "sandbox.egress_refresh_unswept",
                    owner_id=handle.owner_id,
                    reason="proxy_alias_resolve_miss",
                )
                await self._invalidate_session_egress_by_id(
                    handle.owner_id, reason="proxy_alias_resolve_miss"
                )
                return
            proxy_ip = sorted(proxy_ips[WORKER_NETWORK_ALIAS])[0]
            proxy_port = fallback_proxy_port
        from aios.models.vaults import parse_allowed_host_entry

        # The observed intercept set, derived from the LIVE read-back. A
        # configured host is reported intercepted only when at least one of its
        # currently resolved IPs carries an installed DNAT rule. This publishes
        # unconditionally — including the empty list when `credentials` is
        # empty — because the row must describe THIS provisioning, and a
        # credential-free (or fully un-intercepted) provisioning is a real
        # observation, not a reason to leave the previous one standing.
        hosts = []
        for credential in credentials:
            for entry in credential.allowed_hosts:
                host, _prefix = parse_allowed_host_entry(entry)
                if resolved.get(host, set()) & dnat_ips:
                    hosts.append(
                        {
                            "host": host,
                            "intercepted": True,
                            "source_credential_id": credential.credential_id,
                            "secret_name": credential.secret_name,
                        }
                    )
        await self._publish_session_egress(handle, hosts)

        self._egress_states[handle.owner_id] = EgressRefreshState(
            credential_hosts=credential_hosts,
            limited_hosts=limited_hosts,
            proxy_port=proxy_port,
            proxy_ip=proxy_ip,
            runtime=runtime,
            pinned=self._seed_pinned_from_installed(
                resolved,
                credential_hosts=credential_hosts,
                limited_hosts=limited_hosts,
                dnat_ips=dnat_ips,
                accept_ips=accept_ips,
            ),
            operator_hosts=operator_hosts,
        )

    @staticmethod
    async def _publish_session_egress(
        handle: SandboxHandle, hosts: list[dict[str, object]]
    ) -> None:
        """Publish the observed intercept set for a successful session provision.

        Best-effort by construction. This call sits inside the provisioning
        ``try`` whose ``except BaseException`` destroys the container, so an
        exception escaping here would tear down a HEALTHY, fully provisioned
        sandbox over a purely observational write — trading a working session
        for a diagnostics row. The failure is logged and swallowed: a missing
        row already reads as "not observable" (``NotFoundError``), which is the
        honest answer, whereas a destroyed sandbox is an outage.
        """
        if not handle.owner_id.startswith(f"{ids.SESSION}_"):
            return
        from aios.harness import runtime as harness_runtime

        try:
            async with harness_runtime.require_pool().acquire() as conn:
                await queries.stamp_session_egress(conn, handle.owner_id, hosts)
        except Exception as err:
            log.warning(
                "sandbox.session_egress_publish_failed",
                owner_id=handle.owner_id,
                error=str(err),
            )

    @staticmethod
    async def _invalidate_session_egress_by_id(session_id: str, *, reason: str) -> None:
        """Tombstone a session's persisted intercept set by id.

        Called both when live rules could not be read back after a publish
        (the prior row would present a dead configuration as the current
        intercept set — "unknown" is recoverable, a confidently wrong answer
        misroutes an incident) and on the teardown paths
        (``release``/``evict``/idle-reap/``stop_all``), which hold no
        ``SandboxHandle`` — they have already popped it — yet are exactly the
        paths that must invalidate: a destroyed sandbox's hosts are the
        clearest case of state outliving the provisioning it describes.

        Best-effort for the same reason as the publish path: this runs during
        teardown, and a DB hiccup must not turn releasing a sandbox into a
        raised exception on a shutdown path.
        """
        if not session_id.startswith(f"{ids.SESSION}_"):
            # Only sessions persist an egress intercept set; run/browser owners
            # (and anything else) have nothing to tombstone.
            return
        from aios.harness import runtime as harness_runtime

        log.warning(
            "sandbox.session_egress_state_invalidated",
            owner_id=session_id,
            reason=reason,
        )
        try:
            async with harness_runtime.require_pool().acquire() as conn:
                await queries.clear_session_egress(conn, session_id)
        except Exception as err:
            log.warning(
                "sandbox.session_egress_invalidate_failed",
                owner_id=session_id,
                reason=reason,
                error=str(err),
            )

    async def _read_installed_egress_rules(
        self, handle: SandboxHandle, runtime: str | None
    ) -> tuple[set[str], set[str], set[tuple[str, int]]] | None:
        """Read back the per-host egress rules live in the sandbox netns.

        Returns ``(dnat_ips, accept_ips, proxy_targets)`` — the destination
        IPs carrying a nat-OUTPUT :443 DNAT, the destination IPs carrying a
        filter-OUTPUT :80/:443 ACCEPT, and the set of distinct DNAT
        ``--to-destination`` endpoints — or ``None`` when the read-back
        sidecar itself failed (the caller leaves the session unswept).
        """
        settings = get_settings()
        result = await self._backend.run_netns_sidecar(
            handle.sandbox_id,
            image=settings.docker_image,
            script=build_egress_dump_script(),
            timeout_seconds=15,
            max_output_bytes=settings.bash_max_output_bytes,
            runtime=runtime,
        )
        if result.exit_code != 0:
            return None
        dnat_ips: set[str] = set()
        accept_ips: set[str] = set()
        proxy_targets: set[tuple[str, int]] = set()
        section = ""
        for line in result.stdout.splitlines():
            line = line.strip()
            if line in ("=filter=", "=nat="):
                section = line
                continue
            match = _EGRESS_RULE_RE.match(line)
            if match is None:
                continue
            port = int(match.group("port"))
            if (
                section == "=nat="
                and match.group("verdict") == "DNAT"
                and port == 443
                and match.group("target_ip") is not None
            ):
                dnat_ips.add(match.group("ip"))
                proxy_targets.add((match.group("target_ip"), int(match.group("target_port"))))
            elif section == "=filter=" and match.group("verdict") == "ACCEPT" and port in (80, 443):
                accept_ips.add(match.group("ip"))
        return dnat_ips, accept_ips, proxy_targets

    @staticmethod
    def _seed_pinned_from_installed(
        resolved: dict[str, set[str]],
        *,
        credential_hosts: frozenset[str],
        limited_hosts: frozenset[str],
        dnat_ips: set[str],
        accept_ips: set[str],
    ) -> dict[str, dict[str, int]]:
        """Attribute the installed rule IPs to hosts, seeding ``pinned``.

        An installed IP is attributed to a host when that host's stamp-time
        resolution returned it (and the rule shape matches the host's
        category). Installed IPs NO host's resolution claims (the apply's
        in-script resolve diverged from the stamp-time one) are attributed to
        EVERY host of the matching category, so aging can still evict them —
        the refresh script's idempotent deletes make any over-attributed
        extra ``-D`` a harmless no-op.
        """
        pinned: dict[str, dict[str, int]] = {}
        claimed_dnat: set[str] = set()
        claimed_accept: set[str] = set()
        for host in sorted(credential_hosts | limited_hosts):
            ips: set[str] = set()
            fresh = resolved.get(host, set())
            if host in credential_hosts:
                hit = fresh & dnat_ips
                claimed_dnat |= hit
                ips |= hit
            if host in limited_hosts:
                hit = fresh & accept_ips
                claimed_accept |= hit
                ips |= hit
            pinned[host] = dict.fromkeys(sorted(ips), 0)
        for host, ages in pinned.items():
            if host in credential_hosts:
                for ip in sorted(dnat_ips - claimed_dnat):
                    ages.setdefault(ip, 0)
            if host in limited_hosts:
                for ip in sorted(accept_ips - claimed_accept):
                    ages.setdefault(ip, 0)
        return pinned

    async def _resolve_egress_hosts(
        self,
        handle: SandboxHandle,
        hosts: set[str],
        runtime: str | None,
        *,
        scope: ResolveScope,
        operator_hosts: Mapping[str, str],
    ) -> dict[str, set[str]]:
        settings = get_settings()
        result = await self._backend.run_netns_sidecar(
            handle.sandbox_id,
            image=settings.docker_image,
            script=build_egress_resolve_script(hosts, scope=scope, operator_hosts=operator_hosts),
            timeout_seconds=15,
            max_output_bytes=settings.bash_max_output_bytes,
            runtime=runtime,
        )
        if result.exit_code != 0:
            return {}
        resolved: dict[str, set[str]] = {host: set() for host in hosts}
        for line in result.stdout.splitlines():
            host, separator, ip = line.partition(" ")
            if separator and host in resolved:
                resolved[host].add(ip)
        return resolved

    async def _merge_egress_resolutions(
        self, session_id: str, resolved: dict[str, set[str]]
    ) -> None:
        state = self._egress_states[session_id]
        old = {host: set(ips) for host, ips in state.pinned.items()}
        candidate = {host: dict(ips) for host, ips in state.pinned.items()}
        for host, fresh in resolved.items():
            if not fresh:
                continue
            ages = candidate.setdefault(host, {})
            for ip in list(ages):
                ages[ip] = 0 if ip in fresh else ages[ip] + 1
                if ages[ip] >= _EGRESS_EVICT_AFTER_SUCCESSES:
                    del ages[ip]
            for ip in fresh:
                ages[ip] = 0
        new = {host: set(ips) for host, ips in candidate.items()}
        if new == old:
            state.pinned = candidate
            return
        handle = self._handles.get(session_id)
        if handle is None:
            return
        # The SAME predicate the builder refuses deletions on, read here too.
        # The refusal script exits 0, so advancing ``pinned`` on that success
        # would FORGET IPs whose rules were deliberately left installed —
        # permanently untracked and un-evictable, which inverts the discipline
        # the nonzero-exit path below establishes. Hold ``pinned`` and warn
        # instead, so the next tick retries the same delta once the inventory
        # is complete. That is the refusal's escalation path: it is a retry
        # with an operator signal, never a terminal state.
        unread = egress_unread_hosts(
            new_ips=new,
            credential_hosts=set(state.credential_hosts),
            limited_hosts=set(state.limited_hosts),
        )
        settings = get_settings()
        result = await self._backend.run_netns_sidecar(
            handle.sandbox_id,
            image=settings.docker_image,
            script=build_egress_refresh_script(
                old_ips=old,
                new_ips=new,
                credential_hosts=set(state.credential_hosts),
                limited_hosts=set(state.limited_hosts),
                dnat_target=(state.proxy_ip, state.proxy_port),
            ),
            timeout_seconds=15,
            max_output_bytes=settings.bash_max_output_bytes,
            runtime=state.runtime,
        )
        if result.exit_code == 0 and not unread:
            state.pinned = candidate
        elif unread:
            # Deletions were refused (incomplete inventory). The adds DID
            # apply, but ``pinned`` must not advance past the IPs whose
            # deletes were withheld, or their rules stay installed with
            # nothing tracking them.
            log.warning(
                "sandbox.egress_refresh_deletes_refused",
                session_id=session_id,
                unread_hosts=unread,
            )
        else:
            # Loud, not silent: `pinned` is deliberately NOT advanced, so the
            # next tick retries the SAME old→new delta (the refresh script's
            # idempotent adds/deletes make the retry safe). A repeating
            # warning here is the operator signal that a session's egress
            # refresh is wedged.
            log.warning(
                "sandbox.egress_refresh_apply_failed",
                session_id=session_id,
                exit_code=result.exit_code,
                stderr=result.stderr[:500],
            )

    async def _refresh_egress_once(self) -> None:
        for session_id, state in list(self._egress_states.items()):
            lock = self._lock_for(session_id)
            if lock.locked():
                continue
            await lock.acquire()
            try:
                handle = self._handles.get(session_id)
                if handle is not None:
                    # REFRESH scope: the tenant has owned this container since
                    # the provision stamp, so its ``/etc/hosts`` is no longer
                    # operator input and is not read. An allowed name resolves
                    # from the operator table or from DNS, never from a file a
                    # tenant could point at an address of their choosing to
                    # widen the ACCEPTs this tick installs (#2410).
                    resolved = await self._resolve_egress_hosts(
                        handle,
                        set(state.credential_hosts) | set(state.limited_hosts),
                        state.runtime,
                        scope=ResolveScope.REFRESH,
                        operator_hosts=state.operator_hosts,
                    )
                    await self._merge_egress_resolutions(session_id, resolved)
            except Exception as err:
                log.warning("sandbox.egress_refresh_skipped", session_id=session_id, error=str(err))
            finally:
                lock.release()

    async def _egress_refresh_loop(self) -> None:
        while True:
            await asyncio.sleep(_EGRESS_REFRESH_INTERVAL_SECONDS)
            await self._refresh_egress_once()

    def start_egress_refresh(self) -> asyncio.Task[None]:
        if self._egress_refresh_task is None:
            self._egress_refresh_task = asyncio.create_task(
                self._egress_refresh_loop(), name="sandbox-egress-refresh"
            )
        return self._egress_refresh_task

    def stop_egress_refresh(self) -> None:
        if self._egress_refresh_task is not None:
            self._egress_refresh_task.cancel()
            self._egress_refresh_task = None

    async def _stop_proxy_silently(
        self, proxy: GitProxy | SecretEgressProxy, session_id: str, *, kind: str
    ) -> None:
        """Stop ``proxy``, log + swallow any error.

        Used by every cleanup path; a stuck proxy must never block
        sandbox teardown or propagate a secondary exception over a
        primary one. ``kind`` (``"git_proxy"`` / ``"secret_proxy"``)
        names the proxy type in the failure log so a secret-egress stop
        failure isn't mis-attributed to the git proxy in logs/alerts.
        """
        try:
            await proxy.stop()
        except Exception as err:
            log.warning(
                "sandbox.proxy_stop_failed",
                kind=kind,
                session_id=session_id,
                error=str(err),
            )

    def _spawn_evict_proxy_stop(
        self, proxy: GitProxy | SecretEgressProxy, session_id: str, *, kind: str
    ) -> None:
        """Fire-and-forget stop of an evicted proxy, holding a strong ref.

        ``evict`` is on a retry path and can't block on ``stop()``'s up-to-5s
        graceful drain, so the stop runs as a detached task. asyncio only
        weak-refs tasks, so the task is parked in ``_evict_proxy_stop_tasks``
        (cleared via a done-callback) to keep it alive until ``stop()`` unwinds
        the proxy's uvicorn server, httpx client and bound TCP port.
        """
        task = asyncio.create_task(
            self._stop_proxy_silently(proxy, session_id, kind=kind),
            name=f"sandbox-evict-{kind}-stop:{session_id}",
        )
        self._evict_proxy_stop_tasks.add(task)
        task.add_done_callback(self._evict_proxy_stop_tasks.discard)

    def _spawn_egress_invalidate(self, session_id: str, *, reason: str) -> None:
        """Fire-and-forget tombstone of an evicted session's intercept set.

        ``evict`` is synchronous and on a retry path, so it cannot await the DB
        write. Mirrors :meth:`_spawn_evict_proxy_stop` exactly, including the
        strong-ref set: asyncio only weak-refs tasks, so an un-parked task can
        be collected before the UPDATE lands, which would silently leave a dead
        sandbox's hosts readable as live state.

        No running loop (``evict`` called from sync context in tests) is not an
        error: there is nothing to schedule onto, and the next provision
        republishes or invalidates the row anyway.
        """
        coro = self._invalidate_session_egress_by_id(session_id, reason=reason)
        try:
            task = asyncio.create_task(
                coro,
                name=f"sandbox-evict-egress-invalidate:{session_id}",
            )
        except RuntimeError:
            # Close the never-scheduled coroutine explicitly. Otherwise it is
            # collected un-awaited and CPython emits ``RuntimeWarning:
            # coroutine ... was never awaited`` at an arbitrary later GC,
            # attributed to whatever test happens to be running then.
            coro.close()
            return
        self._evict_proxy_stop_tasks.add(task)
        task.add_done_callback(self._evict_proxy_stop_tasks.discard)

    def _release_tool_broker_secret(self, session_id: str) -> None:
        """Drop the per-session entry from the tool broker's secret map.

        Idempotent: a missing entry is silently ignored. Called at every
        sandbox teardown site so the broker doesn't accumulate dangling
        secrets for sessions whose sandboxes are gone.

        Also removes the per-session secret file written by the spec
        builder when UDS transport is in use (issue #698). Reads the
        socket path from settings; if no UDS is configured the cleanup
        is a no-op.
        """
        from aios.config import get_settings
        from aios.harness import runtime

        # Skip broker-side unregistration when worker_main never ran (e.g.
        # e2e tests that wire the registry directly). The cleanup of the
        # on-disk .secret file is independent and still runs. Going through
        # ``require_tool_broker()`` (rather than reading the attribute
        # directly) keeps the function-level indirection that unit tests
        # patch — ``runtime.tool_broker`` itself is a module global that
        # can't be cleanly mocked per-test.
        try:
            broker = runtime.require_tool_broker()
        except RuntimeError:
            broker = None
        if broker is not None:
            broker.unregister_session(session_id)
        settings = get_settings()
        cleanup_session_secret_file(session_id, settings.tool_broker_socket_path)

    async def _destroy_quietly(self, handle: SandboxHandle, session_id: str) -> None:
        """Tear down the handle's sandbox and stop the session's proxy.

        Used by the partial-failure cleanup path during provisioning, so
        cleanup errors are warnings (not raises). Caller's exception is
        propagating.
        """
        try:
            await self._backend.destroy(handle)
        except Exception as err:
            log.warning(
                "sandbox.destroy_during_cleanup_failed",
                session_id=session_id,
                container_id=handle.sandbox_id[:12],
                error=str(err),
            )
        proxy = self._git_proxies.pop(session_id, None)
        if proxy is not None:
            await self._stop_proxy_silently(proxy, session_id, kind="git_proxy")
        secret_proxy = self._secret_proxies.pop(session_id, None)
        if secret_proxy is not None:
            await self._stop_proxy_silently(secret_proxy, session_id, kind="secret_proxy")
        self._release_tool_broker_secret(session_id)

    # ── durable-session-sandbox lifecycle helpers (§5.2-§5.4) ───────────────

    async def _snapshot_and_remove(self, session_id: str, handle: SandboxHandle) -> None:
        """Snapshot ``handle``'s rootfs → write the pointer → remove the container.

        **Ordering invariant**: the container is removed only after the
        snapshot verb AND the pointer write both succeed. On failure the
        stopped corpse is retained (no ``rm``) — the next provision's salvage
        preamble or the GC tick converges. Best-effort by contract: a snapshot
        failure here must not propagate (release/recycle callers continue).
        """
        # Lightweight registries used outside ``worker_main`` have no DB
        # pointer surface. Preserve their historical release semantics rather
        # than trying to publish an unusable snapshot.
        from aios.harness import runtime

        if runtime.pool is None:
            await self._backend.destroy(handle)
            return
        if await self._snapshot_and_record(
            session_id, handle.sandbox_id, disk_limit_bytes=handle.disk_limit_bytes
        ):
            await self._backend.destroy(handle)

    async def _snapshot_and_record(
        self, session_id: str, sandbox_id: str, *, disk_limit_bytes: int | None
    ) -> bool:
        """Run the snapshot verb and write the DB pointer for ``sandbox_id``.

        Returns ``True`` iff the container may now be removed (snapshot verb
        and pointer write both succeeded). A failed pointer write is treated
        identically to a failed snapshot verb (§5.2): corpse retained, return
        ``False``, converge via salvage.
        """
        settings = get_settings()
        tag = snapshot_tag(settings.instance_id, session_id)
        ref = self._store.make_ref(session_id, tag)
        try:
            outcome = await self._backend.snapshot(
                sandbox_id,
                tag,
                empty_floor_bytes=settings.sandbox_snapshot_empty_floor_bytes,
                flatten_if_unique_bytes_over=disk_limit_bytes,
            )
        except Exception as err:
            cause = str(err)
            self._last_snapshot_failure[sandbox_id] = cause
            is_timeout = isinstance(err, SandboxSnapshotTimeoutError)
            timeout_failures = 0
            if is_timeout:
                timeout_failures = self._snapshot_timeout_failures.get(sandbox_id, 0) + 1
                self._snapshot_timeout_failures[sandbox_id] = timeout_failures
            logger = log.error if is_timeout else log.warning
            logger(
                "sandbox.snapshot_failed_corpse_retained",
                session_id=session_id,
                container_id=sandbox_id[:12],
                cause="TIMEOUT" if is_timeout else "ERROR",
                timeout_failures=timeout_failures,
                error=cause,
            )
            if (
                is_timeout
                and timeout_failures >= settings.sandbox_salvage_breaker_threshold
                and sandbox_id not in self._snapshot_timeout_alarmed
            ):
                try:
                    await self._alert_operator(
                        session_id,
                        f"Sandbox snapshot TIMEOUT repeated {timeout_failures} times for corpse "
                        f"{sandbox_id[:12]}; corpse retained and provisioning remains fail-closed.",
                        cause="sandbox.snapshot_failed_corpse_retained.TIMEOUT",
                    )
                except Exception as alert_err:
                    log.warning("sandbox.snapshot_timeout_alert_failed", error=str(alert_err))
                else:
                    self._snapshot_timeout_alarmed.add(sandbox_id)
            return False

        # ``image_id is None`` ⇒ skipped_empty with no prior tag (a session
        # that never wrote): nothing to point at, leave the pointer NULL. Avoid
        # touching the DB in that case; release is also used by lightweight
        # registries that deliberately run without a worker runtime.
        if outcome.image_id is not None:
            # Observe after commit but before durable publication. The session
            # lock serializes local producers; the CAS also protects against DB
            # writers.
            observed = await self._read_snapshot_pointer(session_id)
            # Edge-trigger the over-limit notice only on the crossing — read
            # the prior bytes only when we're actually over budget (rare).
            # The notice (this read + the append below) is BEST-EFFORT: the
            # snapshot verb and pointer write are the durable outcome, so a DB
            # hiccup on the informational notice must not propagate. If it did,
            # it would skip ``backend.destroy`` in the caller and surface as a
            # harness_error retry — undoing a successful snapshot, which the
            # no-propagate contract on ``_snapshot_and_remove`` forbids. A
            # failed read loses the edge signal, so skip the notice rather than
            # emit a possibly-spurious one.
            prev_bytes: int | None = None
            over_now = disk_limit_bytes is not None and outcome.unique_bytes > disk_limit_bytes
            if over_now:
                try:
                    prev_bytes = await self._read_snapshot_bytes(session_id)
                except Exception as err:
                    log.warning(
                        "sandbox.over_limit_notice_read_failed",
                        session_id=session_id,
                        container_id=sandbox_id[:12],
                        error=str(err),
                    )
                    over_now = False
            try:
                # Canonical publication is synchronous and precedes the pointer:
                # no crash can expose a ref whose durable artifact is incomplete.
                await self._store.put(tag, ref)
                published = await self._write_snapshot_pointer(
                    session_id, ref, outcome.unique_bytes, observed=observed
                )
                if not published:
                    await self._store.remove(ref)
                    log.warning("sandbox.snapshot_publication_cas_lost", session_id=session_id)
                    return False
            except Exception as err:
                cause = f"snapshot pointer write failed: {err}"
                self._last_snapshot_failure[sandbox_id] = cause
                log.warning(
                    "sandbox.snapshot_publication_failed_corpse_retained",
                    session_id=session_id,
                    container_id=sandbox_id[:12],
                    error=str(err),
                )
                return False
            if (
                disk_limit_bytes is not None
                and over_now
                and (prev_bytes is None or prev_bytes <= disk_limit_bytes)
            ):
                try:
                    await self._append_fs_event(
                        session_id,
                        SANDBOX_FS_OVER_LIMIT_EVENT,
                        {"unique_bytes": outcome.unique_bytes, "limit_bytes": disk_limit_bytes},
                    )
                except Exception as err:
                    log.warning(
                        "sandbox.over_limit_notice_append_failed",
                        session_id=session_id,
                        container_id=sandbox_id[:12],
                        error=str(err),
                    )

        self._snapshot_timeout_failures.pop(sandbox_id, None)
        self._snapshot_timeout_alarmed.discard(sandbox_id)
        self._last_snapshot_failure.pop(sandbox_id, None)
        log.info(
            "sandbox.snapshot",
            session_id=session_id,
            container_id=sandbox_id[:12],
            kind=outcome.kind,
            unique_bytes=outcome.unique_bytes,
            depth=outcome.depth,
        )
        return True

    async def _salvage_session_corpses(
        self, session_id: str, *, disk_limit_bytes: int | None = None
    ) -> None:
        """Provision preamble: snapshot + remove every corpse of ``session_id``.

        Container death no longer loses data — a crash/OOM/daemon-restart
        corpse is committed here before the session's next container starts.
        **Salvage failure fails the provision** (raw error, model-actionable):
        a retained corpse must never be silently bypassed into a stale-tag
        resume. ``disk_limit_bytes`` is the budget of a sandbox the caller
        evicted, which carries its environment's override. Otherwise the
        budget is the global default, since a crash corpse has no spec or
        handle to carry one. A handle's budget is ``None`` only when the
        global one is, so ``None`` means the global default either way.
        """
        settings = get_settings()
        if disk_limit_bytes is None:
            disk_limit_bytes = settings.sandbox_snapshot_budget_bytes
        refs = await self._backend.list_managed(
            instance_id=settings.instance_id, session_id=session_id
        )
        # GC only THIS session's stale counters. ``present`` is session-local
        # (``list_managed`` was filtered to ``session_id``), so we must never
        # reconcile it against other sessions' entries — doing so would clear a
        # different session's open breaker and let it retry the expensive
        # flatten and re-emit its "one-shot" alert.
        present = {ref.sandbox_id for ref in refs}
        for corpse_id, (owner, _failures, _alarmed) in list(self._salvage_failures.items()):
            if owner == session_id and corpse_id not in present:
                self._salvage_failures.pop(corpse_id, None)
                self._salvage_failure_causes.pop(corpse_id, None)
                self._last_snapshot_failure.pop(corpse_id, None)
                self._salvage_breaker_opened_at.pop(corpse_id, None)
        for ref in refs:
            _owner, failures, alarmed = self._salvage_failures.get(
                ref.sandbox_id, (session_id, 0, False)
            )
            if failures >= settings.sandbox_salvage_breaker_threshold:
                cause, same_cause_count = self._salvage_failure_causes.get(
                    ref.sandbox_id, ("unknown salvage failure", 0)
                )
                if same_cause_count >= settings.sandbox_salvage_breaker_threshold:
                    alarmed = await self._alarm_salvage_breaker_once(
                        session_id, ref.sandbox_id, failures, alarmed, cause=cause
                    )
                    self._salvage_failures[ref.sandbox_id] = (session_id, failures, alarmed)
                    raise SandboxBackendError(
                        "salvage breaker open (escalated): deterministic salvage failure "
                        "for corpse "
                        f"{ref.sandbox_id[:12]}: {cause}; refusing to provision over "
                        f"unrecovered state; {_salvage_recovery_hint(session_id)}"
                    )
                opened_at = self._salvage_breaker_opened_at.setdefault(
                    ref.sandbox_id, time.monotonic()
                )
                if time.monotonic() - opened_at < _SALVAGE_BREAKER_COOLDOWN_S:
                    # Suppress retries until the cooldown expires, then permit
                    # one half-open attempt under the backend snapshot budget.
                    alarmed = await self._alarm_salvage_breaker_once(
                        session_id, ref.sandbox_id, failures, alarmed
                    )
                    self._salvage_failures[ref.sandbox_id] = (session_id, failures, alarmed)
                    raise SandboxBackendError(
                        f"salvage breaker open for corpse {ref.sandbox_id[:12]}; "
                        "refusing to provision over unrecovered state"
                    )
            removable = await self._snapshot_and_record(
                session_id, ref.sandbox_id, disk_limit_bytes=disk_limit_bytes
            )
            if not removable:
                failures += 1
                cause = self._last_snapshot_failure.get(
                    ref.sandbox_id, "snapshot or pointer write failed"
                )
                previous_cause, previous_count = self._salvage_failure_causes.get(
                    ref.sandbox_id, ("", 0)
                )
                same_cause_count = previous_count + 1 if cause == previous_cause else 1
                self._salvage_failure_causes[ref.sandbox_id] = (cause, same_cause_count)
                if failures >= settings.sandbox_salvage_breaker_threshold:
                    alarmed = await self._alarm_salvage_breaker_once(
                        session_id, ref.sandbox_id, failures, alarmed, cause=cause
                    )
                self._salvage_failures[ref.sandbox_id] = (session_id, failures, alarmed)
                self._salvage_breaker_opened_at[ref.sandbox_id] = time.monotonic()
                raise SandboxBackendError(
                    f"salvage of corpse {ref.sandbox_id[:12]} for session {session_id} "
                    "failed (snapshot or pointer write); refusing to provision over "
                    "unrecovered state"
                )
            self._salvage_failures.pop(ref.sandbox_id, None)
            self._salvage_failure_causes.pop(ref.sandbox_id, None)
            self._last_snapshot_failure.pop(ref.sandbox_id, None)
            self._salvage_breaker_opened_at.pop(ref.sandbox_id, None)
            await self._backend.force_remove(ref.sandbox_id)

    async def _alarm_salvage_breaker_once(
        self,
        session_id: str,
        corpse_id: str,
        failures: int,
        alarmed: bool,
        *,
        cause: str = "unknown salvage failure",
    ) -> bool:
        """Emit the one-shot operator wake for an open salvage breaker.

        Returns the (possibly newly-``True``) ``alarmed`` flag. It only flips
        to ``True`` after the channel-less wake write lands, so a failed write
        stays ``False`` and is retried on the next provision attempt of this
        still-present corpse rather than being silently dropped.
        """
        if alarmed:
            return True
        log.error(
            "sandbox.salvage_breaker_open",
            session_id=session_id,
            container_id=corpse_id[:12],
            failures=failures,
        )
        try:
            await self._alert_operator(
                session_id,
                f"Sandbox salvage breaker OPEN for corpse {corpse_id[:12]}: "
                f"{failures} consecutive salvage failures with cause: {cause}. "
                "Provisioning remains fail-closed over unrecovered state. To recover, "
                f"{_salvage_recovery_hint(session_id)}.",
                cause="sandbox.salvage_breaker_open",
            )
        except Exception as err:
            log.warning("sandbox.salvage_breaker_alert_failed", error=str(err))
            return False
        return True

    async def _reconcile_pointer_from_local(self, session_id: str) -> None:
        """First-commit crash heal (§5.3): if the canonical tag exists locally,
        ensure the pointer points at it.

        Closes the window where a commit succeeded but its pointer write
        crashed (and the container was already removed), leaving a tag with a
        NULL pointer that resolution would otherwise miss. Idempotent — a
        no-op when the pointer already matches. ``snapshot_bytes`` is set to
        the full image size here (reporting-only; the next real commit writes
        the accurate unique figure).
        """
        if not isinstance(self._store, LocalDaemonStore):
            return
        tag = snapshot_tag(get_settings().instance_id, session_id)
        try:
            if not await self._store.exists(tag):
                return
            size = await self._store.size(tag)
        except SandboxBackendError as err:
            log.warning(
                "sandbox.pointer_reconcile_probe_failed", session_id=session_id, error=str(err)
            )
            return
        await self._write_snapshot_pointer(session_id, tag, size)

    async def _migrate_legacy_snapshot(self, session_id: str, legacy_ref: str) -> str:
        """Backfill a Docker-only pointer without ever making Docker disposable early."""
        observed = await self._read_snapshot_pointer(session_id)
        if observed is None or observed[0] != legacy_ref:
            # Another worker already converged; use its exact current identity.
            current = await self._read_snapshot_pointer(session_id)
            if current is None or current[0] is None:
                raise SandboxBackendError("legacy snapshot migration lost pointer ownership")
            return current[0]
        durable_ref = self._store.make_ref(session_id, legacy_ref)
        try:
            await self._store.put(legacy_ref, durable_ref)
            # get() verifies digest and test-loads the archive before publication.
            await self._store.get(durable_ref)
            size = await self._store.size(durable_ref)
            converted = await self._write_snapshot_pointer(
                session_id, durable_ref, size, observed=observed
            )
            if converted:
                return durable_ref
            await self._store.remove(durable_ref)
            current = await self._read_snapshot_pointer(session_id)
            if current is None or current[0] is None:
                raise SandboxBackendError("legacy snapshot migration did not converge")
            return current[0]
        except BaseException:
            await self._store.remove(durable_ref)
            raise

    async def _resolve_snapshot(self, session_id: str, spec: SandboxSpec) -> SandboxSpec:
        """Resolve the DB snapshot pointer to a runnable spec (§5.3).

        ``spec.snapshot_image`` arrives as the raw pointer ref. Returns a spec
        whose ``snapshot_image`` is the locally-runnable tag for a valid
        resume, or ``None`` (cold start) on a detected reset. Verified-negative
        throughout: an indeterminate store probe raises and fails the provision
        rather than silently cold-starting (which the next idle's lineage gate
        would then punish as ``skipped_stale``).
        """
        ref = spec.snapshot_image
        if ref is None:
            return spec  # cold start — no pointer

        # Lossless rolling migration from the old Docker-tag pointer. Publish a
        # verified archive, test-load it, then CAS the pointer. The Docker image
        # remains until the durable pointer is observed, so prune cannot open a
        # gap between the two representations.
        if isinstance(self._store, TarballStore) and self._store.is_legacy_ref(ref):
            ref = await self._migrate_legacy_snapshot(session_id, ref)
            spec = dataclasses.replace(spec, snapshot_image=ref)

        # Verified-negative existence through the store (raises on indeterminate).
        if not await self._store.exists(ref):
            # Pointer set + store verified-not-found ⇒ external mutation
            # (operator rmi, image-store loss, host replacement w/o transport).
            await self._reset_snapshot(session_id, reason="snapshot_missing", expected_ref=ref)
            return dataclasses.replace(spec, snapshot_image=None)

        # Materialize remote/durable refs before inspection. The backend only
        # understands runnable local tags; LocalDaemonStore remains identity.
        local_tag = await self._store.get(ref)

        # Base-image drift: the snapshot's recorded base vs the currently
        # resolved env image. A mismatch means the operator deliberately
        # redefined the environment image.
        snap_labels = await self._backend.image_labels(local_tag)
        if snap_labels is None:
            # The image was removed between the existence probe and here (an
            # operator rmi racing resume). That's the snapshot-missing case, not
            # base drift — record the right reason and cold-start; nothing to
            # remove (it's already gone).
            await self._reset_snapshot(session_id, reason="snapshot_missing", expected_ref=ref)
            return dataclasses.replace(spec, snapshot_image=None)
        snap_base = snap_labels.get(BASE_IMAGE_LABEL_KEY)
        snap_base_id = snap_labels.get(BASE_IMAGE_ID_LABEL_KEY)
        current_base_id: str | None = None
        if snap_base_id is not None and snap_base == spec.image:
            # #390: a mutable tag (``:stable``) can advance under an unchanged
            # reference; compare the resolved content ID. Absent label (every
            # pre-#390 snapshot) => no drift. Unresolvable (registry outage) =>
            # no drift too: resuming the old base beats blocking provisioning
            # or discarding the durable filesystem on a transient failure.
            try:
                current_base_id = await self._backend.image_id(spec.image)
            except SandboxBackendError as exc:
                log.warning(
                    "sandbox.base_image_id_unresolved",
                    session_id=session_id,
                    image=spec.image,
                    error=str(exc),
                )
                current_base_id = snap_base_id
        if snap_base != spec.image or (
            snap_base_id is not None and snap_base_id != current_base_id
        ):
            reason = (
                "environment_image_changed" if snap_base != spec.image else "base_image_updated"
            )
            # Discard — the artifact must actually be GONE: a surviving tag
            # would be re-pointered by GC pass 4, and the next idle's lineage
            # gate would see a corpse rooted on the new base against the old
            # tag and discard live post-drift work as skipped_stale. remove +
            # clear + event, in the same step.
            await self._store.remove(ref)
            await self._reset_snapshot(session_id, reason=reason, expected_ref=ref)
            return dataclasses.replace(spec, snapshot_image=None)

        # Valid resume: use the locally materialized durable snapshot.
        resumed = self._neutralize_stale_placeholder_env(
            dataclasses.replace(spec, snapshot_image=local_tag), snap_labels
        )
        if resumed is None:
            # Unlabeled snapshot whose stale placeholder keys cannot be
            # determined: cold-start rather than resume an image that may bake
            # an unexchangeable placeholder (see the method docstring).
            await self._reset_snapshot(
                session_id, reason="unverifiable_placeholder_env", expected_ref=ref
            )
            return dataclasses.replace(spec, snapshot_image=None)
        return resumed

    @staticmethod
    def _neutralize_stale_placeholder_env(
        spec: SandboxSpec, snap_labels: dict[str, str]
    ) -> SandboxSpec | None:
        """Ensure a resumed container inherits NO vault placeholder from its snapshot.

        Returns the resume spec, or ``None`` meaning **do not resume this
        snapshot** (the caller cold-starts) because its stale placeholder keys
        cannot be determined.

        The invariant (eumemic/eumemic-ops#331): a sandbox's vault-credential
        placeholder env vars are **re-derived from the currently-active
        credentials on every sandbox start — provision AND snapshot-resume —
        and are never restored or reused from the snapshot.**

        ``spec.environment`` is already re-derived: ``build_spec_from_session``
        calls ``resolve_session_env_var_credentials`` against ACTIVE credentials
        on every provision, and ``docker run --env`` overrides the image's baked
        ENV. Placeholders are a deterministic function of (salt, owner,
        credential id), so re-deriving is idempotent — a no-op when the
        credentials are unchanged, and a self-heal when a credential was
        RECREATED (same ``secret_name``, new credential id ⇒ new placeholder
        overriding the old one).

        The residual hole this closes is the credential that was ARCHIVED and
        not replaced. Its ``secret_name`` is absent from the current
        placeholder set, so no ``--env`` is emitted for that key and the
        resumed container silently inherits the value baked into the snapshot
        by the provision that minted it — a placeholder bound to a dead
        credential id. The egress proxy builds its swap set from ACTIVE
        credentials only, so that placeholder can never be exchanged: before
        the fail-loud fence it rode out to the remote literally and drew a
        misleading ``401``.

        So: every key the snapshot recorded as a vault placeholder that the
        CURRENT provision does not re-inject is explicitly set to the empty
        string. Empty (not merely absent) is required — ``docker run --env
        K=`` is what actually overrides a baked ``ENV K=<stale>``; omitting the
        key would let the snapshot's value survive, which is the bug.

        **A PRESENT but EMPTY label is not the same as an ABSENT one.** Every
        post-#331 provision stamps ``aios.vault_placeholder_keys``, and it
        stamps the empty string when the sandbox had no vault env credentials
        to inject. That empty value is EVIDENCE — the snapshot positively
        recorded that it baked no placeholder — so the correct action is to
        scrub nothing and resume unchanged. Only an ABSENT label means "unknown
        provenance" and takes the legacy path below. The branch is therefore on
        label PRESENCE, not on the parsed list's truthiness: treating
        present-empty as legacy costs a needless env scrub or, when the snapshot
        also records no env keys, a COLD START that discards the session's
        filesystem for a snapshot already proven clean.

        **The unlabeled (pre-#331) snapshot.** A snapshot committed before this
        fix carries no ``aios.vault_placeholder_keys`` label at all, so the
        stale-key diff has nothing to diff against. Treating that as "nothing
        to neutralize" PRESERVES THE ORIGINAL VULNERABILITY for exactly the
        population that has it: a pre-#331 snapshot is precisely the artifact
        that could have baked a placeholder for a since-archived credential,
        and resuming it unchanged re-injects that dead placeholder. Absence of
        evidence is not evidence of absence, and this is a credential path, so
        the unlabeled case must not fail open.

        We resolve it WITHOUT needing the label, by scrubbing on SHAPE rather
        than on name: the image's own baked ENV is inspected
        (``snap_labels[aios.env_keys]`` records every env key the snapshot
        carries) and any key whose value the current provision does not
        re-inject is emptied when it could plausibly hold a placeholder. When
        the snapshot records no env-key inventory either — nothing to inspect,
        nothing to scrub, and no way to bound the risk — we return ``None`` and
        the caller COLD-STARTS. Cold-start is the correct fallback: it costs
        the session's filesystem state, which is recoverable and visible (an
        ``fs_reset`` event the model sees), whereas the alternative is silently
        shipping an unexchangeable credential placeholder to a remote, which is
        neither.
        """
        # Branch on label PRESENCE, never on truthiness. ``split_label_list``
        # maps BOTH a missing label and a present-but-empty one to ``[]``, but
        # those are different states with different correct behaviours:
        #
        #   * PRESENT-AND-EMPTY — a post-#331 provision stamped the label and
        #     recorded that it injected NO placeholder keys (a sandbox with no
        #     active environment_variable credentials). That is a positive,
        #     verified statement about the snapshot: there is no stale
        #     placeholder to neutralize, so scrub NOTHING and resume as-is.
        #   * ABSENT — a pre-#331 snapshot whose provenance is unknown. It may
        #     have baked a placeholder for a since-archived credential, so it
        #     takes the legacy handling below.
        #
        # Conflating them (``if not recorded``) sent every fully-verifiable
        # empty-label snapshot down the legacy path: with a non-empty
        # ``aios.env_keys`` it needlessly EMPTIES baked env the current
        # provision does not re-inject, and with an empty one it COLD-STARTS —
        # discarding a user's sandbox filesystem to defend against a stale
        # placeholder the label already proved is not there. Avoidable
        # filesystem loss is not a safe default; it is a bug.
        if VAULT_PLACEHOLDER_KEYS_LABEL_KEY not in snap_labels:
            return SandboxRegistry._neutralize_unlabeled_placeholder_env(spec, snap_labels)
        recorded = split_label_list(snap_labels[VAULT_PLACEHOLDER_KEYS_LABEL_KEY])
        stale = sorted(key for key in recorded if key not in spec.environment)
        if not stale:
            return spec
        log.info(
            "sandbox.stale_placeholder_env_neutralized",
            owner_id=spec.session_id,
            # Names only — never a placeholder value or a credential id.
            secret_names=stale,
        )
        return dataclasses.replace(
            spec, environment={**spec.environment, **dict.fromkeys(stale, "")}
        )

    @staticmethod
    def _neutralize_unlabeled_placeholder_env(
        spec: SandboxSpec, snap_labels: dict[str, str]
    ) -> SandboxSpec | None:
        """Handle a snapshot with no ``aios.vault_placeholder_keys`` label.

        Two sub-cases, both fail-safe:

        * The snapshot DOES record its env-key inventory (``aios.env_keys``,
          which predates #331 and is stamped by every provision that also bakes
          ENV). Every recorded key the CURRENT provision does not re-inject is
          emptied — a superset of the placeholder keys, which is exactly the
          right side to err on: a baked env var the current provision no longer
          sets is start-time-derived state the resume must not inherit, and the
          only keys with a legitimate claim to survive are the ones the current
          provision re-injects (which it does, by ``--env``). Ordinary
          operator/session env is unaffected because the current provision
          still sets it.
        * The snapshot records NOTHING (a truly opaque pre-#331 artifact, or a
          non-aios base). ``None`` ⇒ cold start. We cannot enumerate what it
          baked, so we cannot prove it holds no stale placeholder, so we do not
          resume it.

        Either way the pre-#331 hole is closed rather than preserved, and the
        first snapshot this session takes afterwards carries the label — so
        this path is self-clearing, not a permanent tax.
        """
        baked = split_label_list(snap_labels.get(ENV_KEYS_LABEL_KEY))
        if not baked:
            log.warning(
                "sandbox.unlabeled_snapshot_cold_start",
                owner_id=spec.session_id,
                # No names to report — the snapshot recorded no inventory. That
                # IS the reason, and it is why this cold-starts.
                reason="no_placeholder_or_env_key_label",
            )
            return None
        stale = sorted(key for key in baked if key not in spec.environment)
        if not stale:
            return spec
        log.info(
            "sandbox.unlabeled_snapshot_env_scrubbed",
            owner_id=spec.session_id,
            # Names only — never a value.
            env_keys=stale,
        )
        return dataclasses.replace(
            spec, environment={**spec.environment, **dict.fromkeys(stale, "")}
        )

    async def _reset_snapshot(
        self, session_id: str, *, reason: str, expected_ref: str | None = None
    ) -> None:
        """Clear the exact pointer proved invalid and append a reset notice."""
        from aios.harness import runtime

        pool = runtime.require_pool()
        async with pool.acquire() as conn:
            cleared = True
            if expected_ref is None:
                await queries.unscoped_clear_session_snapshot(conn, session_id)
            else:
                cleared = await queries.unscoped_compare_and_clear_session_snapshot(
                    conn, session_id, expected_ref=expected_ref
                )
        if not cleared:
            return
        await self._append_fs_event(session_id, SANDBOX_FS_RESET_EVENT, {"reason": reason})
        log.info("sandbox.fs_reset", session_id=session_id, reason=reason)

    async def _write_snapshot_pointer(
        self,
        session_id: str,
        ref: str,
        unique_bytes: int,
        *,
        observed: tuple[str | None, object | None] | None = None,
    ) -> bool:
        """CAS-publish a pointer; direct mode is retained only for local GC healing."""
        from aios.harness import runtime

        pool = runtime.require_pool()
        async with pool.acquire() as conn:
            if observed is None:
                await queries.unscoped_set_session_snapshot(
                    conn,
                    session_id,
                    ref=ref,
                    host=get_settings().instance_id,
                    snapshot_bytes=unique_bytes,
                )
                return True
            return await queries.unscoped_compare_and_set_session_snapshot(
                conn,
                session_id,
                observed_ref=observed[0],
                observed_updated_at=observed[1],
                ref=ref,
                host=get_settings().instance_id,
                snapshot_bytes=unique_bytes,
            )

    async def _read_snapshot_pointer(
        self, session_id: str
    ) -> tuple[str | None, object | None] | None:
        from aios.harness import runtime

        pool = runtime.require_pool()
        async with pool.acquire() as conn:
            return await queries.unscoped_get_session_snapshot_pointer(conn, session_id)

    async def _read_snapshot_bytes(self, session_id: str) -> int | None:
        from aios.harness import runtime

        pool = runtime.require_pool()
        async with pool.acquire() as conn:
            return await queries.unscoped_get_session_snapshot_bytes(conn, session_id)

    async def _append_fs_event(self, session_id: str, event: str, payload: dict[str, Any]) -> None:
        """Append a model-visible FS-loss lifecycle event (§5.9).

        Append-only and **not** stimulus-bearing — ``append_event`` only
        advances ``last_stimulus_seq`` for user/tool roles, and a lifecycle
        event carries no role, so a GC/reset append never wakes the session or
        costs a model call; the notice is read at the next genuine wake.
        """
        from aios.harness import runtime
        from aios.services import sessions as sessions_service

        pool = runtime.require_pool()
        account_id = await sessions_service.load_session_account_id(pool, session_id)
        await sessions_service.append_event(
            pool,
            session_id,
            "lifecycle",
            {"event": event, **payload},
            account_id=account_id,
        )

    async def _alert_operator(self, session_id: str, content: str, *, cause: str) -> None:
        """Surface a channel-less operator alert that ACTIVELY wakes the session.

        Unlike :meth:`_append_fs_event` — a non-stimulus ``lifecycle`` notice
        that advances no stimulus seq and so is read only on some *future*
        wake — this uses the platform's ``Tell(ExistingSession)`` writer: a
        user-role message plus a deferred wake, opening no response obligation.
        Used for detection-hole alerts (e.g. the salvage breaker opening) that
        must reach an operator promptly rather than sit unread until an
        unrelated wake. Raises on write failure so the caller can leave the
        one-shot un-alarmed and retry on the next occurrence.
        """
        from aios.harness import runtime
        from aios.services import sessions as sessions_service

        pool = runtime.require_pool()
        account_id = await sessions_service.load_session_account_id(pool, session_id)
        await sessions_service.tell_existing_session(
            pool,
            session_id,
            content=content,
            cause=cause,
            account_id=account_id,
        )

    async def exec(
        self,
        handle: SandboxHandle,
        command: str,
        *,
        timeout_seconds: int,
        max_output_bytes: int,
        cwd: str = "/workspace",
    ) -> CommandResult:
        """Run ``command`` while protecting its sandbox from idle teardown."""
        owner_id = handle.owner_id
        # No await between this check and the increment: atomic w.r.t. the
        # reaper's check-and-reserve in ``_reap_idle_once``.
        if owner_id in self._idle_teardown:
            raise SandboxTornDownError(
                f"sandbox for {owner_id} is being released after idle timeout; "
                "the command was not started — retry to provision a fresh sandbox"
            )
        self._active_execs[owner_id] = self._active_execs.get(owner_id, 0) + 1
        self._last_used[owner_id] = time.monotonic()
        try:
            return await self._backend.exec(
                handle,
                command,
                timeout_seconds=timeout_seconds,
                max_output_bytes=max_output_bytes,
                cwd=cwd,
            )
        finally:
            remaining = self._active_execs[owner_id] - 1
            if remaining:
                self._active_execs[owner_id] = remaining
            else:
                self._active_execs.pop(owner_id, None)
            self._last_used[owner_id] = time.monotonic()

    async def release(self, session_id: str) -> None:
        """Tear down one session's sandbox + proxy. No-op if not cached.

        Also clears worker-process runtime caches keyed on this session
        (``_session_memory_mounts``, ``_session_read_shas`` in
        :mod:`aios.harness.runtime`). Without this cleanup, every
        session that ran a step on this worker left an entry that
        persisted for the worker's process lifetime — slow unbounded
        growth across long-running workers handling many sessions. The
        caches are documented as "after session unload" but had no
        production caller until this hook. Re-populated naturally by
        the next step if the session wakes back up.

        Deferred import of ``aios.harness.runtime`` matches the existing
        pattern at :meth:`_provision_with_span` (line 191) and
        :meth:`_release_tool_broker_secret`-adjacent paths — the runtime
        module lists ``aios.sandbox.registry`` under ``TYPE_CHECKING``,
        so a top-level import here would create a runtime cycle.

        Cleanup is sequenced BEFORE ``backend.destroy`` so the
        "registry says unloaded ⇒ runtime caches cleared" invariant
        holds even when ``destroy`` raises (Docker hiccup): a
        half-finished release shouldn't leave stale per-session caches
        pretending the session is still live.
        """
        from aios.harness import runtime

        handle = self._handles.pop(session_id, None)
        self._last_used.pop(session_id, None)
        self._egress_states.pop(session_id, None)
        # The sandbox this session's persisted intercept set describes is being
        # destroyed. Without this, GET keeps serving a DEAD sandbox's hosts as
        # the current live intercept set — the same "state outliving the
        # provisioning it describes" defect the provision path already guards,
        # reachable from every teardown. Tombstoned (not deleted) so the
        # generation counter stays monotonic.
        await self._invalidate_session_egress_by_id(session_id, reason="released")
        # NOTE: do NOT pop self._locks[session_id] here.  The caller
        # (the idle reaper) wraps this call in ``async with
        # self._lock_for(session_id)``; popping the entry mid-release
        # would leave the caller holding a lock that's no longer
        # findable in the dict, so a concurrent ``get_or_provision``
        # would call ``_lock_for()``, see no entry, create a new
        # lock, and race with the in-progress release.  The race
        # leaks: ``_release_tool_broker_secret`` below would
        # unregister the new provision's broker secret, wedging the
        # new sandbox.  The accumulation of one ``asyncio.Lock`` per
        # ever-touched session is a bounded leak that the worker's
        # eventual restart clears; the race is unacceptable.
        # ``stop_all()`` clears the whole dict at teardown.
        proxy = self._git_proxies.pop(session_id, None)
        secret_proxy = self._secret_proxies.pop(session_id, None)

        if proxy is not None:
            await self._stop_proxy_silently(proxy, session_id, kind="git_proxy")
        if secret_proxy is not None:
            await self._stop_proxy_silently(secret_proxy, session_id, kind="secret_proxy")
        self._release_tool_broker_secret(session_id)
        runtime.clear_session_memory_mounts(session_id)
        runtime.clear_session_read_shas(session_id)
        if handle is None:
            return
        # Durable session sandboxes: snapshot the rootfs → write the DB
        # pointer → remove (instead of a bare destroy). On snapshot/pointer
        # failure the corpse is retained and converges via the next
        # provision's salvage preamble or the GC tick. Host-side cleanup above
        # already ran, so a retained corpse never leaves a stale proxy/secret.
        await self._snapshot_and_remove(session_id, handle)

    def release_if_mounts_changed(
        self,
        session_id: str,
        memory_echoes: list[MemoryStoreResourceEcho],
        github_echoes: list[GithubRepositoryResourceEcho],
        env_var_credential_echoes: list[EnvVarCredentialEcho],
    ) -> None:
        """Recycle the cached sandbox if its mount snapshot has drifted.

        Drift includes: memory store attachments added/removed, github
        repos added/removed, github token rotated, and env-var credentials
        added/removed/rotated (the ``updated_at`` timestamp on the github
        echo and the env-var echo are part of the snapshot key, see
        :func:`mount_snapshot_from_echoes`).

        Every step calls this before its model call, and the model needs no
        sandbox, so the step never awaits sandbox work here (#2579). The
        evict runs now, so no tool task can get the drifted handle, its
        credential proxies or its broker secret, and the next provision
        builds from the current mounts. The evict keeps the session caches,
        since this step's memory tools read the mounts it just stored. The
        container is left as a corpse, and a background task salvages it
        under the lock, as the next provision's salvage preamble or the GC
        tick would otherwise do later.
        """
        handle = self._handles.get(session_id)
        if handle is None or handle.mount_snapshot == mount_snapshot_from_echoes(
            memory_echoes, github_echoes, env_var_credential_echoes
        ):
            return
        log.info(
            "sandbox.released_for_mount_change",
            session_id=session_id,
            container_id=handle.sandbox_id[:12],
        )
        self.evict(session_id, unload_session_caches=False)
        task = asyncio.create_task(
            self._salvage_evicted(session_id, handle.disk_limit_bytes),
            name=f"sandbox-mount-salvage:{session_id}",
        )
        self._mount_salvage_tasks.add(task)
        task.add_done_callback(self._mount_salvage_tasks.discard)

    async def _salvage_evicted(self, session_id: str, disk_limit_bytes: int | None) -> None:
        """The background half of :meth:`release_if_mounts_changed`."""
        try:
            async with self._lock_for(session_id):
                # A provision since the evict has salvaged it already.
                if session_id not in self._handles:
                    await self._salvage_session_corpses(
                        session_id, disk_limit_bytes=disk_limit_bytes
                    )
        except Exception:
            log.exception("sandbox.mount_salvage_failed", session_id=session_id)

    def peek(self, session_id: str) -> SandboxHandle | None:
        """Return the cached handle without provisioning. ``None`` if not cached."""
        return self._handles.get(session_id)

    def evict(self, session_id: str, *, unload_session_caches: bool = True) -> None:
        """Drop the cache entry without backend teardown.

        Used by tool_dispatch when it detects a sandbox-side failure that
        suggests the sandbox itself is unhealthy; the next tool call will
        cold-start a fresh one. The drift recycles evict a live sandbox and
        then snapshot and remove it.

        The per-session :class:`GitProxy` is stopped in the background:
        the caller is on a retry path and can't block on stop()'s up-to-5s
        graceful drain. Skipping stop() entirely would strand the proxy's
        uvicorn server, httpx client and bound TCP port — ``stop_all``
        only sees ``_git_proxies`` (which we've popped here), so without
        the background stop the proxy leaks for the worker's lifetime.

        ``unload_session_caches`` (default True) clears the per-session
        runtime caches (``_session_memory_mounts``, ``_session_read_shas``).
        That is correct when the session is being unloaded or its sandbox
        recycled *between* steps (the next step repopulates). The stale-
        handle recycle inside :meth:`get_or_provision` passes False: it
        happens *mid-step* and immediately re-provisions the same session,
        so the caches are still valid and — for ``_session_memory_mounts``
        — load-bearing for the bash memory-reconcile that runs right after
        provisioning. Clearing them there would silently drop the step's
        memory-store writes (the before/after diff would see no mounts).
        """
        from aios.harness import runtime

        self._last_used.pop(session_id, None)
        self._egress_states.pop(session_id, None)
        # The sandbox is dead or is being recycled, so its persisted intercept
        # set no longer describes anything live. ``evict`` is sync and
        # on a retry path, so the tombstone is fire-and-forget like the proxy
        # stops below — it shares the same strong-ref set so the task is not
        # GC'd mid-flight.
        self._spawn_egress_invalidate(session_id, reason="evicted")
        # NOTE: do NOT pop self._locks[session_id] here either — same
        # reason as ``release()``.  A concurrent ``get_or_provision``
        # that is already inside ``async with self._lock_for(sid)``
        # (awaiting ``_provision``) would have its lock disappear
        # from the dict; a subsequent third task arriving via
        # ``_lock_for(sid)`` would see no entry, create a new lock,
        # and race with the in-flight provision.  ``_release_tool_broker_secret``
        # below would then unregister that in-flight provision's
        # broker secret, wedging the new sandbox.
        if self._handles.pop(session_id, None) is not None:
            log.info("sandbox.evicted", session_id=session_id)
        # Drop the proxies too — a fresh sandbox will get fresh proxies
        # from the next provision pass. Both stops are fire-and-forget
        # (the caller is on a retry path) and share the strong-ref set so
        # neither task is GC'd before stop() unwinds its server/port.
        git_proxy = self._git_proxies.pop(session_id, None)
        if git_proxy is not None:
            self._spawn_evict_proxy_stop(git_proxy, session_id, kind="git_proxy")
        secret_proxy = self._secret_proxies.pop(session_id, None)
        if secret_proxy is not None:
            self._spawn_evict_proxy_stop(secret_proxy, session_id, kind="secret_proxy")
        # Same story for the tool broker secret: drop it immediately; a
        # fresh sandbox will get a fresh secret from the next provision.
        self._release_tool_broker_secret(session_id)
        # Drop the runtime caches so a fresh sandbox doesn't serve a stale
        # read-sha precondition match against a different container's file
        # state. Skipped on the mid-step recycle path (see the
        # ``unload_session_caches`` note in the docstring) where the same
        # session keeps running and the caches remain valid.
        if unload_session_caches:
            runtime.clear_session_memory_mounts(session_id)
            runtime.clear_session_read_shas(session_id)

    async def stop_all(self) -> None:
        """Worker shutdown: bounded parallel STOP (no commits) + host cleanup.

        Under durable persistence, shutdown does NOT commit — a commit per
        container is unbounded and could eat the SIGTERM grace. It stops the
        containers under one overall ``wait_for`` so a hung daemon can't wedge
        teardown, leaving stopped corpses (``--restart no``) that the next
        worker's immediate first GC tick salvages. Per-container stop failures
        are ops-log noise; the boot tick converges regardless.

        Replaces the old destroy-everything ``release_all`` — destroying at
        shutdown would lose every active session's filesystem.
        """
        handles = list(self._handles.values())
        proxies = list(self._git_proxies.values())
        secret_proxies = list(self._secret_proxies.values())
        # Drop the per-session tool broker secret (and its on-disk ``.secret``
        # file when UDS transport is in use) for every active session, matching
        # the cleanup path in ``release()``/``evict()``.
        for h in handles:
            self._release_tool_broker_secret(h.owner_id)
        # Every one of these sandboxes is being stopped, so no persisted
        # intercept set still describes a live sandbox. Tombstone them before
        # dropping the maps (the ids are only knowable from ``handles``).
        for h in handles:
            await self._invalidate_session_egress_by_id(h.owner_id, reason="worker_shutdown")
        self._handles.clear()
        self._last_used.clear()
        self._egress_states.clear()
        self._locks.clear()
        self._git_proxies.clear()
        self._secret_proxies.clear()
        # Cancel the mount-drift salvages before the next await. One that took
        # the lock after the clear above would read the empty cache as "no
        # provision since the evict", and snapshot and remove a live sandbox
        # that this method is about to stop.
        mount_salvage_tasks = list(self._mount_salvage_tasks)
        for task in mount_salvage_tasks:
            task.cancel()

        kinded_proxies: list[tuple[str, GitProxy | SecretEgressProxy]] = [
            *(("git_proxy", p) for p in proxies),
            *(("secret_proxy", p) for p in secret_proxies),
        ]
        if kinded_proxies:
            proxy_results = await asyncio.gather(
                *(p.stop() for _kind, p in kinded_proxies), return_exceptions=True
            )
            for (kind, _p), result in zip(kinded_proxies, proxy_results, strict=True):
                if isinstance(result, BaseException):
                    log.warning("sandbox.stop_all_proxy_error", kind=kind, error=str(result))

        # Drain any evict-triggered fire-and-forget proxy-stop tasks still in
        # flight: evict() pops the proxy out of ``_git_proxies`` /
        # ``_secret_proxies`` (so the gather above can't see it) and stops it in
        # the background. Without awaiting them here, shutdown would abandon an
        # in-progress teardown, leaking the proxy's server/port past worker
        # exit. Snapshot first — each task removes itself from the set via its
        # done-callback. These tasks already log+swallow internally, so
        # ``return_exceptions=True`` is belt-and-suspenders.
        evict_tasks = list(self._evict_proxy_stop_tasks)
        if evict_tasks:
            await asyncio.gather(*evict_tasks, return_exceptions=True)
        if mount_salvage_tasks:
            await asyncio.gather(*mount_salvage_tasks, return_exceptions=True)

        if not handles:
            return
        log.info("sandbox.stop_all", count=len(handles))
        try:
            results = await asyncio.wait_for(
                asyncio.gather(
                    *(self._backend.stop(h.sandbox_id) for h in handles),
                    return_exceptions=True,
                ),
                timeout=_STOP_ALL_TIMEOUT_S,
            )
        except TimeoutError:
            log.warning("sandbox.stop_all_timeout", count=len(handles), timeout=_STOP_ALL_TIMEOUT_S)
            return
        for h, result in zip(handles, results, strict=True):
            if isinstance(result, BaseException):
                log.warning(
                    "sandbox.stop_all_error",
                    owner_id=h.owner_id,
                    container_id=h.sandbox_id[:12],
                    error=str(result),
                )

    # ── idle-TTL reaper ──────────────────────────────────────────────────

    async def _release_owner(self, owner_id: str) -> None:
        """Route an idle release to the right teardown by owner kind (#988).

        The ``_handles`` map holds session (``sess_…``), workflow-run
        (``wfr_…``), and browser (``acc_…``) sandboxes; their teardowns differ
        (a session snapshots its rootfs + stops proxies; a run is a bare
        ephemeral destroy + broker-secret drop; a browser is a bare destroy —
        its durable state lives on the plane bind mount). The discriminator is
        :func:`aios.ids.sandbox_owner_kind` — EXHAUSTIVE, raising on an unknown
        prefix. The historical fall-through-to-session default would run the
        session-release path for a non-session owner: the pointer write is a
        0-row no-op (prefixes are disjoint, so no ``sessions.id`` matches an
        ``acc_``/``wfr_`` id), but it still wastes a rootfs commit and leaks a
        garbage snapshot image (jarbot#106 §4.3), so an unknown owner fails hard
        here instead.
        """
        match sandbox_owner_kind(owner_id):
            case "run":
                await self.release_run(owner_id)
            case "browser":
                await self.release_browser(owner_id)
            case "session":
                await self.release(owner_id)
            case _ as unreachable:
                # A fourth owner kind added to the Literal without an arm here
                # would otherwise fall through with NO teardown (mypy does not
                # enforce match exhaustiveness without this backstop).
                assert_never(unreachable)

    async def _reap_idle_once(self, idle_timeout: float) -> None:
        """One reap pass: release every owner idle past ``idle_timeout``.

        Extracted from :meth:`_reap_idle_loop` for deterministic testing.
        Driven once per tick by the loop; never called directly in
        production. Routes by owner-id prefix (:meth:`_release_owner`) so a run
        sandbox and a session sandbox each get their correct teardown.
        """
        now = time.monotonic()
        to_release: list[str] = []
        for sid, last in list(self._last_used.items()):
            if now - last > idle_timeout:
                to_release.append(sid)
        for sid in to_release:
            async with self._lock_for(sid):
                # Re-check under the lock: a concurrent get_or_provision
                # warm hit could have freshened _last_used[sid] between
                # the scan above and now. The warm path takes no lock (it
                # only does a liveness probe, not the per-session lock —
                # see get_or_provision), so this re-check is the only place
                # we serialize against it. #566 added the lock, which closes
                # the cold-path race; the missing piece was that the reaper
                # trusted its stale to_release snapshot. ``evict`` can also
                # pop _last_used out from under us, so absence means skip.
                current = self._last_used.get(sid)
                if (
                    current is not None
                    and not self._active_execs.get(sid)
                    and time.monotonic() - current > idle_timeout
                ):
                    # Reserve the teardown in the same synchronous step as the
                    # ``_active_execs`` re-check above: from here on ``exec``
                    # refuses this owner, so no command can be admitted onto a
                    # container that ``_release_owner`` is about to destroy
                    # (its await points would otherwise let one in).
                    self._idle_teardown.add(sid)
                    log.info("sandbox.idle_release", owner_id=sid)
                    try:
                        await self._release_owner(sid)
                    except Exception as err:
                        log.warning("sandbox.idle_release_failed", owner_id=sid, error=str(err))
                    finally:
                        self._idle_teardown.discard(sid)

    async def _reap_idle_loop(self, idle_timeout: float, interval: float = 60.0) -> None:
        """Background loop: release sandboxes idle > idle_timeout seconds.

        The try/except is nested INSIDE ``while True`` (mirroring
        :func:`aios.harness.worker._periodic_sweep` and the PR #443 fix
        for ``_run_interrupt_listener``): a Docker daemon hiccup raising
        ``SandboxBackendError`` from ``release()`` must not silently
        disable the reaper for the worker's lifetime — that would
        leak every subsequent idle sandbox until process exit.
        ``CancelledError`` is not an :class:`Exception` subclass, so
        ``stop_reaper()``'s cancel still exits the loop cleanly.
        """
        while True:
            try:
                await asyncio.sleep(interval)
                await self._reap_idle_once(idle_timeout)
            except Exception:
                log.exception("sandbox.reap_idle_loop_failed")

    def start_reaper(self, idle_timeout: float = 300.0) -> asyncio.Task[None]:
        """Start the idle-TTL reaper background task and return its handle."""
        if self._reaper_task is not None:
            return self._reaper_task
        self._reaper_task = asyncio.create_task(
            self._reap_idle_loop(idle_timeout),
            name="sandbox-idle-reaper",
        )
        return self._reaper_task

    def stop_reaper(self) -> None:
        """Cancel the idle-TTL reaper."""
        if self._reaper_task is not None:
            self._reaper_task.cancel()
            self._reaper_task = None

    # ── GC: one retain-rule reconciler (§5.5) ───────────────────────────────

    def start_gc(
        self, pool: asyncpg.Pool[Any], *, pressure_callback: PressureCallback | None = None
    ) -> asyncio.Task[None]:
        """Start the snapshot GC reconciler (hourly, immediate first tick).

        Replaces the old boot-time ``reap_orphans``: instead of removing every
        managed container at boot, the first tick salvages crash corpses and
        reconciles images/pointers against store truth, then repeats hourly.
        Boot is not blocked — a session waking mid-reconcile salvages its own
        corpse inline under its own lock.
        """
        if self._gc_task is not None:
            return self._gc_task
        self._gc_task = asyncio.create_task(
            self._gc_loop(pool, pressure_callback), name="sandbox-snapshot-gc"
        )
        return self._gc_task

    def stop_gc(self) -> None:
        """Cancel the GC reconciler."""
        if self._gc_task is not None:
            self._gc_task.cancel()
            self._gc_task = None

    async def _gc_loop(
        self, pool: asyncpg.Pool[Any], pressure_callback: PressureCallback | None
    ) -> None:
        """Background loop: immediate first tick, then hourly.

        The try/except is nested INSIDE the loop (mirroring the idle reaper):
        a Docker/DB hiccup in one tick must not silently disable the GC for the
        worker's lifetime. ``CancelledError`` is not an ``Exception``, so
        ``stop_gc()`` still exits cleanly.

        A failed tick is DELIBERATELY fail-static, and that is a correctness
        property, not an oversight:

        * ``pressure_callback`` is not invoked, so ``_provisioning_pressure``
          RETAINS the last tick's value and the cold-provision admission gate
          keeps whatever state it had. Reporting a fabricated all-clear here
          (e.g. by swallowing an incomplete image enumeration and reading the
          resulting empty listing as "0 bytes used") would re-open provisioning
          onto a possibly-full disk -- the same "could not read it" =>
          "it does not exist" inversion (aios#2138) this GC exists to remove,
          relocated from the pointer clear to the budget figure.
        * No pass is skipped selectively: the budget/account passes are purely
          observational (they contain no deletion), so "saving" them would
          reclaim nothing while destroying the backpressure above.

        What the failure costs is REAL, though, and it is invisible: no disk is
        reclaimed and the admission gate is frozen on a stale figure until a
        tick succeeds. So the abort is reported with the operator-relevant
        consequences attached -- how long the GC has been down, and what
        admission state is being carried forward -- rather than as a bare
        stack trace.
        """
        first = True
        consecutive_failures = 0
        health = self._gc_health
        while True:
            try:
                if not first:
                    await asyncio.sleep(_GC_INTERVAL_SECONDS)
                first = False
                pressure = await self._gc_once(pool)
                if consecutive_failures:
                    log.info(
                        "sandbox.gc_tick_recovered",
                        failed_ticks=consecutive_failures,
                    )
                consecutive_failures = 0
                health.record_success()
            except Exception as exc:
                consecutive_failures += 1
                health.record_failure(exc)
                carried = self._provisioning_pressure
                # Escalate once the GC has been down long enough that the
                # carried-forward figure is materially stale: one aborted tick
                # is a hiccup, a run of them is an outage with no reclamation.
                emit = (
                    log.exception
                    if consecutive_failures >= _GC_FAILURE_ALARM_TICKS
                    else log.warning
                )
                emit(
                    "sandbox.gc_tick_failed",
                    consecutive_failures=consecutive_failures,
                    # No pass ran to completion: nothing was reclaimed this tick.
                    reclaimed_this_tick=False,
                    # The admission gate is frozen on the last good tick's
                    # figure (fail-static); these are the values still in force.
                    carried_pool_used_bytes=carried.pool_used_bytes,
                    carried_pool_budget_bytes=carried.pool_budget_bytes,
                    carried_pressured_accounts=sorted(carried.pressured_accounts),
                    provisioning_gate_closed=carried.pressured,
                    next_attempt_seconds=_GC_INTERVAL_SECONDS,
                )
                if consecutive_failures >= GC_STALLED_AFTER_FAILURES:
                    # A distinct, greppable state: the disk reclaimer is not
                    # running (aios#2343). The production watchdog also alarms
                    # on it from the published health state.
                    last_success_at = health.last_success_at
                    log.error(
                        "sandbox.gc_stalled",
                        alarm_event=True,
                        consecutive_failures=consecutive_failures,
                        last_success_at=(last_success_at.isoformat() if last_success_at else None),
                        error_class=type(exc).__name__,
                        error=str(exc),
                        next_attempt_seconds=_GC_INTERVAL_SECONDS,
                    )
                continue
            # The GC tick itself succeeded. A failing pressure consumer is a
            # separate fault: it must not be recorded as a GC failure (which
            # would raise a false ``snapshot_gc_stalled`` while reclamation is
            # running fine), so it is reported on its own.
            if pressure_callback is not None:
                try:
                    callback_result = pressure_callback(pressure)
                    if callback_result is not None:
                        await callback_result
                except Exception as exc:
                    log.exception(
                        "sandbox.gc_pressure_callback_failed",
                        error_class=type(exc).__name__,
                        error=str(exc),
                    )

    async def _gc_once(self, pool: asyncpg.Pool[Any]) -> GcPressureResult:
        """One GC tick: corpse pass, image pass, pool-budget pass, pointer reconcile."""
        settings = get_settings()
        instance_id = settings.instance_id
        now = datetime.now(UTC)

        # Pass 1 — corpses (may commit + remove, so it runs before the image enum).
        containers = await self._backend.list_managed(instance_id=instance_id)
        corpse_states = await self._load_gc_states(
            pool, {c.session_id for c in containers if c.session_id}
        )
        await self._gc_corpse_pass(containers, corpse_states, now, settings, instance_id)

        # Pass 2 — images (enumerated AFTER the corpse pass settled).
        # Bound the observation before enumeration so a concurrent commit is
        # not cleared based on a host view taken before that commit completed.
        images_observed_after = datetime.now(UTC)
        images = await self._backend.list_managed_images(instance_id=instance_id)
        if isinstance(self._store, LocalDaemonStore):
            present_refs = {tag for image in images for tag in image.repo_tags}
            await self._gc_reconcile_absent_pointers(
                present_refs, instance_id, observed_before=images_observed_after
            )
        image_states = await self._load_gc_states(
            pool,
            {sid for img in images if (sid := img.labels.get(SESSION_LABEL_KEY)) is not None},
        )
        verdicts = _classify_images(
            images,
            image_states,
            this_host=instance_id,
        )
        retained = await self._gc_image_pass(verdicts, image_states, instance_id)

        # Separate canonical filesystem pass; it never derives truth from Docker.
        await self._gc_canonical_store_pass(now)

        # Docker cache and canonical store have independent budgets/verdicts.
        docker_budget = (
            settings.sandbox_docker_cache_high_watermark_bytes
            if isinstance(self._store, TarballStore)
            else settings.sandbox_snapshot_pool_bytes
        )
        pool_pressure = await self._gc_pool_budget_pass(
            retained,
            image_states,
            docker_budget,
            instance_id,
            dry_run=settings.sandbox_snapshot_pool_reclaim_mode == "dry_run",
        )
        if isinstance(self._store, TarballStore):
            used = self._store.used_bytes()
            budget = settings.sandbox_canonical_store_budget_bytes
            stat = os.statvfs(self._store._root)
            free = stat.f_bavail * stat.f_frsize
            effective_used = used
            if free < settings.sandbox_canonical_store_headroom_bytes:
                effective_used += settings.sandbox_canonical_store_headroom_bytes - free
            pool_pressure = GcPressureResult(effective_used, budget)

        # Pass 3b — per-account snapshot cap (quota tiers / plan limits, §5.7).
        account_pressure = await self._gc_account_cap_pass(retained, image_states, instance_id)

        # Pass 4 — pointer reconciliation against local store truth. Pass 3
        # drops every image it reclaims from ``retained``; pass 3b only reports.
        await self._gc_reconcile_pointers(retained, image_states, instance_id)

        log.info(
            "sandbox.gc_tick",
            corpses=len(containers),
            images=len(images),
            retained=len(retained),
            removed=len(verdicts) - len(retained),
        )
        return GcPressureResult(
            pool_used_bytes=pool_pressure.pool_used_bytes,
            pool_budget_bytes=pool_pressure.pool_budget_bytes,
            pressured_accounts=account_pressure.pressured_accounts,
        )

    async def _load_gc_states(
        self, pool: asyncpg.Pool[Any], session_ids: set[str]
    ) -> dict[str, SessionSnapshotState]:
        """Batch-load per-session GC inputs; absent ⇒ deleted (collectible)."""
        if not session_ids:
            return {}
        async with pool.acquire() as conn:
            rows = await queries.gc_snapshot_session_states(conn, list(session_ids))
        return {
            row["id"]: SessionSnapshotState(
                session_id=row["id"],
                account_id=row["account_id"],
                archived_at=row["archived_at"],
                last_event_at=row["last_event_at"],
                snapshot_ref=row["snapshot_ref"],
                snapshot_host=row["snapshot_host"],
                snapshot_bytes=row["snapshot_bytes"],
            )
            for row in rows
        }

    async def _fresh_session_state(self, session_id: str) -> SessionSnapshotState | None:
        """Re-read one session's GC state — the **condition re-verify** the
        retain rule needs under the per-session lock (§5.5).

        The tick-start ``states`` snapshot can be stale across archive,
        unarchive, or rearchive. Re-reading under the lock proves the lifecycle
        timestamp, pointer, and ownership used by a destructive
        decision. ``None`` means deleted and is collectible only on paths whose
        contract explicitly permits deleted-session cleanup.
        """
        from aios.harness import runtime

        states = await self._load_gc_states(runtime.require_pool(), {session_id})
        return states.get(session_id)

    async def _gc_corpse_pass(
        self,
        containers: list[Any],
        states: dict[str, SessionSnapshotState],
        now: datetime,
        settings: Any,
        instance_id: str,
    ) -> None:
        """Salvage (or drop) every managed container that isn't a live cached handle.

        Retain rule first: a deleted or archived session's corpse is removed
        WITHOUT paying a commit; every non-archived existing session is
        salvaged (committed) and then removed. Best-effort — a snapshot failure leaves the corpse for
        the next tick (the GC never raises). Each corpse is handled under the
        per-session lock with the cached-handle re-check.

        Routes on owner kind up front (mirroring :meth:`_release_owner`): a
        workflow-run (``wfr_``) corpse is the corpse-collection analog of
        :meth:`release_run` — ephemeral scratch, never salvageable, never in
        ``sessions`` — so it is bare-destroyed by kind, without any session
        retain logic.
        """
        for ref in containers:
            sid = ref.session_id
            if sid is None:
                # Unlabeled container — can't salvage without a session; drop it.
                await self._backend.force_remove(ref.sandbox_id)
                continue
            async with self._lock_for(sid):
                cached = self._handles.get(sid)
                if cached is not None and cached.sandbox_id == ref.sandbox_id:
                    continue  # the live, in-use container — never touch it
                try:
                    owner_kind = sandbox_owner_kind(sid)
                except ValueError:
                    # Foreign/garbage owner label on a managed container: the
                    # GC never raises — treat like unlabeled and drop it.
                    owner_kind = None
                if owner_kind != "session":
                    # A workflow-run sandbox is ephemeral scratch with no durable
                    # rootfs, no pointer, no proxies — the corpse-collection analog
                    # of release_run. Never salvageable; never in `sessions`. Bare
                    # destroy, no DB lookup. A browser corpse (``acc_…``) is the
                    # same shape: its durable state (the profile) lives on the
                    # plane bind mount, never the rootfs — this arm is also what
                    # heals ``stop_all``'s deliberate stopped corpses next boot.
                    await self._backend.force_remove(ref.sandbox_id)
                    continue
                # ── session corpse: lifecycle rule + under-lock re-verify ──
                state = states.get(sid)
                fresh = await self._fresh_session_state(sid)
                keep_fs = fresh is not None and fresh.archived_at is None
                # Archived destruction requires the exact timestamp
                # seen by the scan. Any lifecycle race fails closed.
                if (
                    not keep_fs
                    and fresh is not None
                    and (state is None or fresh.archived_at != state.archived_at)
                ):
                    keep_fs = True
                if keep_fs:
                    removable = await self._snapshot_and_record(
                        sid, ref.sandbox_id, disk_limit_bytes=settings.sandbox_snapshot_budget_bytes
                    )
                    if removable:
                        await self._backend.force_remove(ref.sandbox_id)
                    # else: snapshot failed — leave the corpse for the next tick.
                else:
                    # Deleted/archived: remove without paying a commit.
                    await self._backend.force_remove(ref.sandbox_id)

    async def _gc_image_pass(
        self,
        verdicts: list[GcImageVerdict],
        states: dict[str, SessionSnapshotState],
        instance_id: str,
    ) -> list[GcImageVerdict]:
        """Remove every non-retained image (under per-session locks); return the retained."""
        retained: list[GcImageVerdict] = []
        live_residue_reclaim = get_settings().sandbox_live_residue_reclaim
        live_residue_attempts = 0
        for v in verdicts:
            if v.verdict == "retain":
                # In tarball mode this image is only a runnable Docker cache.
                # Reclaim it once DB truth names a verified durable generation;
                # never clear/convert that durable pointer as a side effect.
                sid = v.session_id
                state = states.get(sid) if sid is not None else None
                store = self._store
                durable_ref = state.snapshot_ref if state is not None else None
                if not (
                    isinstance(store, TarballStore)
                    and v.is_canonical
                    and sid is not None
                    and durable_ref is not None
                    and not store.is_legacy_ref(durable_ref)
                ):
                    retained.append(v)
                    continue
                async with self._lock_for(sid):
                    if self._handles.get(sid) is not None:
                        retained.append(v)
                        continue
                    fresh = await self._fresh_session_state(sid)
                    durable_exists = False
                    if (
                        fresh is not None
                        and fresh.snapshot_ref == durable_ref
                        and not store.is_legacy_ref(durable_ref)
                    ):
                        durable_exists = await store.exists(durable_ref)
                    if not durable_exists or not await self._backend.remove_image(v.removal_ref):
                        retained.append(v)
                continue
            sid = v.session_id
            if sid is None:
                # Residue with no session label — remove directly.
                await self._backend.remove_image(v.removal_ref)
                continue
            async with self._lock_for(sid):
                # Re-check under the lock: a waking session may now hold a
                # cached handle (raced between corpse-salvage and docker run);
                # never rmi a just-salvaged snapshot out from under it.
                if self._handles.get(sid) is not None:
                    if v.reason != "residue" or not live_residue_reclaim:
                        retained.append(v)
                        continue
                    # aios#2594: a live handle protects what the session runs
                    # on, not its history. Untagged residue (a flatten's
                    # superseded predecessor) is reclaimable under fresh,
                    # fail-closed checks; everything else keeps the retain.
                    if live_residue_attempts >= _LIVE_RESIDUE_RECLAIMS_PER_TICK:
                        self._log_live_residue(sid, v, "kept", "tick_cap")
                        retained.append(v)
                        continue
                    keep_reason = await self._live_residue_keep_reason(sid, v, instance_id)
                    if keep_reason is not None:
                        self._log_live_residue(sid, v, "kept", keep_reason)
                        retained.append(v)
                        continue
                    live_residue_attempts += 1
                    try:
                        removed = await self._backend.remove_image(v.removal_ref)
                    except Exception as exc:  # timeout / daemon error: keep
                        self._log_live_residue(sid, v, "kept", f"rmi_error:{type(exc).__name__}")
                        retained.append(v)
                        continue
                    if not removed:
                        self._log_live_residue(sid, v, "kept", "rmi_refused")
                        retained.append(v)
                        continue
                    self._log_live_residue(sid, v, "reclaimed", "untagged_superseded")
                    continue
                # Condition re-verify: destructive archive cleanup requires a
                # fresh proof of lifecycle, pointer, grace, and host ownership.
                fresh = await self._fresh_session_state(sid)
                if v.reason == "archived":
                    candidate = states.get(sid)
                    if (
                        candidate is None
                        or fresh is None
                        or fresh.archived_at != candidate.archived_at
                        or fresh.archived_at is None
                        or fresh.snapshot_ref != v.removal_ref
                        or fresh.snapshot_host != instance_id
                    ):
                        retained.append(v)
                        continue
                elif (
                    v.reason == "residue"
                    and fresh is not None
                    and fresh.snapshot_ref
                    in (
                        v.removal_ref,
                        *v.image.repo_tags,
                    )
                ):
                    # Publication raced the scan: it is current now, not residue.
                    retained.append(v)
                    continue
                if v.is_canonical:
                    removed = await self._remove_canonical_image_and_clear_pointer(
                        v, instance_id, states
                    )
                else:
                    removed = await self._backend.remove_image(v.removal_ref)
                if not removed:
                    # Refused, or the DB-locked lifecycle recheck no longer
                    # permits removal — retain this tick.
                    retained.append(v)
                    continue
                if v.reason == "archived":
                    try:
                        await self._append_fs_event(
                            sid, SANDBOX_FS_EXPIRED_EVENT, {"reason": "archived"}
                        )
                    except NotFoundError:
                        # Archived sessions deliberately reject event writes. The
                        # image is already gone, so this courtesy notice must not
                        # abort the remaining bounded GC pass.
                        log.info("sandbox.gc_archived_fs_event_skipped", session_id=sid)
        return retained

    @staticmethod
    def _log_live_residue(sid: str, v: GcImageVerdict, outcome: str, reason: str) -> None:
        log.info(
            "sandbox.live_residue",
            session_id=sid,
            image_id=v.removal_ref,
            outcome=outcome,
            reason=reason,
        )

    async def _live_residue_keep_reason(
        self, sid: str, v: GcImageVerdict, instance_id: str
    ) -> str | None:
        """Return why a live session's residue image must be KEPT, else ``None``.

        Caller holds ``_lock_for(sid)``. Every check is a fresh read and every
        failure keeps the image (aios#2594):

        1. a fresh ``docker image inspect`` shows no RepoTags, ``aios.managed``
           and this instance's ``aios.instance_id``;
        2. the id is neither the fresh ``snapshot_ref`` nor the image that ref
           resolves to;
        3. ``Created`` is older than 30 min — a mid-creation guard, NOT an
           age-based retention policy.

        The container predicate is left to the caller's no-force ``rmi``.
        """
        try:
            image = await self._backend.inspect_image(v.removal_ref)
            if image is None:
                return "image_absent"
            if image.repo_tags:
                return "tagged"
            if image.labels.get(MANAGED_LABEL_KEY) != MANAGED_LABEL_VALUE:
                return "not_managed"
            if image.labels.get(INSTANCE_LABEL_KEY) != instance_id:
                return "wrong_instance"
            if not _same_image_id(image.image_id, v.removal_ref):
                return "id_mismatch"
            if image.created is None:
                return "created_unknown"
            if datetime.now(UTC) - image.created <= _LIVE_RESIDUE_MIN_AGE:
                return "too_young"
            fresh = await self._fresh_session_state(sid)
            if fresh is None or not fresh.snapshot_ref:
                return "pointer_missing"
            ref = fresh.snapshot_ref
            if ref in (v.removal_ref, image.image_id) or _same_image_id(ref, image.image_id):
                return "pointer_current"
            current = await self._backend.inspect_image(ref)
            if current is None:
                return "pointer_unresolvable"
            if _same_image_id(current.image_id, image.image_id):
                return "pointer_current"
        except Exception as exc:
            return f"check_error:{type(exc).__name__}"
        return None

    async def _gc_canonical_store_pass(self, now: datetime) -> int:
        """Filesystem-store GC, deliberately independent from Docker cache GC."""
        if not isinstance(self._store, TarballStore):
            return 0
        grace = get_settings().sandbox_archive_gc_grace_seconds
        removed = 0
        for ref, mtime in self._store.artifacts():
            if now.timestamp() - mtime < grace:
                continue
            sid = ref.split("/", 1)[0]
            async with self._lock_for(sid):
                # A process lock is insufficient with multiple workers. Hold the
                # session row lock across lifecycle recheck, artifact deletion,
                # and pointer CAS so publish/unarchive cannot interleave.
                from aios.harness import runtime

                pool = runtime.require_pool()
                expired_current = False
                async with pool.acquire() as conn, conn.transaction():
                    row = await queries.unscoped_lock_session_snapshot_state(conn, sid)
                    current = row is not None and row["snapshot_ref"] == ref
                    if row is not None and current:
                        fresh = SessionSnapshotState(
                            row["id"],
                            row["account_id"],
                            row["archived_at"],
                            row["last_event_at"],
                            row["snapshot_ref"],
                            row["snapshot_host"],
                            row["snapshot_bytes"],
                        )
                        if not _archive_eligible(fresh, now, grace):
                            continue
                    if await self._store.remove(  # pooled-connection-await: allow eumemic/aios#2100
                        ref
                    ):
                        removed += 1
                        if current:
                            expired_current = (
                                await queries.unscoped_compare_and_clear_session_snapshot(
                                    conn, sid, expected_ref=ref
                                )
                            )
                if expired_current:
                    await self._append_fs_event(
                        sid, SANDBOX_FS_EXPIRED_EVENT, {"reason": "archived"}
                    )
        return removed

    async def _gc_pool_budget_pass(
        self,
        retained: list[GcImageVerdict],
        states: dict[str, SessionSnapshotState],
        pool_bytes: int | None,
        instance_id: str,
        *,
        dry_run: bool | None = None,
    ) -> GcPressureResult:
        """Reclaim inactive snapshots least-recently-used until the host bound holds."""
        # Retry durable loss notices independently of image enumeration. Once
        # deletion succeeds, the absent image/pointer cannot rediscover this work.
        await self._flush_pending_snapshot_reset_notices()
        if pool_bytes is None:
            return GcPressureResult()
        if dry_run is None:
            dry_run = get_settings().sandbox_snapshot_pool_reclaim_mode == "dry_run"
        base_sizes: dict[str, ImageDiskCost | None] = {}
        sized = [
            (v, await self._unique_bytes_for_image(v.image, base_sizes))
            for v in retained
            if v.is_canonical
        ]
        before = sum(size for _, size in sized)
        # aios#2594: untagged managed residue is invisible to ``before`` — report
        # it separately; it never feeds the budget comparison or ``pressured``.
        dangling_managed_bytes = sum(
            {
                v.image.image_id: v.image.size_bytes
                for v in retained
                if not v.is_canonical and v.reason == "residue"
            }.values()
        )
        after = before
        planned_after = before
        deleted_refs: list[str] = []
        reclaimable_refs: list[str] = []
        reclaimable_bytes = 0
        pending = [
            (v, size) for v, size in sized if v.session_id is not None and v.session_id in states
        ]
        while pending and planned_after > pool_bytes:
            # Tick-start ordering is only a hint. Re-read every remaining
            # candidate while its session is locked before choosing the next
            # LRU, so a session that just became active is not selected first.
            refreshed: list[tuple[GcImageVerdict, int, SessionSnapshotState]] = []
            for verdict, size in pending:
                fresh = await self._fresh_pool_candidate_state(verdict, instance_id)
                if fresh is not None:
                    refreshed.append((verdict, size, fresh))
            if not refreshed:
                break
            refreshed.sort(
                key=lambda item: item[2].last_event_at or datetime.min.replace(tzinfo=UTC)
            )
            verdict, size, selected_state = refreshed[0]
            reclaimable_refs.append(verdict.removal_ref)
            reclaimable_bytes += size
            if dry_run:
                pending.remove((verdict, size))
                planned_after -= size
                continue

            # Make the ordering state a deletion precondition. The candidate is
            # read again while its session lock is held; activity between this
            # selection and lock acquisition must force a fresh LRU choice.
            session_id = verdict.session_id
            assert session_id is not None
            states[session_id] = selected_state
            if await self._reclaim_pool_candidate(verdict, states, instance_id):
                pending.remove((verdict, size))
                deleted_refs.append(verdict.removal_ref)
                retained.remove(verdict)
                after -= size
                planned_after = after
                continue

            latest = await self._fresh_pool_candidate_state(verdict, instance_id)
            if latest is not None and latest.last_event_at != selected_state.last_event_at:
                # Its ordering key changed before the destructive decision.
                # Re-read all candidates rather than deleting the stale choice.
                continue
            pending.remove((verdict, size))
        log_method = log.error if after > pool_bytes else log.info
        log_method(
            "sandbox.snapshot_pool_reclaim",
            before_bytes=before,
            after_bytes=after,
            reclaimed_bytes=before - after,
            reclaimable_bytes=reclaimable_bytes,
            dangling_managed_bytes=dangling_managed_bytes,
            budget_bytes=pool_bytes,
            deleted_refs=deleted_refs,
            reclaimable_refs=reclaimable_refs,
            dry_run=dry_run,
            blocked_reason=(
                "dry_run"
                if dry_run and before > pool_bytes
                else "all_remaining_images_in_use_or_removal_refused"
                if after > pool_bytes
                else None
            ),
        )
        return GcPressureResult(pool_used_bytes=after, pool_budget_bytes=pool_bytes)

    async def _fresh_pool_candidate_state(
        self, verdict: GcImageVerdict, instance_id: str
    ) -> SessionSnapshotState | None:
        """Return current ordering state only while the candidate remains safe."""
        session_id = verdict.session_id
        assert session_id is not None
        async with self._lock_for(session_id):
            if self._handles.get(session_id) is not None:
                return None
            fresh = await self._fresh_session_state(session_id)
            if (
                fresh is None
                or fresh.archived_at is not None
                or fresh.snapshot_ref != verdict.removal_ref
                or fresh.snapshot_host != instance_id
                or verdict.removal_ref != snapshot_tag(instance_id, session_id)
                or verdict.image.labels.get(MANAGED_LABEL_KEY) != MANAGED_LABEL_VALUE
                or verdict.image.labels.get(INSTANCE_LABEL_KEY) != instance_id
                or verdict.image.labels.get(SESSION_LABEL_KEY) != session_id
            ):
                return None
            return fresh

    async def _reclaim_pool_candidate(
        self,
        verdict: GcImageVerdict,
        states: dict[str, SessionSnapshotState],
        instance_id: str,
    ) -> bool:
        """Revalidate identity, containment, ownership, and liveness before deletion."""
        session_id = verdict.session_id
        assert session_id is not None
        async with self._lock_for(session_id):
            pending_reason = self._pending_snapshot_reset_notices.get(session_id)
            if pending_reason is not None:
                await self._emit_pending_snapshot_reset_notice(session_id, pending_reason)
            if self._handles.get(session_id) is not None:
                return False
            fresh = await self._fresh_session_state(session_id)
            candidate = states.get(session_id)
            if (
                fresh is None
                or candidate is None
                or fresh.last_event_at != candidate.last_event_at
                or fresh.archived_at is not None
                or fresh.snapshot_ref != verdict.removal_ref
                or fresh.snapshot_host != instance_id
                or verdict.removal_ref != snapshot_tag(instance_id, session_id)
                or verdict.image.labels.get(MANAGED_LABEL_KEY) != MANAGED_LABEL_VALUE
                or verdict.image.labels.get(INSTANCE_LABEL_KEY) != instance_id
                or verdict.image.labels.get(SESSION_LABEL_KEY) != session_id
            ):
                return False
            pressure_verdict = dataclasses.replace(verdict, reason="protected_live")
            removed = await self._remove_canonical_image_and_clear_pointer(
                pressure_verdict, instance_id, states
            )
            if removed:
                self._pending_snapshot_reset_notices[session_id] = "snapshot_pool_pressure"
                await self._emit_pending_snapshot_reset_notice(session_id, "snapshot_pool_pressure")
            return removed

    async def _flush_pending_snapshot_reset_notices(self) -> None:
        """Retry filesystem-loss events recorded by the transactional outbox."""
        from aios.harness import runtime

        # Unit-level planning callers may exercise this method without a worker
        # runtime. Production GC always has the pool that owns the outbox.
        if runtime.pool is None:
            return
        pool = runtime.require_pool()
        async with pool.acquire() as conn:
            pending = await queries.unscoped_list_pending_snapshot_reset_notices(conn)
        for session_id, reason in pending:
            self._pending_snapshot_reset_notices[session_id] = reason
            try:
                await self._emit_pending_snapshot_reset_notice(session_id, reason)
            except Exception:
                # One unavailable session/event writer must not prevent retries
                # for other durable outbox entries. Leave this marker intact.
                # Permanent undeliverables (the session was archived between
                # set and emit) never reach here: the lister excludes archived
                # rows, and ``_emit_pending_snapshot_reset_notice`` retires the
                # marker on a claim miss instead of raising, so this swallow
                # only covers transient writer failures — which SHOULD retry.
                log.exception(
                    "sandbox.snapshot_reset_notice_retry_failed",
                    session_id=session_id,
                    reason=reason,
                )

    async def _emit_pending_snapshot_reset_notice(self, session_id: str, reason: str) -> None:
        """Atomically claim, append, and acknowledge one durable loss notice.

        A ``False`` claim means another worker owns the row, already delivered
        it, or the row no longer matches the deliverable predicate. The latter
        happens when the session was archived between the durable outbox listing
        and this claim: ``unscoped_deliver_pending_snapshot_reset_notice``
        fences on ``archived_at IS NULL`` (mirroring ``append_event``) and
        returns ``False`` rather than raising ``NotFoundError``. An archived
        session can never consume a ``sandbox_fs_reset`` event, so the marker
        is retired here instead of the flush retrying a permanent failure every
        tick. A transient miss (row changed but still live) stays set for the
        next flush to retry.
        """
        from aios.harness import runtime

        pool = runtime.require_pool()
        use_event_writer_seam = False
        async with pool.acquire() as conn:
            if not hasattr(conn, "transaction"):
                # Lightweight unit callers have no transactional DB surface;
                # retain the event-writer seam they use to observe delivery,
                # but never hold a pooled connection across non-DB I/O.
                use_event_writer_seam = True
            else:
                delivered = await queries.unscoped_deliver_pending_snapshot_reset_notice(
                    conn, session_id, expected_reason=reason
                )
                if not delivered:
                    # The claim lost to a concurrent worker OR the row stopped
                    # being deliverable. Only the archived terminal state is
                    # permanent: retire it so the outbox stops retrying a
                    # notice whose session can no longer accept the event.
                    archived = await queries.unscoped_session_is_archived(conn, session_id)
                    if archived:
                        await queries.unscoped_clear_pending_snapshot_reset_notice(
                            conn, session_id, expected_reason=reason
                        )
        if use_event_writer_seam:
            await self._append_fs_event(session_id, SANDBOX_FS_RESET_EVENT, {"reason": reason})
        # A false result means another worker owns or already delivered it.
        # Either way this process-local mirror must not independently append.
        self._pending_snapshot_reset_notices.pop(session_id, None)

    async def _gc_account_cap_pass(
        self,
        retained: list[GcImageVerdict],
        states: dict[str, SessionSnapshotState],
        instance_id: str,
    ) -> GcPressureResult:
        """Report account pressure without deleting canonical session state."""
        from aios.harness import runtime

        totals: dict[str, int] = {}
        base_sizes: dict[str, ImageDiskCost | None] = {}
        for v in retained:
            if v.is_canonical and v.session_id in states:
                account = states[v.session_id].account_id
                size = await self._unique_bytes_for_image(v.image, base_sizes)
                totals[account] = totals.get(account, 0) + size
        pool = runtime.require_pool()
        pressured: set[str] = set()
        for account, total in totals.items():
            async with pool.acquire() as conn:
                cap = await queries.resolve_effective_sandbox_snapshot_bytes(conn, account)
            if cap is not None and total > cap:
                pressured.add(account)
                log.error(
                    "sandbox.snapshot_account_pressure",
                    account_id=account,
                    used_bytes=total,
                    budget_bytes=cap,
                )
        return GcPressureResult(pressured_accounts=frozenset(pressured))

    async def _gc_reconcile_absent_pointers(
        self,
        present_refs: set[str],
        instance_id: str,
        *,
        observed_before: datetime,
    ) -> None:
        """Clear this host's DB pointers missing from a complete daemon view.

        Absence is evidence, never proof, so the clear is scoped away from
        state that must never be reconciled by absence:

        * sessions this worker currently holds a sandbox for (``_handles``) —
          their snapshot may be mid-commit, which no DB predicate can observe;
        * pointers younger than ``_ABSENCE_RECONCILE_MIN_AGE`` — the ones
          likeliest to be racing this very enumeration.

        Both are *additive* to the ``observed_before`` CAS, which only protects
        pointers already written when the enumeration started.

        LIVENESS ASSUMPTION (deployment scope limit, not a defect in this
        build): ``_handles`` is *this process's* in-memory handle table, so it
        is authoritative for "is this session live?" ONLY while exactly one
        worker owns a given ``instance_id``. The clear is scoped by
        ``snapshot_host = instance_id``, so the guard is sound exactly as long
        as that ownership is 1:1 -- the v1 single-host assumption this module
        is written to (S5.5).

        Scaling workers horizontally while SHARING ``AIOS_INSTANCE_ID`` makes
        the assumption silently false: worker A enumerates its own daemon, does
        not see the tag for a session worker B is actively running, and B's
        handle is invisible to A's ``_handles``. The liveness conjunct then
        passes vacuously and A clears a LIVE session's durable-FS pointer.
        Nothing here detects that -- the failure is silent and indistinguishable
        from a legitimate reconcile. The recency floor and the
        ``observed_before`` CAS still apply (so it takes a pointer older than
        ``_ABSENCE_RECONCILE_MIN_AGE``), but neither closes the hole.

        Two deployments are safe: one worker per ``instance_id``, or a
        per-worker-unique ``AIOS_INSTANCE_ID`` so each worker only reconciles
        pointers it owns. Making a shared-instance-id deployment safe requires
        DB-observable liveness (a worker/lease column) rather than a
        process-local set; that is the deferred S5.5 multi-host refinement.
        """
        from aios.harness import runtime

        protected = sorted(self._handles)
        pool = runtime.require_pool()
        async with pool.acquire() as conn:
            cleared = await queries.unscoped_reconcile_absent_host_snapshots(
                conn,
                instance_id,
                sorted(present_refs),
                observed_before=observed_before,
                protected_session_ids=protected,
                min_age=_ABSENCE_RECONCILE_MIN_AGE,
            )
        if cleared:
            log.info("sandbox.gc_absent_pointers_reconciled", cleared=cleared)

    async def _gc_reconcile_pointers(
        self,
        retained: list[GcImageVerdict],
        states: dict[str, SessionSnapshotState],
        instance_id: str,
    ) -> None:
        """Heal a NULL/stale pointer for a retained canonical tag (§5.5 pass 4).

        Ownership-gated: a tick touches ``sessions.snapshot_*`` only for
        sessions whose ``snapshot_host`` is this host (or NULL, for the crash
        heal). Multi-host compare-and-swap is deferred — the ``snapshot_host``
        column is the seam that makes it additive.

        A canonical image reclaimed by pass 3 this tick is removed from
        ``retained`` by that pass, so this heal never sees it and cannot
        resurrect a pointer to an image that no longer exists.
        """
        # This pass enumerates Docker images and therefore has authority only
        # when Docker itself is the canonical store.  In TarballStore mode an
        # image is disposable cache: rewriting a durable ref to its local tag
        # would make an external ``docker image prune -af`` destructive.
        if not isinstance(self._store, LocalDaemonStore):
            return
        base_sizes: dict[
            str, ImageDiskCost | None
        ] = {}  # shared across the pass (sessions share a base)
        for v in retained:
            if not v.is_canonical:
                continue
            sid = v.session_id
            if sid is None:
                continue
            st = states.get(sid)
            if st is None:
                continue
            if st.snapshot_host not in (None, instance_id):
                continue  # owned by another host — never reach across
            if st.snapshot_ref == v.removal_ref:
                continue  # already correct
            async with self._lock_for(sid):
                if self._handles.get(sid) is not None:
                    continue  # active; its own commit owns the pointer
                ub = await self._unique_bytes_for_image(v.image, base_sizes)
                await self._write_snapshot_pointer(sid, v.removal_ref, ub)

    async def _unique_bytes_for_image(
        self, image: ManagedImage, base_sizes: dict[str, ImageDiskCost | None]
    ) -> int:
        """Unique bytes for accounting: full chain cost for a flattened
        (standalone) image, else ``tag chain - base chain``. ``base_sizes``
        caches base lookups (``None`` = base unresolvable).

        The figure is the on-disk CHAIN cost (Σ layer bytes), not ``.Size``
        (#2349). ``.Size`` is the current filesystem view: it charges a byte
        once however many superseded copies overlay still holds in the interior
        layers, so a long commit chain reports a fraction of the disk it
        occupies. Enforced against the view, the pool budget was structurally
        unenforceable — it read 28.6 GB used against a 60 GB budget while the
        tagged images held ~38 GB of unique layer bytes, and logged
        ``reclaimed_bytes: 0`` every tick in enforce mode.

        The base is subtracted only when BOTH the image's and the base's chains
        were measured (:func:`base_relative_disk_bytes`). A failed history
        probe on either side makes the pair unmeasurable, and the image is then
        charged its full best-known cost — never ``view - chain``, which clamps
        a multi-GB session to 0 and silences pool reclaim and the cap notice.
        """
        cost = await self._disk_cost_for_image(image)
        flattened = image.labels.get(FLATTENED_LABEL_KEY) == FLATTENED_LABEL_VALUE
        base_ref = image.labels.get(BASE_IMAGE_LABEL_KEY)
        base: ImageDiskCost | None = None
        if base_ref and not flattened:
            if base_ref not in base_sizes:
                try:
                    base_sizes[base_ref] = await self._backend.image_disk_cost(base_ref)
                except SandboxBackendError:
                    base_sizes[base_ref] = None  # over-count is safe; never under-report
            base = base_sizes[base_ref]
        return base_relative_disk_bytes(cost, base, flattened=flattened)

    async def _disk_cost_for_image(self, image: ManagedImage) -> ImageDiskCost:
        """View + (when measurable) chain of an enumerated image.

        The enumeration carries ``.Size`` only, so the chain is measured by a
        second probe keyed on the (content-addressed, hence cacheable) image id.
        An unreadable probe degrades to ``chain=None`` with the enumerated view
        rather than failing the tick — raising here would stop reclamation
        altogether — and :func:`base_relative_disk_bytes` then charges the full
        view instead of subtracting a base it cannot compare against.
        """
        try:
            return await self._backend.image_disk_cost(image.image_id)
        except SandboxBackendError:
            log.warning("sandbox.chain_bytes_unavailable", image_id=image.image_id[:19])
            return ImageDiskCost(view=image.size_bytes, chain=None)

    async def _remove_canonical_image_and_clear_pointer(
        self,
        verdict: GcImageVerdict,
        instance_id: str,
        states: dict[str, SessionSnapshotState],
    ) -> bool:
        """Remove a Docker-native canonical image and clear only its pointer.

        The database row lock spans the final lifecycle check, Docker removal,
        and exact-ref CAS.  It is intentionally held across the daemon call:
        this is the conservative ordering that prevents another worker from
        publishing a replacement between removal and pointer clearing.
        """
        session_id = verdict.session_id
        assert session_id is not None
        from aios.harness import runtime

        pool = runtime.require_pool()

        # Docker removal cannot participate in a database rollback. Commit the
        # reset-notice intent first while final ordering and ownership are row-
        # locked. If the later pointer-clear write fails, this marker survives.
        if verdict.reason == "protected_live":
            async with pool.acquire() as conn, conn.transaction():
                row = await queries.unscoped_lock_session_snapshot_state(conn, session_id)
                candidate = states.get(session_id)
                if (
                    row is None
                    or candidate is None
                    or row["last_event_at"] != candidate.last_event_at
                    or row["archived_at"] is not None
                    or row["snapshot_ref"] != verdict.removal_ref
                    or row["snapshot_host"] != instance_id
                ):
                    return False
                prepared = await queries.unscoped_prepare_snapshot_reset_notice(
                    conn,
                    session_id,
                    expected_ref=verdict.removal_ref,
                    reason="snapshot_pool_pressure",
                )
                if not prepared:
                    return False

        async with pool.acquire() as conn, conn.transaction():
            row = await queries.unscoped_lock_session_snapshot_state(conn, session_id)
            if verdict.reason == "archived":
                candidate = states.get(session_id)
                if (
                    row is None
                    or candidate is None
                    or row["archived_at"] != candidate.archived_at
                    or row["archived_at"] is None
                    or row["snapshot_ref"] != verdict.removal_ref
                    or row["snapshot_host"] != instance_id
                ):
                    return False
            elif verdict.reason == "protected_live":
                candidate = states.get(session_id)
                if (
                    row is None
                    or candidate is None
                    or row["last_event_at"] != candidate.last_event_at
                    or row["archived_at"] is not None
                    or row["snapshot_ref"] != verdict.removal_ref
                    or row["snapshot_host"] != instance_id
                    or row["snapshot_reset_pending_reason"] != "snapshot_pool_pressure"
                ):
                    return False
            elif (
                verdict.reason == "residue"
                and row is not None
                and row["snapshot_ref"] in (verdict.removal_ref, *verdict.image.repo_tags)
            ):
                return False

            if not await self._backend.remove_image(  # pooled-connection-await: allow eumemic/aios#2145
                verdict.removal_ref
            ):
                return False
            if verdict.reason == "protected_live":
                await queries.unscoped_compare_and_clear_session_snapshot(
                    conn,
                    session_id,
                    expected_ref=verdict.removal_ref,
                    pending_reset_reason="snapshot_pool_pressure",
                )
            else:
                await queries.unscoped_compare_and_clear_session_snapshot(
                    conn, session_id, expected_ref=verdict.removal_ref
                )
            return True
