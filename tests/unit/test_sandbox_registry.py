"""Unit tests for ``SandboxRegistry`` worker-side cleanup paths.

``TestReleaseIfMountsChanged`` covers the mount-drift detector that
recycles a cached sandbox when the session's attached memory stores
have changed since provisioning (issue #198). ``TestEvictReclamation``
covers the ``evict`` fast path used by ``tool_dispatch`` when a
sandbox-side failure suggests the sandbox itself is unhealthy.
``TestStaleHandleDetection`` covers the liveness probe inserted into
``get_or_provision`` so a container that Docker auto-removed (``--rm``
after entrypoint exit / OOM / daemon-side cleanup) doesn't poison the
next exec with "No such container" (issue #691).
"""

from __future__ import annotations

import asyncio
import dataclasses
import gc
from collections.abc import Iterator
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from aios.config import get_settings
from aios.db.queries import EnvVarCredentialEcho
from aios.harness import runtime
from aios.ids import VAULT_CREDENTIAL
from aios.models.environments import UnrestrictedNetworking
from aios.models.memory_stores import Access, MemoryStoreResourceEcho
from aios.sandbox.backends.base import (
    CommandResult,
    ManagedSandboxRef,
    Mount,
    SandboxBackendError,
    SandboxHandle,
    SandboxSpec,
)
from aios.sandbox.registry import SandboxRegistry
from aios.sandbox.spec import (
    BrowserRuntimeUnsupportedError,
    ProvisioningPlan,
    mount_snapshot_from_echoes,
)
from aios.services.vaults import ResolvedEnvVarCredential
from tests.helpers.sandbox import FakeBackend, FakePool, make_handle


@pytest.fixture(autouse=True)
def _fake_runtime_pool() -> Iterator[None]:
    """Provide a fake ``runtime.pool`` so ``release()``'s snapshot-pointer write
    succeeds — otherwise ``require_pool()`` raises, the pointer write is treated
    as a snapshot failure, and ``backend.destroy`` is never reached (which would
    hang the blocking-destroy test and fail the mount-drift destroy assertions)."""
    prev = runtime.pool
    runtime.pool = cast(Any, FakePool())
    try:
        yield
    finally:
        runtime.pool = prev


def _echo(
    memory_store_id: str, name: str, access: Access = "read_write"
) -> MemoryStoreResourceEcho:
    return MemoryStoreResourceEcho(
        memory_store_id=memory_store_id,
        access=access,
        instructions="",
        name=name,
        description="",
        mount_path=f"/mnt/memory/{name}",
    )


def _env_echo(credential_id: str, updated_at: datetime) -> EnvVarCredentialEcho:
    return EnvVarCredentialEcho(credential_id=credential_id, updated_at=updated_at)


class FakeSecretProxy:
    """Stand-in for ``SecretEgressProxy`` — records ``stop()`` calls and
    exposes a fake ``port`` so registry lifecycle paths can be exercised
    without booting a real TLS server (#877)."""

    def __init__(self, port: int = 49152, dns_port: int = 53535) -> None:
        self.port = port
        # The real proxy owns this session's credential resolver and exposes
        # its port so the netns can DNAT all :53 to it (#2042).
        self.dns_port = dns_port
        self.stop = AsyncMock()


def _seed(
    registry: SandboxRegistry,
    session_id: str,
    snapshot: frozenset[tuple[str, ...]] = frozenset(),
) -> SandboxHandle:
    handle = make_handle(session_id=session_id, mount_snapshot=snapshot)
    registry._handles[session_id] = handle
    registry._last_used[session_id] = 0.0
    return handle


def _seed_listed(
    registry: SandboxRegistry,
    backend: FakeBackend,
    session_id: str,
    snapshot: frozenset[tuple[str, ...]] = frozenset(),
) -> SandboxHandle:
    """Seed a cached handle whose container the backend also lists, so the
    salvage that follows an evict can find it."""
    handle = _seed(registry, session_id, snapshot)
    backend.managed.append(
        ManagedSandboxRef(sandbox_id=handle.sandbox_id, session_id=session_id, running=True)
    )
    return handle


def _removed(backend: FakeBackend) -> list[str]:
    """Sandbox ids that a salvage removed."""
    return [c[1]["sandbox_id"] for c in backend.calls if c[0] == "force_remove"]


async def _drain_mount_salvages(registry: SandboxRegistry) -> None:
    """Wait for the background work ``release_if_mounts_changed`` started: the
    salvage tasks, and the proxy stops and egress tombstones ``evict`` spawns."""
    await asyncio.gather(*registry._mount_salvage_tasks)
    await asyncio.gather(*registry._evict_proxy_stop_tasks)


class _RemovingBackend(FakeBackend):
    """A backend whose ``force_remove`` drops the container from its listing,
    so a later salvage does not find it again."""

    async def force_remove(self, sandbox_id: str) -> None:
        await super().force_remove(sandbox_id)
        self.managed = [ref for ref in self.managed if ref.sandbox_id != sandbox_id]


class TestReleaseIfMountsChanged:
    async def test_no_cached_handle_is_noop(self) -> None:
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        registry.release_if_mounts_changed("sess_NONE", [_echo("memstore_a", "a")], [], [])
        assert registry._mount_salvage_tasks == set()
        assert backend.calls == []

    async def test_identical_snapshot_does_not_release(self) -> None:
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        snapshot = frozenset([("memstore", "memstore_a", "a", "read_write")])
        _seed(registry, "sess_X", snapshot)

        registry.release_if_mounts_changed("sess_X", [_echo("memstore_a", "a")], [], [])

        # Every step runs the check, so the steady state spawns no task.
        assert registry._mount_salvage_tasks == set()
        assert registry.peek("sess_X") is not None

    async def test_reorder_does_not_release(self) -> None:
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        snapshot = frozenset(
            [
                ("memstore", "memstore_a", "a", "read_write"),
                ("memstore", "memstore_b", "b", "read_only"),
            ]
        )
        _seed_listed(registry, backend, "sess_X", snapshot)

        registry.release_if_mounts_changed(
            "sess_X",
            [_echo("memstore_b", "b", "read_only"), _echo("memstore_a", "a")],
            [],
            [],
        )
        await _drain_mount_salvages(registry)

        assert _removed(backend) == []
        assert registry.peek("sess_X") is not None

    @pytest.mark.parametrize(
        "current_echoes,description",
        [
            ([_echo("memstore_a", "a"), _echo("memstore_b", "b")], "added a store"),
            ([], "detached all stores"),
            ([_echo("memstore_a", "renamed")], "name_at_attach changed"),
            ([_echo("memstore_a", "a", access="read_only")], "access changed"),
            ([_echo("memstore_other", "a")], "store_id changed"),
        ],
    )
    async def test_diverging_snapshot_releases(
        self, current_echoes: list[MemoryStoreResourceEcho], description: str
    ) -> None:
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        snapshot = frozenset([("memstore", "memstore_a", "a", "read_write")])
        handle = _seed_listed(registry, backend, "sess_X", snapshot)

        registry.release_if_mounts_changed("sess_X", current_echoes, [], [])

        # Evicted before the check returns, so no tool task can get it.
        assert registry.peek("sess_X") is None
        assert "sess_X" not in registry._last_used
        await _drain_mount_salvages(registry)

        assert _removed(backend) == [handle.sandbox_id]

    async def test_detaches_a_drifted_sandbox_while_the_lock_is_held(self) -> None:
        """Every step runs this check before its model call, and a corpse
        salvage held Ultron's session lock for 11 minutes, so every step
        waited it out (#2579). The GC also holds the lock while it salvages
        an older corpse, and a live sandbox can stay cached meanwhile. The
        check returns without waiting and with the drifted sandbox already
        detached, so a tool task cannot get it or its credential proxy. The
        tool waits on the lock and then provisions with the current mounts."""
        backend = _RemovingBackend(next_handle_id="fresh_sandbox")
        registry = SandboxRegistry(backend=backend)
        snapshot = frozenset([("memstore", "memstore_a", "a", "read_write")])
        stale = _seed_listed(registry, backend, "sess_X", snapshot)
        proxy = FakeSecretProxy()
        registry._secret_proxies["sess_X"] = cast(Any, proxy)
        attached = [_echo("memstore_b", "b")]
        current_mounts = mount_snapshot_from_echoes(attached, [], [])

        with (
            patch(
                "aios.sandbox.registry.build_spec_from_session",
                AsyncMock(return_value=_provisioning_plan("sess_X", mount_snapshot=current_mounts)),
            ),
            patch("aios.sandbox.registry.install_egress_ca", AsyncMock()),
            patch("aios.sandbox.registry.install_packages", AsyncMock()),
            patch("aios.sandbox.registry.apply_network_lockdown", AsyncMock()),
        ):
            async with registry._lock_for("sess_X"):
                registry.release_if_mounts_changed("sess_X", attached, [], [])
                assert registry.peek("sess_X") is None
                assert "sess_X" not in registry._secret_proxies
                tool = asyncio.create_task(registry.get_or_provision("sess_X"))
                await asyncio.sleep(0)
                assert not tool.done()
            fresh = await tool
            await _drain_mount_salvages(registry)

        proxy.stop.assert_awaited_once()
        assert _removed(backend) == [stale.sandbox_id]
        assert fresh.sandbox_id == "fresh_sandbox"
        assert fresh.mount_snapshot == current_mounts

    async def test_keeps_the_memory_mounts_the_step_stored(self) -> None:
        """The step stores its memory mounts just before this check, and its
        memory tools read them. Clearing them on a recycle would leave that
        step's memory-store writes unsynced."""
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        _seed_listed(
            registry, backend, "sess_X", frozenset([("memstore", "memstore_a", "a", "read_write")])
        )
        attached = [_echo("memstore_b", "b")]
        runtime.set_session_memory_mounts("sess_X", attached)
        try:
            registry.release_if_mounts_changed("sess_X", attached, [], [])
            await _drain_mount_salvages(registry)

            assert registry.peek("sess_X") is None
            assert runtime.get_session_memory_mounts("sess_X") == attached
        finally:
            runtime.clear_session_memory_mounts("sess_X")

    async def test_keeps_a_sandbox_a_provision_built_from_newer_mounts(self) -> None:
        """A step that runs while a provision holds the lock finds no cached
        sandbox and leaves the provision alone. The provision reads the mounts
        after its salvage, which can be minutes after the step read them, so
        it can hold the newer set. Recycling it against the step's read would
        snapshot a correct sandbox while the step's tools wait."""
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        step_read = [_echo("memstore_a", "a")]
        newer = mount_snapshot_from_echoes(
            [_echo("memstore_a", "a"), _echo("memstore_b", "b")], [], []
        )
        provision_started = asyncio.Event()
        let_provision_continue = asyncio.Event()

        async def build_spec(_session_id: str) -> ProvisioningPlan:
            provision_started.set()
            await let_provision_continue.wait()
            return _provisioning_plan("sess_X", mount_snapshot=newer)

        with (
            patch("aios.sandbox.registry.build_spec_from_session", build_spec),
            patch("aios.sandbox.registry.install_egress_ca", AsyncMock()),
            patch("aios.sandbox.registry.install_packages", AsyncMock()),
            patch("aios.sandbox.registry.apply_network_lockdown", AsyncMock()),
        ):
            provision = asyncio.create_task(registry.get_or_provision("sess_X"))
            await provision_started.wait()

            registry.release_if_mounts_changed("sess_X", step_read, [], [])
            assert registry._mount_salvage_tasks == set()

            let_provision_continue.set()
            handle = await provision

        assert registry.peek("sess_X") is handle
        assert _removed(backend) == []

    async def test_skips_the_salvage_once_a_provision_has_run(self) -> None:
        """A tool task that takes the lock first provisions a new sandbox, and
        its salvage preamble removes the evicted corpse. The background salvage
        must then leave the session alone: a salvage lists every container of
        the session and would remove the new, live one too."""
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        snapshot = frozenset([("memstore", "memstore_a", "a", "read_write")])
        _seed_listed(registry, backend, "sess_X", snapshot)
        registry.release_if_mounts_changed("sess_X", [_echo("memstore_b", "b")], [], [])
        # A provision that ran before the background salvage got the lock.
        fresh = make_handle(session_id="sess_X", sandbox_id="fresh_sandbox")
        registry._handles["sess_X"] = fresh
        backend.managed.append(
            ManagedSandboxRef(sandbox_id="fresh_sandbox", session_id="sess_X", running=True)
        )

        await _drain_mount_salvages(registry)

        assert _removed(backend) == []
        assert registry.peek("sess_X") is fresh

    async def test_salvages_with_the_evicted_sandboxs_budget(self) -> None:
        """The evicted handle carries its environment's snapshot budget, which
        the salvage of a crash corpse has no way to know."""
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        snapshot = frozenset([("memstore", "memstore_a", "a", "read_write")])
        handle = _seed_listed(registry, backend, "sess_X", snapshot)
        registry._handles["sess_X"] = dataclasses.replace(handle, disk_limit_bytes=123_456_789)

        registry.release_if_mounts_changed("sess_X", [_echo("memstore_b", "b")], [], [])
        await _drain_mount_salvages(registry)

        (call,) = [c[1] for c in backend.calls if c[0] == "snapshot"]
        assert call["flatten_if_unique_bytes_over"] == 123_456_789

    async def test_stop_all_cancels_a_salvage_waiting_for_the_lock(self) -> None:
        """Shutdown does not wait for the lock holder to finish. The evicted
        container is left for the next worker's boot salvage, as any evicted
        container is."""
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        snapshot = frozenset([("memstore", "memstore_a", "a", "read_write")])
        _seed_listed(registry, backend, "sess_X", snapshot)
        lock = registry._lock_for("sess_X")
        await lock.acquire()
        registry.release_if_mounts_changed("sess_X", [_echo("memstore_b", "b")], [], [])
        (task,) = registry._mount_salvage_tasks
        await asyncio.sleep(0)

        await asyncio.wait_for(registry.stop_all(), timeout=1.0)

        assert task.cancelled()
        assert _removed(backend) == []
        lock.release()

    async def test_stop_all_cancels_a_salvage_before_it_sees_the_cleared_cache(self) -> None:
        """stop_all clears the handle cache and then awaits the proxy stops. A
        salvage that got the lock in that window would read the empty cache as
        "no provision since the evict", and snapshot and remove the live
        sandbox that a provision cached after the evict."""
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        snapshot = frozenset([("memstore", "memstore_a", "a", "read_write")])
        _seed_listed(registry, backend, "sess_X", snapshot)
        lock = registry._lock_for("sess_X")
        await lock.acquire()
        registry.release_if_mounts_changed("sess_X", [_echo("memstore_b", "b")], [], [])
        await asyncio.sleep(0)
        # The lock holder is a provision: its preamble removed the evicted
        # corpse and it cached a new, live sandbox.
        backend.managed.clear()
        registry._handles["sess_X"] = make_handle(session_id="sess_X", sandbox_id="fresh_sandbox")
        backend.managed.append(
            ManagedSandboxRef(sandbox_id="fresh_sandbox", session_id="sess_X", running=True)
        )

        async def release_the_lock_during_shutdown() -> None:
            lock.release()
            for _ in range(10):
                await asyncio.sleep(0)

        proxy = FakeSecretProxy()
        proxy.stop = AsyncMock(side_effect=release_the_lock_during_shutdown)
        registry._secret_proxies["sess_X"] = cast(Any, proxy)

        await asyncio.wait_for(registry.stop_all(), timeout=1.0)

        proxy.stop.assert_awaited_once()
        assert _removed(backend) == []


class TestLocksDictCleanup:
    """``SandboxRegistry._locks`` is reclaimed at registry teardown
    (``stop_all``) only.  Both ``release()`` and ``evict()``
    deliberately keep the per-session entry so a concurrent
    ``get_or_provision`` (or one already in-flight) serializes via
    the same lock instance — popping while another task is mid-
    provision would let it run unprotected against the cleanup's
    broker-secret unregistration, wedging the new sandbox.  One
    ``asyncio.Lock`` per ever-touched session_id is a bounded leak
    that the worker's eventual restart clears; the race is
    unacceptable."""

    async def test_stop_all_clears_locks(self) -> None:
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        _seed(registry, "sess_X")
        _seed(registry, "sess_Y")
        _ = registry._lock_for("sess_X")
        _ = registry._lock_for("sess_Y")
        assert set(registry._locks) == {"sess_X", "sess_Y"}

        await registry.stop_all()

        assert registry._locks == {}

    async def test_evict_does_not_pop_lock_entry(self) -> None:
        """``evict()`` must also keep ``_locks[sid]`` so an in-flight
        ``get_or_provision`` that already acquired the lock isn't left
        holding an instance that's no longer findable — a third caller
        arriving via ``_lock_for(sid)`` would then create a new lock
        and race with the in-flight provision."""
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        _seed(registry, "sess_X")
        original_lock = registry._lock_for("sess_X")

        registry.evict("sess_X")

        assert registry._lock_for("sess_X") is original_lock

    async def test_release_does_not_pop_lock_entry_mid_release(self) -> None:
        """``release()`` must NOT pop ``_locks[sid]`` mid-release.

        ``release_if_mounts_changed`` and the idle reaper both wrap
        ``release()`` in ``async with self._lock_for(sid)`` so that a
        concurrent ``get_or_provision`` serializes behind them.  If
        ``release()`` pops ``_locks[sid]`` while its awaits (proxy
        stop, ``backend.destroy``) are still in flight, the lock the
        caller holds is no longer findable in the dict — a concurrent
        ``get_or_provision`` would call ``_lock_for()``, see no entry,
        and create a NEW lock.  Both tasks then run unprotected, and
        ``release()``'s subsequent ``_release_tool_broker_secret`` call
        unregisters the new provision's broker secret, wedging the
        new sandbox with no MCP authentication until the next eviction
        cycle.
        """
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        _seed(registry, "sess_X")

        destroy_started = asyncio.Event()
        destroy_unblock = asyncio.Event()

        async def blocking_destroy(handle: SandboxHandle) -> None:
            destroy_started.set()
            await destroy_unblock.wait()

        backend.destroy = blocking_destroy  # type: ignore[method-assign]

        original_lock = registry._lock_for("sess_X")

        async def release_task() -> None:
            async with registry._lock_for("sess_X"):
                await registry.release("sess_X")

        task = asyncio.create_task(release_task())
        try:
            await destroy_started.wait()

            # While release() is in progress, ``_lock_for`` MUST return
            # the same lock instance the caller is holding.  Otherwise a
            # concurrent provision creates a new lock and races.
            lock_during_release = registry._lock_for("sess_X")
            assert lock_during_release is original_lock, (
                "release() popped _locks[sid] mid-release; a concurrent "
                "get_or_provision would create a new lock and race with "
                "the still-running release."
            )
        finally:
            destroy_unblock.set()
            await task


class TestEvictReclamation:
    """``evict`` reclaims the per-session ``GitProxy`` through ``stop()``."""

    async def test_evict_records_stop_task_in_strong_ref_set(self) -> None:
        """evict() must strongly reference its fire-and-forget stop task
        while it runs and discard it once the task completes."""
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)

        class _StubProxy:
            async def stop(self) -> None: ...

        registry._git_proxies["sess_X"] = cast(Any, _StubProxy())
        registry._handles["sess_X"] = make_handle(session_id="sess_X")
        registry._last_used["sess_X"] = 0.0

        registry.evict("sess_X")
        # set.add runs synchronously inside evict — the loop hasn't yielded
        # yet, so the new task is still in flight.
        #
        # Select the git-proxy stop task BY NAME rather than counting the set.
        # ``_evict_proxy_stop_tasks`` is shared with the egress-invalidate
        # tombstone (and may gain further kinds), so a cardinality assertion
        # would pin a strictly weaker property — "something was parked" — and
        # would silently stop covering the proxy stop the moment another kind
        # joins. What must hold is that THIS task is strongly referenced
        # across the pre-yield GC window.
        parked = {t.get_name() for t in registry._evict_proxy_stop_tasks}
        assert "sandbox-evict-git_proxy-stop:sess_X" in parked, (
            f"evict() did not park the git-proxy stop task in the strong-ref set; parked={parked}"
        )

        for _ in range(3):
            await asyncio.sleep(0)
        # add_done_callback(discard) reclaims the slot — otherwise the
        # set grows unboundedly across the worker's lifetime.
        assert len(registry._evict_proxy_stop_tasks) == 0

    async def test_evict_proxy_actually_stops_under_gc(self) -> None:
        """GC between evict() and the loop's first yield must not lose the
        stop task — asyncio only weak-refs tasks, so without the strong-ref
        set the freshly created task is eligible for collection here."""
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)

        proxy_stopped = asyncio.Event()

        class _StubProxy:
            async def stop(self) -> None:
                proxy_stopped.set()

        registry._git_proxies["sess_X"] = cast(Any, _StubProxy())
        registry._handles["sess_X"] = make_handle(session_id="sess_X")
        registry._last_used["sess_X"] = 0.0

        registry.evict("sess_X")
        gc.collect()

        await asyncio.wait_for(proxy_stopped.wait(), timeout=1.0)


def _provisioning_plan(
    session_id: str, *, mount_snapshot: frozenset[tuple[str, ...]] = frozenset()
) -> ProvisioningPlan:
    """Build a minimal :class:`ProvisioningPlan` for stale-handle tests.

    The plan is returned by a patched ``build_spec_from_session`` so the
    registry's cold path runs without touching the DB. The fresh handle's
    sandbox_id is controlled by the caller via ``FakeBackend.next_handle_id``;
    the spec itself doesn't carry one.
    """
    spec = SandboxSpec(
        session_id=session_id,
        instance_id="inst_TEST",
        workspace=Mount(host_path=Path("/tmp/w"), sandbox_path="/workspace"),
        extra_mounts=(),
        environment={},
        labels={},
        network_policy=UnrestrictedNetworking(),
        host_gateway_alias=None,
        image="aios-sandbox:test",
        mount_snapshot=mount_snapshot,
    )
    return ProvisioningPlan(
        spec=spec,
        env_config=None,
        memory_echoes=[],
        github_echoes=[],
        git_proxy=None,
        env_var_credentials=(),
    )


def _provisioning_plan_limited(session_id: str) -> ProvisioningPlan:
    """Like :func:`_provisioning_plan` but with a :class:`Limited` network
    policy, so the registry's cold path actually runs
    ``apply_network_lockdown`` (the security gate under test)."""
    from aios.models.environments import EnvironmentConfig, LimitedNetworking

    spec = SandboxSpec(
        session_id=session_id,
        instance_id="inst_TEST",
        workspace=Mount(host_path=Path("/tmp/w"), sandbox_path="/workspace"),
        extra_mounts=(),
        environment={},
        labels={},
        network_policy=LimitedNetworking(type="limited", allowed_hosts=["api.example.com"]),
        host_gateway_alias=None,
        image="aios-sandbox:test",
    )
    return ProvisioningPlan(
        spec=spec,
        env_config=EnvironmentConfig(
            networking=LimitedNetworking(type="limited", allowed_hosts=["api.example.com"])
        ),
        memory_echoes=[],
        github_echoes=[],
        git_proxy=None,
        env_var_credentials=(),
    )


class TestLockdownFailsClosed:
    """A :class:`Limited` provision whose iptables lockdown fails must tear
    the sandbox down and abort, never hand back a box with unrestricted
    networking (silent #724 image-override bypass otherwise)."""

    async def test_lockdown_failure_destroys_sandbox_and_raises(self) -> None:
        backend = FakeBackend()
        # Durable session sandboxes: the lockdown is applied from the netns
        # sidecar, not backend.exec. Make the apply sidecar return nonzero so
        # the fail-closed gate fires (a poisoned/missing iptables in the
        # sidecar's operator image, or a partial flush).
        backend.sidecar_results = [
            CommandResult(
                exit_code=2,
                stdout="",
                stderr="iptables: not found",
                timed_out=False,
                truncated=False,
            )
        ]
        registry = SandboxRegistry(backend=backend)

        broker = MagicMock()
        broker.port = 8765

        with (
            patch("aios.harness.runtime.require_tool_broker", lambda: broker),
            patch(
                "aios.sandbox.registry.build_spec_from_session",
                AsyncMock(return_value=_provisioning_plan_limited("sess_X")),
            ),
            patch("aios.sandbox.registry.install_egress_ca", AsyncMock()),
            patch("aios.sandbox.registry.install_packages", AsyncMock()),
            # NOTE: apply_network_lockdown is NOT patched — we want the real
            # fail-closed behavior to fire against the failing backend.exec.
        ):
            from aios.sandbox.backends.base import SandboxBackendError

            with pytest.raises(SandboxBackendError, match="network lockdown failed"):
                await registry.get_or_provision("sess_X")

        # Sandbox was created then torn down — no live handle left behind.
        assert any(c[0] == "create" for c in backend.calls)
        destroys = [c for c in backend.calls if c[0] == "destroy"]
        assert len(destroys) == 1, "failed lockdown must destroy the just-created sandbox"
        assert registry.peek("sess_X") is None, (
            "a Limited sandbox whose lockdown failed must not remain cached"
        )


class TestSecretProxyDnatThreading:
    """The registry threads the secret-egress-proxy endpoint + the credential
    hosts into ``apply_network_lockdown`` so the lockdown can DNAT credential
    :443 egress through the proxy (#878).

    ``apply_network_lockdown`` is patched with an ``AsyncMock`` spy:
    ``_apply_egress_rules``'s extraction logic still runs in full, so the
    captured kwargs reflect the real wiring without booting a sidecar.
    """

    @staticmethod
    def _provision_patches(plan: ProvisioningPlan, lockdown: AsyncMock) -> ExitStack:
        """Enter the cold-provision dep patches + a spy ``apply_network_lockdown``."""
        broker = MagicMock()
        broker.port = 8765
        stack = ExitStack()
        for cm in (
            patch("aios.harness.runtime.require_tool_broker", lambda: broker),
            patch(
                "aios.sandbox.registry.build_spec_from_session",
                AsyncMock(return_value=plan),
            ),
            patch("aios.sandbox.registry.install_egress_ca", AsyncMock()),
            patch("aios.sandbox.registry.install_packages", AsyncMock()),
            patch("aios.sandbox.registry.apply_network_lockdown", lockdown),
        ):
            stack.enter_context(cm)
        return stack

    async def test_secret_proxy_dnat_threaded_when_creds_present(self) -> None:
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        cred = ResolvedEnvVarCredential(
            credential_id="cred_1",
            secret_name="API_TOKEN",
            secret_value="real-secret",
            allowed_hosts=("api.secret.com", "data.secret.com/v1"),
            updated_at=datetime(2025, 1, 1, tzinfo=UTC),
            placeholder="AIOS_SECRET_PLACEHOLDER_deadbeef",
        )
        base = _provisioning_plan_limited("sess_X")
        plan = ProvisioningPlan(
            spec=base.spec,
            env_config=base.env_config,
            memory_echoes=base.memory_echoes,
            github_echoes=base.github_echoes,
            git_proxy=base.git_proxy,
            env_var_credentials=(cred,),
            secret_proxy=cast(Any, FakeSecretProxy(port=49152)),
        )
        lockdown = AsyncMock()

        with self._provision_patches(plan, lockdown):
            await registry.get_or_provision("sess_X")

        kwargs = lockdown.call_args.kwargs
        assert ("aios-worker", 49152) in kwargs["extra_host_ports"]
        assert kwargs["dnat_target"] == ("aios-worker", 49152)
        # The ``/v1`` path prefix is stripped and the bare hosts de-dup'd.
        assert set(kwargs["dnat_hosts"]) == {"api.secret.com", "data.secret.com"}
        # #2042: the session's credential-resolver port is threaded through, so
        # the netns DNATs all :53 to it and credential names resolve only to
        # the sentinel — interception keyed on the NAME, not on sampled IPs.
        assert kwargs["dns_port"] == 53535

    async def test_missing_resolver_port_fails_closed(self) -> None:
        """A credentialed sandbox with no resolver must not be provisioned.

        The fail-closed backstop for #2042: rather than silently fall back to
        an address-keyed shape (which IS the defect), provisioning raises — a
        sandbox that cannot protect a credential must not be able to send one.
        """
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        cred = ResolvedEnvVarCredential(
            credential_id="cred_1",
            secret_name="API_TOKEN",
            secret_value="real-secret",
            allowed_hosts=("api.secret.com",),
            updated_at=datetime(2025, 1, 1, tzinfo=UTC),
            placeholder="AIOS_SECRET_PLACEHOLDER_deadbeef",
        )
        base = _provisioning_plan_limited("sess_X")
        proxy = FakeSecretProxy(port=49152)
        proxy.dns_port = None  # type: ignore[assignment]
        plan = ProvisioningPlan(
            spec=base.spec,
            env_config=base.env_config,
            memory_echoes=base.memory_echoes,
            github_echoes=base.github_echoes,
            git_proxy=base.git_proxy,
            env_var_credentials=(cred,),
            secret_proxy=cast(Any, proxy),
        )
        lockdown = AsyncMock()

        with (
            self._provision_patches(plan, lockdown),
            pytest.raises(SandboxBackendError, match="credential resolver port missing"),
        ):
            await registry.get_or_provision("sess_X")

        # Nothing was wired: no half-installed, address-keyed egress path.
        lockdown.assert_not_awaited()

    async def test_no_dnat_when_no_secret_proxy(self) -> None:
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        plan = _provisioning_plan_limited("sess_X")  # secret_proxy None, no creds
        lockdown = AsyncMock()

        with self._provision_patches(plan, lockdown):
            await registry.get_or_provision("sess_X")

        kwargs = lockdown.call_args.kwargs
        assert kwargs["dnat_target"] is None
        assert not kwargs["dnat_hosts"]
        assert ("aios-worker", 49152) not in kwargs["extra_host_ports"]

    async def test_run_secret_proxy_recorded_and_dnat_threaded(self) -> None:
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        cred = ResolvedEnvVarCredential(
            credential_id="cred_1",
            secret_name="API_TOKEN",
            secret_value="real-secret",
            allowed_hosts=("api.secret.com",),
            updated_at=datetime(2025, 1, 1, tzinfo=UTC),
            placeholder="AIOS_SECRET_PLACEHOLDER_deadbeef",
        )
        base = _provisioning_plan_limited("run_X")
        proxy = cast(Any, FakeSecretProxy(port=49152))
        plan = ProvisioningPlan(
            spec=base.spec,
            env_config=base.env_config,
            memory_echoes=base.memory_echoes,
            github_echoes=base.github_echoes,
            git_proxy=base.git_proxy,
            env_var_credentials=(cred,),
            secret_proxy=proxy,
        )
        lockdown = AsyncMock()
        broker = MagicMock()
        broker.port = 8765

        with ExitStack() as stack:
            for cm in (
                patch("aios.harness.runtime.require_tool_broker", lambda: broker),
                patch("aios.sandbox.registry.build_spec_from_run", AsyncMock(return_value=plan)),
                patch("aios.sandbox.registry.install_egress_ca", AsyncMock()),
                patch("aios.sandbox.registry.install_packages", AsyncMock()),
                patch("aios.sandbox.registry.apply_network_lockdown", lockdown),
            ):
                stack.enter_context(cm)
            await registry.get_or_provision_run("run_X")

        assert registry._secret_proxies["run_X"] is proxy
        kwargs = lockdown.call_args.kwargs
        assert kwargs["dnat_target"] == ("aios-worker", 49152)
        assert kwargs["dnat_hosts"] == ["api.secret.com"]

    async def test_run_create_failure_stops_secret_proxy(self) -> None:
        backend = FakeBackend()
        backend.create = AsyncMock(side_effect=RuntimeError("create failed"))  # type: ignore[method-assign]
        registry = SandboxRegistry(backend=backend)
        base = _provisioning_plan_limited("run_X")
        proxy = cast(Any, FakeSecretProxy())
        plan = ProvisioningPlan(
            spec=base.spec,
            env_config=base.env_config,
            memory_echoes=base.memory_echoes,
            github_echoes=base.github_echoes,
            git_proxy=None,
            env_var_credentials=(),
            secret_proxy=proxy,
        )

        with (
            patch("aios.sandbox.registry.build_spec_from_run", AsyncMock(return_value=plan)),
            pytest.raises(RuntimeError, match="create failed"),
        ):
            await registry.get_or_provision_run("run_X")

        proxy.stop.assert_awaited_once()
        assert "run_X" not in registry._secret_proxies

    async def test_release_run_stops_secret_proxy_without_handle(self) -> None:
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        proxy = FakeSecretProxy()
        registry._secret_proxies["run_X"] = cast(Any, proxy)

        await registry.release_run("run_X")

        proxy.stop.assert_awaited_once()
        assert "run_X" not in registry._secret_proxies


class TestUnrestrictedSecretEgressDnat:
    """Under an Unrestricted (or no-config) environment that carries env-var
    credentials, the registry routes egress wiring to ``apply_secret_egress_dnat``
    (DNAT-only, general egress open) instead of ``apply_network_lockdown`` (#1153).
    Both are patched with spies so the branch selection + credential-host
    extraction run in full without booting a sidecar.
    """

    @staticmethod
    def _unrestricted_plan_with_creds(
        session_id: str, *, proxy_port: int = 49152
    ) -> ProvisioningPlan:
        cred = ResolvedEnvVarCredential(
            credential_id="cred_1",
            secret_name="API_TOKEN",
            secret_value="real-secret",
            allowed_hosts=("api.secret.com", "data.secret.com/v1"),
            updated_at=datetime(2025, 1, 1, tzinfo=UTC),
            placeholder="AIOS_SECRET_PLACEHOLDER_deadbeef",
        )
        base = _provisioning_plan(session_id)  # Unrestricted, env_config=None
        return ProvisioningPlan(
            spec=base.spec,
            env_config=base.env_config,
            memory_echoes=base.memory_echoes,
            github_echoes=base.github_echoes,
            git_proxy=base.git_proxy,
            env_var_credentials=(cred,),
            secret_proxy=cast(Any, FakeSecretProxy(port=proxy_port)),
        )

    @staticmethod
    def _patches(plan: ProvisioningPlan, lockdown: AsyncMock, dnat_only: AsyncMock) -> ExitStack:
        broker = MagicMock()
        broker.port = 8765
        stack = ExitStack()
        for cm in (
            patch("aios.harness.runtime.require_tool_broker", lambda: broker),
            patch("aios.sandbox.registry.build_spec_from_session", AsyncMock(return_value=plan)),
            patch("aios.sandbox.registry.install_egress_ca", AsyncMock()),
            patch("aios.sandbox.registry.install_packages", AsyncMock()),
            patch("aios.sandbox.registry.apply_network_lockdown", lockdown),
            patch("aios.sandbox.registry.apply_secret_egress_dnat", dnat_only),
        ):
            stack.enter_context(cm)
        return stack

    async def test_dnat_only_called_not_lockdown_when_creds_under_unrestricted(self) -> None:
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        plan = self._unrestricted_plan_with_creds("sess_X")
        lockdown = AsyncMock()
        dnat_only = AsyncMock()

        with self._patches(plan, lockdown, dnat_only):
            await registry.get_or_provision("sess_X")

        # The Unrestricted path uses the DNAT-only helper, never the lockdown.
        lockdown.assert_not_awaited()
        dnat_only.assert_awaited_once()
        kwargs = dnat_only.call_args.kwargs
        assert kwargs["dnat_target"] == ("aios-worker", 49152)
        # The ``/v1`` path prefix is stripped and bare hosts de-dup'd — same
        # extraction the Limited path uses (shared ``_secret_dnat`` helper).
        assert set(kwargs["dnat_hosts"]) == {"api.secret.com", "data.secret.com"}
        # #2042: Unrestricted gets the same name-based interception as Limited —
        # all :53 DNATed to this session's credential resolver. This is the mode
        # that used to fail open on an unsampled address.
        assert kwargs["dns_port"] == 53535

    async def test_runtime_threaded_to_dnat_only(self) -> None:
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        plan = self._unrestricted_plan_with_creds("sess_X")
        # The plan's spec carries the sandbox runtime; assert it reaches the DNAT call.
        lockdown = AsyncMock()
        dnat_only = AsyncMock()

        with self._patches(plan, lockdown, dnat_only):
            await registry.get_or_provision("sess_X")

        assert "runtime" in dnat_only.call_args.kwargs

    async def test_no_egress_wiring_when_unrestricted_without_creds(self) -> None:
        # Unrestricted, no secret proxy / no creds → neither helper fires (the
        # historical early-return path, preserved).
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        plan = _provisioning_plan("sess_X")  # Unrestricted, no creds, no proxy
        lockdown = AsyncMock()
        dnat_only = AsyncMock()

        with self._patches(plan, lockdown, dnat_only):
            await registry.get_or_provision("sess_X")

        lockdown.assert_not_awaited()
        dnat_only.assert_not_awaited()


class TestStaleHandleDetection:
    """``get_or_provision`` validates handle liveness on every warm hit.

    Issue #691: containers spawned with ``--rm`` auto-remove on any exit
    (entrypoint exit, OOM, daemon-side cleanup). The registry's cached
    handle outlives the dead container, so the next ``exec`` against the
    cached handle fails with Docker's "No such container". The fix is to
    probe the backend (``is_alive``) on the warm path and treat a
    not-alive answer the same as a cache miss — evict the dead cache
    entry and re-provision under the per-session lock.

    All tests patch the registry's provisioning helpers so the cold
    path runs without DB or Docker; they assert behavior via the
    :class:`FakeBackend` call log.
    """

    async def test_live_handle_returned_without_reprovision(self) -> None:
        """Default warm path: ``is_alive`` returns True ⇒ cached handle returned."""
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        cached = _seed(registry, "sess_X")

        result = await registry.get_or_provision("sess_X")

        assert result is cached
        assert any(c[0] == "is_alive" for c in backend.calls)
        assert not any(c[0] == "create" for c in backend.calls), (
            "live handle must not trigger re-provision"
        )

    async def test_dead_handle_triggers_reprovision(self) -> None:
        """Stale cached handle ⇒ evict + provision; caller gets the new handle."""
        backend = FakeBackend(next_handle_id="fresh_sandbox_id")
        registry = SandboxRegistry(backend=backend)
        stale = _seed(registry, "sess_X")
        backend.dead_sandbox_ids.add(stale.sandbox_id)

        with (
            patch(
                "aios.sandbox.registry.build_spec_from_session",
                AsyncMock(return_value=_provisioning_plan("sess_X")),
            ),
            patch("aios.sandbox.registry.install_egress_ca", AsyncMock()),
            patch("aios.sandbox.registry.install_packages", AsyncMock()),
            patch("aios.sandbox.registry.apply_network_lockdown", AsyncMock()),
        ):
            result = await registry.get_or_provision("sess_X")

        assert result is not stale
        assert result.sandbox_id == "fresh_sandbox_id"
        assert registry.peek("sess_X") is result
        create_calls = [c for c in backend.calls if c[0] == "create"]
        assert len(create_calls) == 1, (
            "stale-handle path must re-provision exactly once via backend.create"
        )

    async def test_cold_start_skips_liveness_check(self) -> None:
        """Empty cache ⇒ no ``is_alive`` (nothing to check)."""
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)

        with (
            patch(
                "aios.sandbox.registry.build_spec_from_session",
                AsyncMock(return_value=_provisioning_plan("sess_X")),
            ),
            patch("aios.sandbox.registry.install_egress_ca", AsyncMock()),
            patch("aios.sandbox.registry.install_packages", AsyncMock()),
            patch("aios.sandbox.registry.apply_network_lockdown", AsyncMock()),
        ):
            await registry.get_or_provision("sess_X")

        assert not any(c[0] == "is_alive" for c in backend.calls), (
            "cold start has no cached handle to probe — is_alive must not fire"
        )

    async def test_dead_handle_eviction_clears_proxy_and_broker_secret(self) -> None:
        """The evict-before-reprovision must release the proxy and broker secret.

        Without this, the new sandbox would inherit the dead handle's proxy
        (its uvicorn server and TCP port) and the broker would still serve
        the dead session's secret to the new container. ``evict()`` is the
        method that bundles these; verify the stale-handle path delegates
        through it.
        """
        backend = FakeBackend(next_handle_id="fresh_sandbox_id")
        registry = SandboxRegistry(backend=backend)
        stale = _seed(registry, "sess_X")
        backend.dead_sandbox_ids.add(stale.sandbox_id)

        proxy_stopped = asyncio.Event()

        class _StubProxy:
            async def stop(self) -> None:
                proxy_stopped.set()

        registry._git_proxies["sess_X"] = cast(Any, _StubProxy())

        broker = MagicMock()
        broker.port = 0

        with (
            patch(
                "aios.harness.runtime.require_tool_broker",
                lambda: broker,
            ),
            patch(
                "aios.sandbox.registry.build_spec_from_session",
                AsyncMock(return_value=_provisioning_plan("sess_X")),
            ),
            patch("aios.sandbox.registry.install_egress_ca", AsyncMock()),
            patch("aios.sandbox.registry.install_packages", AsyncMock()),
            patch("aios.sandbox.registry.apply_network_lockdown", AsyncMock()),
        ):
            await registry.get_or_provision("sess_X")

        # Proxy stop is fire-and-forget — give the loop a chance to run it.
        await asyncio.wait_for(proxy_stopped.wait(), timeout=1.0)
        # Broker secret is unregistered immediately (synchronous part of evict).
        broker.unregister_session.assert_called_with("sess_X")

    async def test_recycle_preserves_session_runtime_caches(self) -> None:
        """The mid-step recycle must NOT clear ``_session_memory_mounts``/
        ``_session_read_shas`` (issue #691 follow-up — data-loss guard).

        Ordering that makes this load-bearing: ``bash_handler`` calls
        ``get_or_provision`` and only THEN snapshots the memory mounts for
        its post-exec reconcile. If the mounts cache were empty by then, the
        reconcile's before/after diff would see no mounts and silently drop
        every memory-store write the command made. Provisioning fills that
        cache from its plan, but nothing refills the read shas. So a recycle
        inside get_or_provision must leave the session caches intact (the
        fresh sandbox re-mounts the same host dirs).
        """
        runtime._session_memory_mounts.clear()
        runtime._session_read_shas.clear()
        try:
            backend = FakeBackend(next_handle_id="fresh_sandbox_id")
            registry = SandboxRegistry(backend=backend)
            stale = _seed(registry, "sess_X")
            backend.dead_sandbox_ids.add(stale.sandbox_id)

            echo = _echo("memstore_a", "a")
            runtime.set_session_memory_mounts("sess_X", [echo])
            runtime.set_read_sha("sess_X", "memstore_a", "/notes.md", "sha_before")

            broker = MagicMock()
            broker.port = 0
            with (
                patch("aios.harness.runtime.require_tool_broker", lambda: broker),
                patch(
                    "aios.sandbox.registry.build_spec_from_session",
                    AsyncMock(
                        return_value=dataclasses.replace(
                            _provisioning_plan("sess_X"), memory_echoes=[echo]
                        )
                    ),
                ),
                patch("aios.sandbox.registry.install_egress_ca", AsyncMock()),
                patch("aios.sandbox.registry.install_packages", AsyncMock()),
                patch("aios.sandbox.registry.apply_network_lockdown", AsyncMock()),
            ):
                await registry.get_or_provision("sess_X")

            assert runtime.get_session_memory_mounts("sess_X") == [echo], (
                "recycle cleared the memory-mounts cache mid-step → bash reconcile "
                "would see no mounts and lose the step's memory writes"
            )
            assert runtime.get_read_sha("sess_X", "memstore_a", "/notes.md") == "sha_before", (
                "recycle cleared the read-sha cache mid-step → spurious precondition misses"
            )
        finally:
            runtime._session_memory_mounts.clear()
            runtime._session_read_shas.clear()

    @pytest.mark.parametrize("step_meanwhile", [False, True])
    async def test_the_newest_reading_of_the_memory_mounts_wins(self, step_meanwhile: bool) -> None:
        """A store attached since the last step is known once the sandbox that has it
        is built. A step that starts while it is being built knows better still."""
        before, planned, latest = (_echo(f"memstore_{n}", n) for n in ("a", "b", "c"))

        async def install(*_args: Any) -> None:
            if step_meanwhile:
                runtime.set_session_memory_mounts("sess_X", [latest])

        plan = dataclasses.replace(_provisioning_plan("sess_X"), memory_echoes=[planned])
        runtime.set_session_memory_mounts("sess_X", [before])
        try:
            with (
                patch(
                    "aios.sandbox.registry.build_spec_from_session", AsyncMock(return_value=plan)
                ),
                patch("aios.sandbox.registry.install_egress_ca", AsyncMock()),
                patch("aios.sandbox.registry.install_packages", install),
                patch("aios.sandbox.registry.apply_network_lockdown", AsyncMock()),
            ):
                await SandboxRegistry(backend=FakeBackend()).get_or_provision("sess_X")
            assert runtime.get_session_memory_mounts("sess_X") == [
                latest if step_meanwhile else planned
            ]
        finally:
            runtime.clear_session_memory_mounts("sess_X")

    async def test_concurrent_stale_handle_reprovisions_once(self) -> None:
        """Two concurrent ``get_or_provision`` calls both seeing the same
        stale handle must re-provision exactly once.

        This exercises both arms of the under-lock identity check: the
        winner (task_a) finds its captured stale handle still cached and
        recycles it; the loser (task_b) acquires the lock after task_a
        installed a *different* fresh handle and trusts it via identity
        rather than recycling+reprovisioning a third container. Without
        the identity guard the loser would churn another container.
        """
        backend = FakeBackend(next_handle_id="fresh_sandbox_id")
        registry = SandboxRegistry(backend=backend)
        stale = _seed(registry, "sess_X")
        backend.dead_sandbox_ids.add(stale.sandbox_id)

        # Gate the cold-path provision so the second task piles up on the lock.
        let_provision_continue = asyncio.Event()
        first_provision_started = asyncio.Event()

        async def slow_build_spec(_session_id: str) -> ProvisioningPlan:
            first_provision_started.set()
            await let_provision_continue.wait()
            return _provisioning_plan("sess_X")

        with (
            patch("aios.sandbox.registry.build_spec_from_session", slow_build_spec),
            patch("aios.sandbox.registry.install_egress_ca", AsyncMock()),
            patch("aios.sandbox.registry.install_packages", AsyncMock()),
            patch("aios.sandbox.registry.apply_network_lockdown", AsyncMock()),
        ):
            task_a = asyncio.create_task(registry.get_or_provision("sess_X"))
            # Wait until task_a is inside _provision (lock held).
            await first_provision_started.wait()
            task_b = asyncio.create_task(registry.get_or_provision("sess_X"))
            # task_b is now contending for the lock. Let task_a finish.
            await asyncio.sleep(0)
            let_provision_continue.set()
            result_a, result_b = await asyncio.gather(task_a, task_b)

        # Both callers see the fresh handle.
        assert result_a.sandbox_id == "fresh_sandbox_id"
        assert result_b.sandbox_id == "fresh_sandbox_id"
        # Exactly one create call across the two callers.
        create_calls = [c for c in backend.calls if c[0] == "create"]
        assert len(create_calls) == 1, (
            f"expected exactly one re-provision; got {len(create_calls)} (calls={backend.calls})"
        )


def _seed_versioned(
    registry: SandboxRegistry, session_id: str, *, spec_version: int
) -> SandboxHandle:
    """Seed a live cached handle stamped with ``spec_version`` (#713)."""
    handle = make_handle(session_id=session_id, spec_version=spec_version)
    registry._handles[session_id] = handle
    registry._last_used[session_id] = 0.0
    return handle


class TestSpecVersionDrift:
    """``get_or_provision`` recycles a live cached sandbox when the
    session's ``spec_version`` has drifted past the snapshot stamped on
    the handle (#713).

    The version probe is the API-process / direct-SQL safety net behind
    the worker-only write-path eviction: a memory store or github repo
    attached/detached between steps bumps ``sessions.spec_version`` via a
    Postgres trigger, and the next warm hit notices the mismatch and
    re-provisions even though the cached container is still alive.

    The probe only runs when ``get_or_provision`` is passed a ``pool``
    (the cold-start span path already passes one); without a pool the
    version check is skipped so the existing lock/liveness tests keep
    their no-DB behavior. All tests patch the registry's provisioning
    helpers so the cold path runs without DB or Docker.
    """

    async def test_warm_hit_recycles_when_spec_version_changed(self) -> None:
        """Live handle, current spec_version > snapshot ⇒ recycle."""
        backend = FakeBackend(next_handle_id="fresh_sandbox_id")
        registry = SandboxRegistry(backend=backend)
        stale = _seed_versioned(registry, "sess_X", spec_version=1)

        with (
            patch(
                "aios.sandbox.registry.queries.unscoped_get_session_spec_version",
                AsyncMock(return_value=2),
            ),
            # The recycle path re-provisions via the span wrapper, which
            # looks up the account and appends a sandbox_provision span
            # pair; stub both so the MagicMock pool isn't driven through
            # real SQL.
            patch(
                "aios.services.sessions.load_session_account_id",
                AsyncMock(return_value="acct_x"),
            ),
            patch("aios.services.sessions.append_event", AsyncMock()),
            patch(
                "aios.sandbox.registry.build_spec_from_session",
                AsyncMock(return_value=_provisioning_plan("sess_X")),
            ),
            patch("aios.sandbox.registry.install_egress_ca", AsyncMock()),
            patch("aios.sandbox.registry.install_packages", AsyncMock()),
            patch("aios.sandbox.registry.apply_network_lockdown", AsyncMock()),
        ):
            result = await registry.get_or_provision("sess_X", pool=cast(Any, MagicMock()))

        assert result is not stale
        assert result.sandbox_id == "fresh_sandbox_id"
        create_calls = [c for c in backend.calls if c[0] == "create"]
        assert len(create_calls) == 1, "spec-version drift must re-provision exactly once"
        # The alive-but-drifted container must be destroyed (not just evicted):
        # evict() skips backend.destroy (designed for dead containers), but a
        # spec-version drift recycles a LIVE container — not destroying it would
        # leave it running until the next worker restart (#713 fix).
        destroys = [c for c in backend.calls if c[0] == "destroy"]
        assert len(destroys) == 1, "spec-version drift must backend.destroy the live old container"

    async def test_warm_hit_returns_handle_when_spec_version_matches(self) -> None:
        """Live handle, current spec_version == snapshot ⇒ cached returned."""
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        cached = _seed_versioned(registry, "sess_X", spec_version=3)

        with patch(
            "aios.sandbox.registry.queries.unscoped_get_session_spec_version",
            AsyncMock(return_value=3),
        ):
            result = await registry.get_or_provision("sess_X", pool=cast(Any, MagicMock()))

        assert result is cached
        assert not any(c[0] == "create" for c in backend.calls), (
            "matching spec_version must not re-provision"
        )

    async def test_warm_hit_without_pool_skips_version_check(self) -> None:
        """No pool ⇒ the version query is never called; cached handle returned."""
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        cached = _seed_versioned(registry, "sess_X", spec_version=1)

        version_query = AsyncMock(return_value=99)
        with patch(
            "aios.sandbox.registry.queries.unscoped_get_session_spec_version", version_query
        ):
            result = await registry.get_or_provision("sess_X")

        assert result is cached
        version_query.assert_not_awaited()
        assert not any(c[0] == "create" for c in backend.calls)

    async def test_spec_version_probe_failure_does_not_recycle(self) -> None:
        """A transient version-read error must not churn a healthy sandbox."""
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        cached = _seed_versioned(registry, "sess_X", spec_version=1)

        with patch(
            "aios.sandbox.registry.queries.unscoped_get_session_spec_version",
            AsyncMock(side_effect=RuntimeError("db hiccup")),
        ):
            result = await registry.get_or_provision("sess_X", pool=cast(Any, MagicMock()))

        assert result is cached, "a failed probe must return the live cached handle"
        assert not any(c[0] == "create" for c in backend.calls)

    async def test_handle_carries_spec_version_from_spec(self) -> None:
        """Cold provision stamps the plan's spec_version onto the cached handle."""
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        plan = _provisioning_plan("sess_X")
        # Rebuild the spec with a non-default spec_version to prove the
        # backend copies it through to the handle.
        from dataclasses import replace

        plan = ProvisioningPlan(
            spec=replace(plan.spec, spec_version=7),
            env_config=plan.env_config,
            memory_echoes=plan.memory_echoes,
            github_echoes=plan.github_echoes,
            git_proxy=plan.git_proxy,
            env_var_credentials=(),
        )

        with (
            patch(
                "aios.sandbox.registry.build_spec_from_session",
                AsyncMock(return_value=plan),
            ),
            patch("aios.sandbox.registry.install_egress_ca", AsyncMock()),
            patch("aios.sandbox.registry.install_packages", AsyncMock()),
            patch("aios.sandbox.registry.apply_network_lockdown", AsyncMock()),
        ):
            await registry.get_or_provision("sess_X")

        handle = registry.peek("sess_X")
        assert handle is not None
        assert handle.spec_version == 7


class TestSecretProxyLifecycle:
    """The per-session ``SecretEgressProxy`` is owned by the registry, not the
    handle (mirroring ``GitProxy``): stopped on release, mount-drift release,
    evict, and stop_all, and stored at provision time (#877).

    LIFECYCLE-ONLY and inert until #878 wires egress routing — these tests
    never drive a secret swap, only the start/store/stop bookkeeping.
    """

    async def test_release_stops_secret_proxy(self) -> None:
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        _seed(registry, "sess_X")
        proxy = FakeSecretProxy()
        registry._secret_proxies["sess_X"] = cast(Any, proxy)

        await registry.release("sess_X")

        proxy.stop.assert_awaited_once()
        assert "sess_X" not in registry._secret_proxies

    async def test_release_if_mounts_changed_stops_secret_proxy(self) -> None:
        """A diverged echo set detaches the secret proxy at once and stops it."""
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        snapshot = frozenset([("memstore", "memstore_a", "a", "read_write")])
        _seed(registry, "sess_X", snapshot)
        proxy = FakeSecretProxy()
        registry._secret_proxies["sess_X"] = cast(Any, proxy)

        # Detach all memory stores → snapshot diverges → recycle fires.
        registry.release_if_mounts_changed("sess_X", [], [], [])
        assert "sess_X" not in registry._secret_proxies
        await _drain_mount_salvages(registry)

        proxy.stop.assert_awaited_once()

    async def test_evict_stops_secret_proxy(self) -> None:
        """``evict`` stops the secret proxy in the background (reusing the
        evict task-keepalive set); await the tracked task to observe it."""
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        registry._handles["sess_X"] = make_handle(session_id="sess_X")
        registry._last_used["sess_X"] = 0.0
        proxy = FakeSecretProxy()
        registry._secret_proxies["sess_X"] = cast(Any, proxy)

        registry.evict("sess_X")
        assert "sess_X" not in registry._secret_proxies
        # The stop is fire-and-forget — drain the tracked tasks.
        for _ in range(3):
            await asyncio.sleep(0)
        proxy.stop.assert_awaited_once()

    async def test_stop_all_stops_all_secret_proxies(self) -> None:
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        _seed(registry, "sess_X")
        _seed(registry, "sess_Y")
        proxy_x = FakeSecretProxy()
        proxy_y = FakeSecretProxy()
        registry._secret_proxies["sess_X"] = cast(Any, proxy_x)
        registry._secret_proxies["sess_Y"] = cast(Any, proxy_y)

        await registry.stop_all()

        proxy_x.stop.assert_awaited_once()
        proxy_y.stop.assert_awaited_once()
        assert registry._secret_proxies == {}

    async def test_provision_stores_secret_proxy(self) -> None:
        """A cold provision whose plan carries a non-None ``secret_proxy``
        stores it on ``registry._secret_proxies`` (mirrors
        ``test_handle_carries_spec_version_from_spec``)."""
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        proxy = FakeSecretProxy()
        plan = _provisioning_plan("sess_X")
        plan = ProvisioningPlan(
            spec=plan.spec,
            env_config=plan.env_config,
            memory_echoes=plan.memory_echoes,
            github_echoes=plan.github_echoes,
            git_proxy=plan.git_proxy,
            env_var_credentials=(),
            secret_proxy=cast(Any, proxy),
        )

        with (
            patch(
                "aios.sandbox.registry.build_spec_from_session",
                AsyncMock(return_value=plan),
            ),
            patch("aios.sandbox.registry.install_egress_ca", AsyncMock()),
            patch("aios.sandbox.registry.install_packages", AsyncMock()),
            patch("aios.sandbox.registry.apply_network_lockdown", AsyncMock()),
        ):
            await registry.get_or_provision("sess_X")

        assert registry._secret_proxies["sess_X"] is cast(Any, proxy)

    async def test_provision_failure_after_build_spec_stops_both_proxies(self) -> None:
        """A raise from ``_resolve_snapshot`` — after ``build_spec_from_session``
        has started the proxies and registered the broker secret, but before the
        sandbox exists — must stop BOTH proxies exactly once, unregister the
        broker, and leave neither proxy in the registry dicts. Without the
        cleanup span covering resolution, the proxies leak (their ports + the
        broker secret outlive the worker) (#877)."""
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        git_proxy = FakeSecretProxy()
        secret_proxy = FakeSecretProxy()
        plan = _provisioning_plan("sess_X")
        plan = ProvisioningPlan(
            spec=plan.spec,
            env_config=plan.env_config,
            memory_echoes=plan.memory_echoes,
            github_echoes=plan.github_echoes,
            git_proxy=cast(Any, git_proxy),
            env_var_credentials=(),
            secret_proxy=cast(Any, secret_proxy),
        )
        broker = MagicMock()

        with (
            patch(
                "aios.sandbox.registry.build_spec_from_session",
                AsyncMock(return_value=plan),
            ),
            patch.object(
                registry,
                "_resolve_snapshot",
                AsyncMock(side_effect=RuntimeError("store probe indeterminate")),
            ),
            patch("aios.harness.runtime.require_tool_broker", return_value=broker),
            pytest.raises(RuntimeError, match="store probe indeterminate"),
        ):
            await registry.get_or_provision("sess_X")

        git_proxy.stop.assert_awaited_once()
        secret_proxy.stop.assert_awaited_once()
        broker.unregister_session.assert_called_once_with("sess_X")
        assert "sess_X" not in registry._git_proxies
        assert "sess_X" not in registry._secret_proxies
        # No sandbox was ever created — teardown must not destroy a phantom.
        assert [c for c in backend.calls if c[0] in ("create", "destroy")] == []


class TestEnvVarCredentialDrift:
    """The step-time half of constraint A: an env-var credential rotation
    (bumped ``updated_at``), add, or remove diverges the mount snapshot and
    recycles the cached sandbox; an identical echo set does not (#877)."""

    _TS_V1 = datetime(2026, 6, 10, tzinfo=UTC)
    _TS_V2 = datetime(2026, 6, 11, tzinfo=UTC)

    @pytest.mark.parametrize(
        "current_echoes,description,expect_release",
        [
            ([_env_echo("vcr_01", _TS_V2)], "rotated (updated_at bumped)", True),
            (
                [_env_echo("vcr_01", _TS_V1), _env_echo("vcr_02", _TS_V1)],
                "added a cred",
                True,
            ),
            ([], "removed the cred", True),
            ([_env_echo("vcr_01", _TS_V1)], "identical", False),
        ],
    )
    async def test_env_var_drift(
        self,
        current_echoes: list[EnvVarCredentialEcho],
        description: str,
        expect_release: bool,
    ) -> None:
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        snapshot = frozenset([(VAULT_CREDENTIAL, "vcr_01", self._TS_V1.isoformat())])
        handle = _seed_listed(registry, backend, "sess_X", snapshot)

        registry.release_if_mounts_changed("sess_X", [], [], current_echoes)
        await _drain_mount_salvages(registry)

        removed = _removed(backend)
        if expect_release:
            assert removed == [handle.sandbox_id], f"{description!r} should recycle the sandbox"
            assert registry.peek("sess_X") is None
        else:
            assert removed == [], f"{description!r} must not recycle the sandbox"
            assert registry.peek("sess_X") is not None


class TestRunSandboxLifecycle:
    """Dedicated unit assertions for the workflow-run (#988) sandbox lifecycle:
    warm-hit container reuse, ``release_run``, and the ``_release_owner`` owner-kind
    routing — paths exercised by integration tests but not previously pinned by
    dedicated unit assertions (issue #995, "test coverage breadth").
    """

    @staticmethod
    def _run_provision_patches(plan: ProvisioningPlan) -> ExitStack:
        """Patch the run cold-path's external collaborators so ``_provision_run``
        runs against the in-memory backend only. The Unrestricted, no-credential
        plan makes ``_apply_egress_rules`` a no-op, so no lockdown sidecar fires."""
        stack = ExitStack()
        for cm in (
            patch("aios.sandbox.registry.build_spec_from_run", AsyncMock(return_value=plan)),
            patch("aios.sandbox.registry.install_egress_ca", AsyncMock()),
            patch("aios.sandbox.registry.install_packages", AsyncMock()),
        ):
            stack.enter_context(cm)
        return stack

    async def test_warm_hit_reuses_container_create_count_stays_one(self) -> None:
        """Two ``get_or_provision_run`` calls in one run provision the container
        ONCE: the second is a warm hit (liveness probe only, no re-create). This
        pins the #988 e2e warm-hit-reuse strategy item — ``create_count == 1``
        across two ``sandbox()`` calls in one run."""
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        plan = _provisioning_plan("wfr_X")  # Unrestricted, no creds → no egress wiring

        with self._run_provision_patches(plan):
            h1 = await registry.get_or_provision_run("wfr_X")
            h2 = await registry.get_or_provision_run("wfr_X")

        assert h1 is h2  # same cached handle
        creates = [c for c in backend.calls if c[0] == "create"]
        assert len(creates) == 1, "warm hit must NOT re-create the container"
        # The warm call took the liveness-probe path, not a second provision.
        assert any(c[0] == "is_alive" for c in backend.calls)

    async def test_warm_hit_after_dead_container_reprovisions(self) -> None:
        """If the cached container died between calls, the warm probe fails and the
        run cold-reprovisions (a fresh ``create``) — the run sandbox is snapshot-free
        so the dead handle is dropped without salvage."""
        backend = FakeBackend(next_handle_id="run_sandbox_1")
        registry = SandboxRegistry(backend=backend)
        plan = _provisioning_plan("wfr_X")

        with self._run_provision_patches(plan):
            await registry.get_or_provision_run("wfr_X")
            # Mark the cached container dead so the next warm probe fails.
            backend.dead_sandbox_ids.add("run_sandbox_1")
            backend.next_handle_id = "run_sandbox_2"
            h2 = await registry.get_or_provision_run("wfr_X")

        assert h2.sandbox_id == "run_sandbox_2"
        creates = [c for c in backend.calls if c[0] == "create"]
        assert len(creates) == 2  # cold start + reprovision after death
        # The dead container was destroyed (no snapshot — run sandboxes are scratch).
        assert any(c[0] == "destroy" for c in backend.calls)
        assert not any(c[0] == "snapshot" for c in backend.calls)

    async def test_release_run_destroys_cached_container_no_snapshot(self) -> None:
        """``release_run`` is a bare destroy + cache eviction — no snapshot/pointer
        machinery (a run sandbox has no durable rootfs)."""
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        plan = _provisioning_plan("wfr_X")

        with self._run_provision_patches(plan):
            handle = await registry.get_or_provision_run("wfr_X")

        await registry.release_run("wfr_X")

        destroys = [c for c in backend.calls if c[0] == "destroy"]
        assert len(destroys) == 1
        assert destroys[0][1]["sandbox_id"] == handle.sandbox_id
        assert not any(c[0] == "snapshot" for c in backend.calls)
        assert registry.peek("wfr_X") is None

    async def test_release_run_is_noop_when_not_cached(self) -> None:
        """``release_run`` for an unknown run never touches the backend."""
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)

        await registry.release_run("wfr_unknown")

        assert not any(c[0] == "destroy" for c in backend.calls)

    async def test_release_owner_routes_run_id_to_release_run(self) -> None:
        """A ``wfr_`` owner routes to ``release_run`` (the ephemeral-destroy path),
        NOT the session ``release`` path."""
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        registry.release_run = AsyncMock()  # type: ignore[method-assign]
        registry.release = AsyncMock()  # type: ignore[method-assign]

        await registry._release_owner("wfr_01TEST")

        registry.release_run.assert_awaited_once_with("wfr_01TEST")
        registry.release.assert_not_awaited()

    async def test_release_owner_routes_session_id_to_release(self) -> None:
        """A ``sess_`` owner falls through to the session ``release`` path."""
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        registry.release_run = AsyncMock()  # type: ignore[method-assign]
        registry.release = AsyncMock()  # type: ignore[method-assign]

        await registry._release_owner("sess_01TEST")

        registry.release.assert_awaited_once_with("sess_01TEST")
        registry.release_run.assert_not_awaited()


class TestBrowserSandboxLifecycle:
    """The account browser container ("the computer", jarbot#106): the third
    registry owner kind, keyed on the ``acc_`` account id itself. Mirrors
    :class:`TestRunSandboxLifecycle` — warm-hit reuse, dead-handle recycle,
    bare-destroy release — plus the exhaustive owner routing that replaces the
    old fall-through-to-session default.
    """

    @staticmethod
    def _browser_spec_patch() -> Any:
        spec = SandboxSpec(
            session_id="acc_X",
            instance_id="test-instance",
            workspace=Mount(host_path=Path("/tmp/plane"), sandbox_path="/workspace"),
            extra_mounts=(),
            environment={},
            labels={},
            network_policy=None,
            host_gateway_alias=None,
            image="browser-image:test",
            network_name="aios-browser",
        )
        return patch("aios.sandbox.registry.build_spec_from_browser", return_value=spec)

    async def test_warm_hit_reuses_container_create_count_stays_one(self) -> None:
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)

        with self._browser_spec_patch():
            h1 = await registry.get_or_provision_browser("acc_X")
            h2 = await registry.get_or_provision_browser("acc_X")

        assert h1 is h2
        creates = [c for c in backend.calls if c[0] == "create"]
        assert len(creates) == 1, "warm hit must NOT re-create the container"

    async def test_dead_container_reprovisions_without_snapshot(self) -> None:
        backend = FakeBackend(next_handle_id="browser_1")
        registry = SandboxRegistry(backend=backend)

        with self._browser_spec_patch():
            await registry.get_or_provision_browser("acc_X")
            backend.dead_sandbox_ids.add("browser_1")
            backend.next_handle_id = "browser_2"
            h2 = await registry.get_or_provision_browser("acc_X")

        assert h2.sandbox_id == "browser_2"
        assert len([c for c in backend.calls if c[0] == "create"]) == 2
        assert any(c[0] == "destroy" for c in backend.calls)
        assert not any(c[0] == "snapshot" for c in backend.calls)

    async def test_release_browser_bare_destroys_no_snapshot(self) -> None:
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)

        with self._browser_spec_patch():
            handle = await registry.get_or_provision_browser("acc_X")

        await registry.release_browser("acc_X")

        destroys = [c for c in backend.calls if c[0] == "destroy"]
        assert len(destroys) == 1
        assert destroys[0][1]["sandbox_id"] == handle.sandbox_id
        assert not any(c[0] == "snapshot" for c in backend.calls)
        assert registry.peek("acc_X") is None

    async def test_release_browser_is_noop_when_not_cached(self) -> None:
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)

        await registry.release_browser("acc_unknown")

        assert not any(c[0] == "destroy" for c in backend.calls)

    async def test_unconfigured_image_raises_before_any_docker_call(self) -> None:
        """No browser image configured (the pre-Phase-2 deployment default) →
        the typed error propagates out of the provision path and the backend is
        never touched."""
        from aios.sandbox.spec import BrowserImageUnconfiguredError

        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)

        with (
            patch(
                "aios.sandbox.registry.build_spec_from_browser",
                side_effect=BrowserImageUnconfiguredError("no browser image is configured"),
            ),
            pytest.raises(BrowserImageUnconfiguredError),
        ):
            await registry.get_or_provision_browser("acc_X")

        assert not any(c[0] == "create" for c in backend.calls)

    async def test_touch_browser_bumps_only_cached_owners(self) -> None:
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)

        registry.touch_browser("acc_missing")
        assert "acc_missing" not in registry._last_used

        with self._browser_spec_patch():
            await registry.get_or_provision_browser("acc_X")
        before = registry._last_used["acc_X"]
        registry.touch_browser("acc_X")
        assert registry._last_used["acc_X"] >= before

    async def test_release_owner_routes_account_id_to_release_browser(self) -> None:
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        registry.release_run = AsyncMock()  # type: ignore[method-assign]
        registry.release = AsyncMock()  # type: ignore[method-assign]
        registry.release_browser = AsyncMock()  # type: ignore[method-assign]

        await registry._release_owner("acc_01TEST")

        registry.release_browser.assert_awaited_once_with("acc_01TEST")
        registry.release.assert_not_awaited()
        registry.release_run.assert_not_awaited()

    async def test_release_owner_raises_on_unknown_prefix(self) -> None:
        """The fall-through-to-session default is dead: an unknown owner kind
        fails hard rather than publishing a bogus snapshot pointer through the
        session arm (jarbot#106 §4.3)."""
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        registry.release = AsyncMock()  # type: ignore[method-assign]

        with pytest.raises(ValueError, match="not a sandbox owner id"):
            await registry._release_owner("vlt_01TEST")

        registry.release.assert_not_awaited()


class TestSalvageBreaker:
    """The salvage circuit breaker (flatten-brick fix): consecutive salvage
    failures of one corpse suppress further retries, and the transition to
    open fires a ONE-SHOT channel-less operator wake — persisted alarmed only
    after the wake write lands, so a lost wake is retried, not dropped.
    """

    def _corpse_ref(
        self, session_id: str, sandbox_id: str = "corpse0123456789"
    ) -> ManagedSandboxRef:
        return ManagedSandboxRef(sandbox_id=sandbox_id, session_id=session_id, running=False)

    def _snapshot_count(self, backend: FakeBackend) -> int:
        return sum(1 for verb, _ in backend.calls if verb == "snapshot")

    async def test_breaker_opens_after_threshold_and_alerts_once(self) -> None:
        backend = FakeBackend()
        session_id = "sess_brk"
        ref = self._corpse_ref(session_id)
        backend.managed = [ref]
        backend.snapshot_raises = True
        registry = SandboxRegistry(backend=backend)
        alert = AsyncMock()
        registry._alert_operator = alert  # type: ignore[method-assign]
        threshold = get_settings().sandbox_salvage_breaker_threshold

        # Sub-threshold failures keep retrying the salvage (a snapshot attempt
        # each) and never alert.
        for _ in range(threshold - 1):
            with pytest.raises(SandboxBackendError, match="failed"):
                await registry._salvage_session_corpses(session_id)
        assert alert.await_count == 0
        assert self._snapshot_count(backend) == threshold - 1

        # The threshold-th failure opens the breaker and fires the one-shot.
        with pytest.raises(SandboxBackendError, match="failed"):
            await registry._salvage_session_corpses(session_id)
        assert alert.await_count == 1
        assert self._snapshot_count(backend) == threshold

        # Once open, provisioning is suppressed: NO further snapshot attempt
        # and NO re-alert.
        with pytest.raises(SandboxBackendError, match="breaker open"):
            await registry._salvage_session_corpses(session_id)
        assert alert.await_count == 1
        assert self._snapshot_count(backend) == threshold  # unchanged

    async def test_repeated_same_cause_escalates_without_half_open_retry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        backend = FakeBackend()
        session_id = "sess_deterministic"
        ref = self._corpse_ref(session_id)
        backend.managed = [ref]
        backend.snapshot_raises = True
        registry = SandboxRegistry(backend=backend)
        alert = AsyncMock()
        registry._alert_operator = alert  # type: ignore[method-assign]
        threshold = get_settings().sandbox_salvage_breaker_threshold
        now = 1000.0
        monkeypatch.setattr("aios.sandbox.registry.time.monotonic", lambda: now)

        for _ in range(threshold):
            with pytest.raises(SandboxBackendError):
                await registry._salvage_session_corpses(session_id)

        now += 300.0
        with pytest.raises(SandboxBackendError, match="deterministic salvage failure") as excinfo:
            await registry._salvage_session_corpses(session_id)

        assert self._snapshot_count(backend) == threshold
        assert "fake snapshot failure" in str(excinfo.value)
        call = alert.await_args
        assert call is not None
        content = call.args[1]
        assert "fake snapshot failure" in content
        # The surfaced recovery action must EXIST in this build. The route is
        # only named when it is actually registered on the sessions router;
        # otherwise the always-true corpse-removal fallback is surfaced.
        from aios.sandbox import registry as registry_mod

        if registry_mod._recycle_route_registered():
            assert f"POST /v1/sessions/{session_id}/sandbox/recycle" in content
        else:
            assert "/sandbox/recycle" not in content
            assert "docker rm -f" in content

    async def test_escalation_never_advertises_an_unregistered_route(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The escalated state must never name an endpoint this build does not
        serve: a 404'ing instruction is worse than a vague one because it looks
        actionable (the exact failure mode the review blocked on).

        Both branches are asserted against the router's OWN route table, so the
        hint tracks reality whether or not the self-recycle route (#2031) has
        landed in this revision.
        """
        from aios.api.routers.sessions import router as sessions_router
        from aios.sandbox import registry as registry_mod

        served = {getattr(route, "path", "") for route in sessions_router.routes}

        monkeypatch.setattr(registry_mod, "_recycle_route_available", None)
        registered = registry_mod._recycle_route_registered()
        assert registered == any(path.endswith("/sandbox/recycle") for path in served)

        hint = registry_mod._salvage_recovery_hint("sess_x")
        if registered:
            assert "POST /v1/sessions/sess_x/sandbox/recycle" in hint
            assert "discard_unsalvaged" in hint  # the route's required ack
        else:
            # No endpoint may be named when the route is not served.
            assert "/v1/sessions/" not in hint
            assert "POST " not in hint
            assert "docker rm -f" in hint

        # Force the not-available branch: no endpoint may be named at all.
        monkeypatch.setattr(registry_mod, "_recycle_route_available", False)
        fallback = registry_mod._salvage_recovery_hint("sess_x")
        assert "/v1/sessions/" not in fallback
        assert "docker rm -f" in fallback

    async def test_advertised_recovery_clears_breaker_and_allows_provisioning(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The advertised recovery must actually work: once the corpse is gone
        (what every branch of the hint achieves — the route force-removes it,
        the fallback tells you to), the breaker clears and salvage stops
        raising, so provisioning is permitted again.
        """
        backend = FakeBackend()
        session_id = "sess_recovered"
        ref = self._corpse_ref(session_id)
        backend.managed = [ref]
        backend.snapshot_raises = True
        registry = SandboxRegistry(backend=backend)
        registry._alert_operator = AsyncMock()  # type: ignore[method-assign]
        threshold = get_settings().sandbox_salvage_breaker_threshold
        now = 1000.0
        monkeypatch.setattr("aios.sandbox.registry.time.monotonic", lambda: now)

        for _ in range(threshold):
            with pytest.raises(SandboxBackendError):
                await registry._salvage_session_corpses(session_id)
        # Escalated: fail-closed, and no further snapshot attempts.
        with pytest.raises(SandboxBackendError, match="deterministic salvage failure"):
            await registry._salvage_session_corpses(session_id)
        assert self._snapshot_count(backend) == threshold

        # Perform the advertised recovery: the corpse is discarded.
        backend.managed = []

        # Salvage now succeeds (nothing to salvage) and every scrap of breaker
        # state for that corpse is gone — a fresh sandbox can be provisioned.
        await registry._salvage_session_corpses(session_id)
        assert ref.sandbox_id not in registry._salvage_failures
        assert ref.sandbox_id not in registry._salvage_failure_causes
        assert ref.sandbox_id not in registry._last_snapshot_failure
        assert ref.sandbox_id not in registry._salvage_breaker_opened_at
        assert self._snapshot_count(backend) == threshold  # no extra attempt

    async def test_breaker_half_open_recovers_after_cooldown_when_causes_differ(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        backend = FakeBackend()
        session_id = "sess_half_open"
        ref = self._corpse_ref(session_id)
        backend.managed = [ref]
        backend.snapshot_raises = True
        registry = SandboxRegistry(backend=backend)
        registry._alert_operator = AsyncMock()  # type: ignore[method-assign]
        threshold = get_settings().sandbox_salvage_breaker_threshold
        now = 1000.0
        monkeypatch.setattr("aios.sandbox.registry.time.monotonic", lambda: now)

        for _ in range(threshold):
            with pytest.raises(SandboxBackendError):
                await registry._salvage_session_corpses(session_id)
        # Model distinct transient causes: no single cause reached threshold.
        registry._salvage_failure_causes[ref.sandbox_id] = ("latest transient", 1)
        with pytest.raises(SandboxBackendError, match="breaker open"):
            await registry._salvage_session_corpses(session_id)

        now += 300.0
        backend.snapshot_raises = False
        await registry._salvage_session_corpses(session_id)
        assert ref.sandbox_id not in registry._salvage_failures
        assert ("force_remove", {"sandbox_id": ref.sandbox_id}) in backend.calls

    async def test_breaker_alert_retries_when_wake_write_fails(self) -> None:
        """A failed wake write must leave the one-shot un-alarmed so the next
        provision retries it — the ``alarmed``-after-success ordering."""
        backend = FakeBackend()
        session_id = "sess_retry"
        backend.managed = [self._corpse_ref(session_id)]
        backend.snapshot_raises = True
        registry = SandboxRegistry(backend=backend)
        threshold = get_settings().sandbox_salvage_breaker_threshold

        attempts: list[str] = []

        async def _flaky_alert(session_id: str, content: str, *, cause: str) -> None:
            attempts.append(cause)
            if len(attempts) == 1:
                raise RuntimeError("wake write failed")

        registry._alert_operator = _flaky_alert  # type: ignore[method-assign]

        # Drive to the transition; the alert is attempted once and fails.
        for _ in range(threshold):
            with pytest.raises(SandboxBackendError):
                await registry._salvage_session_corpses(session_id)
        assert len(attempts) == 1

        # Breaker now open: the suppressed pass retries the lost wake, which
        # lands this time.
        with pytest.raises(SandboxBackendError, match="breaker open"):
            await registry._salvage_session_corpses(session_id)
        assert len(attempts) == 2

        # Alarmed now persisted → no further re-fire.
        with pytest.raises(SandboxBackendError, match="breaker open"):
            await registry._salvage_session_corpses(session_id)
        assert len(attempts) == 2

    async def test_successful_salvage_resets_failure_counter(self) -> None:
        backend = FakeBackend()
        session_id = "sess_reset"
        ref = self._corpse_ref(session_id)
        backend.managed = [ref]
        backend.snapshot_raises = True
        registry = SandboxRegistry(backend=backend)
        registry._alert_operator = AsyncMock()  # type: ignore[method-assign]

        with pytest.raises(SandboxBackendError):
            await registry._salvage_session_corpses(session_id)
        # value = (owning_session_id, failures, alarmed)
        assert registry._salvage_failures[ref.sandbox_id] == (session_id, 1, False)

        # A subsequent SUCCESSFUL salvage clears the counter and removes the corpse.
        backend.snapshot_raises = False
        await registry._salvage_session_corpses(session_id)
        assert ref.sandbox_id not in registry._salvage_failures
        assert ("force_remove", {"sandbox_id": ref.sandbox_id}) in backend.calls

    async def test_counter_cleared_when_corpse_disappears(self) -> None:
        backend = FakeBackend()
        session_id = "sess_gone"
        ref = self._corpse_ref(session_id)
        backend.managed = [ref]
        backend.snapshot_raises = True
        registry = SandboxRegistry(backend=backend)
        registry._alert_operator = AsyncMock()  # type: ignore[method-assign]

        with pytest.raises(SandboxBackendError):
            await registry._salvage_session_corpses(session_id)
        assert ref.sandbox_id in registry._salvage_failures

        # Corpse removed out of band → the stale counter is GC'd on the next pass.
        backend.managed = []
        await registry._salvage_session_corpses(session_id)
        assert ref.sandbox_id not in registry._salvage_failures

    async def test_disk_deferral_counts_toward_breaker(self) -> None:
        """A flatten deferred for insufficient disk surfaces as a snapshot
        ``SandboxBackendError`` → ``removable=False`` → increments the breaker
        exactly like any other salvage failure (no silent bypass)."""

        class _DiskDeferBackend(FakeBackend):
            async def snapshot(
                self,
                sandbox_id: str,
                tag: str,
                *,
                empty_floor_bytes: int,
                flatten_if_unique_bytes_over: int | None,
            ) -> Any:
                self.calls.append(("snapshot", {"sandbox_id": sandbox_id, "tag": tag}))
                raise SandboxBackendError("flatten deferred: 1000 free bytes, 999999999 required")

        backend = _DiskDeferBackend()
        session_id = "sess_disk"
        backend.managed = [self._corpse_ref(session_id)]
        registry = SandboxRegistry(backend=backend)
        alert = AsyncMock()
        registry._alert_operator = alert  # type: ignore[method-assign]
        threshold = get_settings().sandbox_salvage_breaker_threshold

        for _ in range(threshold):
            with pytest.raises(SandboxBackendError):
                await registry._salvage_session_corpses(session_id)
        assert alert.await_count == 1
        assert self._snapshot_count(backend) == threshold
        with pytest.raises(SandboxBackendError, match="breaker open"):
            await registry._salvage_session_corpses(session_id)

    async def test_alert_operator_uses_tell_existing_session(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The operator alert must go through the platform's channel-less
        ``Tell(ExistingSession)`` writer (user message + deferred wake), NOT
        a non-stimulus lifecycle event that only surfaces on some future wake."""
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)
        tell = AsyncMock()
        monkeypatch.setattr("aios.services.sessions.tell_existing_session", tell)
        monkeypatch.setattr(
            "aios.services.sessions.load_session_account_id",
            AsyncMock(return_value="acct_x"),
        )

        await registry._alert_operator(
            "sess_1", "salvage breaker OPEN", cause="sandbox.salvage_breaker_open"
        )

        tell.assert_awaited_once()
        call = tell.await_args
        assert call is not None
        assert call.args[1] == "sess_1"
        assert call.kwargs["content"] == "salvage breaker OPEN"
        assert call.kwargs["cause"] == "sandbox.salvage_breaker_open"
        assert call.kwargs["account_id"] == "acct_x"

    async def test_pass_for_one_session_does_not_reset_another_sessions_breaker(self) -> None:
        """A salvage pass for session A must NOT clear session B's open-breaker
        state. ``list_managed`` is session-filtered, so the stale-counter GC must
        be scoped to the CURRENT session's entries; otherwise A's pass GCs B's
        entry (B's corpse isn't in A's present set), B retries the expensive
        flatten and re-emits its 'one-shot' alert — the breaker is defeated in
        normal multi-session operation."""
        backend = FakeBackend()
        corpse_a = self._corpse_ref("sess_A", sandbox_id="corpseAAAAAAAAAA")
        corpse_b = self._corpse_ref("sess_B", sandbox_id="corpseBBBBBBBBBB")
        backend.managed = [corpse_a, corpse_b]
        backend.snapshot_raises = True
        registry = SandboxRegistry(backend=backend)
        registry._alert_operator = AsyncMock()  # type: ignore[method-assign]
        threshold = get_settings().sandbox_salvage_breaker_threshold

        # Drive session B's corpse to an OPEN breaker.
        for _ in range(threshold):
            with pytest.raises(SandboxBackendError):
                await registry._salvage_session_corpses("sess_B")
        assert registry._salvage_failures[corpse_b.sandbox_id] == ("sess_B", threshold, True)

        # A salvage pass for session A (its own corpse also fails) must leave
        # B's entry fully intact — this is the fail-before/pass-after.
        with pytest.raises(SandboxBackendError, match="failed"):
            await registry._salvage_session_corpses("sess_A")
        assert corpse_b.sandbox_id in registry._salvage_failures
        assert registry._salvage_failures[corpse_b.sandbox_id] == ("sess_B", threshold, True)

        # B's breaker is still OPEN: a fresh B pass is suppressed (no new
        # snapshot attempt, no re-alert) rather than retrying the flatten.
        snaps_before = self._snapshot_count(backend)
        with pytest.raises(SandboxBackendError, match="breaker open"):
            await registry._salvage_session_corpses("sess_B")
        assert self._snapshot_count(backend) == snaps_before


class TestBrowserEgressProvision:
    """``_provision_browser`` locks the browser's egress down to deny-internal
    after create, fails the provision (tearing the container down) if it doesn't
    land, and refuses a custom container runtime up front (its netns iptables
    path does not initialize under runsc)."""

    @staticmethod
    def _browser_spec(account_id: str) -> SandboxSpec:
        return SandboxSpec(
            session_id=account_id,
            instance_id="inst_TEST",
            workspace=Mount(host_path=Path("/tmp/plane"), sandbox_path="/workspace"),
            extra_mounts=(),
            environment={},
            labels={},
            network_policy=None,
            host_gateway_alias=None,
            image="aios-browser:test",
        )

    async def test_custom_runtime_rejected_before_create(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A custom runtime is refused up front — never created and left running
        # WITHOUT egress isolation (the sidecar iptables path fails under runsc).
        monkeypatch.setattr(get_settings(), "sandbox_browser_runtime", "runsc")
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)

        with pytest.raises(BrowserRuntimeUnsupportedError):
            await registry._provision_browser("acc_X")

        assert not any(c[0] == "create" for c in backend.calls)

    async def test_egress_applied_after_create(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(get_settings(), "sandbox_browser_runtime", None)
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)

        with patch(
            "aios.sandbox.registry.build_spec_from_browser",
            return_value=self._browser_spec("acc_X"),
        ):
            handle = await registry._provision_browser("acc_X")

        verbs = [c[0] for c in backend.calls]
        # create, then the apply + read-back-verify sidecars, in that order, and
        # NO teardown on the happy path.
        assert verbs == ["create", "run_netns_sidecar", "run_netns_sidecar"]
        assert handle.owner_id == "acc_X"

    async def test_egress_failure_destroys_and_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(get_settings(), "sandbox_browser_runtime", None)
        backend = FakeBackend()
        backend.sidecar_results = [
            CommandResult(
                exit_code=2,
                stdout="",
                stderr="iptables: not found",
                timed_out=False,
                truncated=False,
            )
        ]
        registry = SandboxRegistry(backend=backend)

        with (
            patch(
                "aios.sandbox.registry.build_spec_from_browser",
                return_value=self._browser_spec("acc_X"),
            ),
            pytest.raises(SandboxBackendError, match="egress failed"),
        ):
            await registry._provision_browser("acc_X")

        verbs = [c[0] for c in backend.calls]
        # create, the apply sidecar (which fails so verify never runs), then the
        # fail-closed teardown — in that exact order.
        assert verbs == ["create", "run_netns_sidecar", "destroy"]

    async def test_public_path_rejects_custom_runtime_without_caching(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Route through the PUBLIC entry point (get_or_provision_browser wraps
        # _provision_browser with capacity admission + handle caching): the
        # refusal must propagate unwrapped AND leave no cached handle, so a later
        # call reprovisions cleanly rather than serving/looping on a poisoned entry.
        monkeypatch.setattr(get_settings(), "sandbox_browser_runtime", "runsc")
        backend = FakeBackend()
        registry = SandboxRegistry(backend=backend)

        with pytest.raises(BrowserRuntimeUnsupportedError):
            await registry.get_or_provision_browser("acc_X")

        assert "acc_X" not in registry._handles
        assert not any(c[0] == "create" for c in backend.calls)

    async def test_public_path_egress_failure_leaves_no_cached_handle(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(get_settings(), "sandbox_browser_runtime", None)
        backend = FakeBackend()
        backend.sidecar_results = [
            CommandResult(
                exit_code=2,
                stdout="",
                stderr="iptables: not found",
                timed_out=False,
                truncated=False,
            )
        ]
        registry = SandboxRegistry(backend=backend)

        with (
            patch(
                "aios.sandbox.registry.build_spec_from_browser",
                return_value=self._browser_spec("acc_X"),
            ),
            pytest.raises(SandboxBackendError, match="egress failed"),
        ):
            await registry.get_or_provision_browser("acc_X")

        assert "acc_X" not in registry._handles
        assert [c[0] for c in backend.calls].count("destroy") == 1
