"""Pointer-discipline coverage for the registry's snapshot lifecycle (§5.1-§5.4).

Drives ``release`` / salvage-reconcile / reset against a ``FakeBackend`` with
the snapshot-pointer queries patched, so we can assert the ordering invariant
(pointer written after snapshot success and BEFORE rm; never on failure), the
first-commit crash heal, and the reset clear-plus-event — all without Docker.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest

from aios.harness import runtime
from aios.models.environments import UnrestrictedNetworking
from aios.sandbox.backends.base import SandboxHandle, SnapshotOutcome
from aios.sandbox.registry import SandboxRegistry
from tests.helpers.sandbox import FakeBackend, FakePool, make_handle


@pytest.fixture
def harness(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[SandboxRegistry, FakeBackend, list[Any]]]:
    """A registry over a FakeBackend with the pointer queries patched.

    ``timeline`` records pointer-set / pointer-clear / destroy / fs-event in the
    order they happen so the after-success-before-rm invariant is assertable.
    """
    backend = FakeBackend()
    registry = SandboxRegistry(backend=backend)
    timeline: list[Any] = []

    async def _set(
        _conn: Any, session_id: str, *, ref: str, host: str, snapshot_bytes: int
    ) -> None:
        timeline.append(("pointer_set", ref, snapshot_bytes))

    async def _clear(_conn: Any, session_id: str) -> None:
        timeline.append(("pointer_clear", session_id))

    async def _cas_clear(_conn: Any, session_id: str, *, expected_ref: str) -> bool:
        timeline.append(("pointer_clear", session_id))
        return True

    async def _cas_set(
        _conn: Any,
        session_id: str,
        *,
        observed_ref: str | None,
        observed_updated_at: object,
        ref: str,
        host: str,
        snapshot_bytes: int,
    ) -> bool:
        timeline.append(("pointer_set", ref, snapshot_bytes))
        return True

    monkeypatch.setattr("aios.sandbox.registry.queries.unscoped_set_session_snapshot", _set)
    monkeypatch.setattr("aios.sandbox.registry.queries.unscoped_clear_session_snapshot", _clear)
    monkeypatch.setattr(
        "aios.sandbox.registry.queries.unscoped_compare_and_clear_session_snapshot",
        _cas_clear,
    )
    monkeypatch.setattr(
        "aios.sandbox.registry.queries.unscoped_compare_and_set_session_snapshot",
        _cas_set,
    )
    monkeypatch.setattr(
        "aios.sandbox.registry.queries.unscoped_get_session_snapshot_bytes",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        "aios.services.sessions.load_session_account_id", AsyncMock(return_value="acct")
    )

    async def _append(
        pool: Any, session_id: str, kind: str, data: dict[str, Any], **k: Any
    ) -> None:
        timeline.append(("fs_event", data.get("event"), data.get("reason")))

    monkeypatch.setattr("aios.services.sessions.append_event", _append)

    # Record destroy in the same timeline so ordering vs the pointer is visible.
    orig_destroy = backend.destroy

    async def _destroy(handle: Any) -> None:
        timeline.append(("destroy", handle.sandbox_id))
        await orig_destroy(handle)

    backend.destroy = _destroy  # type: ignore[method-assign]

    prev_pool = runtime.pool
    runtime.pool = cast(Any, FakePool())
    try:
        yield registry, backend, timeline
    finally:
        runtime.pool = prev_pool


@pytest.mark.asyncio
async def test_release_writes_pointer_before_rm(
    harness: tuple[SandboxRegistry, FakeBackend, list[Any]],
) -> None:
    registry, _backend, timeline = harness
    registry._handles["sess_x"] = make_handle(session_id="sess_x")
    registry._last_used["sess_x"] = 0.0

    await registry.release("sess_x")

    kinds = [t[0] for t in timeline]
    assert "pointer_set" in kinds, "release must write the snapshot pointer"
    assert "destroy" in kinds, "release must remove the container after snapshotting"
    assert kinds.index("pointer_set") < kinds.index("destroy"), (
        "the pointer must be written AFTER snapshot success and BEFORE rm"
    )


@pytest.mark.asyncio
async def test_snapshot_failure_retains_corpse_no_pointer(
    harness: tuple[SandboxRegistry, FakeBackend, list[Any]],
) -> None:
    registry, backend, timeline = harness
    backend.snapshot_raises = True
    registry._handles["sess_x"] = make_handle(session_id="sess_x")
    registry._last_used["sess_x"] = 0.0

    await registry.release("sess_x")

    kinds = [t[0] for t in timeline]
    assert "pointer_set" not in kinds, "a failed snapshot must not write a pointer"
    assert "destroy" not in kinds, "a failed snapshot must retain the corpse (no rm)"


@pytest.mark.asyncio
async def test_pointer_write_failure_treated_as_snapshot_failure(
    harness: tuple[SandboxRegistry, FakeBackend, list[Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry, _backend, timeline = harness

    async def _boom(*a: Any, **k: Any) -> None:
        raise RuntimeError("db down")

    monkeypatch.setattr("aios.sandbox.registry.queries.unscoped_set_session_snapshot", _boom)
    registry._handles["sess_x"] = make_handle(session_id="sess_x")
    registry._last_used["sess_x"] = 0.0

    await registry.release("sess_x")

    # A failed pointer write is treated identically to a failed snapshot verb:
    # corpse retained, no rm.
    assert ("destroy", "abc123def456abc123def456") not in timeline


@pytest.mark.asyncio
async def test_salvage_preamble_heals_null_pointer(
    harness: tuple[SandboxRegistry, FakeBackend, list[Any]],
) -> None:
    """First-commit crash heal (§5.3): the canonical tag exists locally but the
    pointer is NULL → the preamble reconcile sets it before resolution runs."""
    registry, backend, timeline = harness
    from aios.config import get_settings
    from aios.sandbox.spec import snapshot_tag

    tag = snapshot_tag(get_settings().instance_id, "sess_x")
    backend.image_labels_by_ref[tag] = {}  # tag exists locally
    backend.image_sizes_by_ref[tag] = 500_000  # ``.Size``, which is compressed
    backend.image_chain_bytes_by_ref[tag] = 1_100_000

    await registry._reconcile_pointer_from_local("sess_x")

    # Sized the way a save sizes it, by what its layers occupy.
    assert [t for t in timeline if t[0] == "pointer_set"] == [("pointer_set", tag, 1_100_000)]


@pytest.mark.asyncio
async def test_a_pointer_that_already_matches_is_left_alone(
    harness: tuple[SandboxRegistry, FakeBackend, list[Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every provision runs the heal, just after the save that recorded the size.
    Rewriting it recorded the compressed size, about half, for as long as the sandbox
    ran, so each save of one over its limit looked like the first to cross it."""
    registry, backend, timeline = harness
    from aios.config import get_settings
    from aios.sandbox.spec import snapshot_tag

    tag = snapshot_tag(get_settings().instance_id, "sess_x")
    backend.image_labels_by_ref[tag] = {}
    backend.image_sizes_by_ref[tag] = 500_000
    monkeypatch.setattr(
        "aios.sandbox.registry.queries.unscoped_get_session_snapshot_pointer",
        AsyncMock(return_value=(tag, None)),
    )

    await registry._reconcile_pointer_from_local("sess_x")

    assert timeline == []


@pytest.mark.asyncio
async def test_reset_clears_pointer_and_events(
    harness: tuple[SandboxRegistry, FakeBackend, list[Any]],
) -> None:
    registry, _backend, timeline = harness

    await registry._reset_snapshot("sess_x", reason="snapshot_missing")

    assert ("pointer_clear", "sess_x") in timeline
    assert ("fs_event", "sandbox_fs_reset", "snapshot_missing") in timeline


@pytest.mark.asyncio
async def test_resolve_base_drift_removes_and_resets(
    harness: tuple[SandboxRegistry, FakeBackend, list[Any]],
) -> None:
    """Base-image drift (§5.3): the snapshot's recorded base != the current env
    image → discard (store.remove + pointer clear + event), cold start."""
    registry, backend, timeline = harness
    from aios.sandbox.backends.base import Mount, SandboxSpec

    ref = "aios-sbx-default-sess_x:latest"
    backend.image_labels_by_ref[ref] = {"aios.base_image": "OLD-IMAGE"}
    spec = SandboxSpec(
        session_id="sess_x",
        instance_id="default",
        workspace=Mount(host_path=cast(Any, "/tmp/w"), sandbox_path="/workspace"),
        extra_mounts=(),
        environment={},
        labels={},
        network_policy=UnrestrictedNetworking(),
        host_gateway_alias=None,
        image="NEW-IMAGE",  # differs from the snapshot's base_image
        snapshot_image=ref,
    )

    resolved = await registry._resolve_snapshot("sess_x", spec)

    assert resolved.snapshot_image is None, "drift must clear the resume source (cold start)"
    assert ref in backend.removed_image_refs, "the stale snapshot artifact must actually be removed"
    assert ("pointer_clear", "sess_x") in timeline
    assert ("fs_event", "sandbox_fs_reset", "environment_image_changed") in timeline


@pytest.mark.asyncio
async def test_resolve_mutable_base_update_removes_and_resets(
    harness: tuple[SandboxRegistry, FakeBackend, list[Any]],
) -> None:
    """An unchanged mutable ref whose resolved image ID advanced cold-starts."""
    registry, backend, timeline = harness
    from aios.sandbox.backends.base import (
        BASE_IMAGE_ID_LABEL_KEY,
        BASE_IMAGE_LABEL_KEY,
        Mount,
        SandboxSpec,
    )

    ref = "aios-sbx-default-sess_x:latest"
    base = "ghcr.io/eumemic/aios-sandbox:stable"
    backend.image_ids_by_ref[base] = "sha256:new"
    backend.image_labels_by_ref[ref] = {
        BASE_IMAGE_LABEL_KEY: base,
        BASE_IMAGE_ID_LABEL_KEY: "sha256:old",
    }
    spec = SandboxSpec(
        session_id="sess_x",
        instance_id="default",
        workspace=Mount(host_path=cast(Any, "/tmp/w"), sandbox_path="/workspace"),
        extra_mounts=(),
        environment={},
        labels={},
        network_policy=UnrestrictedNetworking(),
        host_gateway_alias=None,
        image=base,
        snapshot_image=ref,
    )

    resolved = await registry._resolve_snapshot("sess_x", spec)

    assert resolved.snapshot_image is None
    assert ref in backend.removed_image_refs
    assert ("fs_event", "sandbox_fs_reset", "base_image_updated") in timeline


@pytest.mark.asyncio
async def test_resolve_same_base_id_resumes(
    harness: tuple[SandboxRegistry, FakeBackend, list[Any]],
) -> None:
    """#390: the common post-#390 resume path -- a stamped snapshot whose base
    ref AND resolved content ID are unchanged -- must resume, never discard.

    Pins the negative side of the ``base_image_updated`` guard: a guard that
    discarded every stamped snapshot would delete every session's durable
    filesystem on every resume.
    """
    registry, backend, timeline = harness
    from aios.sandbox.backends.base import (
        BASE_IMAGE_ID_LABEL_KEY,
        BASE_IMAGE_LABEL_KEY,
        ENV_KEYS_LABEL_KEY,
        VAULT_PLACEHOLDER_KEYS_LABEL_KEY,
        Mount,
        SandboxSpec,
    )

    ref = "aios-sbx-default-sess_x:latest"
    base = "ghcr.io/eumemic/aios-sandbox:stable"
    backend.image_ids_by_ref[base] = "sha256:same"
    backend.image_labels_by_ref[ref] = {
        BASE_IMAGE_LABEL_KEY: base,
        BASE_IMAGE_ID_LABEL_KEY: "sha256:same",
        ENV_KEYS_LABEL_KEY: "",
        VAULT_PLACEHOLDER_KEYS_LABEL_KEY: "",
    }
    spec = SandboxSpec(
        session_id="sess_x",
        instance_id="default",
        workspace=Mount(host_path=cast(Any, "/tmp/w"), sandbox_path="/workspace"),
        extra_mounts=(),
        environment={},
        labels={},
        network_policy=UnrestrictedNetworking(),
        host_gateway_alias=None,
        image=base,
        snapshot_image=ref,
    )

    resolved = await registry._resolve_snapshot("sess_x", spec)

    assert resolved.snapshot_image == ref
    assert ref not in backend.removed_image_refs
    assert ("pointer_clear", "sess_x") not in timeline
    assert not any(item[0] == "fs_event" for item in timeline)


@pytest.mark.asyncio
async def test_resolve_legacy_snapshot_without_base_id_resumes(
    harness: tuple[SandboxRegistry, FakeBackend, list[Any]],
) -> None:
    """Snapshots created before the ID label shipped remain readable."""
    registry, backend, timeline = harness
    from aios.sandbox.backends.base import (
        BASE_IMAGE_LABEL_KEY,
        ENV_KEYS_LABEL_KEY,
        VAULT_PLACEHOLDER_KEYS_LABEL_KEY,
        Mount,
        SandboxSpec,
    )

    ref = "aios-sbx-default-sess_x:latest"
    base = "ghcr.io/eumemic/aios-sandbox:stable"
    backend.image_ids_by_ref[base] = "sha256:new"
    backend.image_labels_by_ref[ref] = {
        BASE_IMAGE_LABEL_KEY: base,
        ENV_KEYS_LABEL_KEY: "",
        VAULT_PLACEHOLDER_KEYS_LABEL_KEY: "",
    }
    spec = SandboxSpec(
        session_id="sess_x",
        instance_id="default",
        workspace=Mount(host_path=cast(Any, "/tmp/w"), sandbox_path="/workspace"),
        extra_mounts=(),
        environment={},
        labels={},
        network_policy=UnrestrictedNetworking(),
        host_gateway_alias=None,
        image=base,
        snapshot_image=ref,
    )

    resolved = await registry._resolve_snapshot("sess_x", spec)

    assert resolved.snapshot_image == ref
    assert ref not in backend.removed_image_refs
    assert not any(item[0] == "fs_event" for item in timeline)


@pytest.mark.asyncio
async def test_resolve_unresolvable_base_id_resumes(
    harness: tuple[SandboxRegistry, FakeBackend, list[Any]],
) -> None:
    """#390: a registry outage while resolving the base ID must not discard
    the durable filesystem or block resume — unknown is treated as no drift."""
    registry, backend, timeline = harness
    from aios.sandbox.backends.base import (
        BASE_IMAGE_ID_LABEL_KEY,
        BASE_IMAGE_LABEL_KEY,
        ENV_KEYS_LABEL_KEY,
        VAULT_PLACEHOLDER_KEYS_LABEL_KEY,
        Mount,
        SandboxBackendError,
        SandboxSpec,
    )

    ref = "aios-sbx-default-sess_x:latest"
    base = "ghcr.io/eumemic/aios-sandbox:stable"
    backend.image_labels_by_ref[ref] = {
        BASE_IMAGE_LABEL_KEY: base,
        BASE_IMAGE_ID_LABEL_KEY: "sha256:old",
        ENV_KEYS_LABEL_KEY: "",
        VAULT_PLACEHOLDER_KEYS_LABEL_KEY: "",
    }

    async def _boom(image: str) -> str:
        raise SandboxBackendError(f"docker pull failed for {image}: registry down")

    backend.image_id = _boom  # type: ignore[method-assign]
    spec = SandboxSpec(
        session_id="sess_x",
        instance_id="default",
        workspace=Mount(host_path=cast(Any, "/tmp/w"), sandbox_path="/workspace"),
        extra_mounts=(),
        environment={},
        labels={},
        network_policy=UnrestrictedNetworking(),
        host_gateway_alias=None,
        image=base,
        snapshot_image=ref,
    )

    resolved = await registry._resolve_snapshot("sess_x", spec)

    assert resolved.snapshot_image == ref
    assert ref not in backend.removed_image_refs
    assert not any(item[0] == "fs_event" for item in timeline)


@pytest.mark.asyncio
async def test_resolve_snapshot_missing_resets(
    harness: tuple[SandboxRegistry, FakeBackend, list[Any]],
) -> None:
    """Pointer set + store verified-not-found → snapshot_missing reset + cold start."""
    registry, _backend, timeline = harness
    from aios.sandbox.backends.base import Mount, SandboxSpec

    ref = "aios-sbx-default-sess_x:latest"  # not in image_labels_by_ref ⇒ absent
    spec = SandboxSpec(
        session_id="sess_x",
        instance_id="default",
        workspace=Mount(host_path=cast(Any, "/tmp/w"), sandbox_path="/workspace"),
        extra_mounts=(),
        environment={},
        labels={},
        network_policy=UnrestrictedNetworking(),
        host_gateway_alias=None,
        image="NEW-IMAGE",
        snapshot_image=ref,
    )

    resolved = await registry._resolve_snapshot("sess_x", spec)

    assert resolved.snapshot_image is None
    assert ("fs_event", "sandbox_fs_reset", "snapshot_missing") in timeline


def _over_budget_handle() -> SandboxHandle:
    """A handle whose snapshot will exceed its disk limit (drives the
    over-limit notice path: the FakeBackend outcome reports 2000 unique
    bytes against a 1000-byte budget)."""
    return SandboxHandle(
        owner_id="sess_x",
        sandbox_id="abc123def456abc123def456",
        workspace_path=Path("/tmp/w"),
        disk_limit_bytes=1_000,
    )


@pytest.mark.asyncio
async def test_over_limit_notice_read_failure_does_not_propagate(
    harness: tuple[SandboxRegistry, FakeBackend, list[Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The over-limit notice is best-effort. A DB failure reading the prior
    snapshot bytes (the edge-trigger probe) must NOT propagate: the snapshot
    verb and pointer write already succeeded, so the corpse must still be
    removed. Propagating skips ``backend.destroy`` and burns a harness retry,
    violating the docstring's no-propagate contract (§5.2)."""
    registry, backend, timeline = harness
    backend.next_snapshot_outcome = SnapshotOutcome(
        kind="flattened", image_id="img", unique_bytes=2_000, depth=1
    )

    async def _boom(*_a: Any, **_k: Any) -> int | None:
        raise RuntimeError("db down")

    monkeypatch.setattr("aios.sandbox.registry.queries.unscoped_get_session_snapshot_bytes", _boom)
    registry._handles["sess_x"] = _over_budget_handle()
    registry._last_used["sess_x"] = 0.0

    await registry.release("sess_x")  # must not raise

    kinds = [t[0] for t in timeline]
    assert "pointer_set" in kinds, "snapshot + pointer succeeded"
    assert "destroy" in kinds, "corpse must still be removed despite the notice read failure"


@pytest.mark.asyncio
async def test_over_limit_notice_append_failure_does_not_propagate(
    harness: tuple[SandboxRegistry, FakeBackend, list[Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The over-limit fs-event append is best-effort too: a DB failure
    emitting the model-visible notice must NOT propagate (same contract).
    Prior bytes default to None (harness) → crossing edge → append fires."""
    registry, backend, timeline = harness
    backend.next_snapshot_outcome = SnapshotOutcome(
        kind="flattened", image_id="img", unique_bytes=2_000, depth=1
    )

    async def _boom(*_a: Any, **_k: Any) -> None:
        raise RuntimeError("db down")

    monkeypatch.setattr("aios.services.sessions.append_event", _boom)
    registry._handles["sess_x"] = _over_budget_handle()
    registry._last_used["sess_x"] = 0.0

    await registry.release("sess_x")  # must not raise

    kinds = [t[0] for t in timeline]
    assert "pointer_set" in kinds, "snapshot + pointer succeeded"
    assert "destroy" in kinds, "corpse must still be removed despite the notice append failure"


@pytest.mark.asyncio
async def test_resolve_opaque_pre_331_snapshot_cold_starts(
    harness: tuple[SandboxRegistry, FakeBackend, list[Any]],
) -> None:
    """A snapshot recording NEITHER placeholder-keys NOR env-keys is opaque.

    Pre-#331 artifacts carry no ``aios.vault_placeholder_keys`` label, so the
    stale-key diff has nothing to diff against — and a pre-#331 snapshot is
    precisely the artifact that may have baked a placeholder for a
    since-archived credential. With no env-key inventory either we cannot
    enumerate what it baked, so we cannot prove it holds no stale placeholder.

    Fail safe: cold-start (costing recoverable, model-visible filesystem state)
    rather than resume an image that may re-inject an unexchangeable
    placeholder into a credential path.
    """
    registry, backend, timeline = harness
    from aios.sandbox.backends.base import Mount, SandboxSpec

    ref = "aios-sbx-default-sess_x:latest"
    backend.image_labels_by_ref[ref] = {"aios.base_image": "IMG"}
    spec = SandboxSpec(
        session_id="sess_x",
        instance_id="default",
        workspace=Mount(host_path=cast(Any, "/tmp/w"), sandbox_path="/workspace"),
        extra_mounts=(),
        environment={"GITHUB_TOKEN": "AIOS_SECRET_PLACEHOLDER_" + "b" * 32},
        labels={},
        network_policy=UnrestrictedNetworking(),
        host_gateway_alias=None,
        image="IMG",  # base matches: this is NOT drift, it is unverifiability
        snapshot_image=ref,
    )

    resolved = await registry._resolve_snapshot("sess_x", spec)

    assert resolved.snapshot_image is None, "an unverifiable snapshot must not resume"
    assert ("fs_event", "sandbox_fs_reset", "unverifiable_placeholder_env") in timeline
    # The current provision's own placeholder is still injected as usual.
    assert resolved.environment["GITHUB_TOKEN"].startswith("AIOS_SECRET_PLACEHOLDER_")
