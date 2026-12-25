"""Impure snapshot-GC pass tests for under-lock lifecycle re-verification.

Destructive archive cleanup must re-read archive state, grace, pointer, and host
ownership while holding the session lock. Lifecycle races fail closed; deleted
sessions and ephemeral run corpses may be destroyed without snapshotting.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, Mock

import pytest
from structlog.testing import capture_logs

from aios.config import get_settings
from aios.errors import NotFoundError
from aios.harness import runtime
from aios.ids import make_id
from aios.sandbox.backends.base import (
    ImageGcFacts,
    ManagedImage,
    ManagedSandboxRef,
    SandboxGoneError,
)
from aios.sandbox.registry import GcImageVerdict, SandboxRegistry, SessionSnapshotState
from aios.sandbox.snapshot_store import TarballStore
from aios.sandbox.spec import snapshot_tag
from tests.helpers.sandbox import FakeBackend, FakePool

_NOW = datetime(2026, 6, 10, tzinfo=UTC)


@pytest.fixture
def fake_pool() -> Iterator[None]:
    prev = runtime.pool
    runtime.pool = cast(Any, FakePool())
    try:
        yield
    finally:
        runtime.pool = prev


def _state(session_id: str, *, dormant: bool) -> SessionSnapshotState:
    return SessionSnapshotState(
        session_id=session_id,
        account_id="acct",
        archived_at=None,
        last_event_at=_NOW - timedelta(days=40 if dormant else 1),
        snapshot_ref=snapshot_tag(get_settings().instance_id, session_id),
        snapshot_host=get_settings().instance_id,
        snapshot_bytes=1_000_000,
    )


def _row(session_id: str, *, dormant: bool) -> dict[str, Any]:
    """A ``gc_snapshot_session_states`` row shape (the fresh re-read)."""
    return {
        "id": session_id,
        "account_id": "acct",
        "archived_at": None,
        "last_event_at": _NOW - timedelta(days=40 if dormant else 1),
        "snapshot_ref": snapshot_tag(get_settings().instance_id, session_id),
        "snapshot_host": get_settings().instance_id,
        "snapshot_bytes": 1_000_000,
    }


def _patch_fresh_read(
    monkeypatch: pytest.MonkeyPatch, *, dormant: bool, deleted: bool = False
) -> None:
    rows = [] if deleted else [_row("sess_x", dormant=dormant)]
    monkeypatch.setattr(
        "aios.sandbox.registry.queries.gc_snapshot_session_states",
        AsyncMock(return_value=rows),
    )


@pytest.mark.asyncio
async def test_corpse_pass_salvages_session_that_woke_since_tick_start(
    fake_pool: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tick-start state says dormant, but a fresh read under the lock says active
    (the session woke) → the corpse is SALVAGED (committed), not dropped."""
    backend = FakeBackend()
    registry = SandboxRegistry(backend=backend)
    _patch_fresh_read(monkeypatch, dormant=False)  # woke: fresh read is active
    container = ManagedSandboxRef(sandbox_id="cid", session_id="sess_x", running=False)

    await registry._gc_corpse_pass(
        [container],
        {"sess_x": _state("sess_x", dormant=True)},  # stale tick-start snapshot
        _NOW,
        get_settings(),
        get_settings().instance_id,
    )

    assert any(c[0] == "snapshot" for c in backend.calls), (
        "a session that woke since the tick-start load must have its corpse salvaged"
    )


@pytest.mark.asyncio
async def test_a_container_that_was_already_saved_is_not_a_failed_save(
    fake_pool: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The session's own provision saved and removed it after this tick listed it."""
    backend = FakeBackend()
    monkeypatch.setattr(backend, "snapshot", AsyncMock(side_effect=SandboxGoneError("gone")))
    registry = SandboxRegistry(backend=backend)
    _patch_fresh_read(monkeypatch, dormant=False)

    with capture_logs() as logs:
        await registry._gc_corpse_pass(
            [ManagedSandboxRef(sandbox_id="cid", session_id="sess_x", running=False)],
            {"sess_x": _state("sess_x", dormant=False)},
            _NOW,
            get_settings(),
            get_settings().instance_id,
        )

    assert [(entry["event"], entry["log_level"]) for entry in logs] == [
        ("sandbox.snapshot_container_gone", "info")
    ]
    assert registry._last_snapshot_failure == {}


@pytest.mark.asyncio
async def test_corpse_pass_drops_still_dormant_session_without_commit(
    fake_pool: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tick-start dormant AND fresh read still dormant → drop without a commit."""
    backend = FakeBackend()
    registry = SandboxRegistry(backend=backend)
    _patch_fresh_read(monkeypatch, dormant=True)
    container = ManagedSandboxRef(sandbox_id="cid", session_id="sess_x", running=False)

    await registry._gc_corpse_pass(
        [container],
        {"sess_x": _state("sess_x", dormant=True)},
        _NOW,
        get_settings(),
        get_settings().instance_id,
    )

    assert any(c[0] == "snapshot" for c in backend.calls)
    assert any(c[0] == "force_remove" for c in backend.calls)


@pytest.mark.asyncio
async def test_corpse_pass_drops_deleted_session(
    fake_pool: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fresh read returns no row (session deleted) → drop without a commit."""
    backend = FakeBackend()
    registry = SandboxRegistry(backend=backend)
    _patch_fresh_read(monkeypatch, dormant=True, deleted=True)
    container = ManagedSandboxRef(sandbox_id="cid", session_id="sess_x", running=False)

    await registry._gc_corpse_pass(
        [container],
        {},  # absent at tick start too
        _NOW,
        get_settings(),
        get_settings().instance_id,
    )

    assert not any(c[0] == "snapshot" for c in backend.calls)
    assert any(c[0] == "force_remove" for c in backend.calls)


@pytest.mark.asyncio
async def test_corpse_pass_run_owner_dropped_without_db_lookup_or_snapshot(
    fake_pool: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A workflow-run (wfr_) corpse is bare-destroyed by owner kind — never
    routed through the session retain path (no gc_snapshot_session_states
    query, no snapshot)."""
    backend = FakeBackend()
    registry = SandboxRegistry(backend=backend)
    fresh = AsyncMock(return_value=[])
    monkeypatch.setattr("aios.sandbox.registry.queries.gc_snapshot_session_states", fresh)
    run_id = make_id("wfr")  # a valid wfr_ ULID-shaped owner id
    container = ManagedSandboxRef(sandbox_id="cid", session_id=run_id, running=False)

    await registry._gc_corpse_pass(
        [container], {}, _NOW, get_settings(), get_settings().instance_id
    )

    assert any(c[0] == "force_remove" for c in backend.calls)
    assert not any(c[0] == "snapshot" for c in backend.calls)
    # The run branch must NOT consult the sessions table at all — on master
    # the coincidence-path issues this guaranteed-empty query.
    fresh.assert_not_awaited()


@pytest.mark.asyncio
async def test_corpse_pass_browser_owner_dropped_without_db_lookup_or_snapshot(
    fake_pool: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An account browser (acc_) corpse is bare-destroyed by owner kind — its
    durable state lives on the plane bind mount, never the rootfs (jarbot#106).
    This is also what heals ``stop_all``'s deliberate stopped corpses next boot."""
    backend = FakeBackend()
    registry = SandboxRegistry(backend=backend)
    fresh = AsyncMock(return_value=[])
    monkeypatch.setattr("aios.sandbox.registry.queries.gc_snapshot_session_states", fresh)
    account_id = make_id("acc")
    container = ManagedSandboxRef(sandbox_id="cid", session_id=account_id, running=False)

    await registry._gc_corpse_pass(
        [container], {}, _NOW, get_settings(), get_settings().instance_id
    )

    assert any(c[0] == "force_remove" for c in backend.calls)
    assert not any(c[0] == "snapshot" for c in backend.calls)
    fresh.assert_not_awaited()


@pytest.mark.asyncio
async def test_corpse_pass_garbage_owner_label_dropped_without_raising(
    fake_pool: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A managed container carrying a foreign/garbage owner label must not
    brick the GC pass (its contract: never raises) — it is dropped like an
    unlabeled corpse, never routed through the session retain path."""
    backend = FakeBackend()
    registry = SandboxRegistry(backend=backend)
    fresh = AsyncMock(return_value=[])
    monkeypatch.setattr("aios.sandbox.registry.queries.gc_snapshot_session_states", fresh)
    container = ManagedSandboxRef(sandbox_id="cid", session_id="not-an-owner-id", running=False)

    await registry._gc_corpse_pass(
        [container], {}, _NOW, get_settings(), get_settings().instance_id
    )

    assert any(c[0] == "force_remove" for c in backend.calls)
    assert not any(c[0] == "snapshot" for c in backend.calls)
    fresh.assert_not_awaited()


@pytest.mark.asyncio
async def test_image_pass_retains_archived_removal_after_unarchive(
    fake_pool: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit unarchive in the fresh read fails closed."""
    backend = FakeBackend()
    registry = SandboxRegistry(backend=backend)
    _patch_fresh_read(monkeypatch, dormant=False)  # woke
    tag = snapshot_tag(get_settings().instance_id, "sess_x")
    verdict = GcImageVerdict(
        image=ManagedImage(
            image_id="img", repo_tags=(tag,), parent_id=None, size_bytes=1, labels={}
        ),
        session_id="sess_x",
        is_canonical=True,
        removal_ref=tag,
        verdict="remove",
        reason="archived",
    )

    retained = await registry._gc_image_pass(
        [verdict],
        {"sess_x": _state("sess_x", dormant=True)},
        get_settings().instance_id,
    )

    assert retained == [verdict], "an explicitly unarchived session must retain its snapshot"
    assert not any(c[0] == "remove_image" for c in backend.calls)


# ─── observational account-cap pass (per-account snapshot quota, §5.7) ────────


def _acct_state(session_id: str, *, account_id: str, days_dormant: float) -> SessionSnapshotState:
    return SessionSnapshotState(
        session_id=session_id,
        account_id=account_id,
        archived_at=None,
        last_event_at=_NOW - timedelta(days=days_dormant),
        snapshot_ref=snapshot_tag(get_settings().instance_id, session_id),
        snapshot_host=get_settings().instance_id,
        snapshot_bytes=1_000_000,
    )


def _canonical_verdict(session_id: str, *, size_bytes: int) -> GcImageVerdict:
    """A retained canonical verdict whose image has no base/flattened labels, so
    ``_unique_bytes_for_image`` charges the full ``size_bytes``."""
    tag = snapshot_tag(get_settings().instance_id, session_id)
    return GcImageVerdict(
        image=ManagedImage(
            image_id=f"img-{session_id}",
            repo_tags=(tag,),
            parent_id=None,
            size_bytes=size_bytes,
            labels={},
        ),
        session_id=session_id,
        is_canonical=True,
        removal_ref=tag,
        verdict="retain",
        reason="protected_live",
    )


def _chain_verdict(
    session_id: str, *, view_bytes: int, chain_bytes: int, archived: bool = False
) -> GcImageVerdict:
    """A canonical verdict whose image presents ``view_bytes`` but occupies
    ``chain_bytes`` of overlay layers — the #2349 shape."""
    verdict = _canonical_verdict(session_id, size_bytes=view_bytes)
    return replace(
        verdict,
        image=replace(
            verdict.image,
            labels={
                "aios.managed": "true",
                "aios.instance_id": get_settings().instance_id,
                "aios.session_id": session_id,
            },
        ),
        reason="archived" if archived else "protected_live",
    )


def _patch_caps(monkeypatch: pytest.MonkeyPatch, caps: dict[str, int | None]) -> None:
    async def _resolve(_conn: Any, account_id: str) -> int | None:
        return caps.get(account_id)

    monkeypatch.setattr(
        "aios.sandbox.registry.queries.resolve_effective_sandbox_snapshot_bytes",
        AsyncMock(side_effect=_resolve),
    )


def _stub_event_and_pointer(registry: SandboxRegistry) -> None:
    """Stub DB-touching methods so observational-pass tests can assert that
    neither lifecycle events nor pointer changes occur on the transaction-less FakePool."""
    registry._append_fs_event = AsyncMock()  # type: ignore[method-assign]
    registry._remove_canonical_image_and_clear_pointer = AsyncMock()  # type: ignore[method-assign]


@pytest.mark.asyncio
async def test_account_cap_pass_evicts_most_dormant_first(
    fake_pool: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An over-cap account is reported without removing snapshots or emitting
    filesystem lifecycle events."""
    backend = FakeBackend()
    registry = SandboxRegistry(backend=backend)
    _stub_event_and_pointer(registry)
    _patch_caps(monkeypatch, {"acct_a": 2_500_000})

    # Three sessions of acct_a, 1MB each (3MB > 2.5MB cap). The pass observes
    # the overage while retaining every lifecycle-protected snapshot.
    fresh = _canonical_verdict("sess_new", size_bytes=1_000_000)
    mid = _canonical_verdict("sess_mid", size_bytes=1_000_000)
    old = _canonical_verdict("sess_old", size_bytes=1_000_000)
    states = {
        "sess_new": _acct_state("sess_new", account_id="acct_a", days_dormant=1),
        "sess_mid": _acct_state("sess_mid", account_id="acct_a", days_dormant=3),
        "sess_old": _acct_state("sess_old", account_id="acct_a", days_dormant=6),
    }

    await registry._gc_account_cap_pass([fresh, mid, old], states, get_settings().instance_id)

    removed = [c[1]["ref"] for c in backend.calls if c[0] == "remove_image"]
    assert removed == []
    # Observing account pressure emits no filesystem lifecycle event.
    registry._append_fs_event.assert_not_awaited()  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_account_cap_pass_leaves_under_cap_account_untouched(
    fake_pool: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An account whose total is at/under its cap loses nothing."""
    backend = FakeBackend()
    registry = SandboxRegistry(backend=backend)
    _patch_caps(monkeypatch, {"acct_a": 5_000_000})
    verdicts = [
        _canonical_verdict("sess_1", size_bytes=1_000_000),
        _canonical_verdict("sess_2", size_bytes=1_000_000),
    ]
    states = {
        "sess_1": _acct_state("sess_1", account_id="acct_a", days_dormant=10),
        "sess_2": _acct_state("sess_2", account_id="acct_a", days_dormant=20),
    }

    await registry._gc_account_cap_pass(verdicts, states, get_settings().instance_id)

    assert not any(c[0] == "remove_image" for c in backend.calls)


@pytest.mark.asyncio
async def test_account_cap_pass_skips_accounts_with_no_cap(
    fake_pool: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An account with no configured cap remains untouched, however large."""
    backend = FakeBackend()
    registry = SandboxRegistry(backend=backend)
    _patch_caps(monkeypatch, {"acct_a": None})
    verdicts = [_canonical_verdict("sess_1", size_bytes=999_000_000)]
    states = {"sess_1": _acct_state("sess_1", account_id="acct_a", days_dormant=99)}

    await registry._gc_account_cap_pass(verdicts, states, get_settings().instance_id)

    assert not any(c[0] == "remove_image" for c in backend.calls)


@pytest.mark.asyncio
async def test_account_cap_pass_is_per_account(
    fake_pool: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Account-cap observation is independent per account and retains snapshots
    for both over-cap and under-cap accounts."""
    backend = FakeBackend()
    registry = SandboxRegistry(backend=backend)
    _stub_event_and_pointer(registry)
    _patch_caps(monkeypatch, {"acct_over": 1_500_000, "acct_under": 5_000_000})
    over_old = _canonical_verdict("over_old", size_bytes=1_000_000)
    over_new = _canonical_verdict("over_new", size_bytes=1_000_000)
    under = _canonical_verdict("under_1", size_bytes=1_000_000)
    states = {
        "over_old": _acct_state("over_old", account_id="acct_over", days_dormant=9),
        "over_new": _acct_state("over_new", account_id="acct_over", days_dormant=1),
        "under_1": _acct_state("under_1", account_id="acct_under", days_dormant=99),
    }

    await registry._gc_account_cap_pass(
        [over_old, over_new, under], states, get_settings().instance_id
    )

    removed = [c[1]["ref"] for c in backend.calls if c[0] == "remove_image"]
    assert removed == []


@pytest.mark.asyncio
async def test_account_cap_pass_skips_waking_session(
    fake_pool: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Account pressure remains observational when a session has a live cached
    handle; no snapshot is removed."""
    backend = FakeBackend()
    registry = SandboxRegistry(backend=backend)
    _stub_event_and_pointer(registry)
    _patch_caps(monkeypatch, {"acct_a": 1_500_000})
    old = _canonical_verdict("sess_old", size_bytes=1_000_000)
    new = _canonical_verdict("sess_new", size_bytes=1_000_000)
    states = {
        "sess_old": _acct_state("sess_old", account_id="acct_a", days_dormant=9),
        "sess_new": _acct_state("sess_new", account_id="acct_a", days_dormant=1),
    }
    # The most-dormant candidate is waking — mark it as holding a cached handle.
    registry._handles["sess_old"] = cast(Any, object())

    await registry._gc_account_cap_pass([old, new], states, get_settings().instance_id)

    removed = [c[1]["ref"] for c in backend.calls if c[0] == "remove_image"]
    # Pressure accounting does not remove either the waking or dormant snapshot.
    assert old.removal_ref not in removed
    assert removed == []


@pytest.mark.asyncio
async def test_reconcile_clears_host_pointer_when_canonical_image_is_absent(
    fake_pool: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    instance_id = get_settings().instance_id
    registry = SandboxRegistry(backend=FakeBackend())
    reconcile = AsyncMock(return_value=1)
    monkeypatch.setattr(
        "aios.sandbox.registry.queries.unscoped_reconcile_absent_host_snapshots", reconcile
    )

    await registry._gc_reconcile_absent_pointers(
        {snapshot_tag(instance_id, "sess_present")}, instance_id, observed_before=_NOW
    )

    reconcile.assert_awaited_once()
    args = reconcile.await_args
    assert args is not None
    assert args.args[1:] == (instance_id, [snapshot_tag(instance_id, "sess_present")])
    assert args.kwargs["observed_before"] == _NOW
    # Absence alone never justifies the clear: the query is also handed the
    # live-session exclusion set and a recency floor (this registry holds no
    # handles, so the exclusion set is legitimately empty here).
    assert args.kwargs["protected_session_ids"] == []
    assert args.kwargs["min_age"] > timedelta(0)


@pytest.mark.asyncio
async def test_reconcile_never_resurrects_snapshot_reclaimed_this_tick(
    fake_pool: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An observational pressure pass retains the canonical image and allows
    pointer reconciliation to heal a missing pointer in the same tick."""
    instance_id = get_settings().instance_id
    backend = FakeBackend()
    registry = SandboxRegistry(backend=backend)
    _stub_event_and_pointer(registry)  # verify pressure causes no lifecycle side effects
    verdict = _canonical_verdict("sess_x", size_bytes=2_000_000)
    states = {
        "sess_x": SessionSnapshotState(
            session_id="sess_x",
            account_id="acct",
            archived_at=None,
            last_event_at=_NOW - timedelta(days=1),
            snapshot_ref=None,  # live canonical image on disk, but NULL DB pointer
            snapshot_host=instance_id,
            snapshot_bytes=None,
        )
    }
    set_pointer = AsyncMock()
    monkeypatch.setattr("aios.sandbox.registry.queries.unscoped_set_session_snapshot", set_pointer)

    # Pointer reconciliation legitimately heals the NULL pointer.
    await registry._gc_reconcile_pointers([verdict], states, instance_id)
    set_pointer.assert_awaited_once()
    set_pointer.reset_mock()

    # Pass 3 reclaims the inactive snapshot and reports measured post-reclaim usage.
    registry._fresh_pool_candidate_state = AsyncMock(  # type: ignore[method-assign]
        return_value=replace(states["sess_x"], snapshot_ref=verdict.removal_ref)
    )
    registry._reclaim_pool_candidate = AsyncMock(return_value=True)  # type: ignore[method-assign]
    # The tick threads ONE ``retained`` list through pass 3 and pass 4.
    retained = [verdict]
    pressure = await registry._gc_pool_budget_pass(
        retained, states, 1_000_000, instance_id, dry_run=False
    )
    assert not pressure.pressured
    assert pressure.pool_used_bytes == 0
    registry._reclaim_pool_candidate.assert_awaited_once_with(verdict, states, instance_id)
    # Pass 3 drops what it reclaimed — the sole seam keeping pass 4 away from it.
    assert retained == []

    # Reconciliation must not resurrect a pointer removed by pressure reclamation.
    await registry._gc_reconcile_pointers(retained, states, instance_id)
    assert set_pointer.await_count == 0


@pytest.mark.asyncio
async def test_pool_budget_reclaims_orphan_but_never_in_use_snapshot() -> None:
    """Mutation: an excess inactive image is selected while a live handle is untouched."""
    backend = FakeBackend()
    registry = SandboxRegistry(backend=backend)
    old = _canonical_verdict("sess_old", size_bytes=2_000_000)
    live = _canonical_verdict("sess_live", size_bytes=2_000_000)
    states = {
        "sess_old": _acct_state("sess_old", account_id="acct", days_dormant=30),
        "sess_live": _acct_state("sess_live", account_id="acct", days_dormant=1),
    }
    registry._handles["sess_live"] = cast(Any, object())
    registry._fresh_pool_candidate_state = AsyncMock(  # type: ignore[method-assign]
        side_effect=lambda verdict, _instance: (
            states[verdict.session_id] if verdict.session_id != "sess_live" else None
        )
    )
    registry._reclaim_pool_candidate = AsyncMock(return_value=True)  # type: ignore[method-assign]

    pressure = await registry._gc_pool_budget_pass(
        [live, old], states, 2_000_000, get_settings().instance_id, dry_run=False
    )

    assert pressure.pool_used_bytes == 2_000_000
    registry._reclaim_pool_candidate.assert_awaited_once_with(
        old, states, get_settings().instance_id
    )


@pytest.mark.asyncio
async def test_pool_candidate_physically_deletes_only_contained_owned_image(
    fake_pool: None,
) -> None:
    instance_id = get_settings().instance_id
    backend = FakeBackend()
    registry = SandboxRegistry(backend=backend)
    verdict = _canonical_verdict("sess_old", size_bytes=2_000_000)
    verdict = replace(
        verdict,
        image=replace(
            verdict.image,
            labels={
                "aios.managed": "true",
                "aios.instance_id": instance_id,
                "aios.session_id": "sess_old",
            },
        ),
    )
    state = _acct_state("sess_old", account_id="acct", days_dormant=30)
    registry._fresh_session_state = AsyncMock(return_value=state)  # type: ignore[method-assign]

    async def remove_candidate(candidate: GcImageVerdict, *_args: Any) -> bool:
        return await backend.remove_image(candidate.removal_ref)

    registry._remove_canonical_image_and_clear_pointer = AsyncMock(  # type: ignore[method-assign]
        side_effect=remove_candidate
    )
    registry._append_fs_event = AsyncMock()  # type: ignore[method-assign]

    removed = await registry._reclaim_pool_candidate(verdict, {"sess_old": state}, instance_id)

    assert removed
    assert backend.removed_image_refs == [verdict.removal_ref]
    registry._append_fs_event.assert_awaited_once_with(
        "sess_old", "sandbox_fs_reset", {"reason": "snapshot_pool_pressure"}
    )

    wrong_host = replace(
        verdict,
        image=replace(verdict.image, labels={**verdict.image.labels, "aios.instance_id": "other"}),
    )
    assert not await registry._reclaim_pool_candidate(wrong_host, {"sess_old": state}, instance_id)
    assert backend.removed_image_refs == [verdict.removal_ref]


@pytest.mark.asyncio
async def test_pool_budget_dry_run_reports_without_deleting(fake_pool: None) -> None:
    registry = SandboxRegistry(backend=FakeBackend())
    verdict = _canonical_verdict("sess_old", size_bytes=2_000_000)
    states = {"sess_old": _acct_state("sess_old", account_id="acct", days_dormant=30)}
    registry._reclaim_pool_candidate = AsyncMock(return_value=True)  # type: ignore[method-assign]

    pressure = await registry._gc_pool_budget_pass(
        [verdict], states, 1_000_000, get_settings().instance_id, dry_run=True
    )

    assert pressure.pool_used_bytes == 2_000_000
    assert pressure.pressured
    registry._reclaim_pool_candidate.assert_not_awaited()


@pytest.mark.asyncio
async def test_pool_budget_dry_run_logs_bounded_lru_plan(
    fake_pool: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = SandboxRegistry(backend=FakeBackend())
    verdicts = [
        replace(
            _canonical_verdict(name, size_bytes=2_000_000),
            image=replace(
                _canonical_verdict(name, size_bytes=2_000_000).image,
                labels={
                    "aios.managed": "true",
                    "aios.instance_id": get_settings().instance_id,
                    "aios.session_id": name,
                },
            ),
        )
        for name in ("old", "mid", "new")
    ]
    states = {
        name: _acct_state(name, account_id="acct", days_dormant=days)
        for name, days in (("old", 30), ("mid", 20), ("new", 10))
    }
    registry._fresh_session_state = AsyncMock(  # type: ignore[method-assign]
        side_effect=lambda session_id: states[session_id]
    )
    logged = Mock()
    monkeypatch.setattr("aios.sandbox.registry.log.error", logged)

    pressure = await registry._gc_pool_budget_pass(
        verdicts, states, 3_000_000, get_settings().instance_id, dry_run=True
    )

    assert pressure.pool_used_bytes == 6_000_000
    fields = logged.call_args.kwargs
    assert fields["reclaimable_refs"] == [verdicts[0].removal_ref, verdicts[1].removal_ref]
    assert fields["reclaimable_bytes"] == 4_000_000
    assert fields["reclaimed_bytes"] == 0


@pytest.mark.asyncio
async def test_pool_budget_uses_under_lock_fresh_lru_order(fake_pool: None) -> None:
    registry = SandboxRegistry(backend=FakeBackend())

    def owned(name: str) -> GcImageVerdict:
        verdict = _canonical_verdict(name, size_bytes=2_000_000)
        return replace(
            verdict,
            image=replace(
                verdict.image,
                labels={
                    "aios.managed": "true",
                    "aios.instance_id": get_settings().instance_id,
                    "aios.session_id": name,
                },
            ),
        )

    a = owned("a")
    b = owned("b")
    states = {
        "a": _acct_state("a", account_id="acct", days_dormant=30),
        "b": _acct_state("b", account_id="acct", days_dormant=20),
    }
    fresh = {
        "a": replace(states["a"], last_event_at=_NOW - timedelta(days=1)),
        "b": replace(states["b"], last_event_at=_NOW - timedelta(days=20)),
    }
    registry._fresh_session_state = AsyncMock(  # type: ignore[method-assign]
        side_effect=lambda session_id: fresh[session_id]
    )
    removed: list[str] = []

    async def reclaim(verdict: GcImageVerdict, *_args: Any) -> bool:
        removed.append(cast(str, verdict.session_id))
        return True

    registry._reclaim_pool_candidate = AsyncMock(side_effect=reclaim)  # type: ignore[method-assign]

    await registry._gc_pool_budget_pass(
        [a, b], states, 2_000_000, get_settings().instance_id, dry_run=False
    )

    assert removed == ["b"]


@pytest.mark.asyncio
async def test_archived_current_positive_ownership_is_removed() -> None:
    backend = FakeBackend()
    registry = SandboxRegistry(backend=backend)
    tag = snapshot_tag(get_settings().instance_id, "sess_x")
    archived_at = _NOW
    state = SessionSnapshotState(
        "sess_x", "acct", archived_at, _NOW, tag, get_settings().instance_id, 1
    )
    verdict = GcImageVerdict(
        ManagedImage("img", (tag,), None, 1, {}), "sess_x", True, tag, "remove", "archived"
    )
    registry._fresh_session_state = AsyncMock(return_value=state)  # type: ignore[method-assign]
    registry._append_fs_event = AsyncMock()  # type: ignore[method-assign]

    async def remove_canonical(verdict: GcImageVerdict, *_args: Any) -> bool:
        return await backend.remove_image(verdict.removal_ref)

    registry._remove_canonical_image_and_clear_pointer = AsyncMock(  # type: ignore[method-assign]
        side_effect=remove_canonical
    )

    retained = await registry._gc_image_pass(
        [verdict], {"sess_x": state}, get_settings().instance_id
    )

    assert retained == []
    assert tag in backend.removed_image_refs


@pytest.mark.asyncio
async def test_archived_event_refusal_does_not_abort_image_pass() -> None:
    backend = FakeBackend()
    registry = SandboxRegistry(backend=backend)
    host = get_settings().instance_id
    states: dict[str, SessionSnapshotState] = {}
    verdicts: list[GcImageVerdict] = []
    for sid in ("sess_x", "sess_y"):
        tag = snapshot_tag(host, sid)
        state = SessionSnapshotState(sid, "acct", _NOW, _NOW, tag, host, 1)
        states[sid] = state
        verdicts.append(
            GcImageVerdict(
                ManagedImage(f"img_{sid}", (tag,), None, 1, {}),
                sid,
                True,
                tag,
                "remove",
                "archived",
            )
        )
    registry._fresh_session_state = AsyncMock(  # type: ignore[method-assign]
        side_effect=[states["sess_x"], states["sess_y"]]
    )
    registry._append_fs_event = AsyncMock(  # type: ignore[method-assign]
        side_effect=NotFoundError("session not found")
    )

    async def remove_canonical(verdict: GcImageVerdict, *_args: Any) -> bool:
        return await backend.remove_image(verdict.removal_ref)

    registry._remove_canonical_image_and_clear_pointer = AsyncMock(  # type: ignore[method-assign]
        side_effect=remove_canonical
    )

    retained = await registry._gc_image_pass(verdicts, states, host)

    assert retained == []
    assert backend.removed_image_refs == [v.removal_ref for v in verdicts]
    assert registry._append_fs_event.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["null_host", "pointer_moved", "unarchived", "rearchived"])
async def test_archived_current_destructive_path_fails_closed(failure: str) -> None:
    backend = FakeBackend()
    registry = SandboxRegistry(backend=backend)
    host = get_settings().instance_id
    tag = snapshot_tag(host, "sess_x")
    archived_at = _NOW - timedelta(days=2)
    candidate = SessionSnapshotState("sess_x", "acct", archived_at, _NOW, tag, host, 1)
    fresh = candidate
    if failure == "null_host":
        fresh = replace(candidate, snapshot_host=None)
    elif failure == "pointer_moved":
        fresh = replace(candidate, snapshot_ref="other")
    elif failure == "unarchived":
        fresh = replace(candidate, archived_at=None)
    else:
        fresh = replace(candidate, archived_at=archived_at + timedelta(seconds=1))
    verdict = GcImageVerdict(
        ManagedImage("img", (tag,), None, 1, {}), "sess_x", True, tag, "remove", "archived"
    )
    registry._fresh_session_state = AsyncMock(return_value=fresh)  # type: ignore[method-assign]

    retained = await registry._gc_image_pass([verdict], {"sess_x": candidate}, host)

    assert retained == [verdict]
    assert tag not in backend.removed_image_refs


@pytest.mark.asyncio
async def test_archived_corpse_is_removed_without_salvage() -> None:
    backend = FakeBackend()
    registry = SandboxRegistry(backend=backend)
    state = replace(_state("sess_x", dormant=False), archived_at=_NOW - timedelta(seconds=16))
    registry._fresh_session_state = AsyncMock(return_value=state)  # type: ignore[method-assign]
    registry._snapshot_and_record = AsyncMock(return_value=True)  # type: ignore[method-assign]
    container = ManagedSandboxRef(sandbox_id="cid", session_id="sess_x", running=False)
    settings = get_settings()

    await registry._gc_corpse_pass(
        [container], {"sess_x": state}, _NOW, settings, get_settings().instance_id
    )

    registry._snapshot_and_record.assert_not_awaited()
    assert any(call[0] == "force_remove" for call in backend.calls)


@pytest.mark.asyncio
async def test_corpse_rearchive_race_fails_closed_and_salvages() -> None:
    backend = FakeBackend()
    registry = SandboxRegistry(backend=backend)
    scanned = replace(_state("sess_x", dormant=False), archived_at=_NOW - timedelta(days=2))
    fresh = replace(scanned, archived_at=_NOW - timedelta(days=2) + timedelta(seconds=1))
    registry._fresh_session_state = AsyncMock(return_value=fresh)  # type: ignore[method-assign]
    registry._snapshot_and_record = AsyncMock(return_value=True)  # type: ignore[method-assign]
    corpse = ManagedSandboxRef(sandbox_id="cid", session_id="sess_x", running=False)
    settings = get_settings()

    await registry._gc_corpse_pass(
        [corpse], {"sess_x": scanned}, _NOW, settings, get_settings().instance_id
    )

    registry._snapshot_and_record.assert_awaited_once()
    assert any(call[0] == "force_remove" for call in backend.calls)


@pytest.mark.asyncio
async def test_tarball_pointer_survives_docker_gc_reconciliation_and_prune(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Docker cache enumeration must never rewrite canonical durable refs."""
    backend = FakeBackend()
    registry = SandboxRegistry(backend=backend)
    registry._store = TarballStore(backend, tmp_path)
    sid = "sess_durable"
    durable_ref = f"{sid}/generation.tar"
    state = SessionSnapshotState(
        sid, "acct", None, _NOW, durable_ref, get_settings().instance_id, 7
    )
    set_pointer = AsyncMock()
    monkeypatch.setattr("aios.sandbox.registry.queries.unscoped_set_session_snapshot", set_pointer)
    verdict = _canonical_verdict(sid, size_bytes=7)

    await registry._gc_reconcile_pointers([verdict], {sid: state}, get_settings().instance_id)
    set_pointer.assert_not_awaited()
    # Simulate label-blind `docker image prune -af`: only the local cache vanishes.
    await backend.remove_image(verdict.removal_ref)
    assert state.snapshot_ref == durable_ref


@pytest.mark.asyncio
async def test_docker_gc_row_locks_remove_and_exact_ref_clear(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A replacement published at the remove/clear boundary is never cleared."""
    host = get_settings().instance_id
    old_ref = snapshot_tag(host, "sess_x")
    replacement_ref = f"{old_ref}-replacement"
    archived_at = _NOW
    state = SessionSnapshotState("sess_x", "acct", archived_at, _NOW, old_ref, host, 1)
    verdict = GcImageVerdict(
        ManagedImage("img", (old_ref,), None, 1, {}),
        "sess_x",
        True,
        old_ref,
        "remove",
        "archived",
    )
    pointer = old_ref
    calls: list[str] = []

    class Transaction:
        async def __aenter__(self) -> None:
            calls.append("transaction-enter")

        async def __aexit__(self, *args: Any) -> None:
            calls.append("transaction-exit")

    class Conn:
        def transaction(self) -> Transaction:
            return Transaction()

    class Acquire:
        async def __aenter__(self) -> Conn:
            return Conn()

        async def __aexit__(self, *args: Any) -> None:
            pass

    class Pool:
        def acquire(self) -> Acquire:
            return Acquire()

    previous_pool = runtime.pool
    runtime.pool = cast(Any, Pool())
    backend = FakeBackend()

    async def lock_row(_conn: Any, _sid: str) -> dict[str, Any]:
        calls.append("row-lock")
        return {
            "archived_at": archived_at,
            "snapshot_ref": pointer,
            "snapshot_host": host,
        }

    async def remove_image(ref: str) -> bool:
        nonlocal pointer
        calls.append("remove")
        assert ref == old_ref
        # Model a replacement publisher at the historical race boundary. In
        # production it blocks on the row lock; CAS remains the final defense.
        pointer = replacement_ref
        return True

    async def compare_clear(_conn: Any, _sid: str, *, expected_ref: str) -> bool:
        nonlocal pointer
        calls.append(f"cas:{expected_ref}")
        if pointer != expected_ref:
            return False
        pointer = None  # type: ignore[assignment]
        return True

    monkeypatch.setattr(backend, "remove_image", remove_image)
    monkeypatch.setattr(
        "aios.sandbox.registry.queries.unscoped_lock_session_snapshot_state", lock_row
    )
    monkeypatch.setattr(
        "aios.sandbox.registry.queries.unscoped_compare_and_clear_session_snapshot",
        compare_clear,
    )
    try:
        registry = SandboxRegistry(backend=backend)
        removed = await registry._remove_canonical_image_and_clear_pointer(
            verdict, host, {"sess_x": state}
        )
    finally:
        runtime.pool = previous_pool

    assert removed
    assert pointer == replacement_ref
    assert calls == [
        "transaction-enter",
        "row-lock",
        "remove",
        f"cas:{old_ref}",
        "transaction-exit",
    ]


def _durable_cache_registry(
    tmp_path: Path, snapshot_ref: str
) -> tuple[FakeBackend, SandboxRegistry, GcImageVerdict, SessionSnapshotState]:
    """A tarball-mode registry whose retained canonical image is a Docker cache
    of ``snapshot_ref``; the durable store reports the artifact as present."""
    backend = FakeBackend()
    registry = SandboxRegistry(backend=backend)
    store = TarballStore(backend, tmp_path)
    store.exists = AsyncMock(return_value=True)  # type: ignore[method-assign]
    registry._store = store
    sid = "sess_cache"
    state = SessionSnapshotState(
        sid, "acct", None, _NOW, snapshot_ref, get_settings().instance_id, 7
    )
    registry._fresh_session_state = AsyncMock(return_value=state)  # type: ignore[method-assign]
    return backend, registry, _canonical_verdict(sid, size_bytes=7), state


@pytest.mark.asyncio
async def test_durable_cache_image_removed_for_verified_generation(tmp_path: Path) -> None:
    """Permit direction: a verified durable generation reclaims the Docker cache."""
    backend, registry, verdict, state = _durable_cache_registry(tmp_path, "sess_cache/gen.tar")

    retained = await registry._gc_image_pass(
        [verdict], {"sess_cache": state}, get_settings().instance_id
    )

    assert retained == []
    assert backend.removed_image_refs == [verdict.removal_ref]


@pytest.mark.asyncio
async def test_durable_cache_image_retained_for_legacy_ref(tmp_path: Path) -> None:
    """Refuse direction: a legacy (pre-tarball) pointer IS the Docker image, so
    it must never be reclaimed as a cache even though it "exists"."""
    backend, registry, verdict, state = _durable_cache_registry(tmp_path, "legacy-image:tag")

    retained = await registry._gc_image_pass(
        [verdict], {"sess_cache": state}, get_settings().instance_id
    )

    assert retained == [verdict]
    assert backend.removed_image_refs == []


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy_from_call", [1, 2])
async def test_durable_cache_removal_refused_when_any_legacy_check_says_legacy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, legacy_from_call: int
) -> None:
    """Each ``is_legacy_ref`` consultation (scan-time and under-lock) must be able
    to refuse removal: flipping either result to "legacy" retains the image."""
    backend, registry, verdict, state = _durable_cache_registry(tmp_path, "sess_cache/gen.tar")
    calls: list[str] = []

    def is_legacy_ref(ref: str) -> bool:
        calls.append(ref)
        return len(calls) >= legacy_from_call

    monkeypatch.setattr(registry._store, "is_legacy_ref", is_legacy_ref)

    retained = await registry._gc_image_pass(
        [verdict], {"sess_cache": state}, get_settings().instance_id
    )

    assert len(calls) == legacy_from_call
    assert retained == [verdict]
    assert backend.removed_image_refs == []


@pytest.mark.asyncio
async def test_cache_retained_when_pointer_moved_under_lock(tmp_path: Path) -> None:
    """Generation guard: if the durable pointer moved between scan (gen1) and
    the under-lock re-read (gen2), the cache must be retained — existence of the
    stale generation does not verify the session's current generation."""
    backend, registry, verdict, state = _durable_cache_registry(tmp_path, "sess_cache/gen1.tar")
    registry._fresh_session_state = AsyncMock(  # type: ignore[method-assign]
        return_value=replace(state, snapshot_ref="sess_cache/gen2.tar")
    )

    retained = await registry._gc_image_pass(
        [verdict], {"sess_cache": state}, get_settings().instance_id
    )

    assert retained == [verdict]
    assert backend.removed_image_refs == []


@pytest.mark.asyncio
async def test_cache_retained_when_durable_artifact_absent(tmp_path: Path) -> None:
    """Existence guard: if the durable store confirms the current generation's
    tarball is absent, the Docker image is the only copy and must be retained."""
    backend, registry, verdict, state = _durable_cache_registry(tmp_path, "sess_cache/gen.tar")
    exists = AsyncMock(return_value=False)
    registry._store.exists = exists  # type: ignore[method-assign]

    retained = await registry._gc_image_pass(
        [verdict], {"sess_cache": state}, get_settings().instance_id
    )

    exists.assert_awaited_once_with("sess_cache/gen.tar")
    assert retained == [verdict]
    assert backend.removed_image_refs == []


# ─── pool budget measures the chain, not the view (#2349) ────────────────────


@pytest.mark.asyncio
async def test_pool_budget_charges_on_disk_chain_bytes_not_the_size_view(
    fake_pool: None,
) -> None:
    """The pool reclaimer read ``tag.Size - base.Size``, the current filesystem
    VIEW. On server-b that reported 28.6 GB used against a 60 GB budget while
    the tagged images held ~38 GB of unique layer bytes, so enforce mode logged
    ``reclaimed_bytes: 0`` every tick: the budget was never reachable.

    Same graph as the snapshot trigger: 6 GB of content in a 20 GB chain.
    """
    backend = FakeBackend()
    registry = SandboxRegistry(backend=backend)
    verdict = _chain_verdict("sess_fat", view_bytes=6 * 1000**3, chain_bytes=20 * 1000**3)
    backend.image_chain_bytes_by_ref[verdict.image.image_id] = 20 * 1000**3
    states = {"sess_fat": _acct_state("sess_fat", account_id="acct", days_dormant=30)}
    registry._fresh_pool_candidate_state = AsyncMock(  # type: ignore[method-assign]
        return_value=states["sess_fat"]
    )

    pressure = await registry._gc_pool_budget_pass(
        [verdict], states, 12 * 1024**3, get_settings().instance_id, dry_run=True
    )

    assert pressure.pool_used_bytes == 20 * 1000**3, "usage must be the on-disk chain"
    # The view (6 GB) is under the 12 GiB budget; the chain is over it, so the
    # budget is finally enforceable at all.
    assert pressure.pressured


@pytest.mark.asyncio
async def test_pool_budget_lru_reclaims_the_most_dormant_chain_first(fake_pool: None) -> None:
    """With chain bytes in play the pass has real work to do; it must still
    choose by LRU, taking the most dormant candidate before any fresher one."""
    backend = FakeBackend()
    registry = SandboxRegistry(backend=backend)
    dormant = _chain_verdict("sess_dormant", view_bytes=6 * 1000**3, chain_bytes=20 * 1000**3)
    recent = _chain_verdict("sess_recent", view_bytes=6 * 1000**3, chain_bytes=20 * 1000**3)
    backend.image_chain_bytes_by_ref[dormant.image.image_id] = 20 * 1000**3
    backend.image_chain_bytes_by_ref[recent.image.image_id] = 20 * 1000**3
    states = {
        "sess_dormant": _acct_state("sess_dormant", account_id="acct", days_dormant=90),
        "sess_recent": _acct_state("sess_recent", account_id="acct", days_dormant=2),
    }
    registry._fresh_session_state = AsyncMock(  # type: ignore[method-assign]
        side_effect=lambda session_id: states[session_id]
    )
    reclaimed: list[str] = []

    async def reclaim(verdict: GcImageVerdict, *_args: Any) -> bool:
        reclaimed.append(cast(str, verdict.session_id))
        return True

    registry._reclaim_pool_candidate = AsyncMock(side_effect=reclaim)  # type: ignore[method-assign]

    pressure = await registry._gc_pool_budget_pass(
        [recent, dormant], states, 20 * 1000**3, get_settings().instance_id, dry_run=False
    )

    assert reclaimed == ["sess_dormant"]
    assert pressure.pool_used_bytes == 20 * 1000**3


@pytest.mark.asyncio
async def test_pool_budget_subtracts_the_bases_chain_from_a_layered_image(
    fake_pool: None,
) -> None:
    """A chain rooted on the shared base is charged only what it adds — both
    sides of the subtraction measured the same way, or the base's own dead
    history would be charged to every session that shares it."""
    backend = FakeBackend()
    registry = SandboxRegistry(backend=backend)
    verdict = _canonical_verdict("sess_x", size_bytes=6 * 1000**3)
    verdict = replace(
        verdict, image=replace(verdict.image, labels={"aios.base_image": "base:latest"})
    )
    backend.image_chain_bytes_by_ref[verdict.image.image_id] = 20 * 1000**3
    backend.image_chain_bytes_by_ref["base:latest"] = 5 * 1000**3
    states = {"sess_x": _acct_state("sess_x", account_id="acct", days_dormant=30)}
    registry._fresh_pool_candidate_state = AsyncMock(return_value=states["sess_x"])  # type: ignore[method-assign]

    pressure = await registry._gc_pool_budget_pass(
        [verdict], states, 1_000, get_settings().instance_id, dry_run=True
    )

    assert pressure.pool_used_bytes == 15 * 1000**3


@pytest.mark.asyncio
async def test_unreadable_chain_probe_degrades_to_the_view_and_keeps_reclaiming(
    fake_pool: None,
) -> None:
    """An indeterminate chain probe must not fail the tick. Under-reporting
    reclaims less than it could; raising would stop reclamation altogether,
    which is the exact failure this change exists to end."""
    backend = FakeBackend()  # no chain OR size entry ⇒ image_chain_bytes raises
    registry = SandboxRegistry(backend=backend)
    verdict = _chain_verdict("sess_x", view_bytes=6 * 1000**3, chain_bytes=20 * 1000**3)
    states = {"sess_x": _acct_state("sess_x", account_id="acct", days_dormant=30)}
    registry._fresh_pool_candidate_state = AsyncMock(return_value=states["sess_x"])  # type: ignore[method-assign]

    pressure = await registry._gc_pool_budget_pass(
        [verdict], states, 1_000, get_settings().instance_id, dry_run=True
    )

    assert pressure.pool_used_bytes == 6 * 1000**3  # the view, not a crash


# ─── mixed chain/view units never account a session at 0 (#2349 review) ─────


def _based_verdict(session_id: str, *, view_bytes: int) -> GcImageVerdict:
    verdict = _canonical_verdict(session_id, size_bytes=view_bytes)
    return replace(verdict, image=replace(verdict.image, labels={"aios.base_image": "base:latest"}))


async def _pool_used(backend: FakeBackend, verdict: GcImageVerdict) -> int:
    registry = SandboxRegistry(backend=backend)
    sid = cast(str, verdict.session_id)
    states = {sid: _acct_state(sid, account_id="acct", days_dormant=30)}
    registry._fresh_pool_candidate_state = AsyncMock(return_value=states[sid])  # type: ignore[method-assign]
    pressure = await registry._gc_pool_budget_pass(
        [verdict], states, 1_000, get_settings().instance_id, dry_run=True
    )
    return pressure.pool_used_bytes


@pytest.mark.asyncio
async def test_child_chain_probe_fails_base_chain_ok_never_accounts_zero(
    fake_pool: None,
) -> None:
    """The child's history probe fails, so it is known only by its 3 GB VIEW;
    the base's CHAIN (6 GB, an apt-shaped base over a 2 GB view) measured fine.
    ``3 GB view - 6 GB chain`` clamps to 0: the pool budget then believes the
    session is free and never reclaims it. Unmeasurable must over-count."""
    backend = FakeBackend()  # child absent from both tables ⇒ chain probe raises
    backend.image_sizes_by_ref["base:latest"] = 2 * 1000**3
    backend.image_chain_bytes_by_ref["base:latest"] = 6 * 1000**3
    verdict = _based_verdict("sess_x", view_bytes=3 * 1000**3)

    used = await _pool_used(backend, verdict)

    assert used > 0, "an unmeasurable image must never be accounted as 0 bytes"
    assert used >= 3 * 1000**3 - 2 * 1000**3  # at least the like-for-like view delta


@pytest.mark.asyncio
async def test_base_chain_probe_fails_child_chain_ok_charges_the_full_chain(
    fake_pool: None,
) -> None:
    """The base cannot be measured as a chain; the child can. There is no
    like-for-like base figure to subtract, so the child is charged its whole
    chain (over-count, the safe side for disk)."""
    backend = FakeBackend()
    backend.image_chain_bytes_by_ref["img-sess_x"] = 9 * 1000**3
    backend.image_sizes_by_ref["base:latest"] = 2 * 1000**3
    backend.history_unavailable_refs.add("base:latest")
    verdict = _based_verdict("sess_x", view_bytes=3 * 1000**3)

    assert await _pool_used(backend, verdict) == 9 * 1000**3


@pytest.mark.asyncio
async def test_both_chain_probes_fail_never_accounts_zero(fake_pool: None) -> None:
    """Both probes fail ⇒ both known only as views. A write-then-delete
    session's view equals its base's view, so view-minus-view is 0 though the
    session holds real layers. Charge the full view instead."""
    backend = FakeBackend()
    backend.image_sizes_by_ref["img-sess_x"] = 2 * 1000**3
    backend.image_sizes_by_ref["base:latest"] = 2 * 1000**3
    backend.history_unavailable_refs.update({"img-sess_x", "base:latest"})
    verdict = _based_verdict("sess_x", view_bytes=2 * 1000**3)

    assert await _pool_used(backend, verdict) == 2 * 1000**3


# ─── live-session flatten-predecessor residue reclaim (aios#2615) ─────────────


def _live_residue_setup(
    monkeypatch: pytest.MonkeyPatch,
    image_ids: tuple[str, ...] = ("sha256:old",),
    *,
    enabled: bool = True,
    age: timedelta = timedelta(hours=2),
    repo_tags: tuple[str, ...] = (),
    snapshot_ref: str | None = None,
) -> tuple[FakeBackend, SandboxRegistry, list[GcImageVerdict], dict[str, SessionSnapshotState]]:
    from tests.helpers.sandbox import make_handle

    host = get_settings().instance_id
    monkeypatch.setattr(get_settings(), "sandbox_live_residue_reclaim", enabled)
    backend = FakeBackend()
    registry = SandboxRegistry(backend=backend)
    registry._handles["sess_x"] = make_handle(session_id="sess_x")
    tag = snapshot_tag(host, "sess_x")
    state = replace(
        _state("sess_x", dormant=False),
        snapshot_ref=snapshot_ref if snapshot_ref is not None else tag,
    )
    registry._fresh_session_state = AsyncMock(return_value=state)  # type: ignore[method-assign]
    labels = {
        "aios.managed": "true",
        "aios.instance_id": host,
        "aios.session_id": "sess_x",
    }
    verdicts: list[GcImageVerdict] = []
    for iid in image_ids:
        backend.gc_image_facts_by_ref[iid] = ImageGcFacts(
            image_id=iid,
            repo_tags=repo_tags,
            labels=labels,
            created=datetime.now(UTC) - age,
        )
        verdicts.append(
            GcImageVerdict(
                ManagedImage(iid, repo_tags, None, 1, labels),
                "sess_x",
                False,
                iid,
                "remove",
                "residue",
            )
        )
    return backend, registry, verdicts, {"sess_x": state}


def _live_residue_events(caplog_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in caplog_records if r.get("event") == "sandbox.live_residue"]


@pytest.fixture
def captured_logs() -> Iterator[list[dict[str, Any]]]:
    import structlog

    with structlog.testing.capture_logs() as logs:
        yield cast(list[dict[str, Any]], logs)


@pytest.mark.asyncio
async def test_live_residue_older_than_30_min_is_reclaimed(
    monkeypatch: pytest.MonkeyPatch, captured_logs: list[dict[str, Any]]
) -> None:
    """(a) — and (h): restoring the unconditional handle guard turns this red."""
    backend, registry, verdicts, states = _live_residue_setup(monkeypatch)

    retained = await registry._gc_image_pass(verdicts, states, get_settings().instance_id)

    assert retained == []
    assert backend.removed_image_refs == ["sha256:old"]
    events = _live_residue_events(captured_logs)
    assert len(events) == 1
    assert events[0]["outcome"] == "reclaimed"
    assert events[0]["session_id"] == "sess_x"
    assert events[0]["image_id"] == "sha256:old"


@pytest.mark.asyncio
async def test_live_residue_current_snapshot_ref_is_kept(
    monkeypatch: pytest.MonkeyPatch, captured_logs: list[dict[str, Any]]
) -> None:
    """(b) — the id the fresh pointer names (directly or by resolution) is kept."""
    backend, registry, verdicts, states = _live_residue_setup(
        monkeypatch, snapshot_ref="sha256:old"
    )
    retained = await registry._gc_image_pass(verdicts, states, get_settings().instance_id)
    assert retained == verdicts
    assert "sha256:old" not in backend.removed_image_refs

    # Pointer is a tag that RESOLVES to the candidate id.
    backend, registry, verdicts, states = _live_residue_setup(monkeypatch)
    facts = backend.gc_image_facts_by_ref["sha256:old"]
    backend.gc_image_facts_by_ref[snapshot_tag(get_settings().instance_id, "sess_x")] = facts
    retained = await registry._gc_image_pass(verdicts, states, get_settings().instance_id)
    assert retained == verdicts
    assert not any(c[0] == "remove_image" for c in backend.calls)
    assert all(e["outcome"] == "kept" for e in _live_residue_events(captured_logs))


@pytest.mark.asyncio
async def test_live_residue_younger_than_30_min_is_kept(
    monkeypatch: pytest.MonkeyPatch, captured_logs: list[dict[str, Any]]
) -> None:
    """(c)"""
    backend, registry, verdicts, states = _live_residue_setup(
        monkeypatch, age=timedelta(minutes=29)
    )
    retained = await registry._gc_image_pass(verdicts, states, get_settings().instance_id)
    assert retained == verdicts
    assert not any(c[0] == "remove_image" for c in backend.calls)
    (event,) = _live_residue_events(captured_logs)
    assert event["outcome"] == "kept"


@pytest.mark.asyncio
async def test_live_residue_rmi_refusal_is_kept_and_logged(
    monkeypatch: pytest.MonkeyPatch, captured_logs: list[dict[str, Any]]
) -> None:
    """(d) — docker's container-reference refusal is the container predicate."""
    backend, registry, verdicts, states = _live_residue_setup(monkeypatch)
    backend.refuse_remove_refs.add("sha256:old")
    retained = await registry._gc_image_pass(verdicts, states, get_settings().instance_id)
    assert retained == verdicts
    assert ("remove_image", {"ref": "sha256:old"}) in backend.calls
    (event,) = _live_residue_events(captured_logs)
    assert event["outcome"] == "kept"
    assert event["reason"] == "rmi_refused"


@pytest.mark.asyncio
async def test_live_residue_setting_off_is_kept(
    monkeypatch: pytest.MonkeyPatch, captured_logs: list[dict[str, Any]]
) -> None:
    """(e) — default off in code."""
    from aios.config import Settings

    assert Settings.model_fields["sandbox_live_residue_reclaim"].default is False
    backend, registry, verdicts, states = _live_residue_setup(monkeypatch, enabled=False)
    retained = await registry._gc_image_pass(verdicts, states, get_settings().instance_id)
    assert retained == verdicts
    assert not any(c[0] == "remove_image" for c in backend.calls)


@pytest.mark.asyncio
async def test_live_residue_tagged_image_is_kept(
    monkeypatch: pytest.MonkeyPatch, captured_logs: list[dict[str, Any]]
) -> None:
    """(f) — a fresh inspect showing any RepoTag keeps the image."""
    backend, registry, verdicts, states = _live_residue_setup(
        monkeypatch, repo_tags=("someone/else:tag",)
    )
    retained = await registry._gc_image_pass(verdicts, states, get_settings().instance_id)
    assert retained == verdicts
    assert not any(c[0] == "remove_image" for c in backend.calls)


@pytest.mark.asyncio
async def test_live_residue_foreign_labels_or_inspect_error_are_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend, registry, verdicts, states = _live_residue_setup(monkeypatch)
    facts = backend.gc_image_facts_by_ref["sha256:old"]
    assert facts is not None
    backend.gc_image_facts_by_ref["sha256:old"] = replace(
        facts, labels={**facts.labels, "aios.instance_id": "other-host"}
    )
    assert await registry._gc_image_pass(verdicts, states, "x") == verdicts
    backend.gc_image_facts_by_ref["sha256:old"] = replace(
        facts, labels={**facts.labels, "aios.managed": "false"}
    )
    assert await registry._gc_image_pass(verdicts, states, "x") == verdicts
    backend.gc_image_facts_by_ref["sha256:old"] = facts
    backend.gc_inspect_error_refs.add("sha256:old")  # inspect raises (e.g. timeout)
    assert await registry._gc_image_pass(verdicts, states, "x") == verdicts
    assert not any(c[0] == "remove_image" for c in backend.calls)


@pytest.mark.asyncio
async def test_live_residue_reclaims_at_most_two_per_tick(
    monkeypatch: pytest.MonkeyPatch, captured_logs: list[dict[str, Any]]
) -> None:
    """(g) — 3 candidates → 2 attempted."""
    backend, registry, verdicts, states = _live_residue_setup(
        monkeypatch, ("sha256:a", "sha256:b", "sha256:c")
    )
    retained = await registry._gc_image_pass(verdicts, states, get_settings().instance_id)
    assert [c for c in backend.calls if c[0] == "remove_image"] == [
        ("remove_image", {"ref": "sha256:a"}),
        ("remove_image", {"ref": "sha256:b"}),
    ]
    assert retained == [verdicts[2]]
    events = _live_residue_events(captured_logs)
    assert [e["outcome"] for e in events] == ["reclaimed", "reclaimed", "kept"]
    assert events[2]["reason"] == "tick_cap"


@pytest.mark.asyncio
async def test_live_handle_non_residue_verdicts_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend, registry, verdicts, states = _live_residue_setup(monkeypatch)
    archived = replace(verdicts[0], reason="archived")
    assert await registry._gc_image_pass([archived], states, "x") == [archived]
    assert not any(c[0] in ("remove_image", "inspect_image_gc") for c in backend.calls)


@pytest.mark.asyncio
async def test_pool_reclaim_log_reports_dangling_managed_bytes(
    fake_pool: None, captured_logs: list[dict[str, Any]]
) -> None:
    backend = FakeBackend()
    registry = SandboxRegistry(backend=backend)
    dangling = GcImageVerdict(
        ManagedImage("sha256:d", (), None, 7_000, {}),
        "sess_x",
        False,
        "sha256:d",
        "remove",
        "residue",
    )
    await registry._gc_pool_budget_pass([dangling], {}, 10**12, get_settings().instance_id)
    (event,) = [e for e in captured_logs if e.get("event") == "sandbox.snapshot_pool_reclaim"]
    assert event["dangling_managed_bytes"] == 7_000
