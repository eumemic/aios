"""Which credential hosts a sandbox is seen to intercept, and the name table its
egress scripts are given.

Drives the real :class:`SandboxRegistry` against a :class:`FakeBackend` whose
sidecar prints what ``iptables -S`` would.
"""

from __future__ import annotations

import asyncio
import os
import stat
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from aios.harness import runtime
from aios.sandbox.backends.base import CommandResult, Mount, SandboxSpec
from aios.sandbox.credential_dns import CREDENTIAL_SENTINEL_IP
from aios.sandbox.registry import SandboxRegistry
from aios.sandbox.spec import ProvisioningPlan
from aios.services.vaults import ResolvedEnvVarCredential
from tests.helpers.sandbox import FakeBackend, limited_env, make_handle


def _sidecar_result(exit_code: int = 0, stdout: str = "") -> CommandResult:
    return CommandResult(
        exit_code=exit_code, stdout=stdout, stderr="", timed_out=False, truncated=False
    )


def _dnat(ip: str, target: str = "172.18.0.2:49152") -> str:
    return f"-A OUTPUT -d {ip}/32 -p tcp -m tcp --dport 443 -j DNAT --to-destination {target}\n"


def _credential(credential_id: str, secret_name: str, host: str) -> ResolvedEnvVarCredential:
    return ResolvedEnvVarCredential(
        credential_id=credential_id,
        secret_name=secret_name,
        secret_value="not-observable",
        allowed_hosts=(host,),
        placeholder="placeholder",
        updated_at=MagicMock(),
    )


class _Acquire:
    async def __aenter__(self) -> object:
        return object()

    async def __aexit__(self, *_args: object) -> None:
        return None


def _credential_free_plan() -> ProvisioningPlan:
    return ProvisioningPlan(
        spec=SandboxSpec(
            session_id="sess_X",
            instance_id="inst_TEST",
            workspace=Mount(host_path=Path("/tmp/w"), sandbox_path="/workspace"),
            extra_mounts=(),
            environment={},
            labels={},
            network_policy=None,
            host_gateway_alias=None,
            image="aios-sandbox:test",
        ),
        env_config=None,
        memory_echoes=[],
        github_echoes=[],
        git_proxy=None,
        env_var_credentials=(),
    )


async def test_operator_hosts_empty_when_worker_is_on_the_sandbox_network() -> None:
    registry = SandboxRegistry(FakeBackend())
    assert dict(await registry._operator_hosts(_credential_free_plan())) == {}


async def test_operator_hosts_bakes_the_resolved_host_gateway() -> None:
    registry = SandboxRegistry(FakeBackend())
    plan = replace(
        _credential_free_plan(),
        spec=replace(_credential_free_plan().spec, host_gateway_alias="aios-worker"),
    )
    with patch(
        "aios.sandbox.registry.resolve_host_gateway", AsyncMock(return_value="192.168.65.2")
    ):
        assert dict(await registry._operator_hosts(plan)) == {"aios-worker": "192.168.65.2"}


async def test_operator_hosts_carries_the_addresses_the_sandbox_is_pinned_to() -> None:
    """The rules and the sandbox's own clients must use the same address for a name."""
    registry = SandboxRegistry(FakeBackend())
    plan = replace(
        _credential_free_plan(),
        spec=replace(_credential_free_plan().spec, pinned_hosts={"allowed.example": "203.0.113.7"}),
    )
    assert dict(await registry._operator_hosts(plan)) == {"allowed.example": "203.0.113.7"}


async def test_a_limited_sandbox_gets_rules_for_its_pinned_addresses() -> None:
    runtime.require_tool_broker()._port = 54321
    backend = FakeBackend()
    plan = replace(
        _credential_free_plan(),
        spec=replace(_credential_free_plan().spec, pinned_hosts={"allowed.example": "8.8.4.4"}),
        env_config=limited_env("allowed.example"),
    )
    with _patch_pool(), patch("aios.sandbox.registry.queries.clear_session_egress", AsyncMock()):
        await SandboxRegistry(backend)._apply_egress_rules(make_handle(session_id="sess_X"), plan)

    apply_script = next(c[1]["script"] for c in backend.calls if c[0] == "run_netns_sidecar")
    assert "allowed.example) printf '%s\\n' '8.8.4.4' ;;" in apply_script


class _ShellBackend(FakeBackend):
    """Runs a sidecar script for real, with the commands in ``self.bin`` in front."""

    bin: Path

    async def run_netns_sidecar(
        self,
        target_sandbox_id: str,
        *,
        image: str,
        script: str,
        timeout_seconds: int,
        max_output_bytes: int,
        runtime: str | None = None,
    ) -> CommandResult:
        process = await asyncio.create_subprocess_exec(
            "bash",
            "-c",
            script,
            env={"PATH": f"{self.bin}:/usr/bin:/bin"},
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await process.communicate()
        assert process.returncode == 0, stderr.decode()
        return _sidecar_result(stdout=stdout.decode())


def _command(directory: Path, name: str, script: str) -> None:
    path = directory / name
    path.write_text(f"#!/bin/sh\n{script}\n")
    os.chmod(path, path.stat().st_mode | stat.S_IXUSR)


async def test_what_the_readback_script_prints_is_what_gets_published(tmp_path: Path) -> None:
    """The script and its reader, joined: a name that resolves to the redirected
    address is intercepted, and one that resolves elsewhere is not."""
    backend = _ShellBackend()
    backend.bin = tmp_path
    rules = "-P OUTPUT ACCEPT\n" + _dnat(CREDENTIAL_SENTINEL_IP)
    for name in ("iptables", "iptables-legacy"):
        _command(tmp_path, name, f"[ \"$*\" = '-t nat -S OUTPUT' ] && printf '%s' '{rules}'")
    _command(
        tmp_path,
        "busybox",
        f'case "$2" in live.*) ip={CREDENTIAL_SENTINEL_IP};; *) ip=8.8.4.4;; esac\n'
        "printf 'Server:\\t%s\\nAddress:\\t%s:53\\n\\nName:\\t%s\\nAddress: %s\\n' "
        '"$3" "$3" "$2" "$ip"',
    )
    stamp = AsyncMock()
    with _patch_pool(), patch("aios.sandbox.registry.queries.stamp_session_egress", stamp):
        await SandboxRegistry(backend)._publish_intercepted_hosts(
            make_handle(session_id="sess_X"),
            credential_hosts=["live.example.com", "missing.example.com"],
            runtime=None,
            credentials=(
                _credential("vcred_live", "LIVE_TOKEN", "live.example.com"),
                _credential("vcred_missing", "MISSING_TOKEN", "missing.example.com"),
            ),
        )

    assert stamp.await_args is not None
    assert [host["host"] for host in stamp.await_args.args[2]] == ["live.example.com"]


async def test_persisted_intercepts_are_attributed_to_live_dnat_rules_only() -> None:
    backend = FakeBackend()
    registry = SandboxRegistry(backend)
    handle = make_handle(session_id="sess_X")
    credentials = (
        _credential("vcred_live", "LIVE_TOKEN", "live.example.com"),
        _credential("vcred_missing", "MISSING_TOKEN", "missing.example.com"),
    )
    backend.sidecar_results = [
        _sidecar_result(
            stdout="live.example.com 1.1.1.1\nmissing.example.com 2.2.2.2\n"
            "-P OUTPUT ACCEPT\n" + _dnat("1.1.1.1")
        )
    ]
    stamp = AsyncMock()

    with (
        patch(
            "aios.harness.runtime.require_pool",
            return_value=SimpleNamespace(acquire=lambda: _Acquire()),
        ),
        patch("aios.sandbox.registry.queries.stamp_session_egress", stamp),
    ):
        await registry._publish_intercepted_hosts(
            handle,
            credential_hosts=["live.example.com", "missing.example.com"],
            runtime=None,
            credentials=credentials,
        )

    persisted_call = stamp.await_args
    assert persisted_call is not None
    persisted = persisted_call.args[2]
    assert persisted == [
        {
            "host": "live.example.com",
            "intercepted": True,
            "source_credential_id": "vcred_live",
            "secret_name": "LIVE_TOKEN",
        }
    ]


async def test_no_credentials_reprovision_invalidates_rather_than_publishing_empty() -> None:
    """SUPERSEDES the previous round's contract, which pinned the defect.

    This test previously asserted that a credential-free reprovision PUBLISHES
    ``[]``. The 2026-08-15 re-verification identified that as the one place the
    same commit violated the rule it had just established: no rules are
    installed and none are read back on this path, so ``[]`` is an affirmative
    "nothing is intercepted" derived purely from CONFIGURATION — the exact
    config-reported-as-observed error this endpoint exists to expose. Worse, it
    was pinned green, so correcting it had to fight the suite.

    The corrected contract: invalidate (tombstone = "not observable"), which
    still supersedes the previous generation's row without asserting a fact
    nobody measured.
    """
    registry = SandboxRegistry(FakeBackend())
    handle = make_handle(session_id="sess_X")
    plan = _credential_free_plan()
    stamp = AsyncMock()
    clear = AsyncMock()

    with (
        patch(
            "aios.harness.runtime.require_pool",
            return_value=SimpleNamespace(acquire=lambda: _Acquire()),
        ),
        patch("aios.sandbox.registry.queries.stamp_session_egress", stamp),
        patch("aios.sandbox.registry.queries.clear_session_egress", clear),
    ):
        await registry._apply_egress_rules(handle, plan)

    # No affirmative observation is published ...
    stamp.assert_not_awaited()
    # ... but the stale row from the previous generation is still superseded.
    clear.assert_awaited_once()
    assert clear.await_args is not None
    assert clear.await_args.args[1] == "sess_X"


# --- The persisted state must never outlive the provisioning it describes ---
#
# The re-verification finding named a PROPERTY, and used ONE input to show it:
# a credential-free reprovision left the previous generation's row standing.
# That instance is fixed. But the same wrong outcome is reachable from every
# OTHER exit of `_publish_intercepted_hosts`: the provision succeeds, the live rules
# cannot be observed, the function returns early -- and the stale row survives,
# so GET keeps serving a dead sandbox's hosts as the live intercept set.
#
# These pin the property over the whole input space rather than the one shown
# example: for each unobservable-readback shape, the row must be INVALIDATED.


def _unreadable_cases() -> list[tuple[str, CommandResult]]:
    """Each entry drives one early return out of ``_publish_intercepted_hosts``."""
    resolved = "live.example.com 1.1.1.1\n"
    return [
        # The read-back sidecar itself failed.
        ("rule_readback_failed", _sidecar_result(exit_code=1, stdout=resolved)),
        # Two distinct --to-destination targets.
        (
            "ambiguous_dnat_target",
            _sidecar_result(
                stdout=resolved + _dnat("1.1.1.1") + _dnat("3.3.3.3", "172.18.0.9:49152")
            ),
        ),
        # Credential hosts configured but NO DNAT rule installed -- the exact
        # "config says intercepted, live rules disagree" drift this endpoint exists
        # to expose.
        ("no_installed_dnat", _sidecar_result(stdout=resolved + "-P OUTPUT ACCEPT\n")),
    ]


async def test_unobservable_readback_invalidates_stale_persisted_state() -> None:
    """A successful provision whose live rules cannot be read must DELETE the
    persisted intercept set, not leave the previous generation's row serving.

    Same property as the credential-free case, different input. Deleting (not
    stamping empty) is deliberate: an empty host list asserts "nothing is
    intercepted", while an absent row reports "could not observe", which is the
    contract ``get_session_egress`` already states for unreadable state.
    """
    for reason, readback in _unreadable_cases():
        backend = FakeBackend()
        registry = SandboxRegistry(backend)
        handle = make_handle(session_id="sess_X")
        backend.sidecar_results = [readback]
        stamp = AsyncMock()
        clear = AsyncMock()

        with (
            patch(
                "aios.harness.runtime.require_pool",
                return_value=SimpleNamespace(acquire=lambda: _Acquire()),
            ),
            patch("aios.sandbox.registry.queries.stamp_session_egress", stamp),
            patch("aios.sandbox.registry.queries.clear_session_egress", clear),
        ):
            await registry._publish_intercepted_hosts(
                handle,
                credential_hosts=["live.example.com"],
                runtime=None,
                credentials=(_credential("vcred_live", "LIVE_TOKEN", "live.example.com"),),
            )

        # The stale row is invalidated ...
        clear.assert_awaited_once()
        assert clear.await_args is not None
        assert clear.await_args.args[1] == "sess_X", reason
        # ... and nothing is published as an observation, because none was made.
        stamp.assert_not_awaited()


async def test_all_hosts_uninterceped_publishes_empty_not_stale_hosts() -> None:
    """Rules ARE readable, but NO configured host has a live DNAT.

    The read-back succeeds (a DNAT exists for an IP no configured host resolves
    to), so this is a real observation: the answer is "no host is intercepted".
    That must be PUBLISHED as an empty set -- overwriting any previous
    generation's hosts -- rather than skipped, which is what the old
    ``if credentials:``/``if hosts:`` shaped write path would do.
    """
    backend = FakeBackend()
    registry = SandboxRegistry(backend)
    handle = make_handle(session_id="sess_X")
    # A DNAT exists, so the read-back succeeds and its target is unambiguous, but
    # 9.9.9.9 is not what our host resolves to.
    backend.sidecar_results = [
        _sidecar_result(stdout="drifted.example.com 1.1.1.1\n" + _dnat("9.9.9.9"))
    ]
    stamp = AsyncMock()
    clear = AsyncMock()

    with (
        patch(
            "aios.harness.runtime.require_pool",
            return_value=SimpleNamespace(acquire=lambda: _Acquire()),
        ),
        patch("aios.sandbox.registry.queries.stamp_session_egress", stamp),
        patch("aios.sandbox.registry.queries.clear_session_egress", clear),
    ):
        await registry._publish_intercepted_hosts(
            handle,
            credential_hosts=["drifted.example.com"],
            runtime=None,
            credentials=(_credential("vcred_x", "X_TOKEN", "drifted.example.com"),),
        )

    stamp.assert_awaited_once()
    assert stamp.await_args is not None
    assert stamp.await_args.args[1:] == ("sess_X", [])
    clear.assert_not_awaited()


async def test_non_session_owner_never_touches_session_egress_table() -> None:
    """A run sandbox (``wfr_``) has no session row; neither write may fire."""
    backend = FakeBackend()
    registry = SandboxRegistry(backend)
    handle = make_handle(session_id="wfr_01TEST")
    backend.sidecar_results = [_sidecar_result(exit_code=1)]
    stamp = AsyncMock()
    clear = AsyncMock()

    with (
        patch("aios.sandbox.registry.queries.stamp_session_egress", stamp),
        patch("aios.sandbox.registry.queries.clear_session_egress", clear),
    ):
        await registry._publish_intercepted_hosts(
            handle,
            credential_hosts=["live.example.com"],
            runtime=None,
            credentials=(_credential("vcred_live", "LIVE_TOKEN", "live.example.com"),),
        )

    stamp.assert_not_awaited()
    clear.assert_not_awaited()


# ─── persisted state must never outlive the provisioning it describes ─────────
#
# The provision path already invalidated on unobservable readback. These pin the
# SAME property on the inputs that fix never considered: teardown, the credential
# -free path, and the generation counter.


def _patch_pool() -> Any:
    return patch(
        "aios.harness.runtime.require_pool",
        return_value=SimpleNamespace(acquire=lambda: _Acquire()),
    )


async def test_release_invalidates_persisted_egress_state() -> None:
    """A destroyed sandbox's hosts must not remain readable as LIVE state.

    ``release`` tears the sandbox down, so the persisted row now describes a
    sandbox that is gone. Before this, ``clear_session_egress`` had exactly one
    caller (the unobservable-provision path) and GET kept serving a dead
    sandbox's intercept set.
    """
    registry = SandboxRegistry(FakeBackend())
    registry._handles["sess_X"] = make_handle(session_id="sess_X")
    registry._last_used["sess_X"] = 0.0
    clear = AsyncMock()

    with (
        _patch_pool(),
        patch("aios.sandbox.registry.queries.clear_session_egress", clear),
        patch.object(registry, "_snapshot_and_remove", AsyncMock()),
    ):
        await registry.release("sess_X")

    clear.assert_awaited_once()
    assert clear.await_args is not None
    assert clear.await_args.args[1] == "sess_X"


async def test_stop_all_invalidates_every_live_session_egress_state() -> None:
    """Worker shutdown stops every container — no row still describes a live one."""
    backend = FakeBackend()
    registry = SandboxRegistry(backend)
    registry._handles["sess_A"] = make_handle(session_id="sess_A")
    registry._handles["sess_B"] = make_handle(session_id="sess_B")
    clear = AsyncMock()

    with (
        _patch_pool(),
        patch("aios.sandbox.registry.queries.clear_session_egress", clear),
    ):
        await registry.stop_all()

    cleared = {call.args[1] for call in clear.await_args_list}
    assert cleared == {"sess_A", "sess_B"}


async def test_evict_invalidates_persisted_egress_state() -> None:
    """``evict`` means the sandbox is already dead; its intercept set is not live."""
    registry = SandboxRegistry(FakeBackend())
    registry._handles["sess_X"] = make_handle(session_id="sess_X")
    registry._last_used["sess_X"] = 0.0
    clear = AsyncMock()

    with (
        _patch_pool(),
        patch("aios.sandbox.registry.queries.clear_session_egress", clear),
    ):
        registry.evict("sess_X")
        # evict is sync + fire-and-forget; drain the detached task.
        for task in list(registry._evict_proxy_stop_tasks):
            await task

    clear.assert_awaited_once()
    assert clear.await_args is not None
    assert clear.await_args.args[1] == "sess_X"


async def test_publish_failure_never_tears_down_a_healthy_sandbox() -> None:
    """The diagnostics write sits inside the provision try that destroys the container.

    A transient DB error on a purely OBSERVATIONAL write must not cost a
    healthy, fully provisioned sandbox. A missing row already reads as
    "not observable"; a destroyed sandbox is an outage.
    """
    registry = SandboxRegistry(FakeBackend())
    handle = make_handle(session_id="sess_X")

    with (
        _patch_pool(),
        patch(
            "aios.sandbox.registry.queries.stamp_session_egress",
            AsyncMock(side_effect=RuntimeError("pool exhausted")),
        ),
    ):
        # Must not raise.
        await registry._publish_session_egress(handle, [{"host": "a.example"}])
