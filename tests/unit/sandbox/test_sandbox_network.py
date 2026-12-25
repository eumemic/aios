"""Unit tests for :mod:`aios.sandbox.network`. The Docker subprocess
runner is patched so no real daemon is required."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any

import pytest

from aios.sandbox import network as sandbox_network
from aios.sandbox.network import (
    BROWSER_NETWORK_NAME,
    SANDBOX_NETWORK_NAME,
    WORKER_NETWORK_ALIAS,
    ensure_browser_network,
    ensure_sandbox_network,
    pin_hosts,
    resolve_host_gateway,
    resolve_network_alias_ipv4,
)

DockerResponder = Callable[[list[str]], tuple[int, bytes, bytes]]


def install_docker_responder(
    monkeypatch: pytest.MonkeyPatch, responder: DockerResponder
) -> list[list[str]]:
    """Patch the docker subprocess runner and return a log of argv lists.

    Each docker call is recorded in the returned list (callers can
    introspect order/contents) and routed through ``responder`` for the
    return triple.
    """
    calls: list[list[str]] = []

    async def fake_run(
        argv: list[str], *, timeout_s: float = 30.0, snapshot_timeout: bool = False
    ) -> tuple[int, bytes, bytes]:
        del timeout_s
        calls.append(list(argv))
        return responder(argv)

    monkeypatch.setattr(sandbox_network, "run_docker_cli", fake_run)
    return calls


# ── ensure_sandbox_network: on-host worker ───────────────────────────────────


class TestEnsureNetworkOnHost:
    """Worker running on the host (no /.dockerenv) — no self-connect."""

    @pytest.fixture(autouse=True)
    def _on_host(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sandbox_network, "is_running_in_container", lambda: False)

    async def test_existing_network_is_reused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def responder(argv: list[str]) -> tuple[int, bytes, bytes]:
            assert argv[:3] == ["docker", "network", "inspect"]
            return 0, b"[]", b""

        calls = install_docker_responder(monkeypatch, responder)
        await ensure_sandbox_network()

        # Only ``inspect`` runs (no create), and no connect.
        assert calls == [["docker", "network", "inspect", SANDBOX_NETWORK_NAME]]

    async def test_missing_network_is_created(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def responder(argv: list[str]) -> tuple[int, bytes, bytes]:
            if argv[:3] == ["docker", "network", "inspect"]:
                return 1, b"", b"Error: No such network"
            if argv[:3] == ["docker", "network", "create"]:
                return 0, b"netid\n", b""
            pytest.fail(f"unexpected argv: {argv}")

        calls = install_docker_responder(monkeypatch, responder)
        await ensure_sandbox_network()
        assert [c[:3] for c in calls] == [
            ["docker", "network", "inspect"],
            ["docker", "network", "create"],
        ]

    async def test_create_passes_ipv6_false(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """#1207: the network is created with ``--ipv6=false`` so the IPv4-only
        egress lockdown's no-IPv6 invariant is explicit at create time rather
        than resting on the Docker default. (This is the weakest of the three
        v6-disable changes — the load-bearing protection is the per-session
        ip6tables DROP — but the flag must be present on new creates.)"""

        def responder(argv: list[str]) -> tuple[int, bytes, bytes]:
            if argv[:3] == ["docker", "network", "inspect"]:
                return 1, b"", b"Error: No such network"
            if argv[:3] == ["docker", "network", "create"]:
                return 0, b"netid\n", b""
            pytest.fail(f"unexpected argv: {argv}")

        calls = install_docker_responder(monkeypatch, responder)
        await ensure_sandbox_network()
        create = next(c for c in calls if c[:3] == ["docker", "network", "create"])
        assert "--ipv6=false" in create
        # The network name is still the final positional argument.
        assert create[-1] == SANDBOX_NETWORK_NAME


# ── ensure_sandbox_network: in-container worker ──────────────────────────────


class TestEnsureNetworkInContainer:
    """Worker in container — self-connect with alias on the sandbox network."""

    @pytest.fixture(autouse=True)
    def _in_container(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sandbox_network, "is_running_in_container", lambda: True)
        monkeypatch.setattr(socket, "gethostname", lambda: "worker-abc")

    async def test_connects_self_with_alias_when_not_joined(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def responder(argv: list[str]) -> tuple[int, bytes, bytes]:
            if argv[:3] == ["docker", "network", "inspect"]:
                return 0, b"[]", b""  # network exists
            if argv[:2] == ["docker", "inspect"]:
                # container membership check -> not on network
                return 0, b"<nil>\n", b""
            if argv[:3] == ["docker", "network", "connect"]:
                return 0, b"", b""
            pytest.fail(f"unexpected argv: {argv}")

        calls = install_docker_responder(monkeypatch, responder)
        await ensure_sandbox_network()
        connect_calls = [c for c in calls if c[:3] == ["docker", "network", "connect"]]
        assert connect_calls == [
            [
                "docker",
                "network",
                "connect",
                "--alias",
                WORKER_NETWORK_ALIAS,
                SANDBOX_NETWORK_NAME,
                "worker-abc",
            ]
        ]

    async def test_skip_connect_when_already_joined(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def responder(argv: list[str]) -> tuple[int, bytes, bytes]:
            if argv[:3] == ["docker", "network", "inspect"]:
                return 0, b"[]", b""
            if argv[:2] == ["docker", "inspect"]:
                # container is already on the network — non-empty, non-<nil>
                return 0, b"map[Endpoint:abc]\n", b""
            pytest.fail(f"unexpected argv: {argv}")

        calls = install_docker_responder(monkeypatch, responder)
        await ensure_sandbox_network()
        assert not [c for c in calls if c[:3] == ["docker", "network", "connect"]]


# ── ensure_sandbox_network: failure modes ────────────────────────────────────


class TestEnsureNetworkFailures:
    @pytest.fixture(autouse=True)
    def _on_host(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sandbox_network, "is_running_in_container", lambda: False)

    async def test_create_race_resolved_by_reinspect(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A concurrent worker created the network between our inspect and
        our create — the re-inspect should resolve the apparent failure."""
        inspect_calls = 0

        def responder(argv: list[str]) -> tuple[int, bytes, bytes]:
            nonlocal inspect_calls
            if argv[:3] == ["docker", "network", "inspect"]:
                inspect_calls += 1
                if inspect_calls == 1:
                    return 1, b"", b"Error: No such network"
                return 0, b"[]", b""  # second inspect: now exists
            if argv[:3] == ["docker", "network", "create"]:
                return 1, b"", b"Error: network with name aios-sandbox already exists\n"
            pytest.fail(f"unexpected argv: {argv}")

        install_docker_responder(monkeypatch, responder)
        await ensure_sandbox_network()  # should not raise

    async def test_create_hard_failure_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def responder(argv: list[str]) -> tuple[int, bytes, bytes]:
            if argv[:3] == ["docker", "network", "inspect"]:
                return 1, b"", b"Error: No such network"
            if argv[:3] == ["docker", "network", "create"]:
                return 1, b"", b"Error: daemon unreachable\n"
            pytest.fail(f"unexpected argv: {argv}")

        install_docker_responder(monkeypatch, responder)
        with pytest.raises(RuntimeError, match="failed to create sandbox network"):
            await ensure_sandbox_network()


class TestEnsureConnectFailureInContainer:
    @pytest.fixture(autouse=True)
    def _in_container(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sandbox_network, "is_running_in_container", lambda: True)
        monkeypatch.setattr(socket, "gethostname", lambda: "worker-abc")

    async def test_connect_hard_failure_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def responder(argv: list[str]) -> tuple[int, bytes, bytes]:
            if argv[:3] == ["docker", "network", "inspect"]:
                return 0, b"[]", b""
            if argv[:2] == ["docker", "inspect"]:
                # not joined, before or after the failed connect
                return 0, b"<nil>\n", b""
            if argv[:3] == ["docker", "network", "connect"]:
                return 1, b"", b"Error: container not found\n"
            pytest.fail(f"unexpected argv: {argv}")

        install_docker_responder(monkeypatch, responder)
        with pytest.raises(RuntimeError, match="failed to join worker"):
            await ensure_sandbox_network()


# ── ensure_browser_network: ICC-off invariant (jarbot#106 §6.2) ──────────────


class TestEnsureBrowserNetwork:
    """The browser bridge must be created ICC-off, and — because create flags
    are inert for a pre-existing network — a live network whose ICC option is
    not ``"false"`` must hard-fail the worker rather than run browser
    containers on an open bridge."""

    async def test_creates_with_icc_disabled(self, monkeypatch: pytest.MonkeyPatch) -> None:
        state = {"created": False}

        def responder(argv: list[str]) -> tuple[int, bytes, bytes]:
            if argv[:3] == ["docker", "network", "inspect"] and "--format" not in argv:
                return (0, b"[]", b"") if state["created"] else (1, b"", b"not found\n")
            if argv[:3] == ["docker", "network", "create"]:
                state["created"] = True
                return 0, b"", b""
            if argv[:3] == ["docker", "network", "inspect"] and "--format" in argv:
                return 0, b"false\n", b""
            pytest.fail(f"unexpected argv: {argv}")

        calls = install_docker_responder(monkeypatch, responder)
        await ensure_browser_network()

        create = next(c for c in calls if c[:3] == ["docker", "network", "create"])
        assert "-o" in create
        assert "com.docker.network.bridge.enable_icc=false" in create
        assert create[-1] == BROWSER_NETWORK_NAME

    async def test_existing_icc_off_network_is_accepted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def responder(argv: list[str]) -> tuple[int, bytes, bytes]:
            if argv[:3] == ["docker", "network", "inspect"] and "--format" in argv:
                return 0, b"false\n", b""
            if argv[:3] == ["docker", "network", "inspect"]:
                return 0, b"[]", b""
            pytest.fail(f"unexpected argv: {argv}")

        calls = install_docker_responder(monkeypatch, responder)
        await ensure_browser_network()
        assert not any(c[:3] == ["docker", "network", "create"] for c in calls)

    async def test_existing_icc_open_network_hard_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A pre-existing ``aios-browser`` with ICC on (older deploy, hand-made
        network) must fail the worker loudly — the create flag cannot fix it
        and the network must never be torn down while containers run."""

        def responder(argv: list[str]) -> tuple[int, bytes, bytes]:
            if argv[:3] == ["docker", "network", "inspect"] and "--format" in argv:
                return 0, b"<no value>\n", b""
            if argv[:3] == ["docker", "network", "inspect"]:
                return 0, b"[]", b""
            pytest.fail(f"unexpected argv: {argv}")

        install_docker_responder(monkeypatch, responder)
        with pytest.raises(RuntimeError, match="inter-container communication enabled"):
            await ensure_browser_network()

    async def test_existing_ipv6_enabled_network_hard_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A pre-existing ``aios-browser`` with IPv6 enabled must fail the worker:
        the browser egress lockdown is IPv4-only, so a v6 route would bypass it,
        and ``--ipv6=false`` is inert on an already-existing network. ICC is off
        here, so the (earlier) ICC check passes and the v6 check is what fires."""

        def responder(argv: list[str]) -> tuple[int, bytes, bytes]:
            if argv[:3] == ["docker", "network", "inspect"] and "--format" in argv:
                fmt = argv[argv.index("--format") + 1]
                if ".EnableIPv6" in fmt:
                    return 0, b"true\n", b""
                return 0, b"false\n", b""  # ICC option is 'false' — ICC check passes
            if argv[:3] == ["docker", "network", "inspect"]:
                return 0, b"[]", b""
            pytest.fail(f"unexpected argv: {argv}")

        install_docker_responder(monkeypatch, responder)
        with pytest.raises(RuntimeError, match="IPv6 enabled"):
            await ensure_browser_network()


# ── resolve_host_gateway: operator-controlled --add-host address ─────────────


class TestResolveHostGateway:
    """The worker, not the tenant netns, learns what ``host-gateway`` means."""

    @pytest.fixture(autouse=True)
    def _reset_cache(self) -> Iterator[None]:
        sandbox_network._host_gateway_ip = None
        yield
        sandbox_network._host_gateway_ip = None

    @staticmethod
    def _image(monkeypatch: pytest.MonkeyPatch, image: str = "aios-sandbox:test") -> None:
        monkeypatch.setattr(
            sandbox_network, "get_settings", lambda: SimpleNamespace(docker_image=image)
        )

    async def test_reads_the_probe_alias_and_caches(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._image(monkeypatch)
        hosts = f"127.0.0.1\tlocalhost\n192.168.65.2\t{sandbox_network._HOST_GATEWAY_PROBE_ALIAS}\n"

        def responder(argv: list[str]) -> tuple[int, bytes, bytes]:
            assert argv[:5] == ["docker", "run", "--rm", "--network", "none"]
            assert f"{sandbox_network._HOST_GATEWAY_PROBE_ALIAS}:host-gateway" in argv
            assert argv[-2:] == ["aios-sandbox:test", "/etc/hosts"]
            return 0, hosts.encode(), b""

        calls = install_docker_responder(monkeypatch, responder)
        assert await resolve_host_gateway() == "192.168.65.2"
        assert await resolve_host_gateway() == "192.168.65.2"
        assert len(calls) == 1

    async def test_probe_failure_fails_hard(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._image(monkeypatch)

        def responder(argv: list[str]) -> tuple[int, bytes, bytes]:
            del argv
            return 1, b"", b"Error: image not found\n"

        install_docker_responder(monkeypatch, responder)
        with pytest.raises(RuntimeError, match="host-gateway probe failed"):
            await resolve_host_gateway()

    async def test_missing_alias_fails_hard(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._image(monkeypatch)

        def responder(argv: list[str]) -> tuple[int, bytes, bytes]:
            del argv
            return 0, b"127.0.0.1\tlocalhost\n", b""

        install_docker_responder(monkeypatch, responder)
        with pytest.raises(RuntimeError, match="wrote no"):
            await resolve_host_gateway()

    async def test_non_ipv4_substitution_fails_hard(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._image(monkeypatch)
        hosts = f"2001:db8::1\t{sandbox_network._HOST_GATEWAY_PROBE_ALIAS}\n"

        def responder(argv: list[str]) -> tuple[int, bytes, bytes]:
            del argv
            return 0, hosts.encode(), b""

        install_docker_responder(monkeypatch, responder)
        with pytest.raises(ValueError):
            await resolve_host_gateway()


class TestResolveNetworkAliasIPv4:
    """runsc cannot reach Docker's embedded DNS: the alias is resolved HERE
    from the endpoints Docker recorded, and baked into /etc/hosts."""

    @staticmethod
    def _endpoint(aliases: list[str] | None = None, address: str = "172.18.0.2") -> bytes:
        return json.dumps(
            {SANDBOX_NETWORK_NAME: {"Aliases": aliases, "IPAddress": address}}
        ).encode()

    async def test_reads_the_endpoint_publishing_the_alias(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def responder(argv: list[str]) -> tuple[int, bytes, bytes]:
            if argv[1] == "ps":
                assert f"network={SANDBOX_NETWORK_NAME}" in argv
                return 0, b"aaa\nbbb\n", b""
            assert argv[:2] == ["docker", "inspect"]
            assert argv[-2:] == ["aaa", "bbb"]
            # First container is some other sandbox; the worker is second.
            return (
                0,
                self._endpoint(["some-sandbox"])
                + b"\n"
                + self._endpoint([WORKER_NETWORK_ALIAS], "172.18.0.9")
                + b"\n",
                b"",
            )

        install_docker_responder(monkeypatch, responder)
        assert await resolve_network_alias_ipv4(WORKER_NETWORK_ALIAS) == "172.18.0.9"

    async def test_dns_names_field_also_publishes_the_alias(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Engine 25+ records network aliases under ``DNSNames``."""

        def responder(argv: list[str]) -> tuple[int, bytes, bytes]:
            if argv[1] == "ps":
                return 0, b"aaa\n", b""
            record = json.dumps(
                {
                    SANDBOX_NETWORK_NAME: {
                        "Aliases": None,
                        "DNSNames": [WORKER_NETWORK_ALIAS, "worker-1"],
                        "IPAddress": "172.18.0.4",
                    }
                }
            ).encode()
            return 0, record + b"\n", b""

        install_docker_responder(monkeypatch, responder)
        assert await resolve_network_alias_ipv4(WORKER_NETWORK_ALIAS) == "172.18.0.4"

    async def test_no_container_claims_the_alias(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def responder(argv: list[str]) -> tuple[int, bytes, bytes]:
            if argv[1] == "ps":
                return 0, b"aaa\n", b""
            return 0, self._endpoint(["some-sandbox"]) + b"\n", b""

        install_docker_responder(monkeypatch, responder)
        assert await resolve_network_alias_ipv4(WORKER_NETWORK_ALIAS) is None

    async def test_empty_network_needs_no_inspect(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def responder(argv: list[str]) -> tuple[int, bytes, bytes]:
            assert argv[1] == "ps"
            return 0, b"\n", b""

        calls = install_docker_responder(monkeypatch, responder)
        assert await resolve_network_alias_ipv4(WORKER_NETWORK_ALIAS) is None
        assert len(calls) == 1

    async def test_degenerate_records_do_not_poison_the_batch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A vanished container makes inspect exit nonzero and drop lines; the
        worker line that DID come back still answers. Null/odd records are
        skipped rather than raising."""

        def responder(argv: list[str]) -> tuple[int, bytes, bytes]:
            if argv[1] == "ps":
                return 0, b"aaa\nbbb\nccc\nddd\n", b""
            lines = [
                b"not json",
                b"null",
                json.dumps({SANDBOX_NETWORK_NAME: {"Aliases": [WORKER_NETWORK_ALIAS]}}).encode(),
                self._endpoint([WORKER_NETWORK_ALIAS], "172.18.0.7"),
            ]
            return 1, b"\n".join(lines) + b"\n", b"Error: No such object: ddd\n"

        install_docker_responder(monkeypatch, responder)
        assert await resolve_network_alias_ipv4(WORKER_NETWORK_ALIAS) == "172.18.0.7"

    async def test_container_listing_failure_fails_hard(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def responder(argv: list[str]) -> tuple[int, bytes, bytes]:
            del argv
            return 1, b"", b"Error: No such network\n"

        install_docker_responder(monkeypatch, responder)
        with pytest.raises(RuntimeError, match="listing containers on network"):
            await resolve_network_alias_ipv4(WORKER_NETWORK_ALIAS)


class TestPinHosts:
    """Each name is resolved once, to one address, for the life of a sandbox."""

    @staticmethod
    def _answer(monkeypatch: pytest.MonkeyPatch, answers: dict[str, list[str]]) -> None:
        def getaddrinfo(host: str, port: object, family: int, type: int) -> list[Any]:
            assert family == socket.AF_INET
            if host not in answers:
                raise socket.gaierror(socket.EAI_NONAME, "unknown")
            return [(family, type, 6, "", (address, 0)) for address in answers[host]]

        monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)

    async def test_one_address_per_name_and_a_miss_is_left_out(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._answer(monkeypatch, {"a.example": ["8.8.8.8", "8.8.4.4"], "b.example": ["1.1.1.1"]})
        assert await pin_hosts(["b.example", "gone.example", "a.example"]) == {
            "a.example": "8.8.8.8",
            "b.example": "1.1.1.1",
        }

    async def test_a_private_address_is_never_pinned(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The worker can resolve names on networks the sandbox is not on, such as
        another container's. Those stay for the sandbox's own network to answer."""
        self._answer(
            monkeypatch,
            {"database": ["172.18.0.2"], "mixed.example": ["10.0.0.9", "8.8.8.8"]},
        )
        assert await pin_hosts(["database", "mixed.example"]) == {"mixed.example": "8.8.8.8"}

    async def test_a_name_that_never_answers_holds_up_nothing_else(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Neither the other names nor the threads the rest of the worker uses."""
        release = threading.Event()

        def getaddrinfo(host: str, port: object, family: int, type: int) -> list[Any]:
            if host.startswith("slow"):
                release.wait(30)
            return [(family, type, 6, "", ("8.8.8.8", 0))]

        monkeypatch.setattr(sandbox_network, "_PIN_TIMEOUT_S", 0.05)
        monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))
        try:
            async with asyncio.timeout(5):
                slow = [f"slow{n}.example" for n in range(3)]
                assert await pin_hosts([*slow, "a.example"]) == {"a.example": "8.8.8.8"}
                await asyncio.to_thread(lambda: None)
        finally:
            release.set()
