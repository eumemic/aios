"""Unit tests for the TLS-terminating secret-egress proxy.

Boots a real :class:`SecretEgressProxy` (so we exercise the actual asyncio
TLS server, the sni_callback leaf-mint, and h11 framing), terminates TLS with
a leaf the test client trusts via the aios egress CA, and mocks the upstream
httpx transport so requests never leave the test process. DNS resolution is
monkeypatched to a fixed sentinel IP so the SSRF pin proceeds to the mock
without real lookups.

No docker, no real upstream host, no real secret egress.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import socket
import ssl
import struct
import tempfile
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from datetime import UTC, datetime
from typing import Any, cast

import h11
import httpx
import pytest
from cryptography.hazmat.primitives import serialization
from structlog.testing import capture_logs

from aios import pinned_transport
from aios.crypto.vault import CryptoBox
from aios.harness import runtime
from aios.pinned_transport import resolve_pinned_ip
from aios.sandbox import secret_egress_proxy as sep
from aios.sandbox.egress_ca import get_egress_ca, mint_server_leaf
from aios.sandbox.secret_egress_proxy import (
    PLACEHOLDER_SUBSTITUTION_FAILED_CODE,
    PLACEHOLDER_SUBSTITUTION_FAILED_HEADER,
    PLACEHOLDER_SUBSTITUTION_FAILED_STATUS,
    SecretEgressProxy,
    _path_within_prefix,
    _request_path,
)
from aios.services.vaults import SECRET_PLACEHOLDER_PREFIX, ResolvedEnvVarCredential
from tests.helpers.responses import packed, unread

SEED = bytes(range(32))
# TEST-NET-3 sentinel: what the monkeypatched resolver pins to. Never dialed
# (the upstream transport is mocked); used to prove the URL targets the
# resolved IP, not the hostname.
PINNED_IP = "203.0.113.5"


def _ph(tag: str) -> str:
    """A placeholder token shaped like the real ones (prefix + 32 hex chars)."""
    return SECRET_PLACEHOLDER_PREFIX + (tag * 32)[:32]


def _cred(
    secret_name: str, secret_value: str, allowed_hosts: tuple[str, ...], placeholder: str
) -> ResolvedEnvVarCredential:
    return ResolvedEnvVarCredential(
        credential_id="cred_" + secret_name,
        secret_name=secret_name,
        secret_value=secret_value,
        allowed_hosts=allowed_hosts,
        updated_at=datetime.now(UTC),
        placeholder=placeholder,
    )


def _fixed_resolver(ip: str | None) -> Callable[[str, int], Awaitable[str | None]]:
    async def _resolve(host: str, port: int) -> str | None:
        return ip

    return _resolve


@pytest.fixture
def crypto_box_runtime() -> Iterator[None]:
    prev = runtime.crypto_box
    runtime.crypto_box = CryptoBox(SEED)
    try:
        yield
    finally:
        runtime.crypto_box = prev


def _mock_upstream(captured: list[httpx.Request]) -> httpx.MockTransport:
    async def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return unread(httpx.Response(200, headers={"x-upstream": "ok"}, content=b"upstream-body"))

    return httpx.MockTransport(handler)


async def _boot(
    creds: list[ResolvedEnvVarCredential], transport: httpx.MockTransport
) -> SecretEgressProxy:
    proxy = SecretEgressProxy(creds)
    await proxy._client.aclose()
    proxy._client = httpx.AsyncClient(transport=transport)
    await proxy.start()
    return proxy


def _client_ctx() -> ssl.SSLContext:
    """A client trust store containing only the aios egress CA."""
    return ssl.create_default_context(cadata=get_egress_ca().cert_pem)


async def _echo_once(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        writer.write(await reader.read(4096))
        await writer.drain()
    finally:
        writer.close()
        await writer.wait_closed()


async def _request(
    proxy: SecretEgressProxy,
    sni: str | None,
    path: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    content: bytes | None = None,
) -> httpx.Response:
    """One TLS request to the proxy presenting ``sni`` (or no SNI) as the host."""
    extensions = {"sni_hostname": sni} if sni is not None else {}
    async with httpx.AsyncClient(verify=_client_ctx()) as client:
        return await client.request(
            method,
            f"https://127.0.0.1:{proxy.port}{path}",
            headers=headers or {},
            content=content,
            extensions=extensions,
        )


# A single bare-host credential reused by most forwarding tests.
PH_GH = _ph("a")

ProxyAndCapture = tuple[SecretEgressProxy, list[httpx.Request]]
MakeProxy = Callable[..., Awaitable[ProxyAndCapture]]


@pytest.fixture
async def make_proxy(
    crypto_box_runtime: None, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[MakeProxy]:
    """Boot a proxy with a fixed resolver + mock upstream and stop every proxy
    it hands out at teardown. ``resolver_ip=None`` exercises the SSRF block;
    a custom ``transport`` exercises upstream behavior."""
    started: list[SecretEgressProxy] = []

    async def _make(
        creds: list[ResolvedEnvVarCredential],
        *,
        resolver_ip: str | None = PINNED_IP,
        transport: httpx.MockTransport | None = None,
        max_body_bytes: int | None = None,
    ) -> ProxyAndCapture:
        monkeypatch.setattr(sep, "_resolve_pinned_ip", _fixed_resolver(resolver_ip))
        captured: list[httpx.Request] = []
        proxy = await _boot(creds, transport or _mock_upstream(captured))
        if max_body_bytes is not None:
            # The cap is snapshotted from settings at construction; override the
            # stored int so a test can drive an over-cap body without uploading
            # the full default 100 MiB.
            proxy._max_body_bytes = max_body_bytes
        started.append(proxy)
        return proxy, captured

    yield _make
    for proxy in started:
        await proxy.stop()


@pytest.fixture
async def gh_proxy(make_proxy: MakeProxy) -> ProxyAndCapture:
    return await make_proxy([_cred("GH_TOKEN", "ghp_REALSECRET", ("api.allowed.test",), PH_GH)])


def _assert_refused(response: httpx.Response, captured: list[httpx.Request]) -> None:
    """The substitution-failure contract (eumemic/eumemic-ops#331 fix B).

    Asserts BOTH halves that make the failure actionable: a distinguishable,
    machine-readable refusal to the caller, AND — the security half — that the
    literal placeholder never reached the upstream. ``captured`` is the mock
    transport's request log, so an empty log proves no upstream request was
    ever opened, not merely that the body was rewritten.
    """
    assert response.status_code == PLACEHOLDER_SUBSTITUTION_FAILED_STATUS
    assert response.status_code != 401, "must never be conflatable with an upstream 401"
    assert (
        response.headers[PLACEHOLDER_SUBSTITUTION_FAILED_HEADER]
        == PLACEHOLDER_SUBSTITUTION_FAILED_CODE
    )
    assert "placeholder substitution failed" in response.text
    assert captured == [], "the literal placeholder must NOT be transmitted upstream"
    assert SECRET_PLACEHOLDER_PREFIX not in response.text.replace(
        "AIOS_SECRET_PLACEHOLDER_*", ""
    ), "the refusal body must not echo a concrete placeholder token"


class TestPathHelpers:
    def test_request_path_strips_query_and_fragment(self) -> None:
        assert _request_path("/a/b?x=1&y=2") == "/a/b"
        assert _request_path("/a/b#frag") == "/a/b"
        assert _request_path("/a/b?x=1#f") == "/a/b"
        assert _request_path("/a/b") == "/a/b"

    @pytest.mark.parametrize(
        "path,expected",
        [
            ("/repos/eumemic", True),
            ("/repos/eumemic/", True),
            ("/repos/eumemic/x", True),
            ("/repos/eumemic/git/ref/heads%2Ffoo", True),  # encoded slash inside subtree
            ("/repos/eumemic-evil", False),  # segment boundary
            ("/repos/eumemic-evil/x", False),
            ("/repos/other", False),
            ("/repos/eumemic/../../gists", False),  # dot climb-out
            ("/repos/eumemic/%2e%2e/x", False),  # encoded dot climb-out
            ("/repos/eumemic/..%2fgists", False),  # encoded-slash dot climb-out
            ("/repos/eumemic/x/../y", False),  # interior dot-segment
        ],
    )
    def test_path_within_prefix(self, path: str, expected: bool) -> None:
        assert _path_within_prefix("/repos/eumemic", path) is expected


class TestSwapForwarding:
    async def test_swap_in_authorization_header(
        self, gh_proxy: tuple[SecretEgressProxy, list[httpx.Request]]
    ) -> None:
        proxy, captured = gh_proxy
        r = await _request(
            proxy, "api.allowed.test", "/user", headers={"Authorization": f"Bearer {PH_GH}"}
        )
        assert r.status_code == 200
        assert captured[0].headers["authorization"] == "Bearer ghp_REALSECRET"

    async def test_swap_in_arbitrary_header(
        self, gh_proxy: tuple[SecretEgressProxy, list[httpx.Request]]
    ) -> None:
        proxy, captured = gh_proxy
        await _request(proxy, "api.allowed.test", "/x", headers={"X-Api-Key": PH_GH})
        assert captured[0].headers["x-api-key"] == "ghp_REALSECRET"

    async def test_swap_in_body(
        self, gh_proxy: tuple[SecretEgressProxy, list[httpx.Request]]
    ) -> None:
        proxy, captured = gh_proxy
        await _request(
            proxy,
            "api.allowed.test",
            "/x",
            method="POST",
            content=f'{{"token":"{PH_GH}"}}'.encode(),
        )
        assert captured[0].content == b'{"token":"ghp_REALSECRET"}'

    async def test_url_path_and_query_not_swapped_and_therefore_refused(
        self, gh_proxy: tuple[SecretEgressProxy, list[httpx.Request]]
    ) -> None:
        """The request target is still never SWAPPED — but it is no longer
        forwarded either (eumemic/eumemic-ops#331).

        This test previously pinned the placeholder riding through the URL
        verbatim. That is exactly the leak: an unswappable placeholder in a
        path or query parameter reaches the upstream LITERALLY, and (worse) a
        sandbox that puts a credential in ``?access_token=`` gets it
        transmitted in the clear to the real host. Since the target cannot be
        swapped, the only safe handling is refusal, so the residual fence scans
        it too and no upstream connection is opened.
        """
        proxy, captured = gh_proxy
        res = await _request(proxy, "api.allowed.test", f"/v1/{PH_GH}?token={PH_GH}")

        assert res.status_code == 421
        assert res.headers["x-aios-egress-error"] == "placeholder_substitution_failed"
        assert captured == [], "an unswappable URL placeholder must never be forwarded"

    async def test_pins_resolved_ip_and_keeps_sni_on_hostname(
        self, gh_proxy: tuple[SecretEgressProxy, list[httpx.Request]]
    ) -> None:
        proxy, captured = gh_proxy
        await _request(proxy, "api.allowed.test", "/x")
        # Rebind-safe pin: the URL targets the resolved IP, but SNI +
        # verification + Host stay on the hostname.
        assert captured[0].url.host == PINNED_IP
        assert captured[0].extensions["sni_hostname"] == "api.allowed.test"
        assert captured[0].headers["host"] == "api.allowed.test"

    async def test_response_body_streamed_back(
        self, gh_proxy: tuple[SecretEgressProxy, list[httpx.Request]]
    ) -> None:
        proxy, _ = gh_proxy
        r = await _request(proxy, "api.allowed.test", "/x")
        assert r.content == b"upstream-body"
        assert r.headers["x-upstream"] == "ok"

    async def test_keepalive_disabled_so_sni_is_per_request(self, crypto_box_runtime: None) -> None:
        # F2: pooled connections key on IP-origin only and ignore a later
        # request's sni_hostname on reuse; a zero keepalive cap forces a fresh
        # handshake per request so two allowed hosts sharing a pinned IP can't
        # ride one another's verified TLS session.
        proxy = SecretEgressProxy([])
        try:
            assert proxy._client._transport._pool._max_keepalive_connections == 0  # type: ignore[attr-defined]
        finally:
            await proxy._client.aclose()


def _basic(user: str, password: str) -> str:
    """An ``Authorization: Basic <b64>`` header value for ``user:password``.

    UTF-8 per RFC 7617 (the proxy's charset), so a non-ASCII credential survives
    the encode/decode round-trip.
    """
    token = base64.b64encode(f"{user}:{password}".encode()).decode("ascii")
    return f"Basic {token}"


def _decode_basic(value: str) -> str:
    """Decode an ``Authorization: Basic <b64>`` header to its ``user:pass`` (UTF-8)."""
    scheme, token = value.split(" ", 1)
    assert scheme == "Basic"
    return base64.b64decode(token).decode()


class TestBasicAuthSwap:
    """git-over-HTTPS / ``curl -u`` carry the credential as
    ``Authorization: Basic base64("user:placeholder")`` — base64 hides the
    placeholder from the literal-substring swap (#1134). The proxy must decode,
    swap, and re-encode so the remote receives the real secret.
    """

    async def test_basic_auth_placeholder_swapped_after_decode(
        self, gh_proxy: tuple[SecretEgressProxy, list[httpx.Request]]
    ) -> None:
        proxy, captured = gh_proxy
        # x-access-token:$GITHUB_TOKEN is git's HTTPS-auth shape.
        header = _basic("x-access-token", PH_GH)
        # Sanity: the placeholder is NOT a literal substring of the b64 header,
        # so a raw .replace() would be a no-op (this is the bug).
        assert PH_GH not in header
        r = await _request(proxy, "api.allowed.test", "/x", headers={"Authorization": header})
        assert r.status_code == 200
        out = captured[0].headers["authorization"]
        assert _decode_basic(out) == "x-access-token:ghp_REALSECRET"
        # The real secret must never leave as a placeholder.
        assert PH_GH not in _decode_basic(out)

    async def test_basic_auth_non_latin1_secret_round_trips(self, make_proxy: MakeProxy) -> None:
        # A vault secret accepts any UTF-8 string, but the Basic-auth re-encode used
        # latin-1 — which raises UnicodeEncodeError on any non-Latin-1 codepoint,
        # crashing the request into a TLS reset. RFC 7617's default charset is UTF-8;
        # the swap must round-trip a Unicode secret unharmed.
        secret = "ghp_\U0001f511_secret"  # 🔑 — outside latin-1 (U+1F511)
        proxy, captured = await make_proxy(
            [_cred("GH_TOKEN", secret, ("api.allowed.test",), PH_GH)]
        )
        header = _basic("x-access-token", PH_GH)
        r = await _request(proxy, "api.allowed.test", "/x", headers={"Authorization": header})
        assert r.status_code == 200
        assert _decode_basic(captured[0].headers["authorization"]) == f"x-access-token:{secret}"

    async def test_basic_auth_placeholder_in_username(
        self, gh_proxy: tuple[SecretEgressProxy, list[httpx.Request]]
    ) -> None:
        proxy, captured = gh_proxy
        header = _basic(PH_GH, "x-oauth-basic")
        await _request(proxy, "api.allowed.test", "/x", headers={"Authorization": header})
        out = captured[0].headers["authorization"]
        assert _decode_basic(out) == "ghp_REALSECRET:x-oauth-basic"

    async def test_bearer_auth_still_swapped_literally(
        self, gh_proxy: tuple[SecretEgressProxy, list[httpx.Request]]
    ) -> None:
        # Non-Basic schemes keep the existing literal-substring swap.
        proxy, captured = gh_proxy
        await _request(
            proxy, "api.allowed.test", "/x", headers={"Authorization": f"Bearer {PH_GH}"}
        )
        assert captured[0].headers["authorization"] == "Bearer ghp_REALSECRET"

    async def test_malformed_basic_value_falls_through_to_literal_swap(
        self, gh_proxy: tuple[SecretEgressProxy, list[httpx.Request]]
    ) -> None:
        # Not valid base64 → fall through to the literal swap rather than mangle.
        proxy, captured = gh_proxy
        await _request(
            proxy, "api.allowed.test", "/x", headers={"Authorization": f"Basic not-b64-{PH_GH}"}
        )
        assert captured[0].headers["authorization"] == "Basic not-b64-ghp_REALSECRET"

    async def test_basic_auth_outside_prefix_is_refused(self, make_proxy: MakeProxy) -> None:
        # Outside the prefix → no swap fires. Pre-#331 the placeholder rode
        # through verbatim inside the Basic blob; now the request is refused.
        # This is the case a raw substring scan would MISS — base64 shifts the
        # byte boundaries, so the fence must decode Basic before scanning.
        proxy, captured = await make_proxy(
            [_cred("GH_TOKEN", "ghp_REALSECRET", ("api.allowed.test/repos/ok",), PH_GH)]
        )
        header = _basic("x-access-token", PH_GH)
        res = await _request(
            proxy, "api.allowed.test", "/repos/nope", headers={"Authorization": header}
        )
        _assert_refused(res, captured)


class TestPathGating:
    @pytest.fixture
    async def repo_proxy(self, make_proxy: MakeProxy) -> ProxyAndCapture:
        return await make_proxy(
            [_cred("GH_TOKEN", "ghp_REALSECRET", ("api.allowed.test/repos/eumemic",), PH_GH)]
        )

    @pytest.mark.parametrize("path", ["/repos/eumemic", "/repos/eumemic/x"])
    async def test_swaps_within_prefix(
        self, repo_proxy: tuple[SecretEgressProxy, list[httpx.Request]], path: str
    ) -> None:
        proxy, captured = repo_proxy
        await _request(proxy, "api.allowed.test", path, headers={"Authorization": PH_GH})
        assert captured[0].headers["authorization"] == "ghp_REALSECRET"

    @pytest.mark.parametrize("path", ["/repos/eumemic-evil", "/repos/other"])
    async def test_refused_outside_prefix(
        self, repo_proxy: tuple[SecretEgressProxy, list[httpx.Request]], path: str
    ) -> None:
        # Path gate fails → no swap. The gate's SECURITY behaviour is unchanged
        # (the secret is still never sent outside its prefix); what changes is
        # that the placeholder is no longer sent either.
        proxy, captured = repo_proxy
        res = await _request(proxy, "api.allowed.test", path, headers={"Authorization": PH_GH})
        _assert_refused(res, captured)

    async def test_dot_segment_climbout_is_refused(
        self, repo_proxy: tuple[SecretEgressProxy, list[httpx.Request]]
    ) -> None:
        proxy, captured = repo_proxy
        res = await _request(
            proxy,
            "api.allowed.test",
            "/repos/eumemic/../../gists",
            headers={"Authorization": PH_GH},
        )
        _assert_refused(res, captured)

    async def test_mixed_case_stored_host_terminates_and_swaps(self, make_proxy: MakeProxy) -> None:
        # F1: parse_allowed_host_entry stores the host as-given; the proxy must
        # lowercase it so a legitimately allowed mixed-case host doesn't fail
        # closed and the swap still fires for a lowercase SNI.
        proxy, captured = await make_proxy(
            [_cred("GH_TOKEN", "ghp_REALSECRET", ("API.Allowed.Test",), PH_GH)]
        )
        assert proxy._allowed_hosts == frozenset({"api.allowed.test"})
        await _request(proxy, "api.allowed.test", "/x", headers={"Authorization": PH_GH})
        assert captured[0].headers["authorization"] == "ghp_REALSECRET"

    async def test_unauthorized_host_is_refused_not_leaked(self, make_proxy: MakeProxy) -> None:
        # Two allow-set hosts (so TLS terminates for both); a placeholder for
        # host A sent to host B does not swap (B has no matching cred).
        # Pre-#331 it rode through raw — i.e. host A's placeholder was handed
        # to an unrelated host B. Now B never sees it.
        proxy, captured = await make_proxy(
            [
                _cred("A_TOKEN", "secret_A", ("api.a.test",), PH_GH),
                _cred("B_TOKEN", "secret_B", ("api.b.test",), _ph("b")),
            ]
        )
        res = await _request(proxy, "api.b.test", "/x", headers={"Authorization": PH_GH})
        _assert_refused(res, captured)


class TestFailClosed:
    async def test_unrecognized_sni_blind_relays_under_unrestricted(
        self, crypto_box_runtime: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        upstream_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        cert, key = mint_server_leaf(get_egress_ca(), "collateral.test")
        pem = cert.public_bytes(serialization.Encoding.PEM) + key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
        with tempfile.NamedTemporaryFile() as fh:
            fh.write(pem)
            fh.flush()
            upstream_ctx.load_cert_chain(fh.name)
        upstream = await asyncio.start_server(
            lambda r, w: asyncio.create_task(_echo_once(r, w)), "127.0.0.1", 0, ssl=upstream_ctx
        )
        port = upstream.sockets[0].getsockname()[1]
        monkeypatch.setattr(sep, "_UPSTREAM_PORT", port)
        monkeypatch.setattr(sep, "_resolve_pinned_ip", _fixed_resolver("127.0.0.1"))
        proxy = SecretEgressProxy(
            [_cred("GH_TOKEN", "s", ("credential.test",), PH_GH)],
            networking_mode="unrestricted",
            owner_id="sess_collision",
        )
        await proxy.start()
        try:
            reader, writer = await asyncio.open_connection(
                "127.0.0.1", proxy.port, ssl=_client_ctx(), server_hostname="collateral.test"
            )
            writer.write(b"same-ip-different-sni")
            await writer.drain()
            assert await reader.readexactly(21) == b"same-ip-different-sni"
            writer.close()
            await writer.wait_closed()
        finally:
            await proxy.stop()
            upstream.close()
            await upstream.wait_closed()

    async def _relay_probe(self, monkeypatch: pytest.MonkeyPatch, mode: str) -> tuple[bool, int]:
        """Drive one unrecognized-SNI connection at ``mode``.

        Returns ``(relayed, upstream_connections)``. ``relayed`` is True when
        the ClientHello was blind-relayed to the collateral upstream (the
        permissive path); False when the proxy refused (the strict path).
        """
        upstream_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        cert, key = mint_server_leaf(get_egress_ca(), "collateral.test")
        pem = cert.public_bytes(serialization.Encoding.PEM) + key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
        with tempfile.NamedTemporaryFile() as fh:
            fh.write(pem)
            fh.flush()
            upstream_ctx.load_cert_chain(fh.name)
        hits = 0

        async def _count(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
            nonlocal hits
            hits += 1
            await _echo_once(r, w)

        upstream = await asyncio.start_server(
            lambda r, w: asyncio.create_task(_count(r, w)), "127.0.0.1", 0, ssl=upstream_ctx
        )
        port = upstream.sockets[0].getsockname()[1]
        monkeypatch.setattr(sep, "_UPSTREAM_PORT", port)
        monkeypatch.setattr(sep, "_resolve_pinned_ip", _fixed_resolver("127.0.0.1"))
        proxy = SecretEgressProxy(
            [_cred("GH_TOKEN", "s", ("credential.test",), PH_GH)],
            networking_mode=cast(Any, mode),
            owner_id="sess_probe",
        )
        await proxy.start()
        try:
            reader, writer = await asyncio.open_connection(
                "127.0.0.1", proxy.port, ssl=_client_ctx(), server_hostname="collateral.test"
            )
        except (ssl.SSLError, ConnectionResetError, EOFError, OSError):
            return False, hits
        try:
            writer.write(b"same-ip-different-sni")
            await writer.drain()
            echoed = await asyncio.wait_for(reader.readexactly(21), 5)
            return echoed == b"same-ip-different-sni", hits
        except (
            TimeoutError,
            asyncio.IncompleteReadError,
            ssl.SSLError,
            ConnectionResetError,
            OSError,
        ):
            return False, hits
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()
            await proxy.stop()
            upstream.close()
            await upstream.wait_closed()

    async def test_unknown_networking_mode_is_strict(
        self, crypto_box_runtime: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A mode that is neither ``limited`` nor ``unrestricted`` must get the
        STRICT path.

        ``Literal`` is an annotation, not a runtime check: a typo, a
        mis-deserialized field, or a future mode reaches the constructor as an
        arbitrary string. At a credential-exfiltration boundary the unknown
        case must fail closed, not blind-relay.
        """
        relayed, upstream_hits = await self._relay_probe(monkeypatch, "frobnicated-egress")
        assert not relayed, "unknown networking mode was blind-relayed (permissive)"
        assert upstream_hits == 0, "unknown mode reached the collateral upstream"

    async def test_explicit_unrestricted_still_relays_positive_control(
        self, crypto_box_runtime: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """POSITIVE CONTROL: a legitimately Unrestricted environment must still
        blind-relay a colliding SNI (the whole point of #2034). Without this,
        "unknown is strict" would pass on a build that blocks everything."""
        relayed, upstream_hits = await self._relay_probe(monkeypatch, "unrestricted")
        assert relayed, "explicitly unrestricted mode failed to relay"
        assert upstream_hits == 1

    async def test_limited_mode_is_strict_regression(
        self, crypto_box_runtime: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Limited stays fail-closed (unchanged behavior)."""
        relayed, upstream_hits = await self._relay_probe(monkeypatch, "limited")
        assert not relayed
        assert upstream_hits == 0

    @pytest.mark.parametrize("mode", ["limited", "unrestricted"])
    async def test_absent_and_malformed_sni_fail_closed_in_both_modes(
        self, crypto_box_runtime: None, monkeypatch: pytest.MonkeyPatch, mode: str
    ) -> None:
        """Absent/unparseable SNI must fail closed under UNRESTRICTED too.

        The existing coverage exercised this only under ``limited``. Under
        ``unrestricted`` — the mode this PR exists to enable, and the one
        selected for the DEFAULT config — a ClientHello with no SNI has no
        hostname to resolve or pin, so relaying it is relaying to an
        unauthenticated destination. The ``host is None`` check sits ABOVE the
        mode branch; move it below and the suite must go red rather than
        blind-relaying unparseable ClientHellos.

        Proven by the upstream never being contacted, not by an exception.
        """
        hits = 0

        async def _count(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
            nonlocal hits
            hits += 1
            await _echo_once(r, w)

        upstream = await asyncio.start_server(_count, "127.0.0.1", 0)
        monkeypatch.setattr(sep, "_UPSTREAM_PORT", upstream.sockets[0].getsockname()[1])
        monkeypatch.setattr(sep, "_resolve_pinned_ip", _fixed_resolver("127.0.0.1"))
        proxy = SecretEgressProxy(
            [_cred("GH_TOKEN", "s", ("credential.test",), PH_GH)],
            networking_mode=cast(Any, mode),
            owner_id="sess_absent_sni",
        )
        await proxy.start()
        try:
            # An IP-literal server_hostname omits the SNI extension entirely
            # (verified: no 0x0000 extension in the emitted ClientHello).
            for payload in (_raw_client_hello("203.0.113.9"), b"\x16\x03\x01\x00\x05hello"):
                reader, writer = await asyncio.open_connection("127.0.0.1", proxy.port)
                try:
                    writer.write(payload)
                    await writer.drain()
                    assert await asyncio.wait_for(reader.read(4096), 5) == b"", (
                        f"{mode}: a ClientHello with no usable SNI was answered instead of refused"
                    )
                finally:
                    writer.close()
                    with contextlib.suppress(Exception):
                        await writer.wait_closed()
            assert hits == 0, f"{mode}: unparseable/absent SNI reached the upstream"
        finally:
            await proxy.stop()
            upstream.close()
            await upstream.wait_closed()

    async def test_unauthorized_sni_resets_handshake_under_limited(
        self, gh_proxy: tuple[SecretEgressProxy, list[httpx.Request]]
    ) -> None:
        proxy, captured = gh_proxy
        with pytest.raises((httpx.ConnectError, ssl.SSLError)):
            await _request(proxy, "evil.test", "/x")
        assert captured == []  # no leaf, no termination, no upstream call

    async def test_absent_sni_resets_handshake(
        self, gh_proxy: tuple[SecretEgressProxy, list[httpx.Request]]
    ) -> None:
        proxy, captured = gh_proxy
        # No sni_hostname extension → IP-literal SNI is absent → fail closed.
        with pytest.raises((httpx.ConnectError, ssl.SSLError)):
            await _request(proxy, None, "/x")
        assert captured == []

    async def test_ssrf_block_returns_502_without_egress(self, make_proxy: MakeProxy) -> None:
        proxy, captured = await make_proxy(
            [_cred("GH_TOKEN", "ghp_REALSECRET", ("api.allowed.test",), PH_GH)],
            resolver_ip=None,
        )
        r = await _request(proxy, "api.allowed.test", "/x", headers={"Authorization": PH_GH})
        assert r.status_code == 502
        assert captured == []  # the secret never egressed

    async def test_upstream_error_returns_502(self, make_proxy: MakeProxy) -> None:
        async def boom(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("simulated")

        proxy, _ = await make_proxy(
            [_cred("GH_TOKEN", "ghp_REALSECRET", ("api.allowed.test",), PH_GH)],
            transport=httpx.MockTransport(boom),
        )
        r = await _request(proxy, "api.allowed.test", "/x")
        assert r.status_code == 502


class TestOutboundOnly:
    async def test_response_echoing_secret_is_not_redacted(self, make_proxy: MakeProxy) -> None:
        # #881: responses are NOT scrubbed; the env egress allowlist is the
        # hard boundary, not this proxy. A reflecting host returns the real
        # secret straight back into the sandbox.
        async def echo(request: httpx.Request) -> httpx.Response:
            return unread(httpx.Response(200, content=b"you sent ghp_REALSECRET"))

        proxy, _ = await make_proxy(
            [_cred("GH_TOKEN", "ghp_REALSECRET", ("api.allowed.test",), PH_GH)],
            transport=httpx.MockTransport(echo),
        )
        r = await _request(proxy, "api.allowed.test", "/x")
        assert r.content == b"you sent ghp_REALSECRET"


class TestResolvePinnedIp:
    """Direct tests of the resolve-time SSRF gate (monkeypatching the DNS seam,
    no real lookups)."""

    @staticmethod
    def _addrinfos(*ips: str) -> Callable[[str, int], Awaitable[list[tuple[object, ...]]]]:
        async def _resolve(host: str, port: int) -> list[tuple[object, ...]]:
            out: list[tuple[object, ...]] = []
            for ip in ips:
                fam = socket.AF_INET6 if ":" in ip else socket.AF_INET
                out.append((fam, socket.SOCK_STREAM, 0, "", (ip, port)))
            return out

        return _resolve

    async def test_public_ip_returned(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            pinned_transport, "_resolve_addrinfos", self._addrinfos("93.184.216.34")
        )
        assert await resolve_pinned_ip("api.example.com", 443) == "93.184.216.34"

    @pytest.mark.parametrize(
        "ip", ["127.0.0.1", "169.254.169.254", "10.0.0.1", "192.168.1.1", "fd00::1", "100.64.0.1"]
    )
    async def test_blocked_ip_returns_none(self, ip: str, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(pinned_transport, "_resolve_addrinfos", self._addrinfos(ip))
        assert await resolve_pinned_ip("api.example.com", 443) is None

    async def test_any_blocked_ip_in_set_blocks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # A good public IP alongside an internal one still fails closed.
        monkeypatch.setattr(
            pinned_transport, "_resolve_addrinfos", self._addrinfos("93.184.216.34", "10.0.0.1")
        )
        assert await resolve_pinned_ip("api.example.com", 443) is None

    async def test_blocked_hostname_returns_none_without_resolving(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _boom(host: str, port: int) -> object:
            raise AssertionError("must not resolve a blocked hostname")

        monkeypatch.setattr(pinned_transport, "_resolve_addrinfos", _boom)
        assert await resolve_pinned_ip("metadata.google.internal", 443) is None

    async def test_prefers_ipv4(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # F11: AAAA first, A second → pin the reachable IPv4 (worker is v4-only).
        monkeypatch.setattr(
            pinned_transport,
            "_resolve_addrinfos",
            self._addrinfos("2606:2800:220::1", "93.184.216.34"),
        )
        assert await resolve_pinned_ip("api.example.com", 443) == "93.184.216.34"

    @pytest.mark.parametrize("exc", [socket.gaierror("nope"), OSError("EAI_SYSTEM")])
    async def test_resolution_failure_returns_none(
        self, exc: Exception, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # F8: gaierror AND any other OSError fail closed (not just gaierror).
        async def _raise(host: str, port: int) -> list[tuple[object, ...]]:
            raise exc

        monkeypatch.setattr(pinned_transport, "_resolve_addrinfos", _raise)
        assert await resolve_pinned_ip("api.example.com", 443) is None


class TestLifecycle:
    async def test_stop_before_start_is_safe(self, crypto_box_runtime: None) -> None:
        # F5: stop() must None-guard the server and still close the client.
        proxy = SecretEgressProxy([])
        await proxy.stop()
        assert proxy._client.is_closed

    async def test_double_stop_is_safe(
        self, gh_proxy: tuple[SecretEgressProxy, list[httpx.Request]]
    ) -> None:
        proxy, _ = gh_proxy
        await proxy.stop()
        await proxy.stop()  # idempotent


def _raw_client_hello(server_name: str) -> bytes:
    """A real ClientHello for ``server_name``, produced by OpenSSL via MemoryBIO.

    Hand-rolling the bytes would test the parser against a fixture of our own
    invention; this is what an actual TLS client puts on the wire.
    """
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    incoming, outgoing = ssl.MemoryBIO(), ssl.MemoryBIO()
    sslobj = ctx.wrap_bio(incoming, outgoing, server_hostname=server_name)
    with contextlib.suppress(ssl.SSLWantReadError):
        sslobj.do_handshake()
    return outgoing.read()


class TestRelayLifetime:
    """The relay stage must bound a connection whose peer has gone away.

    The TLS-terminating path bounds every inbound read with
    ``_INBOUND_IDLE_TIMEOUT_S``; the blind-relay stage is the one place that
    dropped the bound, so a dispatch task and its TWO sockets survived every
    connection (credential path included) with ``_conns`` uncapped.

    These drive REAL asyncio servers end to end and assert on the proxy's own
    ``_conns`` task set and on socket closure — not on an internal predicate.
    """

    @staticmethod
    async def _relay_conn(
        monkeypatch: pytest.MonkeyPatch,
        *,
        upstream_behavior: Callable[[asyncio.StreamReader, asyncio.StreamWriter], Awaitable[None]],
        idle_s: float,
    ) -> tuple[SecretEgressProxy, asyncio.Server, asyncio.StreamReader, asyncio.StreamWriter]:
        """Open ONE relayed connection and hand back the live objects.

        The client goes idle after the ClientHello and never closes — a quiet
        but still-open sandbox connection, which is exactly the state in which
        the leak was measured.
        """
        upstream = await asyncio.start_server(upstream_behavior, "127.0.0.1", 0)
        monkeypatch.setattr(sep, "_UPSTREAM_PORT", upstream.sockets[0].getsockname()[1])
        monkeypatch.setattr(sep, "_resolve_pinned_ip", _fixed_resolver("127.0.0.1"))
        # ``raising=False``: on a build WITHOUT the bound the constant does not
        # exist, and these tests must then fail on the leak itself rather than
        # on an AttributeError in setup. That keeps the mutation step honest —
        # reverting the fix produces the real red, not a collection error.
        monkeypatch.setattr(sep, "_RELAY_HALF_CLOSE_IDLE_S", idle_s, raising=False)
        proxy = SecretEgressProxy(
            [_cred("GH_TOKEN", "s", ("credential.test",), PH_GH)],
            networking_mode="unrestricted",
            owner_id="sess_relay_lifetime",
        )
        await proxy.start()
        reader, writer = await asyncio.open_connection("127.0.0.1", proxy.port)
        writer.write(_raw_client_hello("collateral.test"))
        await writer.drain()
        return proxy, upstream, reader, writer

    @staticmethod
    async def _teardown(
        proxy: SecretEgressProxy, upstream: asyncio.Server, writer: asyncio.StreamWriter
    ) -> None:
        writer.close()
        with contextlib.suppress(Exception):
            await writer.wait_closed()
        await proxy.stop()
        upstream.close()
        await upstream.wait_closed()

    @staticmethod
    async def _await_drained(proxy: SecretEgressProxy, budget_s: float) -> int:
        """Live dispatch tasks after polling up to ``budget_s``."""
        deadline = asyncio.get_running_loop().time() + budget_s
        while asyncio.get_running_loop().time() < deadline:
            if not [t for t in proxy._conns if not t.done()]:
                return 0
            await asyncio.sleep(0.05)
        return len([t for t in proxy._conns if not t.done()])

    @pytest.mark.parametrize("respond_first", [False, True])
    async def test_upstream_close_with_idle_client_releases_task_and_sockets(
        self, crypto_box_runtime: None, monkeypatch: pytest.MonkeyPatch, respond_first: bool
    ) -> None:
        """(a) upstream closes immediately and (b) upstream answers then closes.

        In both, the client merely goes idle — it never sends again and never
        closes. Pre-fix the client→upstream copy parked on a read that could
        never complete, so the dispatch task and both sockets survived
        indefinitely.
        """

        async def upstream_cb(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
            await r.read(65536)  # the relayed ClientHello
            if respond_first:
                w.write(b"upstream-said-something")
                await w.drain()
            w.close()  # upstream is fully gone
            with contextlib.suppress(Exception):
                await w.wait_closed()

        proxy, upstream, reader, writer = await self._relay_conn(
            monkeypatch, upstream_behavior=upstream_cb, idle_s=0.5
        )
        try:
            alive = await self._await_drained(proxy, 5.0)
            assert alive == 0, (
                "dispatch task still alive after the upstream closed and the "
                "client went idle — the relay has no idle bound (task + 2 fds leak)"
            )
            # EOF PROPAGATION, not merely a timeout: the surviving peer is told
            # the stream ended instead of being left hanging.
            assert await asyncio.wait_for(reader.read(65536), 5.0) in (
                b"",
                b"upstream-said-something",
            )
            assert await asyncio.wait_for(reader.read(65536), 5.0) == b"", (
                "client was never given the upstream's half-close"
            )
        finally:
            await self._teardown(proxy, upstream, writer)

    async def test_quiet_but_open_relay_is_not_reset(
        self, crypto_box_runtime: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """THE OTHER DIRECTION — the bound must not become a hair trigger.

        A relayed connection where BOTH ends are alive and simply quiet (long
        poll, SSE, an idle interactive session) is legitimate and must survive
        far past the idle window. The bound is armed only once one direction
        has ALREADY ended; a blanket idle timeout here would trade a leak for
        a reset on every slow connection.
        """
        gate: asyncio.Event = asyncio.Event()

        async def upstream_cb(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
            await r.read(65536)
            await gate.wait()  # stays open, says nothing
            w.close()
            with contextlib.suppress(Exception):
                await w.wait_closed()

        proxy, upstream, _reader, writer = await self._relay_conn(
            monkeypatch, upstream_behavior=upstream_cb, idle_s=0.2
        )
        try:
            # Ten idle windows with both ends open.
            await asyncio.sleep(2.0)
            assert [t for t in proxy._conns if not t.done()], (
                "a quiet but fully-open relay was torn down — the idle bound "
                "must arm only after one direction has ended"
            )
            # And it still carries data afterwards: not merely un-cancelled.
            writer.write(b"late-but-legitimate")
            await writer.drain()
            gate.set()
            assert await self._await_drained(proxy, 5.0) == 0
        finally:
            gate.set()
            await self._teardown(proxy, upstream, writer)

    async def test_credential_path_also_drains(
        self, crypto_box_runtime: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """THE FIX'S OWN INPUT: the CREDENTIAL path uses this same ``_pipe``.

        The review measured the leak on the relay path, but ``_dispatch`` pipes
        BOTH branches through ``_pipe`` — an allowed SNI is relayed to the local
        terminating listener the same way. Proving the bound only on the relay
        branch would be a completeness proof one layer below where completeness
        is needed, so this drives the branch that carries real secrets.

        The client sends a valid ClientHello for the CREDENTIAL host (so
        ``_dispatch`` takes the ``host in self._allowed_hosts`` branch), then
        garbage, which makes the terminating listener abandon the handshake and
        close. The client then goes idle — and the dispatch task must still be
        released.
        """
        monkeypatch.setattr(sep, "_RELAY_HALF_CLOSE_IDLE_S", 0.5, raising=False)
        proxy = SecretEgressProxy(
            [_cred("GH_TOKEN", "ghp_REALSECRET", ("api.allowed.test",), PH_GH)],
            networking_mode="limited",
            owner_id="sess_credential_path",
        )
        await proxy.start()
        _reader, writer = await asyncio.open_connection("127.0.0.1", proxy.port)
        try:
            writer.write(_raw_client_hello("api.allowed.test"))
            await writer.drain()
            writer.write(b"\x16\x03\x03\x00\x08not-a-tls-flight")  # kills the handshake
            await writer.drain()
            assert await self._await_drained(proxy, 5.0) == 0, (
                "credential-path dispatch task leaked — the bound was added to "
                "the relay branch only, but both branches share _pipe"
            )
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()
            await proxy.stop()

    async def test_client_close_with_silent_upstream_releases_task(
        self, crypto_box_runtime: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The mirror case: the CLIENT hangs up while the upstream stays open.

        Symmetric by construction (one shared flag, both directions), so this
        pins the symmetry rather than trusting it.
        """
        hold: asyncio.Event = asyncio.Event()

        async def upstream_cb(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
            await r.read(65536)
            await hold.wait()
            w.close()
            with contextlib.suppress(Exception):
                await w.wait_closed()

        proxy, upstream, _reader, writer = await self._relay_conn(
            monkeypatch, upstream_behavior=upstream_cb, idle_s=0.5
        )
        try:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()
            assert await self._await_drained(proxy, 5.0) == 0, (
                "client hung up but the dispatch task stayed parked on a silent upstream"
            )
        finally:
            hold.set()
            await self._teardown(proxy, upstream, writer)

    @pytest.mark.parametrize("who_resets", ["client", "upstream"])
    async def test_only_a_reset_by_the_upstream_is_reported(
        self, crypto_box_runtime: None, monkeypatch: pytest.MonkeyPatch, who_resets: str
    ) -> None:
        """A client that has its answer and hangs up is normal. It was logged as an error
        on every request a Python client made, which hid the failures that matter."""

        def reset(w: asyncio.StreamWriter) -> None:
            w.get_extra_info("socket").setsockopt(
                socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
            )
            w.transport.abort()

        relayed = asyncio.Event()

        async def upstream_cb(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
            await r.read(65536)
            relayed.set()
            if who_resets == "upstream":
                reset(w)
                return
            w.write(b"answer")
            await w.drain()
            await r.read(65536)
            w.close()

        with capture_logs() as logs:
            proxy, upstream, reader, writer = await self._relay_conn(
                monkeypatch, upstream_behavior=upstream_cb, idle_s=0.5
            )
            try:
                await asyncio.wait_for(relayed.wait(), 5.0)
                if who_resets == "client":
                    assert await asyncio.wait_for(reader.read(65536), 5.0) == b"answer"
                    reset(writer)
                assert await self._await_drained(proxy, 5.0) == 0
            finally:
                await self._teardown(proxy, upstream, writer)

        errors = [
            {key: entry.get(key) for key in ("error_type", "server_name", "owner_id")}
            for entry in logs
            if entry["event"] == "secret_egress_proxy.dispatch_error"
        ]
        assert errors == (
            []
            if who_resets == "client"
            else [
                {
                    "error_type": "ConnectionResetError",
                    "server_name": "collateral.test",
                    "owner_id": "sess_relay_lifetime",
                }
            ]
        )


async def _open_tls(
    proxy: SecretEgressProxy, sni: str
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    """A raw TLS connection to the proxy (for tests that need wire-level
    control the httpx client doesn't expose, e.g. 100-continue / framing)."""
    return await asyncio.open_connection(
        "127.0.0.1", proxy.port, ssl=_client_ctx(), server_hostname=sni
    )


class TestSecretNeverLogged:
    async def test_upstream_error_does_not_log_the_secret(self, make_proxy: MakeProxy) -> None:
        # An upstream exception whose message embeds the post-swap header value
        # (httpcore's h11 serializer quotes an illegal header verbatim) must not
        # carry the real secret into the logs.
        secret = "ghp_REALSECRET"

        async def boom(request: httpx.Request) -> httpx.Response:
            raise httpx.LocalProtocolError(
                f"Illegal header value {request.headers['authorization']!r}"
            )

        proxy, _ = await make_proxy(
            [_cred("GH_TOKEN", secret, ("api.allowed.test",), PH_GH)],
            transport=httpx.MockTransport(boom),
        )
        with capture_logs() as logs:
            r = await _request(proxy, "api.allowed.test", "/x", headers={"Authorization": PH_GH})
        assert r.status_code == 502
        # The swap fired (the boom message proves it) yet no log entry — in any
        # field — contains the secret.
        assert not any(secret in str(v) for entry in logs for v in entry.values())


class TestSniCallbackGuards:
    """The fail-closed leaf-mint gate, tested directly so the explicit guards
    are pinned (a broad ``except`` would otherwise mask their removal)."""

    async def test_absent_sni_returns_unrecognized_name(self, make_proxy: MakeProxy) -> None:
        proxy, _ = await make_proxy([_cred("GH_TOKEN", "s", ("api.allowed.test",), PH_GH)])
        verdict = proxy._sni_callback(cast(ssl.SSLObject, None), None, cast(ssl.SSLContext, None))
        assert verdict == ssl.ALERT_DESCRIPTION_UNRECOGNIZED_NAME

    async def test_unauthorized_host_returns_unrecognized_name(self, make_proxy: MakeProxy) -> None:
        proxy, _ = await make_proxy([_cred("GH_TOKEN", "s", ("api.allowed.test",), PH_GH)])
        verdict = proxy._sni_callback(
            cast(ssl.SSLObject, None), "evil.test", cast(ssl.SSLContext, None)
        )
        assert verdict == ssl.ALERT_DESCRIPTION_UNRECOGNIZED_NAME


class TestExpect100Continue:
    async def test_emits_100_then_forwards_body(self, make_proxy: MakeProxy) -> None:
        proxy, captured = await make_proxy(
            [_cred("GH_TOKEN", "ghp_REALSECRET", ("api.allowed.test",), PH_GH)]
        )
        reader, writer = await _open_tls(proxy, "api.allowed.test")
        try:
            writer.write(
                b"POST /x HTTP/1.1\r\nHost: api.allowed.test\r\n"
                b"Content-Length: 4\r\nExpect: 100-continue\r\n\r\n"
            )
            await writer.drain()
            # The proxy is the TLS origin and answers 100 before the body.
            interim = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 5)
            assert interim.startswith(b"HTTP/1.1 100")
            writer.write(b"body")
            await writer.drain()
            await asyncio.wait_for(reader.read(4096), 5)
        finally:
            writer.close()
        assert captured[0].content == b"body"

    async def test_blocked_host_502s_before_requiring_the_body(self, make_proxy: MakeProxy) -> None:
        # The gate runs before the body is drained, so a huge declared body
        # toward a blocked host never makes the worker buffer it.
        proxy, captured = await make_proxy(
            [_cred("GH_TOKEN", "ghp_REALSECRET", ("api.allowed.test",), PH_GH)],
            resolver_ip=None,
        )
        reader, writer = await _open_tls(proxy, "api.allowed.test")
        try:
            writer.write(
                b"POST /x HTTP/1.1\r\nHost: api.allowed.test\r\n"
                b"Content-Length: 1000000\r\nExpect: 100-continue\r\n\r\n"
            )
            await writer.drain()
            # We never send the 1 MB body; the 502 arrives on the gate alone.
            resp = await asyncio.wait_for(reader.read(4096), 5)
            assert b" 502 " in resp
        finally:
            writer.close()
        assert captured == []


class TestResponseFraming:
    async def test_known_length_response_is_length_framed(self, make_proxy: MakeProxy) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            # httpx sets content-length: 5
            return unread(httpx.Response(200, content=b"hello"))

        proxy, _ = await make_proxy(
            [_cred("GH_TOKEN", "ghp_REALSECRET", ("api.allowed.test",), PH_GH)],
            transport=httpx.MockTransport(handler),
        )
        reader, writer = await _open_tls(proxy, "api.allowed.test")
        try:
            writer.write(b"GET /x HTTP/1.1\r\nHost: api.allowed.test\r\n\r\n")
            await writer.drain()
            head = (await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 5)).lower()
            body = await asyncio.wait_for(reader.read(4096), 5)
        finally:
            writer.close()
        assert b"content-length: 5" in head
        assert b"transfer-encoding" not in head
        assert b"hello" in body

    @pytest.mark.parametrize("packing", ["gzip", "br"])
    async def test_packed_response_goes_back_as_it_came(
        self, make_proxy: MakeProxy, packing: str
    ) -> None:
        """What Node's ``fetch`` and browsers get from many servers. Unpacked here, a
        small one could fill the worker's memory; httpx can't unpack brotli at all."""
        proxy, _ = await make_proxy(
            [_cred("GH_TOKEN", "ghp_REALSECRET", ("api.allowed.test",), PH_GH)],
            transport=httpx.MockTransport(lambda _request: packed(packing, b"packed-body")),
        )
        reader, writer = await _open_tls(proxy, "api.allowed.test")
        try:
            writer.write(b"GET /x HTTP/1.1\r\nHost: api.allowed.test\r\n\r\n")
            await writer.drain()
            head = (await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 5)).lower()
            body = await asyncio.wait_for(reader.read(), 5)
        finally:
            writer.close()
        assert b"content-encoding: " + packing.encode() in head
        assert b"content-length: 11" in head
        assert body == b"packed-body"

    @pytest.mark.parametrize(
        ("asks", "gets"), [(b"", b"plain"), (b"Accept-Encoding: gzip\r\n", b"packed-body")]
    )
    async def test_packed_only_if_the_caller_asks_for_it(
        self, make_proxy: MakeProxy, asks: bytes, gets: bytes
    ) -> None:
        """Plain ``curl`` says nothing about encodings and can't unpack an answer."""

        def handler(request: httpx.Request) -> httpx.Response:
            if "gzip" in request.headers.get("accept-encoding", ""):
                return packed("gzip", b"packed-body")
            return unread(httpx.Response(200, content=b"plain"))

        proxy, _ = await make_proxy(
            [_cred("GH_TOKEN", "ghp_REALSECRET", ("api.allowed.test",), PH_GH)],
            transport=httpx.MockTransport(handler),
        )
        reader, writer = await _open_tls(proxy, "api.allowed.test")
        try:
            writer.write(b"GET /x HTTP/1.1\r\nHost: api.allowed.test\r\n" + asks + b"\r\n")
            await writer.drain()
            await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 5)
            body = await asyncio.wait_for(reader.read(), 5)
        finally:
            writer.close()
        assert body == gets


class TestRequestBodyCap:
    """The body is buffered whole to swap the placeholder across chunk
    boundaries (#1556). Against a hostile sandbox an uncapped buffer is a
    worker-memory OOM/DoS, so the buffer is hard-capped at
    ``sandbox_egress_max_request_bytes`` and an over-cap body is rejected with
    a clean ``413`` before any upstream connection opens.
    """

    async def test_over_cap_body_413s_and_opens_no_upstream(self, make_proxy: MakeProxy) -> None:
        cap = 16
        proxy, captured = await make_proxy(
            [_cred("GH_TOKEN", "ghp_REALSECRET", ("api.allowed.test",), PH_GH)],
            max_body_bytes=cap,
        )
        # cap + 1 bytes: the smallest body that breaches the ceiling.
        r = await _request(
            proxy,
            "api.allowed.test",
            "/x",
            method="POST",
            content=b"a" * (cap + 1),
        )
        assert r.status_code == 413
        # No upstream connection was opened — the breach is caught before
        # build_request/send, exactly like the 502 egress-blocked path.
        assert captured == []

    async def test_at_cap_body_forwards_normally(self, make_proxy: MakeProxy) -> None:
        # Boundary: a body exactly at the cap is under the strict ">" check and
        # forwards normally — pins that the cap is inclusive of the ceiling.
        cap = 16
        proxy, captured = await make_proxy(
            [_cred("GH_TOKEN", "ghp_REALSECRET", ("api.allowed.test",), PH_GH)],
            max_body_bytes=cap,
        )
        body = b"a" * cap
        r = await _request(proxy, "api.allowed.test", "/x", method="POST", content=body)
        assert r.status_code == 200
        assert len(captured) == 1
        assert captured[0].content == body

    async def test_read_body_returns_over_cap_sentinel_and_never_overbuffers(
        self, make_proxy: MakeProxy
    ) -> None:
        # Drive _read_body directly against an in-memory StreamReader to prove
        # (a) it returns the discriminated over-cap sentinel (not None / not
        # bytes) and (b) it bails before buffering more than one inbound chunk
        # past the cap — the buffer can never balloon to the full upload.
        cap = 8
        proxy, _ = await make_proxy(
            [_cred("GH_TOKEN", "ghp_REALSECRET", ("api.allowed.test",), PH_GH)],
            max_body_bytes=cap,
        )
        # A chunked request whose body far exceeds the cap.
        chunk = b"z" * 64
        wire = (
            b"POST /x HTTP/1.1\r\nHost: api.allowed.test\r\n"
            b"Content-Length: " + str(len(chunk)).encode() + b"\r\n\r\n" + chunk
        )
        reader = asyncio.StreamReader()
        reader.feed_data(wire)
        reader.feed_eof()
        conn = h11.Connection(h11.SERVER)
        request = await proxy._read_head(conn, reader)
        assert request is not None
        outcome = await proxy._read_body(conn, reader)
        assert outcome is sep._BODY_TOO_LARGE

    async def test_complete_body_returns_bytes_not_sentinel(self, make_proxy: MakeProxy) -> None:
        # The third discriminated outcome: a complete under-cap body is plain
        # bytes (the forward path), distinct from None (stall) and the sentinel.
        cap = 64
        proxy, _ = await make_proxy(
            [_cred("GH_TOKEN", "ghp_REALSECRET", ("api.allowed.test",), PH_GH)],
            max_body_bytes=cap,
        )
        chunk = b"hello body"
        wire = (
            b"POST /x HTTP/1.1\r\nHost: api.allowed.test\r\n"
            b"Content-Length: " + str(len(chunk)).encode() + b"\r\n\r\n" + chunk
        )
        reader = asyncio.StreamReader()
        reader.feed_data(wire)
        reader.feed_eof()
        conn = h11.Connection(h11.SERVER)
        assert await proxy._read_head(conn, reader) is not None
        outcome = await proxy._read_body(conn, reader)
        assert outcome == chunk


class TestRequestBodyCapDefault:
    def test_default_cap_is_100_mib_and_ge_zero(self) -> None:
        from aios.config import Settings

        fields = Settings.model_fields["sandbox_egress_max_request_bytes"]
        assert fields.default == 100 * 1024 * 1024
        # ge=0 lets an operator disable body-bearing egress without a sentinel.
        metadata = [getattr(m, "ge", None) for m in fields.metadata]
        assert 0 in metadata


class TestRequestTargetAuthorityInjection:
    """SSRF / IP-pin bypass via request-target authority injection.

    The proxy splices the raw HTTP request-target into the upstream URL
    *authority* position (``https://{pinned}:443{target}`` — the target is NOT
    a path/query-only slot). h11's SERVER parser is permissive and yields a
    non-origin target verbatim, so a target beginning with ``@`` is parsed by
    httpx as URL *userinfo* (``{pinned}:443``) with everything after the ``@``
    as the host — rebinding the upstream connect to an attacker-chosen
    host:port and bypassing the only SSRF gate (``_resolve_pinned_ip`` only
    ever sees the SNI host). httpcore opens TCP to the rebound host BEFORE
    the TLS handshake against the SNI host, so even a cert-mismatched rebound
    is a connect/timing port-scan oracle from the worker's vantage.

    The fix: this proxy is the TLS-terminating ORIGIN, so the only valid
    request-target is origin-form (``/``-leading). Non-origin forms
    (``@``/absolute/asterisk/authority) are rejected with ``400`` before the
    body is read, the upstream is resolved, or the URL is built. httpx itself
    only emits origin-form targets, so a hostile sandbox must put a non-origin
    target on the wire by hand — exactly what the raw-socket tests below do.
    """

    @staticmethod
    async def _raw_roundtrip(
        proxy: SecretEgressProxy, sni: str, request_bytes: bytes
    ) -> tuple[bytes, bytes]:
        """Open TLS to the proxy, write raw request bytes, return ``(head, body)``.

        httpx normalizes request-targets to origin-form, so the non-origin
        forms under test must be written to the wire directly — the only path
        a hostile sandbox has too (it controls the raw bytes of the terminated
        TLS connection).
        """
        reader, writer = await _open_tls(proxy, sni)
        try:
            writer.write(request_bytes)
            await writer.drain()
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 5)
            body = await asyncio.wait_for(reader.read(), 5)
            return head, body
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    async def test_at_target_never_connects_rebound_host(
        self, crypto_box_runtime: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The load-bearing claim: the upstream TCP connection goes to the
        worker-resolved, SSRF-validated, pinned IP for the SNI host — NEVER to
        an attacker-chosen host:port smuggled in via the request-target.

        Before the fix a ``GET @<rebound>:<port>/`` target rebinds the upstream
        URL host to ``<rebound>`` and httpcore opens TCP to it before the TLS
        handshake against the SNI host — an unconditional SSRF / port-scan
        oracle (cert-free, any deployment). This stands up a real loopback
        "attacker", records every host the SSRF gate sees, and uses the
        proxy's REAL upstream httpx client (no mock transport — a mock would
        intercept before ``connect_tcp`` and mask the rebind) to prove the
        proxy never connects to the rebound host, the gate never sees any
        host, and the client gets a clean ``400``.
        """
        hits = 0

        async def _attacker(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
            nonlocal hits
            hits += 1
            w.close()
            with contextlib.suppress(Exception):
                await w.wait_closed()

        attacker = await asyncio.start_server(_attacker, "127.0.0.1", 0)
        attacker_port = attacker.sockets[0].getsockname()[1]
        hosts_seen: list[str] = []

        async def _recording_resolver(host: str, port: int) -> str | None:
            hosts_seen.append(host)
            return PINNED_IP

        monkeypatch.setattr(sep, "_resolve_pinned_ip", _recording_resolver)
        # NOTE: deliberately NOT installing a mock transport — the proxy's
        # real httpx client is the only path that reaches httpcore.connect_tcp,
        # which is where the rebind would open a socket to the rebound host.
        proxy = SecretEgressProxy(
            [_cred("GH_TOKEN", "ghp_REALSECRET", ("api.allowed.test",), PH_GH)]
        )
        await proxy.start()
        try:
            head, body = await self._raw_roundtrip(
                proxy,
                "api.allowed.test",
                b"GET @127.0.0.1:" + str(attacker_port).encode() + b"/ HTTP/1.1\r\n"
                b"Host: api.allowed.test\r\n\r\n",
            )
        finally:
            await proxy.stop()
            attacker.close()
            await attacker.wait_closed()

        assert b" 400 " in head, f"expected 400 for @-form target, got: {head!r}"
        assert b"invalid request-target" in body
        assert hits == 0, (
            "the proxy connected to the attacker-chosen rebound host "
            "(SSRF / IP-pin bypass still live)"
        )
        assert hosts_seen == [], (
            "the rebound host (or the SNI host) reached the SSRF gate — "
            "the guard must short-circuit before _resolve_pinned_ip"
        )

    @pytest.mark.parametrize(
        "target",
        [
            "@evil.com:443/",  # @-form: the SSRF authority rebind (the exploit)
            "http://api.allowed.test/x",  # absolute-form
            "*",  # asterisk-form
            "api.allowed.test:443",  # authority-form (CONNECT-style)
            "evil.com/x",  # malformed (no scheme, no leading slash)
        ],
    )
    async def test_non_origin_form_request_target_rejected(
        self,
        gh_proxy: tuple[SecretEgressProxy, list[httpx.Request]],
        target: str,
    ) -> None:
        """Every non-origin-form target h11 accepts is rejected with ``400``
        and opens no upstream. Without the guard the ``@``-form rebinds the
        URL host (the mock would capture it and return 200); the other forms
        raise ``InvalidURL`` in ``build_request`` and surface as a misleading
        ``502`` after the body is read and the upstream resolved. Origin-form
        is the only valid form for an origin server; reject the rest early.
        """
        proxy, captured = gh_proxy
        head, body = await self._raw_roundtrip(
            proxy,
            "api.allowed.test",
            f"GET {target} HTTP/1.1\r\nHost: api.allowed.test\r\n\r\n".encode(),
        )
        assert b" 400 " in head, f"{target!r}: expected 400, got {head!r}"
        assert b"invalid request-target" in body, f"{target!r}: wrong refusal body"
        assert captured == [], f"{target!r}: an upstream request was opened"

    async def test_rejected_before_body_read_and_no_interim_100(
        self,
        gh_proxy: tuple[SecretEgressProxy, list[httpx.Request]],
    ) -> None:
        """The guard runs BEFORE the body is drained and before a 100-continue
        interim response. A hostile sandbox declaring a huge body toward a
        non-origin target gets the ``400`` immediately — the worker never
        buffers the declared body and never emits an interim ``100``.

        No body is ever sent: pre-fix the proxy would emit ``100`` then block
        on ``_read_body`` (the 60s idle bound) before any final response; the
        ``400`` arriving within the short bound proves the guard precedes both.
        """
        proxy, captured = gh_proxy
        reader, writer = await _open_tls(proxy, "api.allowed.test")
        try:
            writer.write(
                b"POST @evil.com:443/ HTTP/1.1\r\n"
                b"Host: api.allowed.test\r\n"
                b"Content-Length: 1000000\r\n"
                b"Expect: 100-continue\r\n\r\n"
            )
            await writer.drain()
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 5)
            body = await asyncio.wait_for(reader.read(), 5)
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()
        assert head.startswith(b"HTTP/1.1 400 "), head
        assert b"invalid request-target" in body
        assert b" 100 " not in head, "an interim 100-continue was emitted before the guard"
        assert captured == [], "an upstream request was opened before the guard"

    async def test_origin_form_target_still_forwards(
        self,
        gh_proxy: tuple[SecretEgressProxy, list[httpx.Request]],
    ) -> None:
        """Positive control: an origin-form (``/``-leading) target still
        forwards normally and pins the resolved IP — the guard rejects ONLY
        non-origin forms and leaves the documented IP-pin invariant intact.
        """
        proxy, captured = gh_proxy
        r = await _request(
            proxy, "api.allowed.test", "/x", headers={"Authorization": f"Bearer {PH_GH}"}
        )
        assert r.status_code == 200
        assert captured[0].url.host == PINNED_IP
        assert captured[0].extensions["sni_hostname"] == "api.allowed.test"


def test_module_exports() -> None:
    from aios.sandbox import secret_egress_proxy

    # The fence's wire contract is exported alongside the proxy so callers
    # branch on the named constants rather than a hardcoded 421 / header
    # spelling (eumemic/eumemic-ops#331).
    assert secret_egress_proxy.__all__ == [
        "PLACEHOLDER_SUBSTITUTION_FAILED_CODE",
        "PLACEHOLDER_SUBSTITUTION_FAILED_HEADER",
        "PLACEHOLDER_SUBSTITUTION_FAILED_STATUS",
        "SecretEgressProxy",
    ]


def _served_leaf(ctx: ssl.SSLContext, host: str) -> Any:
    """The leaf certificate ``ctx`` actually presents in a TLS handshake
    (in-memory BIOs, no sockets), parsed with ``cryptography``."""
    from cryptography import x509

    client_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    client_ctx.check_hostname = False
    client_ctx.verify_mode = ssl.CERT_NONE
    c_in, c_out, s_in, s_out = (ssl.MemoryBIO() for _ in range(4))
    client = client_ctx.wrap_bio(c_in, c_out, server_hostname=host)
    server = ctx.wrap_bio(s_in, s_out, server_side=True)
    for _ in range(20):
        done = True
        for side, out_bio, peer_in in ((client, c_out, s_in), (server, s_out, c_in)):
            try:
                side.do_handshake()
            except ssl.SSLWantReadError:
                done = False
            data = out_bio.read()
            if data:
                peer_in.write(data)
        if done:
            break
    der = client.getpeercert(binary_form=True)
    assert der is not None
    return x509.load_der_x509_certificate(der)


class TestLeafCacheExpiry:
    """#2553: the per-host leaf cache must not outlive the leaf. A sandbox
    running past ``LEAF_VALIDITY_DAYS`` used to keep serving the expired
    cached leaf, failing every HTTPS call to its credential hosts."""

    async def test_cached_leaf_remints_once_near_expiry(self, make_proxy: MakeProxy) -> None:
        from datetime import timedelta

        from aios.sandbox.egress_ca import LEAF_VALIDITY_DAYS

        host = "api.allowed.test"
        proxy, _ = await make_proxy([_cred("GH_TOKEN", "s", (host,), PH_GH)])
        t0 = datetime.now(UTC)
        first = proxy._leaf_context(host, now=t0)
        # Within the validity window the cache is reused.
        assert proxy._leaf_context(host, now=t0 + timedelta(days=1)) is first

        later = t0 + timedelta(days=LEAF_VALIDITY_DAYS, hours=1)
        refreshed = proxy._leaf_context(host, now=later)
        assert refreshed is not first
        assert _served_leaf(refreshed, host).not_valid_after_utc > later

    async def test_remints_inside_refresh_margin(self, make_proxy: MakeProxy) -> None:
        from datetime import timedelta

        from aios.sandbox.egress_ca import LEAF_VALIDITY_DAYS

        host = "api.allowed.test"
        proxy, _ = await make_proxy([_cred("GH_TOKEN", "s", (host,), PH_GH)])
        t0 = datetime.now(UTC)
        first = proxy._leaf_context(host, now=t0)
        # Not yet expired, but under the refresh margin: re-mint proactively.
        almost = t0 + timedelta(days=LEAF_VALIDITY_DAYS) - timedelta(hours=1)
        refreshed = proxy._leaf_context(host, now=almost)
        assert refreshed is not first
        assert _served_leaf(refreshed, host).not_valid_after_utc > almost + timedelta(days=1)
