"""Per-session TLS-terminating egress proxy that swaps credential
placeholders for real vaulted secrets on the way out of the sandbox.

The generalization of :mod:`aios.sandbox.git_proxy` for arbitrary
``environment_variable`` credentials (#876). Where ``git_proxy`` is a
plaintext HTTP forward proxy that injects a fixed ``Authorization`` header,
this proxy **terminates TLS**: it transparently intercepts an HTTPS
connection (the host comes from the TLS ClientHello SNI), mints a leaf cert
for that host from the aios egress CA (which every sandbox already trusts,
#875), reads the request, replaces the opaque per-session placeholder token
with the real secret as a literal substring **in request headers + body
only** (never the URL path/query — the request-target is forwarded
verbatim), forwards to the real host over a freshly-verified upstream TLS
connection, and streams the response straight back. Because the target is
never swapped, a placeholder-shaped token there can only ever be
transmitted literally, so the residual fence SCANS the target too and
refuses the request rather than forwarding it (eumemic/eumemic-ops#331).

Security posture:

* **Mode-aware SNI dispatch.** The proxy never mints a leaf outside the
  credential allow-set. Limited networking and absent SNI fail closed;
  Unrestricted networking blind-relays an unrecognized SNI after worker-side
  resolution and SSRF validation, preserving the open-egress policy when a
  credential host shares an IP with an unrelated host.
* **SNI is authoritative.** The host is taken from the ClientHello SNI and
  drives the allow-set gate, the placeholder→secret swap, AND the upstream
  connection — never the request ``Host`` header, never the original
  destination IP (which would trust sandbox-controlled DNS). The proxy
  re-resolves the SNI host itself at connect time, blocks internal/SSRF
  ranges, and pins the upstream connection to a checked IP so DNS rebinding
  can't redirect an authorized name to an attacker address.
* **Outbound-only.** Response bodies are NOT scrubbed (#881); the hard
  exfiltration boundary is the environment egress allowlist, not this proxy.
* **Secrets live only in worker memory** (sourced from
  ``ProvisioningPlan.env_var_credentials``); they never enter a log, the
  spec, or the container. Only placeholders are ever container-visible.

Named residuals (operator-facing):

* IP-literal HTTPS destinations have no SNI and are therefore rejected by
  construction — the proxy serves hostname-addressed egress only. Allowed-host
  traffic is redirected here (#878), so a sandbox ``curl https://<ip>`` to an
  allowed host's IP gets its handshake reset rather than connecting.
* The request body is buffered whole to swap across chunk boundaries (memory
  bound = request size); responses stay streamed. The buffer is hard-capped at
  ``sandbox_egress_max_request_bytes`` (default 100 MiB) — a body that exceeds
  it is rejected with a clean ``413`` before any upstream connection opens, so
  the per-request worker-memory ceiling is bounded even for a hostile sandbox.
* The upstream connection pins a single resolved IP (IPv4 preferred); no
  dual-stack failover.

Lifecycle mirrors ``git_proxy``: started per session, stopped on release /
recycle. Wiring into provisioning, the iptables chokepoint, and
recycle-on-rotation landed in #877/#878.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import os
import re
import secrets
import socket
import ssl
import tempfile
import weakref
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from typing import Literal

import h11
import httpx
from cryptography.hazmat.primitives import serialization

from aios.config import get_settings
from aios.logging import get_logger
from aios.models.vaults import parse_allowed_host_entry
from aios.pinned_transport import resolve_pinned_ip
from aios.sandbox.credential_dns import CredentialDnsResolver
from aios.sandbox.egress_ca import EgressCA, get_egress_ca, mint_server_leaf
from aios.services.vaults import SECRET_PLACEHOLDER_PREFIX, ResolvedEnvVarCredential

log = get_logger("aios.sandbox.secret_egress_proxy")

# HTTPS only — the swap path terminates TLS; plaintext :80 is never MITM'd
# (the placeholder rides through inert there). Upstream is always :443.
_UPSTREAM_PORT = 443
# Generous upstream bound — a sandbox CLI may stream a large authenticated
# upload or download. Matches git_proxy.
_UPSTREAM_TIMEOUT_S = 300.0
# Re-mint a cached per-host leaf once less than this much validity remains,
# so a sandbox outliving LEAF_VALIDITY_DAYS never sees an expired leaf
# (#2553), with slack for a sandbox clock running ahead of the worker's.
_LEAF_REFRESH_MARGIN = timedelta(hours=24)
_READ_CHUNK = 65536
# Idle bound on a single inbound read: a client that stalls mid-request (or
# never sends one) must not pin a handler indefinitely. Bounds idle time
# between chunks, not total transfer, so a slow-but-steady upload is unaffected.
_INBOUND_IDLE_TIMEOUT_S = 60.0
# IDLE bound on the surviving relay direction once the OTHER one has hit EOF.
#
# A relay is two independent half-duplex copies. When one direction ends, the
# connection is finishing: the peer is given a half-close (``write_eof``) and
# the surviving copy gets this long to move at least one more byte. Without a
# bound, an upstream that closes while the sandbox client sits idle leaves the
# client→upstream copy awaiting a read that can NEVER complete — the dispatch
# task and BOTH sockets live for the lifetime of the session, on every
# connection, credential path included.
#
# Deliberately an IDLE bound, not a deadline, and deliberately armed only
# AFTER the first EOF:
#   * a live, quiet, fully-open connection (long poll, SSE, an interactive
#     session) is never touched — nothing is armed while both directions live;
#   * a slow-but-steady transfer after a half-close keeps re-arming, so a
#     legitimate large download behind a client half-close is not cut off
#     mid-stream. Only ZERO bytes for the whole window ends it.
# Same semantics as ``_INBOUND_IDLE_TIMEOUT_S`` above (idle between chunks,
# not total transfer), which is the bound the terminating path already had and
# this relay stage was missing.
_RELAY_HALF_CLOSE_IDLE_S = 30.0


class _BodyTooLarge:
    """Distinguished ``_read_body`` outcome: the request body exceeded the
    configured cap. Discriminated from ``None`` (client stalled mid-body) and
    from ``bytes`` (complete body) so ``_serve_one`` can total-match the three
    outcomes and send a ``413`` instead of conflating over-cap with a stall."""


# Singleton sentinel — ``_serve_one`` discriminates it via ``isinstance``.
_BODY_TOO_LARGE = _BodyTooLarge()

# Stripped before forwarding the request upstream. ``authorization`` is
# deliberately ABSENT: the placeholder rides in it and we swap+forward it.
# ``host`` is stripped because we set it explicitly to the SNI host;
# ``content-length`` because the body length changes after the swap.
_HOP_BY_HOP_REQUEST_HEADERS: frozenset[str] = frozenset(
    {
        "host",
        "connection",
        "content-length",
        "transfer-encoding",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "upgrade",
        "expect",
    }
)

# Stripped from the response before streaming it back. ``content-encoding``
# is dropped because httpx decodes the body (we re-stream decoded bytes).
# ``content-length`` is handled separately in ``_stream_response`` (kept when
# the length is still accurate, dropped when we re-decode the body).
_HOP_BY_HOP_RESPONSE_HEADERS: frozenset[str] = frozenset(
    {
        "connection",
        "content-encoding",
        "transfer-encoding",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "upgrade",
    }
)


def _request_path(target: str) -> str:
    """The path portion of an HTTP request-target (drop ?query / #frag).

    The path gate is evaluated on the path only; the query/fragment are
    irrelevant to credential scope (and the URL is forwarded verbatim).
    """
    return target.split("?", 1)[0].split("#", 1)[0]


def _path_within_prefix(prefix: str, path: str) -> bool:
    """Segment-boundary match with dot-segment climb-out rejection (#876).

    ``/repos/eumemic`` matches ``/repos/eumemic`` and ``/repos/eumemic/...``
    but NOT ``/repos/eumemic-evil`` (segment boundary). The remainder after
    the matched prefix is attacker-shaped, so any dot-segment that would
    climb out of the subtree once the upstream normalizes — raw ``..``,
    percent-encoded ``%2e%2e``, or a ``\\``-as-``/`` variant — fails the
    gate. A plain percent-encoded slash *inside* the subtree (e.g.
    ``git/ref/heads%2Ffoo``) is legitimate and keeps matching.

    Note: a True result guarantees the path has no literal dot-segment,
    which is ALSO what makes httpx's own path normalization in
    ``build_request`` harmless (there is nothing left for it to collapse).
    Never drop the dot-segment rejection on the theory that httpx normalizes
    anyway — the two normalizers would then diverge from the upstream's.
    """
    norm = "/" + path.lstrip("/")
    p = prefix.rstrip("/")
    if not (norm == p or norm.startswith(p + "/")):
        return False
    rest = norm[len(p) :]
    decoded = re.sub(r"%2f|%5c", "/", rest, flags=re.IGNORECASE)
    decoded = re.sub(r"%2e", ".", decoded, flags=re.IGNORECASE)
    decoded = decoded.replace("\\", "/")
    return not any(seg in (".", "..") for seg in decoded.split("/"))


def _bracket(ip: str) -> str:
    """Wrap an IPv6 literal in brackets for use in a URL authority."""
    return f"[{ip}]" if ":" in ip else ip


def _apply_swaps_str(value: str, swaps: list[tuple[str, str]]) -> str:
    for placeholder, secret in swaps:
        value = value.replace(placeholder, secret)
    return value


def _apply_swaps_bytes(data: bytes, swaps: list[tuple[str, str]]) -> bytes:
    for placeholder, secret in swaps:
        data = data.replace(placeholder.encode(), secret.encode())
    return data


# ── unexchangeable-placeholder fence (eumemic/eumemic-ops#331) ───────────────
#
# A placeholder that survives the swap is a SUBSTITUTION MISS, not a credential
# the upstream can evaluate: the sandbox holds an opaque stand-in whose real
# secret this proxy could not supply (an archived/recreated credential id, a
# snapshot-resumed env carrying a dead placeholder, a host/path gate that
# excluded the only cred that could have swapped it). Forwarding it emits the
# LITERAL ``AIOS_SECRET_PLACEHOLDER_…`` string to the remote, which answers
# ``401 Bad credentials`` — indistinguishable from a genuinely bad secret, and
# the single reason this class of bug reads as "random intermittent auth
# failure" for weeks. So we refuse the request HERE with a distinguishable
# status + machine-readable reason, and never open the upstream connection.
#
# 421 Misdirected Request is deliberate: it is not 401 (never conflatable with
# an upstream credential verdict), not 5xx (this is not an upstream/plumbing
# outage), and semantically apt — the request was routed to a proxy that
# cannot serve the credential it carries.
_PLACEHOLDER_SUBSTITUTION_FAILED_STATUS = 421
_PLACEHOLDER_SUBSTITUTION_FAILED_HEADER = "x-aios-egress-error"
_PLACEHOLDER_SUBSTITUTION_FAILED_CODE = "placeholder_substitution_failed"
_PLACEHOLDER_SUBSTITUTION_FAILED_BODY = (
    b"aios egress refused this request: placeholder substitution failed.\n"
    b"\n"
    b"An AIOS_SECRET_PLACEHOLDER_* token in this request could not be exchanged\n"
    b"for its vaulted secret, so the request was NOT sent upstream (sending it\n"
    b"would transmit the literal placeholder and draw a misleading 401).\n"
    b"\n"
    b"Cause: the placeholder is not bound to any ACTIVE environment_variable\n"
    b"credential for this sandbox -- typically a credential that was rotated,\n"
    b"archived or recreated after this sandbox's environment was materialized\n"
    b"(placeholders are keyed on credential id), or a credential whose\n"
    b"allowed_hosts / path prefix do not cover this request.\n"
    b"\n"
    b"Fix: re-provision the sandbox so the CURRENT credential's placeholder is\n"
    b"injected, or widen the credential's allowed_hosts to cover this host.\n"
    b"\n"
    b"Note: a placeholder in the URL PATH or QUERY is never substituted (the\n"
    b"request-target is forwarded verbatim), so it is always refused. Send the\n"
    b"credential in a header or the request body instead.\n"
    b"\n"
    b"Note: this fence keys on the placeholder SHAPE, and a whole delimited\n"
    b"placeholder is refused even when it is legitimate payload data (a log\n"
    b"line, a diff, a config file being uploaded). That false positive is\n"
    b"deliberate -- an unexchangeable placeholder is indistinguishable from\n"
    b"one, and guessing wrong transmits a credential-shaped token. Encode or\n"
    b"redact such content (base64, escaping, masking) to send it.\n"
)

# Matches the minted placeholder shape: the greppable prefix plus the 32 hex
# chars ``mint_secret_placeholder`` emits, ANCHORED at both ends on a
# non-placeholder-alphabet boundary. The prefix+hex alone is not enough: a
# 33rd hex char (or a longer opaque blob that merely happens to embed the
# prefix) would match a 32-char window inside it and refuse legitimate
# traffic. A real minted placeholder is always delimited — it is a whole env
# var value, a whole Bearer token, a JSON string, a Basic user/pass field — so
# requiring the boundary keeps every genuine miss while dropping the
# false-positive class (MEDIUM finding: user data / code samples that merely
# CONTAIN a placeholder-shaped substring).
#
# ``[0-9A-Za-z_]`` is the boundary alphabet because the placeholder itself is
# drawn from it (prefix has ``_``, body is hex); anything else — quote, colon,
# space, comma, brace, ``/``, end-of-string — is a legitimate delimiter.
#
# THE REMAINING FALSE POSITIVE, AND WHY IT STAYS (the deliberate decision on
# the MEDIUM finding). Boundary anchoring kills the *embedded-window* class (a
# longer opaque token, prose that merely mentions the prefix). It does NOT and
# CANNOT kill the *delimited* class: a request whose legitimate payload
# contains a whole, delimited, placeholder-shaped token — a log line being
# shipped to an observability API, a diff of a `.env` file, an issue comment
# quoting one — is refused with 421 even though nothing is wrong with it.
#
# We keep that refusal, on purpose:
#
#   * The two cases are NOT DISTINGUISHABLE HERE. The scan runs POST-swap on a
#     request whose provenance is gone: a placeholder that no rule exchanged
#     and a placeholder-shaped literal the sandbox typed are the same bytes in
#     the same position. There is no signal left to separate them — not the
#     header, not the content type, not the position (a real miss can sit in a
#     JSON body, and legitimate data can sit in ``Authorization``).
#   * The two errors are NOT SYMMETRIC. Refusing legitimate content costs a
#     421 with a body that names the cause and the workaround — loud, local,
#     immediately actionable, and the caller can encode/redact the value.
#     Forwarding a real miss puts a credential-shaped token on the wire and
#     draws a 401 that is indistinguishable from a bad secret — the exact
#     silent, weeks-long misdiagnosis eumemic/eumemic-ops#331 exists to end.
#     A fence that fails open on ambiguity is not a fence.
#   * Any narrowing we could write would be a GUESS about intent (allow it in
#     bodies but not headers? only under some content types? only when it
#     doesn't look like a credential?), and every such guess is a rule an
#     attacker — or an unlucky legitimate miss — can land on. Cheap
#     availability cost, uncapped confidentiality cost: take the availability
#     cost.
#   * The false positive is BOUNDED and RARE by construction: it needs a whole
#     ``AIOS_SECRET_PLACEHOLDER_`` + exactly-32-hex token, delimited, in an
#     outbound request. That string is minted by this system; it does not occur
#     in the wild by accident.
#
# So this is a fail-closed-on-ambiguity trade, not an oversight, and
# ``test_legitimate_delimited_placeholder_shaped_payload_is_refused_by_design``
# pins it AS a trade — naming the cost, asserting the operator gets a
# self-explaining refusal, and asserting the encoded workaround passes.
_PLACEHOLDER_BODY = re.escape(SECRET_PLACEHOLDER_PREFIX) + r"[0-9a-f]{32}"
_PLACEHOLDER_RE = re.compile(r"(?<![0-9A-Za-z_])" + _PLACEHOLDER_BODY + r"(?![0-9A-Za-z_])")
_PLACEHOLDER_BODY_BYTES = re.escape(SECRET_PLACEHOLDER_PREFIX.encode()) + rb"[0-9a-f]{32}"
_PLACEHOLDER_RE_BYTES = re.compile(
    rb"(?<![0-9A-Za-z_])" + _PLACEHOLDER_BODY_BYTES + rb"(?![0-9A-Za-z_])"
)


# Where a residual placeholder was found. NON-SECRET by construction: it names
# a REGION of the request, never any request-derived byte. This is the ONLY
# scan-derived value that may ever be logged.
#
# WHY THE MATCHED BYTES MAY NEVER BE LOGGED (the CRITICAL finding on the first
# cut of this fence): the scan runs POST-swap, so the content it inspects
# contains REAL SECRETS. A vault secret is arbitrary operator-supplied text —
# nothing stops one from being, or containing, a placeholder-shaped string. In
# that case a SUCCESSFUL substitution is misread as a residual placeholder and
# logging "the matched token" writes the real credential to the log. There is
# no safe prefix either (a prefix of a secret is still secret material). So the
# refusal log carries the FACT, the REGION, and a count — never a byte, never a
# prefix, never a length-revealing field derived from the match.
_RESIDUAL_IN_AUTHORIZATION = "authorization_header"
_RESIDUAL_IN_BASIC_CREDENTIAL = "authorization_basic_credential"
_RESIDUAL_IN_HEADER = "header_value"
_RESIDUAL_IN_BODY = "body"
_RESIDUAL_IN_REQUEST_TARGET = "request_target"


def _residual_placeholder_region(
    headers: list[tuple[str, str]], body: bytes, target: str | None = None
) -> str | None:
    """The REGION of the post-swap request holding an unexchanged placeholder.

    Runs on the ALREADY-SWAPPED headers, body and (unswappable by design)
    request target, so anything it finds is either a placeholder no rule in
    this session's swap set could exchange, or — indistinguishably from here —
    a real secret that happens to have the placeholder shape. Both outcomes
    must refuse: forwarding case 1 transmits the literal placeholder (the bug),
    and case 2 cannot be told apart from it without comparing against secret
    material, which is exactly what we refuse to do in a decision that gets
    logged.

    ``Authorization: Basic`` values are decoded before the scan for the same
    reason ``_swap_header_value`` decodes them: base64 shifts byte boundaries,
    so a placeholder riding inside a Basic credential is not a literal
    substring of the header and a raw scan would miss the exact case
    (git-over-HTTPS, ``curl -u``) that motivated this fence.

    Returns a fixed REGION LABEL from the ``_RESIDUAL_IN_*`` set — a constant
    chosen from a closed vocabulary, carrying **zero** request-derived bytes
    and therefore safe to log — or ``None`` when the request is clean.
    """
    if target is not None and _PLACEHOLDER_RE.search(target) is not None:
        return _RESIDUAL_IN_REQUEST_TARGET
    for name, value in headers:
        lname = name.lower()
        if lname == "authorization":
            decoded = _decode_basic_credential(value)
            if decoded is not None:
                if _PLACEHOLDER_RE.search(decoded) is not None:
                    return _RESIDUAL_IN_BASIC_CREDENTIAL
                continue
            if _PLACEHOLDER_RE.search(value) is not None:
                return _RESIDUAL_IN_AUTHORIZATION
            continue
        if _PLACEHOLDER_RE.search(value) is not None:
            return _RESIDUAL_IN_HEADER
    if _PLACEHOLDER_RE_BYTES.search(body) is not None:
        return _RESIDUAL_IN_BODY
    return None


def _swap_header_value(name: str, value: str, swaps: list[tuple[str, str]]) -> str:
    """Swap placeholders in a single forwarded header value.

    ``Authorization: Basic <b64>`` is decoded first: HTTP Basic auth carries
    the credential as ``base64("user:pass")``, and base64 shifts byte
    boundaries so the injected ``AIOS_SECRET_PLACEHOLDER_…`` does not appear as
    a literal substring of the encoded value — a raw ``.replace()`` over the
    header is a no-op and the placeholder rides out to the remote (git over
    HTTPS, ``curl -u``, …). So when a Basic credential is present we decode the
    ``user:pass``, run the swap over the *decoded* text, and re-encode. Every
    other header value (``Bearer …``, ``X-Api-Key: …``, custom schemes) keeps
    the literal-substring swap.
    """
    if name.lower() == "authorization":
        decoded = _decode_basic_credential(value)
        if decoded is not None:
            swapped = _apply_swaps_str(decoded, swaps)
            # UTF-8 per RFC 7617's default charset: a vault secret may hold any
            # Unicode codepoint, and ``latin-1`` would ``UnicodeEncodeError`` on one
            # outside U+00FF — crashing the request into a TLS reset.
            reencoded = base64.b64encode(swapped.encode("utf-8")).decode("ascii")
            return f"Basic {reencoded}"
    return _apply_swaps_str(value, swaps)


def _decode_basic_credential(value: str) -> str | None:
    """Decode an ``Authorization: Basic <b64>`` value to its ``user:pass``.

    Returns ``None`` (leaving the value to the literal-substring swap) when the
    scheme is not ``Basic`` or the credential is not valid base64 / not
    decodable text — fail open to the existing path rather than mangle a header
    we don't understand.
    """
    parts = value.split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "basic":
        return None
    try:
        raw = base64.b64decode(parts[1].strip(), validate=True)
        return raw.decode("utf-8")  # RFC 7617 default; symmetric with the re-encode
    except (binascii.Error, ValueError):
        return None


# Promoted to :mod:`aios.pinned_transport` (now shared with ``PinnedTransport``);
# the egress proxy remains the security-critical consumer of its fail-closed /
# IPv4-preferred semantics. The module-scope alias is load-bearing: the connect
# path below and the tests' ``sep._resolve_pinned_ip`` monkeypatch resolve it here.
_resolve_pinned_ip = resolve_pinned_ip

# The ONLY networking modes that permit blind-relaying an unrecognized SNI.
# Membership, not inequality: ``Literal`` is an annotation, NOT runtime
# validation, so a typo, a future mode, or a mis-deserialized field arrives
# here as an arbitrary string. Gating on "is provably in this set" makes every
# unknown value land on the STRICT (fail-closed) side; gating on
# ``!= "limited"`` made every unknown value land on the PERMISSIVE side, which
# at a credential-exfiltration boundary is the wrong default (aios#2138).
_RELAY_PERMITTED_MODES: frozenset[str] = frozenset({"unrestricted"})


def _h11_send(conn: h11.Connection, event: h11.Event) -> bytes:
    """``conn.send`` returns ``None`` for events that frame no bytes."""
    data = conn.send(event)
    return data if data is not None else b""


class SecretEgressProxy:
    """One per session; holds the placeholder→secret map in memory, terminates
    TLS for allow-listed hosts, and swaps placeholders for secrets on egress.

    Lifetime is bounded by the session container's lifetime: when the
    container is released or recycled the proxy is stopped and the in-memory
    secret map is dropped.
    """

    def __init__(
        self,
        credentials: Iterable[ResolvedEnvVarCredential],
        *,
        networking_mode: Literal["limited", "unrestricted"] = "limited",
        owner_id: str | None = None,
    ) -> None:
        # Flatten (cred, allowed-host entry) into swap rules. The host is
        # lowercased ONCE here so the SNI gate and the swap map compare
        # against a normalized host — parse_allowed_host_entry stores the
        # host as-given (mixed case is valid), and the incoming SNI is
        # lowercased, so the stored side must be too or a legitimately
        # allowed mixed-case host fails closed.
        self._rules: list[tuple[str, str | None, str, str]] = []
        for cred in credentials:
            for entry in cred.allowed_hosts:
                host, prefix = parse_allowed_host_entry(entry)
                self._rules.append((host.lower(), prefix, cred.placeholder, cred.secret_value))
        # The leaf-mint gate AND the cache bound: only an SNI host in this set
        # ever reaches the mint path, so a hostile sandbox can't flood
        # distinct SNIs to balloon the leaf cache.
        self._allowed_hosts: frozenset[str] = frozenset(h for h, _, _, _ in self._rules)
        self._networking_mode = networking_mode
        # Resolve the string mode to a capability ONCE, at construction, so the
        # dispatch hot path can never re-derive it with a different (inverted)
        # test. Unknown/unrecognized ⇒ False ⇒ fail closed.
        self._relay_unrecognized_sni: bool = networking_mode in _RELAY_PERMITTED_MODES
        self._owner_id = owner_id
        # Hard cap on the whole-buffered request body (the placeholder→secret
        # swap needs the body buffered, but the sandbox is untrusted, so an
        # over-cap body 413s before any upstream connection). Snapshot the int
        # once at construction so the hot read-loop touches a plain attribute.
        self._max_body_bytes: int = get_settings().sandbox_egress_max_request_bytes
        self._ca: EgressCA = get_egress_ca()
        # host -> (server context, that leaf's notAfter). The expiry is kept
        # alongside the context so a long-lived proxy re-mints before the
        # leaf dies instead of serving it forever (#2553).
        self._leaf_ctx: dict[str, tuple[ssl.SSLContext, datetime]] = {}
        self._sni: weakref.WeakKeyDictionary[ssl.SSLObject, str] = weakref.WeakKeyDictionary()
        self._client = httpx.AsyncClient(
            timeout=_UPSTREAM_TIMEOUT_S,
            follow_redirects=False,
            # Force a fresh upstream handshake per request. Pooled connections
            # key on IP-origin only and silently ignore a later request's
            # sni_hostname on reuse, so two allowed hosts sharing a pinned IP
            # could ride one another's verified TLS session — cross-host
            # secret confusion. A zero keepalive cap makes the per-request
            # sni_hostname always authoritative.
            limits=httpx.Limits(max_keepalive_connections=0),
        )
        # Per-session URL guard (parity with git_proxy): not a true isolation
        # primitive, just limits blast radius if the port is exposed.
        self._secret = secrets.token_urlsafe(32)
        self._server: asyncio.Server | None = None
        self._tls_server: asyncio.Server | None = None
        self._tls_port: int | None = None
        self._port: int | None = None
        # Worker-controlled resolver for THIS session's credential names
        # (#2042). Seeded from the same host set that gates leaf minting, so
        # the names we hijack and the names we will terminate TLS for can never
        # drift apart. Its lifecycle is this proxy's lifecycle: a resolver that
        # cannot start fails ``start()``, which fails the provision — a sandbox
        # that cannot protect a credential must not be able to send one.
        self._dns = CredentialDnsResolver(self._allowed_hosts)
        # In-flight connection handlers, tracked so stop() can cancel them
        # (releasing the secret map) rather than block on wait_closed().
        self._conns: set[asyncio.Task[None]] = set()

    @property
    def secret(self) -> str:
        return self._secret

    @property
    def port(self) -> int:
        assert self._port is not None, "SecretEgressProxy.start() has not completed"
        return self._port

    @property
    def dns_port(self) -> int:
        """Port of this session's credential resolver (#2042).

        The netns DNAT sends ALL sandbox ``:53`` here, so credential names
        resolve to :data:`~aios.sandbox.credential_dns.CREDENTIAL_SENTINEL_IP`
        and can never resolve to a real upstream address — which is what makes
        an address no sampler ever saw structurally incapable of bypassing this
        proxy.
        """
        return self._dns.port

    async def start(self) -> None:
        """Start the credential resolver, then bind the raw ClientHello
        dispatcher and the private terminating listener."""
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.sni_callback = self._sni_callback
        try:
            # The resolver comes up FIRST and its failure is fatal (#2042): if
            # credential names cannot be pinned to the sentinel, the sandbox
            # would learn real pool addresses and could reach them directly, so
            # there must be no sandbox at all. ``CredentialDnsError`` propagates
            # out of ``start()`` exactly like a bind failure below.
            await self._dns.start()
            # TLS termination lives on loopback.  The public listener must see
            # the ClientHello bytes before OpenSSL consumes them so it can send
            # colliding, unrecognized names straight through under Unrestricted.
            self._tls_server = await asyncio.start_server(self._handle, "127.0.0.1", 0, ssl=ctx)
            self._tls_port = self._tls_server.sockets[0].getsockname()[1]
            self._server = await asyncio.start_server(self._dispatch, "0.0.0.0", 0)
            self._port = self._server.sockets[0].getsockname()[1]
        except BaseException:
            await self.stop()
            raise
        log.info("secret_egress_proxy.started", port=self._port)

    async def _dispatch(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        if task is not None:
            self._conns.add(task)
        upstream_writer: asyncio.StreamWriter | None = None
        host: str | None = None
        try:
            hello, host = await self._read_client_hello(reader)
            if host is None:
                log.warning(
                    "secret_egress_proxy.sni_refused",
                    server_name=None,
                    credential_hosts=sorted(self._allowed_hosts),
                    owner_id=self._owner_id,
                    networking_mode=self._networking_mode,
                )
                return
            if host in self._allowed_hosts:
                assert self._tls_port is not None
                upstream_reader, upstream_writer = await asyncio.open_connection(
                    "127.0.0.1", self._tls_port
                )
            elif not self._relay_unrecognized_sni:
                # STRICT path: Limited, and every mode we do not positively
                # recognize as relay-permitting. Fail closed on the unknown.
                log.warning(
                    "secret_egress_proxy.sni_refused",
                    server_name=host,
                    credential_hosts=sorted(self._allowed_hosts),
                    owner_id=self._owner_id,
                    networking_mode=self._networking_mode,
                )
                return
            else:
                pinned = await _resolve_pinned_ip(host, _UPSTREAM_PORT)
                if pinned is None:
                    log.warning(
                        "secret_egress_proxy.sni_relay_blocked",
                        server_name=host,
                        credential_hosts=sorted(self._allowed_hosts),
                        owner_id=self._owner_id,
                    )
                    return
                upstream_reader, upstream_writer = await asyncio.open_connection(
                    pinned, _UPSTREAM_PORT, family=socket.AF_INET if ":" not in pinned else 0
                )
                log.info(
                    "secret_egress_proxy.sni_blind_relay",
                    server_name=host,
                    credential_hosts=sorted(self._allowed_hosts),
                    owner_id=self._owner_id,
                )
            upstream_writer.write(hello)
            await upstream_writer.drain()
            # One shared flag per connection: whichever direction ends first
            # sets it, which bounds the other. gather() then completes instead
            # of parking forever on a peer that has already hung up.
            peer_ended = asyncio.Event()
            await asyncio.gather(
                self._pipe(reader, upstream_writer, peer_ended),
                self._pipe(upstream_reader, writer, peer_ended),
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # A client that hung up is not a failure: Python's HTTP clients reset the
            # connection as soon as they have their answer, on every request.
            if reader.exception() is None:
                log.warning(
                    "secret_egress_proxy.dispatch_error",
                    error_type=type(exc).__name__,
                    server_name=host,
                    owner_id=self._owner_id,
                )
        finally:
            if task is not None:
                self._conns.discard(task)
            if upstream_writer is not None:
                upstream_writer.close()
                with contextlib.suppress(Exception):
                    await upstream_writer.wait_closed()
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    @staticmethod
    async def _read_relay_chunk(
        reader: asyncio.StreamReader, peer_ended: asyncio.Event
    ) -> bytes | None:
        """One relay read. ``b""`` on EOF, ``None`` when the idle bound expires.

        While BOTH directions are live the read is unbounded — a quiet but open
        connection is legitimate. The moment the other direction ends,
        ``peer_ended`` fires and the read becomes bounded, INCLUDING a read that
        is already in flight (which is the whole point: the leak was a read
        parked forever on a peer that had already gone away).
        """
        read = asyncio.ensure_future(reader.read(_READ_CHUNK))
        try:
            if not peer_ended.is_set():
                ended = asyncio.ensure_future(peer_ended.wait())
                try:
                    await asyncio.wait({read, ended}, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    ended.cancel()
                if read.done():
                    return read.result()
            # The peer direction is gone: this side gets a bounded window to
            # move at least one more byte. Re-armed per chunk, so a transfer
            # still in flight completes; only a fully idle window ends it.
            # ``shield`` keeps the in-flight read intact across the bound so
            # the timeout cancels the WAIT, not the read, which is then
            # disposed of once, below.
            try:
                return await asyncio.wait_for(asyncio.shield(read), _RELAY_HALF_CLOSE_IDLE_S)
            except TimeoutError:
                return None
        finally:
            # Never awaited here: awaiting (and suppressing) in a finally can
            # swallow a cancellation aimed at the dispatch task itself, which
            # stop() relies on. Cancel it, or retrieve its exception so asyncio
            # does not warn about an unretrieved one.
            if not read.done():
                read.cancel()
            elif not read.cancelled():
                read.exception()

    @staticmethod
    async def _pipe(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter, peer_ended: asyncio.Event
    ) -> None:
        """Copy one direction of a relay, then half-close and mark it ended.

        The ``finally`` is load-bearing on BOTH counts. Setting ``peer_ended``
        unblocks the sibling direction (an unbounded read parked on a peer that
        has already hung up is exactly how a dispatch task and its two sockets
        leaked on every connection). ``write_eof`` propagates the half-close so
        the surviving peer learns the stream ended instead of waiting out the
        idle bound — EOF propagation, not just a timeout.
        """
        try:
            while True:
                data = await SecretEgressProxy._read_relay_chunk(reader, peer_ended)
                if not data:  # b"" = clean EOF, None = idle bound expired
                    return
                writer.write(data)
                await writer.drain()
        finally:
            peer_ended.set()
            with contextlib.suppress(Exception):
                if writer.can_write_eof():
                    writer.write_eof()

    @staticmethod
    async def _read_client_hello(reader: asyncio.StreamReader) -> tuple[bytes, str | None]:
        """Read bounded TLS records through one ClientHello and extract its SNI."""
        wire = bytearray()
        handshake = bytearray()
        while len(wire) < 131072:
            header = await asyncio.wait_for(reader.readexactly(5), _INBOUND_IDLE_TIMEOUT_S)
            # ``header[3:5]`` is the TLS record length: two bytes, so its range
            # IS 0..65535 and a ``length > 65535`` clause here can never fire
            # (verified: 0 of all 65536 values satisfy it). Dropped rather than
            # kept as reassuring-looking dead code — it read as a bounds check
            # that was doing work when it was not. The real bound on a record
            # is structural (two bytes); the real bound on the HANDSHAKE is the
            # 131072 wire cap in the loop condition and the ``hello_length``
            # check below, both of which are live and load-bearing.
            length = int.from_bytes(header[3:5], "big")
            if header[0] != 22:  # not a handshake record → not a ClientHello
                return bytes(wire + header), None
            payload = await asyncio.wait_for(reader.readexactly(length), _INBOUND_IDLE_TIMEOUT_S)
            wire.extend(header)
            wire.extend(payload)
            handshake.extend(payload)
            if len(handshake) < 4:
                continue
            hello_length = int.from_bytes(handshake[1:4], "big")
            if handshake[0] != 1 or hello_length > 131072:
                return bytes(wire), None
            if len(handshake) >= hello_length + 4:
                return bytes(wire), SecretEgressProxy._client_hello_sni(
                    bytes(handshake[4 : hello_length + 4])
                )
        return bytes(wire), None

    @staticmethod
    def _client_hello_sni(hello: bytes) -> str | None:
        try:
            pos = 34  # version + random
            session_len = hello[pos]
            pos += 1 + session_len
            cipher_len = int.from_bytes(hello[pos : pos + 2], "big")
            pos += 2 + cipher_len
            compression_len = hello[pos]
            pos += 1 + compression_len
            extensions_len = int.from_bytes(hello[pos : pos + 2], "big")
            pos += 2
            end = pos + extensions_len
            if end > len(hello):
                return None
            while pos + 4 <= end:
                kind = int.from_bytes(hello[pos : pos + 2], "big")
                size = int.from_bytes(hello[pos + 2 : pos + 4], "big")
                value = hello[pos + 4 : pos + 4 + size]
                pos += 4 + size
                if pos > end:
                    return None
                if kind == 0 and len(value) >= 5 and value[2] == 0:
                    name_len = int.from_bytes(value[3:5], "big")
                    if name_len != len(value) - 5:
                        return None
                    return value[5:].decode("ascii").lower()
        except (IndexError, UnicodeDecodeError):
            return None
        return None

    async def stop(self) -> None:
        """Stop serving and drop the in-memory secret map.

        ``Server.wait_closed()`` only JOINS in-flight handlers, so a handler
        streaming a slow upstream would block teardown for up to
        ``_UPSTREAM_TIMEOUT_S`` (and keep the secret swap map alive that
        whole time). ``abort_clients()`` tears down every accepted transport —
        including a connection whose TLS handshake is still completing and
        whose handler is therefore not yet in ``_conns`` — and cancelling the
        tracked handlers unwinds their frames promptly. None-guarded so a
        failed-bind start() can still clean up.
        """
        try:
            servers = [s for s in (self._server, self._tls_server) if s is not None]
            for server in servers:
                server.close()
                server.abort_clients()
            if servers:
                tasks = list(self._conns)
                for task in tasks:
                    task.cancel()
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)
                await asyncio.gather(*(server.wait_closed() for server in servers))
        finally:
            # Drop the secret map and per-host leaves (the documented contract);
            # they are otherwise only reclaimed when the proxy object is GC'd.
            self._rules = []
            self._leaf_ctx = {}
            with contextlib.suppress(Exception):
                await self._dns.stop()
            await self._client.aclose()
        log.info("secret_egress_proxy.stopped", port=self._port)

    def _sni_callback(
        self, sslobj: ssl.SSLObject, server_name: str | None, sslctx: ssl.SSLContext
    ) -> int | None:
        """Select (mint) the per-host leaf during the TLS handshake.

        THE fail-closed enforcement point: refuse to mint for an absent SNI
        or a host outside the allow-set, so the handshake aborts before
        anything terminates. Returns an OpenSSL alert (handshake reset) on
        any refusal or error; ``None`` on success.
        """
        try:
            if not server_name:
                return ssl.ALERT_DESCRIPTION_UNRECOGNIZED_NAME
            host = server_name.lower()
            if host not in self._allowed_hosts:
                return ssl.ALERT_DESCRIPTION_UNRECOGNIZED_NAME
            sslobj.context = self._leaf_context(host)
            self._sni[sslobj] = host
            return None
        except Exception:
            log.warning("secret_egress_proxy.sni_callback_error", server_name=server_name)
            return ssl.ALERT_DESCRIPTION_INTERNAL_ERROR

    def _leaf_context(self, host: str, *, now: datetime | None = None) -> ssl.SSLContext:
        """A TLS server context presenting a leaf for ``host``, minted per
        host and cached — but only while the cached leaf has more than
        ``_LEAF_REFRESH_MARGIN`` of validity left. The proxy lives as long
        as the sandbox, which can outlast ``LEAF_VALIDITY_DAYS``; past that
        the cached leaf is re-minted (the SNI callback swaps
        ``sslobj.context`` per handshake, so the next connection picks up
        the fresh leaf) rather than serving an expired cert (#2553).

        ``load_cert_chain`` has no in-memory variant, so the leaf key is
        written to a 0600 temp file and unlinked immediately — always, even
        if the load raises. The key is an ephemeral per-host leaf (not the CA
        key, not the secret)."""
        if now is None:
            now = datetime.now(UTC)
        cached = self._leaf_ctx.get(host)
        if cached is not None:
            cached_ctx, not_after = cached
            if not_after - now > _LEAF_REFRESH_MARGIN:
                return cached_ctx
        cert, key = mint_server_leaf(self._ca, host, now=now)
        pem = cert.public_bytes(serialization.Encoding.PEM) + key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
        fd, tmp = tempfile.mkstemp(suffix=".pem")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(pem)
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(tmp)
        finally:
            os.unlink(tmp)
        self._leaf_ctx[host] = (ctx, cert.not_valid_after_utc)
        return ctx

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        if task is not None:
            self._conns.add(task)
        try:
            await self._serve_one(reader, writer)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # Log only the exception TYPE, never str(exc): post-swap, an
            # exception message can carry the real secret (e.g. an illegal-
            # header error quotes the offending header value verbatim).
            log.warning("secret_egress_proxy.handler_error", error_type=type(exc).__name__)
        finally:
            if task is not None:
                self._conns.discard(task)
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    async def _serve_one(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        ssl_object = writer.get_extra_info("ssl_object")
        host = self._sni.get(ssl_object) if ssl_object is not None else None
        if host is None:
            # The sni_callback gate guarantees an allow-set host before we get
            # here; this is purely defensive (e.g. a dropped weakref).
            return

        conn = h11.Connection(h11.SERVER)
        # Read the head FIRST, gate, and only THEN read the body. A request to
        # a host whose egress is blocked gets a 502 before its body is ever
        # drained, so a sandbox can't force the worker to buffer an arbitrary
        # payload toward a host it will never reach.
        request = await self._read_head(conn, reader)
        if request is None:
            return  # client hung up / stalled before a complete request head

        method = request.method.decode("ascii")
        target = request.target.decode("latin-1")  # request-target is bytes
        # The request-target is spliced into the upstream URL *authority*
        # position (``https://{pinned}:443{target}`` below), not the path. h11's
        # SERVER parser is permissive and yields a non-origin target verbatim —
        # ``GET @evil.com:443/ HTTP/1.1`` arrives here as ``target="@evil.com:443/"``
        # with no complaint — so a target beginning with ``@`` is parsed by httpx
        # as URL *userinfo* (``{pinned}:443``) with everything after the ``@`` as
        # the host, rebinding the upstream connect to an attacker-chosen
        # host:port and bypassing the only SSRF gate (``_resolve_pinned_ip`` only
        # ever sees the SNI host). This proxy is the TLS-terminating origin, so
        # the only valid request-target is origin-form (``/``-leading); reject
        # absolute-form / asterisk-form / ``@``-form / authority-shaped targets
        # BEFORE the body is read, the upstream is resolved, or the URL is built.
        if not target.startswith("/"):
            await self._send_simple(conn, writer, 400, b"invalid request-target")
            return
        path = _request_path(target)

        # Per-request swap map: only creds whose host matches the SNI host AND
        # whose path gate passes. A non-matching cred's placeholder rides
        # through unswapped (clean fail — blocking the host is #878's job).
        swaps = [
            (placeholder, secret)
            for h, prefix, placeholder, secret in self._rules
            if h == host and (prefix is None or _path_within_prefix(prefix, path))
        ]

        pinned = await _resolve_pinned_ip(host, _UPSTREAM_PORT)
        if pinned is None:
            # A final status before the body also tells an Expect: 100-continue
            # client not to send it (RFC 7231 §5.1.1).
            await self._send_simple(conn, writer, 502, b"egress blocked")
            return

        # We are the TLS-terminating origin, so we own the 100-continue
        # handshake the upstream never sees (we strip Expect): tell the client
        # to send the body now that the host has cleared the egress gate.
        if conn.client_is_waiting_for_100_continue:
            writer.write(_h11_send(conn, h11.InformationalResponse(status_code=100, headers=[])))
            await writer.drain()

        body = await self._read_body(conn, reader)
        if body is None:
            return  # client stalled mid-body
        if isinstance(body, _BodyTooLarge):
            # Over the worker-memory cap: fail hard before any upstream
            # connection (parity with the 502 egress-blocked path above). No
            # response has been sent yet, so the connection is still in
            # SEND_RESPONSE and the 413 frames cleanly.
            await self._send_simple(conn, writer, 413, b"request body too large")
            return

        fwd_headers = self._forward_headers(request.headers.raw_items(), host, swaps)
        swapped_body = _apply_swaps_bytes(body, swaps)

        # FAIL LOUD on a substitution miss (eumemic/eumemic-ops#331). Anything
        # still matching the placeholder shape after the swap is a placeholder
        # this session's swap set could not exchange. Historically it rode out
        # to the remote verbatim and came back as the upstream's ``401 Bad
        # credentials`` — an upstream verdict on a credential the upstream
        # never actually received, which is why a substitution miss was
        # indistinguishable from a real auth failure. Refuse it here: no
        # upstream connection is opened, so the literal placeholder is never
        # transmitted, and the caller gets an error that NAMES the cause.
        #
        # The REQUEST TARGET (path + query) is scanned too even though it is
        # deliberately never swapped. Excluding it from the scan while still
        # forwarding it verbatim is a live transmission path: a credential
        # carried in a query parameter (``?token=<placeholder>``,
        # ``?access_token=…``) would go upstream literally — the exact leak the
        # fence exists to stop, one field over. Scanning it makes the invariant
        # whole: NOTHING placeholder-shaped reaches ``self._client.send``.
        residual_region = _residual_placeholder_region(fwd_headers, swapped_body, target)
        if residual_region is not None:
            log.warning(
                "secret_egress_proxy.placeholder_substitution_failed",
                host=host,
                # NOTHING request-derived is logged. The scan runs POST-swap,
                # so its input contains real secrets, and a real secret with
                # the placeholder shape makes a SUCCESSFUL swap look residual —
                # logging the matched bytes (or any prefix of them) would then
                # write the credential to the log. ``region`` is a constant
                # from a closed vocabulary; ``swap_rule_count`` counts this
                # session's rules, not request content. ``path`` is dropped
                # too: it is sandbox-controlled and, per the request-target
                # scan above, may itself be where the token sits.
                region=residual_region,
                swap_rule_count=len(swaps),
            )
            await self._send_substitution_failure(conn, writer)
            return

        # The URL carries the request-target verbatim — the placeholder is
        # NEVER swapped in the path/query, only in headers and body.
        url = f"https://{_bracket(pinned)}:{_UPSTREAM_PORT}{target}"
        try:
            upstream_req = self._client.build_request(
                method,
                url,
                headers=fwd_headers,
                content=swapped_body,
                # Pin the connection to the resolved IP (URL host) while
                # keeping SNI + cert verification on the real hostname.
                extensions={"sni_hostname": host},
            )
            upstream = await self._client.send(upstream_req, stream=True)
        except Exception as exc:
            # Broad by design: build_request can raise non-RequestError (e.g.
            # UnicodeEncodeError on a non-ASCII swapped header value), and the
            # model should see a clean 502 and retry rather than a reset
            # connection. Log only the type — str(exc) can carry the secret.
            log.warning(
                "secret_egress_proxy.upstream_error", host=host, error_type=type(exc).__name__
            )
            await self._send_simple(conn, writer, 502, b"upstream error")
            return
        try:
            await self._stream_response(conn, writer, upstream)
        finally:
            await upstream.aclose()

    async def _read_until_data(self, reader: asyncio.StreamReader) -> bytes | None:
        """One inbound read bounded by the idle timeout; ``None`` on stall."""
        try:
            return await asyncio.wait_for(reader.read(_READ_CHUNK), _INBOUND_IDLE_TIMEOUT_S)
        except TimeoutError:
            return None

    async def _read_head(
        self, conn: h11.Connection, reader: asyncio.StreamReader
    ) -> h11.Request | None:
        """Read up to and including the request head (the ``Request`` event)."""
        while True:
            event = conn.next_event()
            if event is h11.NEED_DATA:
                data = await self._read_until_data(reader)
                if not data:
                    return None  # EOF or idle timeout before the head
                conn.receive_data(data)
                continue
            if isinstance(event, h11.Request):
                return event
            return None  # connection closed before a request

    async def _read_body(
        self, conn: h11.Connection, reader: asyncio.StreamReader
    ) -> bytes | _BodyTooLarge | None:
        """Read the request body (h11 ``Data`` events) up to ``EndOfMessage``.

        The body is buffered whole so the placeholder can be swapped across
        chunk boundaries; this runs only after the egress gate has passed.

        Three discriminated outcomes (the caller total-matches them):

        * ``bytes`` — the complete body (forward it upstream).
        * ``None`` — the client stalled mid-body (idle timeout); drop.
        * ``_BODY_TOO_LARGE`` — the body grew past ``self._max_body_bytes``;
          the caller sends a ``413`` and opens no upstream connection. The
          breach is caught as the ``bytearray`` grows so it can never exceed
          the ceiling by more than one inbound chunk before we bail.
        """
        body = bytearray()
        while True:
            event = conn.next_event()
            if event is h11.NEED_DATA:
                data = await self._read_until_data(reader)
                if data is None:
                    return None  # idle timeout mid-body
                conn.receive_data(data)
                continue
            if isinstance(event, h11.Data):
                body += event.data
                if len(body) > self._max_body_bytes:
                    return _BODY_TOO_LARGE  # discriminated from the None stall
            else:  # EndOfMessage / ConnectionClosed / PAUSED
                return bytes(body)

    def _forward_headers(
        self, raw_items: list[tuple[bytes, bytes]], host: str, swaps: list[tuple[str, str]]
    ) -> list[tuple[str, str]]:
        fwd: list[tuple[str, str]] = []
        for raw_name, raw_value in raw_items:
            name = raw_name.decode("latin-1")
            if name.lower() in _HOP_BY_HOP_REQUEST_HEADERS:
                continue
            fwd.append((name, _swap_header_value(name, raw_value.decode("latin-1"), swaps)))
        # Forward to (and name) the SNI host we terminated for.
        fwd.append(("host", host))
        return fwd

    async def _stream_response(
        self, conn: h11.Connection, writer: asyncio.StreamWriter, upstream: httpx.Response
    ) -> None:
        # httpx decodes content-encoding in aiter_bytes, so a content-length
        # from an encoded response would be wrong — drop it then and let h11
        # re-frame as chunked. With no content-encoding the length is accurate;
        # keep it so a known-length or bodiless response (e.g. a HEAD reply) is
        # length-framed instead of carrying a spurious Transfer-Encoding.
        had_encoding = any(name.lower() == b"content-encoding" for name, _ in upstream.headers.raw)
        resp_headers: list[tuple[bytes, bytes]] = []
        for name, value in upstream.headers.raw:
            lname = name.decode("latin-1").lower()
            if lname == "content-length":
                if not had_encoding:
                    resp_headers.append((name, value))
                continue
            if lname in _HOP_BY_HOP_RESPONSE_HEADERS:
                continue
            resp_headers.append((name, value))
        resp_headers.append((b"connection", b"close"))
        writer.write(
            _h11_send(conn, h11.Response(status_code=upstream.status_code, headers=resp_headers))
        )
        # Responses are NOT scrubbed (#881) — stream straight back.
        async for chunk in upstream.aiter_bytes():
            framed = _h11_send(conn, h11.Data(data=chunk))
            if framed:
                writer.write(framed)
                await writer.drain()
        writer.write(_h11_send(conn, h11.EndOfMessage()))
        await writer.drain()

    async def _send_substitution_failure(
        self, conn: h11.Connection, writer: asyncio.StreamWriter
    ) -> None:
        """Refuse a request carrying an unexchangeable placeholder.

        Distinguishable from every other outcome on this path by construction:
        a dedicated status (``421``, never ``401``/``502``) AND a machine-
        readable ``x-aios-egress-error: placeholder_substitution_failed``
        header, so a caller can branch on the cause without parsing prose.
        """
        body = _PLACEHOLDER_SUBSTITUTION_FAILED_BODY
        if conn.our_state is not h11.SEND_RESPONSE:
            return
        headers = [
            (b"content-length", str(len(body)).encode()),
            (b"content-type", b"text/plain; charset=utf-8"),
            (
                _PLACEHOLDER_SUBSTITUTION_FAILED_HEADER.encode(),
                _PLACEHOLDER_SUBSTITUTION_FAILED_CODE.encode(),
            ),
            (b"connection", b"close"),
        ]
        writer.write(
            _h11_send(
                conn,
                h11.Response(status_code=_PLACEHOLDER_SUBSTITUTION_FAILED_STATUS, headers=headers),
            )
        )
        writer.write(_h11_send(conn, h11.Data(data=body)))
        writer.write(_h11_send(conn, h11.EndOfMessage()))
        await writer.drain()

    async def _send_simple(
        self, conn: h11.Connection, writer: asyncio.StreamWriter, status: int, body: bytes
    ) -> None:
        if conn.our_state is not h11.SEND_RESPONSE:
            return
        headers = [(b"content-length", str(len(body)).encode()), (b"connection", b"close")]
        writer.write(_h11_send(conn, h11.Response(status_code=status, headers=headers)))
        writer.write(_h11_send(conn, h11.Data(data=body)))
        writer.write(_h11_send(conn, h11.EndOfMessage()))
        await writer.drain()


__all__ = [
    "PLACEHOLDER_SUBSTITUTION_FAILED_CODE",
    "PLACEHOLDER_SUBSTITUTION_FAILED_HEADER",
    "PLACEHOLDER_SUBSTITUTION_FAILED_STATUS",
    "SecretEgressProxy",
]

# Public aliases for the fence's wire contract, so callers/tests assert against
# the module's exported names rather than private constants.
PLACEHOLDER_SUBSTITUTION_FAILED_STATUS = _PLACEHOLDER_SUBSTITUTION_FAILED_STATUS
PLACEHOLDER_SUBSTITUTION_FAILED_HEADER = _PLACEHOLDER_SUBSTITUTION_FAILED_HEADER
PLACEHOLDER_SUBSTITUTION_FAILED_CODE = _PLACEHOLDER_SUBSTITUTION_FAILED_CODE
