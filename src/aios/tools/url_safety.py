"""URL safety checks — blocks requests to private/internal network addresses.

Prevents SSRF (Server-Side Request Forgery) where a malicious prompt or
tool could trick the agent into fetching internal resources like cloud
metadata endpoints (169.254.169.254), localhost services, or private
network hosts.

Limitations (documented, not fixable at pre-flight level):
  - DNS rebinding (TOCTOU): an attacker-controlled DNS server with TTL=0
    can return a public IP for the check, then a private IP for the actual
    connection. Fixing this requires connection-level validation (e.g.
    Python's Champion library or an egress proxy like Stripe's Smokescreen).
  - Redirect-based bypass: web tools use Tavily's servers for actual
    fetching, so redirect handling is on their side.
"""

from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urlparse

from aios.logging import get_logger

log = get_logger(__name__)

# Hostnames that should always be blocked regardless of IP resolution
_BLOCKED_HOSTNAMES = frozenset(
    {
        "metadata.google.internal",
        "metadata.goog",
    }
)

# 100.64.0.0/10 (CGNAT / Shared Address Space, RFC 6598) is NOT covered by
# ipaddress.is_private — it returns False for both is_private and is_global.
# Must be blocked explicitly. Used by carrier-grade NAT, Tailscale/WireGuard
# VPNs, and some cloud internal networks.
_CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")


def _is_blocked_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True if the IP should be blocked for SSRF protection."""
    if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
        return True
    if ip.is_multicast or ip.is_unspecified:
        return True
    # CGNAT range not covered by is_private
    return ip in _CGNAT_NETWORK


def is_blocked_hostname(host: str) -> bool:
    """True if ``host`` is a known-internal name (cloud-metadata etc.).

    Public wrapper over :data:`_BLOCKED_HOSTNAMES` for the secret-egress proxy's
    resolve-time SSRF gate, so it doesn't import a private name.
    """
    return host.strip().lower() in _BLOCKED_HOSTNAMES


def is_blocked_ip(ip_str: str) -> bool:
    """True if ``ip_str`` resolves to a blocked range — or fails to parse.

    Fail-closed wrapper over :func:`_is_blocked_ip`: an address string the proxy
    cannot parse is treated as blocked rather than forwarded toward.
    """
    try:
        return _is_blocked_ip(ipaddress.ip_address(ip_str))
    except ValueError:
        return True


def is_safe_url(url: str) -> bool:
    """Return True if the URL target is not a private/internal address."""
    return why_unsafe(url) is None


def why_unsafe(url: str) -> str | None:
    """Why ``url`` must not be fetched, or ``None`` if nothing speaks against it.

    Resolves the hostname to an IP and checks against private ranges.
    Fails closed: DNS errors and unexpected exceptions block the request.
    """
    internal = "URL targets a private/internal address"
    try:
        parsed = urlparse(url)
        hostname = (parsed.hostname or "").strip().lower()
        if not hostname:
            return "URL has no host name"

        # Block known internal hostnames
        if hostname in _BLOCKED_HOSTNAMES:
            log.warning("blocked_internal_hostname", hostname=hostname)
            return internal

        # Try to resolve and check IP
        try:
            addr_info = socket.getaddrinfo(hostname, None, socket.AF_UNSPEC, socket.SOCK_STREAM)
        except socket.gaierror:
            # DNS resolution failed — fail closed. If DNS can't resolve it,
            # the HTTP client will also fail, so blocking loses nothing.
            log.warning("blocked_dns_resolution_failed", hostname=hostname)
            return f"no address found for host {hostname!r}"

        for _family, _, _, _, sockaddr in addr_info:
            ip_str = sockaddr[0]
            try:
                ip = ipaddress.ip_address(ip_str)
            except ValueError:
                continue

            if _is_blocked_ip(ip):
                log.warning("blocked_private_address", hostname=hostname, ip=ip_str)
                return internal

        return None

    except Exception as exc:
        # Fail closed on unexpected errors — don't let parsing edge cases
        # become SSRF bypass vectors
        log.warning("blocked_url_safety_error", url=url, error=str(exc))
        return "URL could not be checked"


def is_cleartext_credential_target(url: str, *, allow_hosts: frozenset[str] = frozenset()) -> bool:
    """True when sending a credential to ``url`` would expose it in cleartext:
    the scheme is not https and the host is not operator-allow-listed.

    Pure scheme+allowlist check — no DNS (connection-time IP validation is
    ``PinnedTransport``'s job). Host matching mirrors ``_guard_url`` and
    ``PinnedTransport``: the bare host or the ``host:port`` netloc form may
    appear in ``allow_hosts`` (the dev-only ``Settings.oauth_allow_insecure_host_set``).
    Callers AND this with "a credential is actually being attached".
    """
    parsed = urlparse(url)
    if parsed.scheme == "https":
        return False
    host = (parsed.hostname or "").lower()
    return host not in allow_hosts and parsed.netloc.lower() not in allow_hosts
