"""Worker-process global state.

Procrastinate registers task functions at import time, which means task bodies
can't be closures over locally-bound state from ``worker_main``. The standard
workaround is a small module that holds module-level globals — set once at
worker startup, read on every job run.

The values are ``None`` between import and ``worker_main`` initialization, so
task bodies use the ``require_*`` family to fail loudly if a task fires
before the worker has finished setting up. The worker process populates
these containers at startup. The api process also sets ``crypto_box`` and
``tool_provider`` (a ``SubsystemToolProvider``) during its app lifespan and
restores the previous values on shutdown (see ``aios.api.app``). The other
globals are worker-only; reading them via ``require_*`` from inside an api
request handler will raise.

This is intentionally NOT a global mutable singleton in the OO sense — it's a
deliberate per-process state holder for procrastinate's import-time task
registration model. Don't add new globals here without thinking about it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import asyncpg

    from aios.crypto.vault import CryptoBox
    from aios.harness.account_fairness import AccountStepGate
    from aios.harness.inflight_tool_registry import InflightToolRegistry
    from aios.mcp.pool import McpSessionPool
    from aios.models.memory_stores import MemoryStoreResourceEcho
    from aios.sandbox.github_clone_breaker import GithubCloneBreaker
    from aios.sandbox.registry import SandboxRegistry
    from aios.sandbox.tool_broker import ToolBroker
    from aios.tools.providers import ToolProvider


pool: asyncpg.Pool[Any] | None = None
crypto_box: CryptoBox | None = None
worker_id: str | None = None
sandbox_registry: SandboxRegistry | None = None
inflight_tool_registry: InflightToolRegistry | None = None
mcp_session_pool: McpSessionPool | None = None
github_clone_breaker: GithubCloneBreaker | None = None
tool_broker: ToolBroker | None = None
tool_provider: ToolProvider | None = None

# Per-session memory-mount cache. Populated at the top of every step (in
# ``loop._run_session_step_body``) and consumed by ``tools.memory_intercept``
# when a file tool resolves a path under ``/mnt/memory/``. The cache is
# purely a performance optimization — without it, every tool call would
# re-query the same row set.
_session_memory_mounts: dict[str, list[MemoryStoreResourceEcho]] = {}

# Per-account step admission gate (issue #418). Built lazily from settings on
# first use so tests and the worker share one construction path.
_account_step_gate: AccountStepGate | None = None


def get_account_step_gate() -> AccountStepGate:
    """Return the worker-process per-account step admission gate."""
    global _account_step_gate
    if _account_step_gate is None:
        from aios.config import get_settings
        from aios.harness.account_fairness import AccountStepGate

        settings = get_settings()
        backoff = settings.account_fairness_backoff_seconds
        _account_step_gate = AccountStepGate(
            settings.effective_account_step_concurrency_max,
            # How long a waiter's liveness stays "confirmed" before a withheld free
            # slot triggers a DURABLE re-check (session live + wake job queued). It
            # is never an expiry: a waiter stuck behind a saturated worker keeps
            # its place however long it waits (#418 acceptance (b)).
            stale_after_seconds=max(30.0, 10 * backoff),
        )
    return _account_step_gate


def reset_account_step_gate() -> None:
    """Drop the gate so the next use rebuilds it from current settings (tests)."""
    global _account_step_gate
    _account_step_gate = None


def set_session_memory_mounts(session_id: str, echoes: list[MemoryStoreResourceEcho]) -> None:
    """Record the attached memory stores for ``session_id``."""
    _session_memory_mounts[session_id] = list(echoes)


def default_session_memory_mounts(session_id: str, echoes: list[MemoryStoreResourceEcho]) -> None:
    """Record the attached memory stores for ``session_id`` unless they are known.

    For a sandbox's plan, which a step may have overtaken with a newer reading while
    the sandbox was being built.
    """
    _session_memory_mounts.setdefault(session_id, list(echoes))


def get_session_memory_mounts(session_id: str) -> list[MemoryStoreResourceEcho]:
    """Return the attached memory stores for ``session_id``, or an empty list.

    Empty list (rather than ``None``) means "no memory stores attached" —
    the absence of an entry is observationally equivalent to an empty list,
    which is what callers want.
    """
    return _session_memory_mounts.get(session_id, [])


def clear_session_memory_mounts(session_id: str) -> None:
    """Drop the cached mounts for ``session_id`` (e.g. after session unload)."""
    _session_memory_mounts.pop(session_id, None)


# Per-session "last sha read by tool" cache: read tool stamps; write tool
# gates updates on it. Mismatch surfaces as a typed precondition error so
# the model re-reads and retries — the optimistic-locking analog of an
# ESTALE error from a kernel-level shared filesystem.
_session_read_shas: dict[str, dict[tuple[str, str], str]] = {}


def set_read_sha(session_id: str, store_id: str, store_path: str, sha: str) -> None:
    """Stamp the sha the read tool just observed for ``(store_id, store_path)``."""
    _session_read_shas.setdefault(session_id, {})[(store_id, store_path)] = sha


def get_read_sha(session_id: str, store_id: str, store_path: str) -> str | None:
    """Return the cached read sha for ``(store_id, store_path)``, or ``None``.

    A miss means the model never read this path in this session — so the
    write tool treats it as a fresh write (no precondition).
    """
    return _session_read_shas.get(session_id, {}).get((store_id, store_path))


def clear_session_read_shas(session_id: str) -> None:
    """Drop the cached read shas for ``session_id`` (e.g. after session unload)."""
    _session_read_shas.pop(session_id, None)


def _require[T](name: str, value: T | None) -> T:
    if value is None:
        raise RuntimeError(
            f"aios.harness.runtime.{name} is not initialized; "
            f"this code is running outside a worker_main context"
        )
    return value


def require_pool() -> asyncpg.Pool[Any]:
    return _require("pool", pool)


def require_crypto_box() -> CryptoBox:
    return _require("crypto_box", crypto_box)


def require_sandbox_registry() -> SandboxRegistry:
    return _require("sandbox_registry", sandbox_registry)


def require_inflight_tool_registry() -> InflightToolRegistry:
    return _require("inflight_tool_registry", inflight_tool_registry)


def require_tool_broker() -> ToolBroker:
    return _require("tool_broker", tool_broker)


def require_tool_provider() -> ToolProvider:
    return _require("tool_provider", tool_provider)
