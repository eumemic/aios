"""Build a :class:`SandboxSpec` (and friends) for a session.

The orchestrator side of provisioning. Reads the session's environment
config, materializes attached memory stores and github repositories
(starting a per-session :class:`GitProxy` if any github repos are
attached), and assembles a :class:`SandboxSpec` plus the side artifacts
the registry needs to track separately:

- The materialized echo lists (used to compute the mount snapshot the
  registry stores on the handle for drift detection).
- The :class:`EnvironmentConfig` (consumed by
  :mod:`aios.sandbox.setup` for package installation and network
  lockdown).
- The :class:`GitProxy` (if any), whose lifecycle the registry owns —
  started here so the spec builder can rewrite working-tree origins
  through the proxy URL, stopped by the registry on session release.

Pure orchestration: no Docker calls, no subprocess calls beyond
the cache-clone helpers in :mod:`aios.sandbox.github_clone`. Whether the
returned spec is realized by a Docker backend, a host-subprocess
backend, or anything else is decided by the worker's selected backend.
"""

from __future__ import annotations

import os
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from aios.config import get_settings
from aios.db import queries
from aios.harness import runtime
from aios.logging import get_logger
from aios.models.environments import (
    RESERVED_SANDBOX_IMAGE_PREFIX,
    EnvironmentConfig,
    LimitedNetworking,
    UnrestrictedNetworking,
)
from aios.models.github_repositories import GithubRepositoryResourceEcho
from aios.models.memory_stores import MemoryStoreResourceEcho
from aios.models.vaults import parse_allowed_host_entry
from aios.sandbox.backends.base import (
    BASE_IMAGE_LABEL_KEY,
    ENV_KEYS_LABEL_KEY,
    INSTANCE_LABEL_KEY,
    MANAGED_LABEL_KEY,
    MANAGED_LABEL_VALUE,
    SESSION_LABEL_KEY,
    VAULT_PLACEHOLDER_KEYS_LABEL_KEY,
    Mount,
    SandboxBackendError,
    SandboxSpec,
)
from aios.sandbox.egress_ca import TRUST_STORE_ENV
from aios.sandbox.env_keys import (
    AIOS_SESSION_ID_ENV_KEY,
    TOOL_BROKER_SECRET_ENV_KEY,
    TOOL_BROKER_URL_ENV_KEY,
)
from aios.sandbox.git_proxy import GitProxy
from aios.sandbox.github_clone import (
    GithubCloneError,
    ensure_cache_clone,
    ensure_session_working_tree,
)
from aios.sandbox.limits import bound_bash_timeout_seconds
from aios.sandbox.network import (
    BROWSER_NETWORK_NAME,
    WORKER_NETWORK_ALIAS,
    is_running_in_container,
    pin_hosts,
)
from aios.sandbox.setup import WORKSPACE_RUNTIME_ENV, limited_hosts
from aios.services import sessions as sessions_service
from aios.services.vaults import (
    ResolvedEnvVarCredential,
    env_var_credential_containment_error,
    resolve_run_env_var_credentials,
    resolve_session_env_var_credentials,
)

if TYPE_CHECKING:
    # Type-only: the step-time drift probe folds these through
    # ``mount_snapshot_from_echoes``. A runtime import isn't needed — the param
    # is only used structurally (``.credential_id`` / ``.updated_at``) — so a
    # TYPE_CHECKING import keeps the annotation honest without coupling.
    # (``aios.db.queries`` is already imported at module level, so this is no
    # new dependency edge regardless.)
    from aios.db.queries import EnvVarCredentialEcho

    # Typing-only here; the concrete class is bound at module bottom (after every
    # def runs) so it stays a patchable ``aios.sandbox.spec.SecretEgressProxy``
    # attribute for unit tests, with a placement robust against import ordering.
    # The spec↔tools cycle is broken upstream: ``secret_egress_proxy`` defers its
    # own ``aios.tools`` import (see that module's import-graph note).
    from aios.sandbox.secret_egress_proxy import SecretEgressProxy

    # Typing-only: a runtime ``from aios.sandbox.tool_broker import ToolBroker``
    # would re-enter the spec↔tools import cycle (``tool_broker`` →
    # ``aios.tools`` → ``aios.tools.bash`` → ``aios.sandbox.spec``). The type is
    # only used as a parameter annotation on ``_release_provision_allocations``,
    # so a TYPE_CHECKING import keeps it honest without coupling at import time.
    from aios.sandbox.tool_broker import ToolBroker

log = get_logger("aios.sandbox.spec")

# Path inside the sandbox container where the worker's tool-broker UDS
# is bind-mounted when ``settings.tool_broker_socket_path`` is set. The
# in-sandbox ``bin/tool`` CLI reads ``TOOL_BROKER_URL`` which the worker
# sets to ``unix://`` + this path. The directory matches the well-known
# location for ephemeral host runtime sockets so it doesn't collide
# with any sandbox workspace path.
TOOL_BROKER_SOCKET_SANDBOX_PATH = "/var/run/aios/tool-broker.sock"

# Path inside the sandbox container where the per-session
# TOOL_BROKER_SECRET is written and bind-mounted (read-only) when UDS
# transport is in use. The in-sandbox ``bin/tool`` CLI reads this file
# as a fallback when ``TOOL_BROKER_SECRET`` isn't in the environment.
TOOL_BROKER_SECRET_SANDBOX_PATH = "/var/run/aios/tool-broker-secret"


def snapshot_tag(deployment: str, session_id: str) -> str:
    """The deterministic snapshot ref for a session (durable session sandboxes).

    ``aios-sbx-{deployment}-{session_id.lower()}:latest`` — a single path
    component, so ``_is_registry_image`` returns False and the ``--pull
    always`` logic never reaches the registry for a snapshot. ULID lowercasing
    is bijective, so the mapping is collision-free.

    ``deployment`` is the **deployment namespace** (the ``instance_id`` in v1),
    kept conceptually distinct from the *host id* (``snapshot_host``): the ref
    must be a pure function of (deployment, session), NEVER of which worker
    committed it. If a future multi-host deployment minted refs from a
    per-worker id, every cross-host handoff would change a session's ref and
    reopen the first-commit crash window (§5.11 invariant 7). The reserved
    prefix this produces (``aios-sbx-``) is gated against tenant ``image``
    overrides at the API boundary and the spec-build choke point.
    """
    return f"{RESERVED_SANDBOX_IMAGE_PREFIX}{deployment}-{session_id.lower()}:latest"


def cleanup_session_secret_file(session_id: str, tool_socket_host_path: Path | None) -> None:
    """Best-effort removal of the per-session secret file written by
    ``_assemble_plan`` when UDS transport is enabled. Idempotent — safe
    to call when no file exists or when UDS was never configured. Logs
    but does not raise on permission / IO errors so a single failing
    session can't abort cleanup for the rest (e.g. inside
    ``SandboxRegistry.release_all``)."""
    if tool_socket_host_path is None:
        return
    secret_path = tool_socket_host_path.parent / f"{session_id}.secret"
    try:
        secret_path.unlink()
    except FileNotFoundError:
        pass
    except OSError as exc:
        log.warning(
            "sandbox.tool_broker_secret_cleanup_failed",
            session_id=session_id,
            path=str(secret_path),
            error=str(exc),
        )


async def _release_provision_allocations(
    *,
    owner_id: str,
    tool_broker: ToolBroker,
    broker_registered: bool,
    tool_socket_host_path: Path | None,
    git_proxy: GitProxy | None,
    secret_proxy: SecretEgressProxy | None,
) -> None:
    """Unwind every worker-process allocation a provision made before it
    returns a :class:`ProvisioningPlan`.

    Single teardown envelope for BOTH provision paths
    (:func:`build_spec_from_session` and :func:`build_spec_from_run`), so the
    cleanup can never drift between session and run. ``owner_id`` is the
    session/run/account owner ULID (the opaque owner label). Each proxy stop is guarded so
    one failing teardown can't mask the primary exception or abort a sibling
    teardown; ``git_proxy`` is ``None`` for the run path (a run never allocates
    one). Idempotent against partial allocation: ``broker_registered`` gates the
    broker/secret-file drop, and each ``*_proxy is None`` short-circuits.

    Sibling of (but deliberately not unified with) the registry-side
    ``registry._stop_proxy_silently`` quiet-stop — that one also destroys the
    backend handle and mutates the registry's proxy-tracking maps, which this
    pre-plan-return envelope has no business doing.
    """
    if broker_registered:
        tool_broker.unregister_session(owner_id)
        cleanup_session_secret_file(owner_id, tool_socket_host_path)
    for proxy, kind in ((git_proxy, "git_proxy"), (secret_proxy, "secret_proxy")):
        if proxy is None:
            continue
        try:
            await proxy.stop()
        except Exception as cleanup_err:
            log.warning(
                f"sandbox.{kind}_cleanup_after_spec_failure",
                owner_id=owner_id,
                error=str(cleanup_err),
            )


@dataclass(frozen=True, slots=True)
class ProvisioningPlan:
    """Everything :class:`SandboxRegistry` needs to provision a session.

    The registry consumes this in three steps: (1) call
    ``backend.create(plan.spec)`` to bring the sandbox up, (2) run the
    setup steps from :mod:`aios.sandbox.setup` against the resulting
    handle, (3) record ``plan.git_proxy`` (if any) for cleanup at
    release time. The mount snapshot used by the drift detector lives
    on ``plan.spec`` and is stamped onto the handle by the backend.
    """

    spec: SandboxSpec
    env_config: EnvironmentConfig | None
    memory_echoes: list[MemoryStoreResourceEcho]
    github_echoes: list[GithubRepositoryResourceEcho]
    git_proxy: GitProxy | None
    # Decrypted env-var credentials + minted placeholders (#873). Alive
    # only for the provision call — the plan is dropped after
    # ``_provision`` consumes it. Materialization (placeholder env
    # injection) and the request-time placeholder→secret map are the
    # follow-up slices (#874, #876).
    env_var_credentials: tuple[ResolvedEnvVarCredential, ...]
    # Per-session :class:`SecretEgressProxy` (#877), started here when the
    # session has env-var credentials. Like ``git_proxy``, the registry owns
    # its lifecycle: it records the proxy at provision time and stops it on
    # release / recycle. ``None`` when the session has no env-var creds. The
    # registry routes credential-host :443 egress through it via the nat-OUTPUT
    # DNAT, under Limited (lockdown) and Unrestricted (DNAT-only) alike (#1153).
    secret_proxy: SecretEgressProxy | None = None


def mount_snapshot_from_echoes(
    memory_echoes: list[MemoryStoreResourceEcho] | tuple[MemoryStoreResourceEcho, ...],
    github_echoes: list[GithubRepositoryResourceEcho] | tuple[GithubRepositoryResourceEcho, ...],
    env_var_credentials: Sequence[ResolvedEnvVarCredential | EnvVarCredentialEcho] = (),
) -> frozenset[tuple[str, ...]]:
    """The set of inputs that determines the spec's mount/credential surface.

    Order-independent so rank reorders don't trigger spurious recycles.
    Each tuple is type-prefixed so memory, github, and vault-credential
    namespaces can't collide. Both the github tuple and the env-var tuple
    include ``updated_at`` so a token/secret rotation (which bumps
    ``updated_at``) propagates to a sandbox recycle (#877).

    ``env_var_credentials`` is a closed union of exactly the two co-located
    credential shapes — provision passes :class:`ResolvedEnvVarCredential`, the
    per-step drift probe passes :class:`aios.db.queries.EnvVarCredentialEcho`.
    Both fold to the SAME ``(VAULT_CREDENTIAL, credential_id, updated_at)``
    element, so the provision-time snapshot stamped on the handle matches the
    step-time echo set (no spurious first-step recycle).
    """
    from aios.ids import GITHUB_REPOSITORY, MEMORY_STORE, VAULT_CREDENTIAL

    items: set[tuple[str, ...]] = set()
    for m in memory_echoes:
        items.add((MEMORY_STORE, m.memory_store_id, m.name, m.access))
    for g in github_echoes:
        items.add((GITHUB_REPOSITORY, g.id, g.mount_path, g.updated_at.isoformat()))
    for c in env_var_credentials:
        items.add((VAULT_CREDENTIAL, c.credential_id, c.updated_at.isoformat()))
    return frozenset(items)


async def _load_environment_config(session_id: str, *, account_id: str) -> EnvironmentConfig | None:
    """Load the environment config for a session from the DB.

    Returns ``None`` if the session or environment doesn't exist (shouldn't
    happen in normal flow, but callers handle it gracefully).
    """

    pool = runtime.require_pool()
    async with pool.acquire() as conn:
        return await queries.get_environment_config_for_session(
            conn, session_id, account_id=account_id
        )


async def resolve_bash_timeout_ceiling(session_id: str) -> int:
    """Return the maximum allowed bash-tool timeout (seconds) for a session.

    A session bound to an environment whose
    :attr:`EnvironmentConfig.bash_timeout_seconds` is set uses that
    environment's ceiling; otherwise the worker-global
    ``settings.bash_default_timeout_seconds`` (issue #725). The agent may
    still request a shorter per-call timeout — this is the cap it is
    clamped to, never a floor.

    Total by design: any failure to load the environment config (no
    environment attached, session/env not found, transient DB hiccup)
    falls back to the global default rather than raising, so a bash call
    never fails to *run* merely because the per-env override couldn't be
    resolved. The bound it falls back to is the conservative (smaller-or-
    equal) global one, so the fallback can't widen the ceiling beyond
    what the operator configured globally.
    """
    settings = get_settings()
    default = settings.bash_default_timeout_seconds
    try:
        account_id = await sessions_service.load_session_account_id(
            runtime.require_pool(), session_id
        )
        env_config = await _load_environment_config(session_id, account_id=account_id)
    except Exception as exc:  # total by contract (see docstring)
        log.warning(
            "sandbox.bash_timeout_resolve_failed",
            session_id=session_id,
            error=str(exc),
        )
        return bound_bash_timeout_seconds(default)
    if env_config is not None and env_config.bash_timeout_seconds is not None:
        return bound_bash_timeout_seconds(env_config.bash_timeout_seconds)
    return bound_bash_timeout_seconds(default)


async def _load_session_provisioning(
    session_id: str, *, account_id: str
) -> tuple[str, dict[str, str], int, str | None]:
    """Load workspace path, env, ``spec_version``, and the snapshot pointer
    (``snapshot_ref``) from the session row in one query."""

    pool = runtime.require_pool()
    async with pool.acquire() as conn:
        return await queries.get_session_provisioning(conn, session_id, account_id=account_id)


async def _materialize_memory_mounts(
    session_id: str,
    *,
    account_id: str,
) -> list[MemoryStoreResourceEcho]:
    """Materialize each attached memory store and return the echo list.

    Returns the per-store metadata used to assemble mounts after this
    call returns. A separate helper (vs inline in ``build_spec``) keeps
    the unit-test mocking surface tight — tests mock this single
    function and don't need a live pool.
    """
    from aios.sandbox.memory_mounts import materialize_store_to_host

    pool = runtime.require_pool()
    async with pool.acquire() as conn:
        echoes = await queries.list_session_memory_store_echoes(
            conn, session_id, account_id=account_id
        )
        # Teardown forgets these and the next step reads them again, but a trigger's
        # command can be the first thing to use the new sandbox. Without them, what it
        # writes to memory is not recorded. Set before anything else is awaited: a step
        # can start while the sandbox is being built, and its reading is newer.
        runtime.set_session_memory_mounts(session_id, echoes)
        restored_store_ids: list[str] = []
        for echo in echoes:
            restored = await materialize_store_to_host(
                conn, store_id=echo.memory_store_id, account_id=account_id
            )
            if restored:
                restored_store_ids.append(echo.memory_store_id)
    if restored_store_ids:
        await sessions_service.append_event(
            pool,
            session_id,
            "lifecycle",
            {"event": "memory_mount_restored", "store_ids": restored_store_ids},
            account_id=account_id,
        )
    return list(echoes)


async def _materialize_env_var_credentials(
    session_id: str,
    *,
    account_id: str,
) -> tuple[ResolvedEnvVarCredential, ...]:
    """Resolve + decrypt the session's env-var credentials and mint their
    placeholders (#873).

    Runs BEFORE :func:`_materialize_github_clones` in
    :func:`build_spec_from_session` by design: this step holds no
    host-side resources, so its deliberate fail-hard on a corrupt blob
    (one bad credential aborts the provision) raises while there is
    nothing to clean up — after the clones step a raise would have to
    unwind a running GitProxy.
    """
    pool = runtime.require_pool()
    crypto_box = runtime.require_crypto_box()
    async with pool.acquire() as conn:
        resolved = await resolve_session_env_var_credentials(
            conn, crypto_box, session_id, account_id=account_id
        )
    return tuple(resolved)


async def _materialize_run_env_var_credentials(
    run_id: str,
    *,
    account_id: str,
) -> tuple[ResolvedEnvVarCredential, ...]:
    """Resolve + decrypt a workflow run's env-var credentials (#882)."""
    pool = runtime.require_pool()
    crypto_box = runtime.require_crypto_box()
    async with pool.acquire() as conn:
        resolved = await resolve_run_env_var_credentials(
            conn, crypto_box, run_id, account_id=account_id
        )
    return tuple(resolved)


async def _materialize_github_clones(
    session_id: str,
    *,
    account_id: str,
) -> tuple[
    list[GithubRepositoryResourceEcho],
    list[GithubRepositoryResourceEcho],
    GitProxy | None,
]:
    """Decrypt tokens, start a per-session :class:`GitProxy`, then run
    the host-side clone for each attached github_repository — rewriting
    each working tree's ``origin`` to the proxy URL so the bind-mounted
    ``.git/config`` inside the sandbox carries no credential.

    Returns ``(materialized, attempted, proxy)`` (proxy is ``None`` when
    the session has no github_repository attachments):

    - ``materialized`` is the subset whose clone succeeded — these drive
      the actual bind mounts.
    - ``attempted`` is EVERY attached github_repository echo (whether or
      not its clone succeeded). This is what the mount snapshot / drift
      key is stamped from, so that a clone failure does not change the
      drift key (issue #1725). If it did, the provision-time snapshot
      (materialized-only) would be structurally unequal to the step-time
      DB echo set (all-attached) forever, churning provision↔release on
      every step for a *permanently* failing clone (e.g. a dead embedded
      token).

    Per-repo clone failures are non-fatal — they log + append a
    lifecycle event and drop the repo from the materialized list (its
    working tree won't be bind-mounted) while STAYING in the attempted
    list. The proxy stays alive for sibling repos. Per-clone wall-clock
    is bounded by ``Settings.github_clone_session_timeout_seconds``
    (issue #697).

    Circuit breaker (#1720): each repo's clone outcome feeds
    ``runtime.github_clone_breaker`` (worker-process, in-memory, keyed on
    resource id). A repo with an open breaker is skipped BEFORE any clone
    subprocess runs — it still lands in ``failures``/``attempted`` (so
    the drift key and the ``github_clone_failed`` event are unaffected)
    but costs none of the actual clone latency. The K-th consecutive
    failure that opens the breaker also appends exactly one
    ``github_clone_degraded`` session event (the DOWN-edge signal a
    caller/ops-agent can alert on instead of rediscovering the same dead
    credential every turn).
    """
    from aios.sandbox.git_proxy import repo_key
    from aios.services import github_repositories as github_repo_service

    pool = runtime.require_pool()
    crypto_box = runtime.require_crypto_box()

    # Load echoes and decrypt all tokens up front so the proxy can be
    # initialized with the full token map before any clone runs.
    async with pool.acquire() as conn:
        echoes = await queries.list_session_github_repo_echoes(
            conn, session_id, account_id=account_id
        )
        if not echoes:
            return [], [], None
        echo_tokens: list[tuple[GithubRepositoryResourceEcho, str]] = []
        repos_map: dict[str, str] = {}
        for echo in echoes:
            token = await github_repo_service.get_session_token(
                conn, crypto_box, session_id, echo.id, account_id=account_id
            )
            echo_tokens.append((echo, token))
            repos_map[repo_key(echo.url)] = token

    proxy = GitProxy(repos_map)
    await proxy.start()

    # The per-repo except below catches only GithubCloneError. Anything
    # else (OSError from a full disk during mkdir/rmtree in
    # ensure_session_working_tree, CancelledError on step interrupt,
    # asyncpg failure during the failure-event append) escapes — and
    # the proxy is already running. Without this outer guard the
    # uvicorn server, httpx client, bound TCP port, and in-memory
    # token map leak for the worker's lifetime. Mirrors the cleanup
    # pattern at build_spec_from_session below.
    breaker = runtime.github_clone_breaker
    try:
        materialized: list[GithubRepositoryResourceEcho] = []
        # (echo, error, breaker_was_open) — ``breaker_was_open`` distinguishes a
        # per-turn skip (breaker already OPEN) from a real clone attempt that
        # failed, so the event-append loop can suppress the former's
        # ``github_clone_failed`` churn (#1720 item 3).
        failures: list[tuple[GithubRepositoryResourceEcho, GithubCloneError, bool]] = []
        degraded_down_edges: list[GithubRepositoryResourceEcho] = []
        for echo, token in echo_tokens:
            # Circuit breaker (#1720): a repo whose clone has failed
            # ``_BREAKER_FAILURE_THRESHOLD`` times in a row is skipped
            # fast — no clone attempt, no wall-clock tax on this step's
            # prelude — until the cooldown window lapses and lets exactly
            # one probe through. Without this, a dead/expired token
            # retries on EVERY step forever (issue #1720's 2,100
            # failures/24h production evidence).
            if breaker is not None and breaker.is_open(echo.id):
                failures.append(
                    (echo, GithubCloneError("clone breaker open; skipping attempt"), True)
                )
                continue
            try:
                cache_dir = await ensure_cache_clone(echo.url, token)
                await ensure_session_working_tree(
                    session_id=session_id,
                    resource_id=echo.id,
                    repo_url=echo.url,
                    token=token,
                    cache_dir=cache_dir,
                    proxy_url=proxy.proxy_url(echo.url, host=WORKER_NETWORK_ALIAS),
                    git_user_name=echo.git_user_name,
                    git_user_email=echo.git_user_email,
                )
            except GithubCloneError as err:
                failures.append((echo, err, False))
                if breaker is not None and breaker.record_failure(
                    echo.id,
                    echo.url,
                    echo.mount_path,
                    auth_failure=err.auth_failure,
                    last_error=str(err),
                ):
                    degraded_down_edges.append(echo)
                continue
            if breaker is not None:
                breaker.record_success(echo.id)
            materialized.append(echo)

        # Log + append failure events outside the conn block so we don't
        # hold one connection while acquiring a second from the same pool.
        if failures:
            for failed_echo, failure, breaker_was_open in failures:
                if breaker_was_open:
                    # Breaker already OPEN — we skipped the clone entirely this
                    # turn. The standing prelude health line + the one-shot
                    # ``github_clone_degraded`` DOWN edge already carry this
                    # signal, so appending a ``github_clone_failed`` event every
                    # step is pure churn (the 2,100-rows/day pathology #1720 set
                    # out to kill). Demote to a debug log; the ``failures`` /
                    # ``attempted`` bookkeeping (drift key) stays intact.
                    log.debug(
                        "sandbox.github_clone_skipped_breaker_open",
                        session_id=session_id,
                        resource_id=failed_echo.id,
                        repo_url=failed_echo.url,
                    )
                    continue
                log.warning(
                    "sandbox.github_clone_failed",
                    session_id=session_id,
                    resource_id=failed_echo.id,
                    repo_url=failed_echo.url,
                    error=str(failure),
                )
                await sessions_service.append_event(
                    pool,
                    session_id,
                    "lifecycle",
                    {
                        "event": "github_clone_failed",
                        "resource_id": failed_echo.id,
                        "repo_url": failed_echo.url,
                        "message": str(failure),
                    },
                    account_id=account_id,
                )
        # Exactly one durable ``github_clone_degraded`` event per breaker
        # DOWN transition (#1720) — dedup lives in the breaker (only the
        # K-th consecutive failure returns True from ``record_failure``),
        # this just stamps the session-visible artifact for it.
        for degraded_echo in degraded_down_edges:
            await sessions_service.append_event(
                pool,
                session_id,
                "span",
                {
                    "event": "github_clone_degraded",
                    "resource_id": degraded_echo.id,
                    "repo_url": degraded_echo.url,
                    "is_error": False,
                },
                account_id=account_id,
            )
        # ``attempted`` is every attached echo regardless of clone outcome
        # — the drift key is stamped from THIS, not ``materialized``, so a
        # failed clone can't skew the provision-time snapshot below the
        # step-time DB echo set (issue #1725).
        attempted = [echo for echo, _ in echo_tokens]
        return materialized, attempted, proxy
    except BaseException:
        try:
            await proxy.stop()
        except Exception as cleanup_err:
            log.warning(
                "sandbox.git_proxy_cleanup_after_materialize_failure",
                session_id=session_id,
                error=str(cleanup_err),
            )
        raise


def _warn_if_creds_under_open_egress(
    owner_id: str,
    env_config: EnvironmentConfig | None,
    env_var_credentials: Sequence[ResolvedEnvVarCredential],
) -> None:
    """Log the operator-facing warning when env-var creds run under open egress.

    Permit-with-warning (#1153): when a provision carries env-var credentials
    AND the environment is not Limited, the secret swap still fires (the
    DNAT-only chokepoint), but the environment allowlist is no longer the
    exfil-containment boundary — the operator has elected that trade. This logs
    a structured, operator-facing warning naming the trade precisely.

    Operator-facing only (not model-visible): this is bowels-of-the-system
    plumbing the operator owns, not something the model can act on.

    No-op when there are no credentials, or when the environment is Limited (the
    allowlist still contains exfiltration there).
    """
    if not env_var_credentials:
        return
    networking = env_config.networking if env_config else None
    if isinstance(networking, LimitedNetworking):
        return
    cred_hosts = sorted({host for cred in env_var_credentials for host in cred.allowed_hosts})
    log.warning(
        "sandbox.envvar_creds_open_egress",
        owner_id=owner_id,
        credential_count=len(env_var_credentials),
        cred_hosts=cred_hosts,
        detail=(
            "env-var credentials active under unrestricted egress. The egress proxy "
            "is a bidirectional TLS-terminating MitM; upstream responses — including "
            "3xx Location headers and error bodies that may echo request data — are "
            "NOT scrubbed (#881), and with open egress there is no allowlist to "
            "contain exfiltration of fetched/reflected data. Secret-string "
            "confidentiality is still enforced by the egress proxy SNI host gate."
        ),
    )


async def _pin_allowed_hosts(
    env_config: EnvironmentConfig | None,
    env_var_credentials: Sequence[ResolvedEnvVarCredential],
) -> dict[str, str]:
    """The addresses a Limited environment's hosts are pinned to; empty otherwise.

    Never a credential host. Inside the sandbox those names must keep resolving to
    the sentinel, whose only route out is the secret-egress proxy.
    """
    networking = env_config.networking if env_config else None
    if not isinstance(networking, LimitedNetworking):
        return {}
    credential_hosts = {
        parse_allowed_host_entry(entry)[0].lower()
        for credential in env_var_credentials
        for entry in credential.allowed_hosts
    }
    return await pin_hosts(
        host for host in limited_hosts(networking) if host.lower() not in credential_hosts
    )


def _proxy_networking_mode(
    env_config: EnvironmentConfig | None,
) -> Literal["limited", "unrestricted"]:
    """Select the egress proxy's networking mode from the environment config.

    TOTAL and explicit, rather than an ``else``-falls-to-permissive ternary
    (aios#2138). The proxy uses this mode to decide whether an unrecognized SNI
    may be blind-relayed, so an unknown configuration shape must NOT silently
    select the permissive value.

    * :class:`LimitedNetworking`      → ``limited``      (strict; there is a
      filter DROP, so the allowlist is the containment boundary).
    * :class:`UnrestrictedNetworking` → ``unrestricted`` (explicitly open).
    * ``None`` env config / ``None`` networking → ``unrestricted``. This is
      NOT an "unknown" — absent networking config is the DOCUMENTED default
      for open egress and is treated as unrestricted by every other consumer
      (``registry._apply_egress_rules`` installs no DROP,
      ``env_var_credential_containment_error`` skips the subset gate,
      ``_warn_if_creds_under_open_egress`` warns). Selecting ``limited`` here
      would make the proxy reset colliding SNIs for the DEFAULT configuration
      — reintroducing the exact outage this PR fixes (#2034) on sessions whose
      egress the firewall leaves wide open.
    * Anything else (a networking class added later that this function has not
      been taught) → ``limited``: the strict side, so a future config shape
      fails closed instead of silently unlocking blind relay.
    """
    # Deliberately widen at this runtime trust boundary.  EnvironmentConfig's
    # current static union is exhaustive, but persisted/deserialized data (and a
    # future networking model not yet handled here) must still land on the
    # fail-closed branch below rather than make that branch type-level dead code.
    networking: object | None = env_config.networking if env_config is not None else None
    if isinstance(networking, LimitedNetworking):
        return "limited"
    if networking is None or isinstance(networking, UnrestrictedNetworking):
        return "unrestricted"
    return "limited"


def _resolve_image(env_config: EnvironmentConfig | None, default_image: str) -> str:
    """Resolve the sandbox image from the environment config (#724) and enforce the
    cross-tenant snapshot gate (durable session sandboxes, §5.8).

    A bound environment with ``image`` set provisions from that image; unset falls
    back to the worker-global default. This is the one resolution point —
    everything downstream (backend create, the ``--pull`` decision) consumes the
    returned string blindly. Shared by the session and run provision paths so the
    reserved-prefix gate (the spec-build choke point ALL writers traverse,
    including direct SQL) lives in exactly one place: reject any image in the
    reserved snapshot namespace so a tenant can't point ``env_config.image`` at
    another owner's snapshot tag (``aios-sbx-<victim>``) and mount its root FS +
    baked secrets. Case-insensitive (Docker lowercases refs).
    """
    image = env_config.image if (env_config and env_config.image) else default_image
    if image.lower().startswith(RESERVED_SANDBOX_IMAGE_PREFIX):
        raise ValueError(
            f"environment image {image!r} uses the reserved "
            f"{RESERVED_SANDBOX_IMAGE_PREFIX!r} prefix (reserved for per-session "
            "snapshot images); refusing to provision"
        )
    return image


async def build_spec_from_session(session_id: str) -> ProvisioningPlan:
    """Assemble a :class:`ProvisioningPlan` for ``session_id``.

    Reads the session row, loads the environment config, materializes
    memory stores and github clones (starting a GitProxy if any github
    repos are attached), mints a per-session MCP-broker secret, then
    assembles the :class:`SandboxSpec` and related artifacts.

    On any failure after the first host resource is allocated — the
    GitProxy started by the clones step, the secret-egress proxy, or the
    broker secret — every allocation made so far is cleaned up before the
    exception propagates so the ports, token map, and secret map don't
    leak for the worker's lifetime. A single ``try`` envelope spans from
    the clones step through plan assembly so no allocation sits in an
    unguarded window (the reserved-image gate and broker registration
    both raise inside it).
    """
    from aios.harness import runtime
    from aios.sandbox.volumes import ensure_workspace_path, validate_workspace_path

    settings = get_settings()
    account_id = await sessions_service.load_session_account_id(runtime.require_pool(), session_id)
    raw_path, session_env, spec_version, snapshot_ref = await _load_session_provisioning(
        session_id, account_id=account_id
    )
    # Re-validate at the bind-mount boundary: ``validate_workspace_path``
    # also runs at session-create time, but a symlink swap on any
    # directory component of ``raw_path`` between then and now would
    # let ``ensure_workspace_path``'s ``Path.resolve()`` dereference
    # to an out-of-jail target.  Re-running the check immediately
    # before the bind-mount closes that TOCTOU window.
    #
    # Passing ``session_id`` enables the legacy carve-out for pre-#409
    # sessions whose row still holds ``<workspace_root>/<session_id>``
    # (no per-tenant subdir).  Without it those sessions cannot
    # cold-start a sandbox post-#590 (issue #626).
    validate_workspace_path(raw_path, account_id, session_id=session_id)
    workspace_path = ensure_workspace_path(raw_path)
    env_config = await _load_environment_config(session_id, account_id=account_id)
    memory_echoes = await _materialize_memory_mounts(session_id, account_id=account_id)
    # Resolve + decrypt env-var credentials BEFORE any host resource is
    # allocated (#873): a corrupt blob fails hard here with nothing to
    # clean up, so this step stays OUTSIDE the cleanup envelope below.
    env_var_credentials = await _materialize_env_var_credentials(session_id, account_id=account_id)
    # Env-var credential gate (#879, relaxed to permit-with-warning by #1153):
    # under Limited, a session carrying environment_variable credentials still
    # requires the env's allowed_hosts to cover every credential host (the
    # egress-escalation guard — the DNAT sits ahead of the filter DROP). Under
    # Unrestricted (or no env config) the credential is now ACCEPTED: the secret
    # swap fires via the DNAT-only chokepoint and, with no DROP, there is no
    # escalation hole to guard. Provision is authoritative — both the env config
    # and the credential set are independently mutable after attach, and only
    # here do we see the current pair together. Skipped entirely when the
    # session has no env-var credentials. Raises before any host resource is
    # allocated, so it too stays OUTSIDE the cleanup envelope.
    containment_error = env_var_credential_containment_error(
        env_config, [c.allowed_hosts for c in env_var_credentials]
    )
    if containment_error is not None:
        raise ValueError(containment_error)
    # Permit-with-warning (#1153): a credentialed provision under non-Limited
    # egress trades away exfil-containment (the operator's CMA-faithful choice);
    # log the operator-facing warning. No-op for Limited or no-creds.
    _warn_if_creds_under_open_egress(session_id, env_config, env_var_credentials)
    pinned_hosts = await _pin_allowed_hosts(env_config, env_var_credentials)

    tool_broker = runtime.require_tool_broker()
    tool_socket_host_path = settings.tool_broker_socket_path
    # Initialized to None before the cleanup envelope so the ``except``
    # can reference them whether or not they were allocated when a raise
    # fired. ``git_proxy`` is assigned by the clones step (first host
    # allocation), ``secret_proxy`` shortly after.
    git_proxy: GitProxy | None = None
    secret_proxy: SecretEgressProxy | None = None
    broker_registered = False
    try:
        github_echoes, attempted_github_echoes, git_proxy = await _materialize_github_clones(
            session_id, account_id=account_id
        )
        # Start the per-session secret-egress proxy when the session has
        # env-var credentials (#877). The registry routes credential-host egress
        # through it via the nat-OUTPUT DNAT (#878 Limited / #1153 Unrestricted);
        # the registry owns its lifecycle from the returned plan, mirroring
        # git_proxy.
        #
        # Construct + start into a LOCAL, and only publish to the outer
        # ``secret_proxy`` once ``start()`` has returned cleanly. ``start()``
        # self-cleans on failure (its own ``except`` calls ``await self.stop()``
        # then re-raises), so a start failure must leave ``secret_proxy`` None —
        # otherwise the outer cleanup below would stop an already-closed proxy a
        # SECOND time. This mirrors git_proxy, whose ref comes from
        # ``_materialize_github_clones``'s return value (only set on a clean
        # start).
        if env_var_credentials:
            proxy = SecretEgressProxy(
                env_var_credentials,
                networking_mode=_proxy_networking_mode(env_config),
                owner_id=session_id,
            )
            await proxy.start()
            secret_proxy = proxy

        tool_broker_secret = secrets.token_urlsafe(32)
        tool_broker.register_session(session_id, tool_broker_secret)
        broker_registered = True
        # Prefer the UDS transport when the operator configured one: it
        # works in deployments where the worker's TCP port isn't reachable
        # from the sandbox network (e.g. Coolify production). Otherwise
        # fall back to the ephemeral TCP URL.
        if tool_socket_host_path is not None:
            tool_broker_url = f"unix://{TOOL_BROKER_SOCKET_SANDBOX_PATH}"
        else:
            tool_broker_url = f"http://{WORKER_NETWORK_ALIAS}:{tool_broker.port}"

        # Per-environment image override (#724) + cross-tenant snapshot gate
        # (§5.8) — see :func:`_resolve_image` (shared with the run provision
        # path so the reserved-prefix choke point lives in one place).
        image = _resolve_image(env_config, settings.docker_image)
        # Per-session snapshot budget (durable session sandboxes, §5.7):
        # environment override wins; otherwise the worker-global default
        # (4 GiB unless the operator set AIOS_SANDBOX_SNAPSHOT_BUDGET_BYTES).
        snapshot_budget_bytes = (
            env_config.snapshot_budget_bytes
            if (env_config and env_config.snapshot_budget_bytes is not None)
            else settings.sandbox_snapshot_budget_bytes
        )

        return _assemble_plan(
            session_id=session_id,
            instance_id=settings.instance_id,
            image=image,
            workspace_path=workspace_path,
            snapshot_ref=snapshot_ref,
            snapshot_budget_bytes=snapshot_budget_bytes,
            env_config=env_config,
            session_env=session_env,
            memory_echoes=memory_echoes,
            github_echoes=github_echoes,
            snapshot_github_echoes=attempted_github_echoes,
            git_proxy=git_proxy,
            tool_broker_url=tool_broker_url,
            tool_broker_secret=tool_broker_secret,
            tool_socket_host_path=tool_socket_host_path,
            spec_version=spec_version,
            env_var_credentials=env_var_credentials,
            secret_proxy=secret_proxy,
            pinned_hosts=pinned_hosts,
        )
    except BaseException:
        # Every host resource allocated above holds worker-process state
        # (ports, token maps, secret-to-session bindings). Anything that
        # raises before we hand back a plan must clean up everything
        # allocated so far on the way out, otherwise state leaks for the
        # worker's lifetime. Shared with the run path's envelope so the
        # teardown can never drift between session and run.
        await _release_provision_allocations(
            owner_id=session_id,
            tool_broker=tool_broker,
            broker_registered=broker_registered,
            tool_socket_host_path=tool_socket_host_path,
            git_proxy=git_proxy,
            secret_proxy=secret_proxy,
        )
        raise


async def build_spec_from_run(run_id: str) -> ProvisioningPlan:
    """Assemble a :class:`ProvisioningPlan` for a workflow run's ephemeral sandbox (#988).

    The run analog of :func:`build_spec_from_session`, sharing its
    environment-derived core (image resolution + reserved-prefix gate, network
    policy, tool-broker secret, plan assembly) but stripped of everything
    session-specific:

    - **No memory stores / github clones** — a run's bash sandbox is scratch
      compute, not a session's attached-resource surface. Env-var credentials are
      resolved from the run's frozen ``wf_run_vaults`` and use the same
      placeholder + secret-egress proxy mechanics as sessions.
    - **No snapshot resume** — the run sandbox is ephemeral, so ``snapshot_ref`` is
      ``None`` (cold start every provision) and ``spec_version`` is ``0`` (a run has
      no ``sessions.spec_version`` row to drift against; the registry's run warm-hit
      does a liveness check only).
    - **Run-scoped workspace** — a fresh host dir under ``<workspace_root>/_runs/
      <run_id>`` bind-mounted at ``/workspace`` so ``backend.exec(cwd="/workspace")``
      resolves.

    The owner label passed to ``_assemble_plan`` is ``session_id=run_id``
    (``SandboxSpec.session_id`` stays the opaque owner-label field carrying a
    session/run/account owner ULID); the backend stamps it onto the handle's ``owner_id``.
    """
    from aios.db.queries import workflows as wf_queries
    from aios.sandbox.volumes import (
        ensure_run_workspace_dir,
        ensure_workspace_path,
        validate_workspace_path,
    )

    settings = get_settings()
    pool = runtime.require_pool()
    async with pool.acquire() as conn:
        run = await wf_queries.get_run_for_step(conn, run_id)
        if run is None:
            raise ValueError(f"workflow run {run_id!r} not found; cannot provision its sandbox")
        # environment_id is NOT NULL on wf_runs; load the env config by id, scoped to
        # the run's account (the run-side analog of the session-join env read).
        env_config = await queries.get_environment_config_for_id(
            conn, run.environment_id, account_id=run.account_id
        )

    env_var_credentials = await _materialize_run_env_var_credentials(
        run_id, account_id=run.account_id
    )
    containment_error = env_var_credential_containment_error(
        env_config, [c.allowed_hosts for c in env_var_credentials]
    )
    if containment_error is not None:
        raise ValueError(containment_error)
    # Permit-with-warning (#1153): same operator-facing warning as the session
    # path when a credentialed run provisions under non-Limited egress.
    _warn_if_creds_under_open_egress(run_id, env_config, env_var_credentials)
    pinned_hosts = await _pin_allowed_hosts(env_config, env_var_credentials)

    run_workspace_path = getattr(run, "workspace_path", None)
    if run_workspace_path is not None:
        validate_workspace_path(
            run_workspace_path, run.account_id, session_id=run.launcher_session_id
        )
        workspace_path = ensure_workspace_path(run_workspace_path)
    elif getattr(run, "workspace", "fresh") == "shared":
        raise ValueError(f"shared workflow run {run_id!r} has no workspace pointer")
    else:
        # Legacy pre-M2 run rows/tests have no persisted pointer.
        workspace_path = ensure_run_workspace_dir(run.account_id, run_id)

    tool_broker = runtime.require_tool_broker()
    tool_socket_host_path = settings.tool_broker_socket_path
    secret_proxy: SecretEgressProxy | None = None
    broker_registered = False
    try:
        if env_var_credentials:
            proxy = SecretEgressProxy(
                env_var_credentials,
                networking_mode=_proxy_networking_mode(env_config),
                owner_id=run_id,
            )
            await proxy.start()
            secret_proxy = proxy

        tool_broker_secret = secrets.token_urlsafe(32)
        tool_broker.register_session(run_id, tool_broker_secret)
        broker_registered = True
        if tool_socket_host_path is not None:
            tool_broker_url = f"unix://{TOOL_BROKER_SOCKET_SANDBOX_PATH}"
        else:
            tool_broker_url = f"http://{WORKER_NETWORK_ALIAS}:{tool_broker.port}"
        image = _resolve_image(env_config, settings.docker_image)
        return _assemble_plan(
            session_id=run_id,
            instance_id=settings.instance_id,
            image=image,
            workspace_path=workspace_path,
            snapshot_ref=None,  # ephemeral scratch — never resume from a snapshot
            snapshot_budget_bytes=None,
            env_config=env_config,
            session_env={},
            memory_echoes=[],
            github_echoes=[],
            git_proxy=None,
            tool_broker_url=tool_broker_url,
            tool_broker_secret=tool_broker_secret,
            tool_socket_host_path=tool_socket_host_path,
            spec_version=0,
            env_var_credentials=env_var_credentials,
            secret_proxy=secret_proxy,
            pinned_hosts=pinned_hosts,
        )
    except BaseException:
        # Drop every worker-side allocation made before a plan is returned.
        # Shared envelope with the session path; a run never allocates a
        # ``GitProxy``, so the git_proxy arm is dropped by passing the inert
        # ``None`` rather than by omitting code.
        await _release_provision_allocations(
            owner_id=run_id,
            tool_broker=tool_broker,
            broker_registered=broker_registered,
            tool_socket_host_path=tool_socket_host_path,
            git_proxy=None,
            secret_proxy=secret_proxy,
        )
        raise


def _assemble_plan(
    *,
    session_id: str,
    instance_id: str,
    image: str,
    workspace_path: Path,
    env_config: EnvironmentConfig | None,
    session_env: dict[str, str],
    memory_echoes: list[MemoryStoreResourceEcho],
    github_echoes: list[GithubRepositoryResourceEcho],
    git_proxy: GitProxy | None,
    tool_broker_url: str,
    tool_broker_secret: str,
    snapshot_github_echoes: list[GithubRepositoryResourceEcho] | None = None,
    tool_socket_host_path: Path | None = None,
    snapshot_ref: str | None = None,
    snapshot_budget_bytes: int | None = None,
    spec_version: int = 0,
    env_var_credentials: tuple[ResolvedEnvVarCredential, ...] = (),
    secret_proxy: SecretEgressProxy | None = None,
    pinned_hosts: Mapping[str, str] | None = None,
) -> ProvisioningPlan:
    """Pure assembly of the plan from already-materialized inputs.

    When ``tool_socket_host_path`` is set, a read-write bind mount of
    the broker socket file is appended at
    ``TOOL_BROKER_SOCKET_SANDBOX_PATH``; the caller is expected to have
    set ``tool_broker_url`` to the matching ``unix://`` URL.

    ``github_echoes`` drives the actual bind mounts (only successfully
    cloned repos). ``snapshot_github_echoes`` — the set folded into the
    ``mount_snapshot`` drift key — defaults to ``github_echoes`` but the
    session path passes the ATTEMPTED (all-attached) set so a failed
    clone does not shift the drift key below the step-time DB echo set
    (issue #1725). The run path has no github attachments, so the
    default keeps the two sets identical there.
    """
    from aios.ids import SESSION
    from aios.sandbox.volumes import (
        ensure_session_attachments_dir,
        ensure_session_cache_dir,
        ensure_session_tmp_dir,
        ensure_session_uploads_dir,
        memory_store_host_dir,
        session_repo_working_tree_dir,
    )

    # Operator-supplied env as one layer (environment config + per-session
    # overrides, session winning) so the vault placeholders below can be
    # checked against it for shadowing.
    operator_env = {
        **(env_config.env if env_config and env_config.env else {}),
        **session_env,
    }
    # Vault env-var credential placeholders (#874): the session's
    # ``environment_variable`` secrets surface in the container as
    # ``secret_name=<opaque placeholder>``. ONLY the placeholder enters
    # the container — the decrypted secret stays on
    # ``plan.env_var_credentials`` in worker memory for the egress swap
    # (#876) and never touches ``merged_env``, the spec, or any log.
    # A vaulted secret outranks an operator/session var of the same name:
    # a deliberate credential beats a loose env var, and it keeps a
    # plaintext value an operator mistakenly set under that name out of
    # the container. The clash is logged so the override is never silent.
    placeholder_env = {cred.secret_name: cred.placeholder for cred in env_var_credentials}
    shadowed = sorted(operator_env.keys() & placeholder_env.keys())
    if shadowed:
        log.warning(
            "sandbox.vault_placeholder_shadows_env",
            session_id=session_id,
            secret_names=shadowed,
        )

    merged_env: dict[str, str] = {
        **WORKSPACE_RUNTIME_ENV,
        # Trust-store defaults precede operator env so a custom image
        # (#724) with a non-Debian CA layout can override them.
        **TRUST_STORE_ENV,
        **operator_env,
        **placeholder_env,
        # Trailers last so nothing shadows them — a placeholder can't reach
        # them anyway (secret_name can't be a reserved key, models/vaults.py).
        TOOL_BROKER_URL_ENV_KEY: tool_broker_url,
        TOOL_BROKER_SECRET_ENV_KEY: tool_broker_secret,
        # A ``sandbox_command`` fire escalates back into its session via
        # ``tool wake_self '{"content": "..."}'`` (timing lives in the
        # trigger primitive, not inside the sandbox). AIOS_SESSION_ID is
        # exposed so the bash can name its own session in logs / messages.
        AIOS_SESSION_ID_ENV_KEY: session_id,
    }

    # Bind the per-session attachments and uploads dirs at every provision
    # so an inbound landing — or a ``POST /v1/sessions/<id>/files`` arriving
    # — during a running step is visible to the live sandbox.  Docker doesn't
    # update binds in place; this works because the bind exposes the
    # *directory* (not a file snapshot), and any new file staged into it
    # appears through the existing kernel namespace bind without re-mounting.
    attachments_path = ensure_session_attachments_dir(session_id)
    uploads_path = ensure_session_uploads_dir(session_id)
    extra_mounts: list[Mount] = [
        Mount(host_path=attachments_path, sandbox_path="/mnt/attachments", read_only=True),
        Mount(host_path=uploads_path, sandbox_path="/mnt/uploads", read_only=True),
    ]

    # Bind ``/tmp`` to per-session host scratch (#2280). Docker excludes
    # bind-mount contents from BOTH ``docker commit`` and ``docker export``,
    # so this is what makes ephemeral scratch structurally unable to enter a
    # snapshot image — as opposed to a stream filter, which covers only the
    # export path and only for as long as nobody forgets to apply it.
    #
    # SESSIONS ONLY, deliberately. A run (``wfr_``) and a browser plane
    # (``acc_``) are torn down with a bare destroy that drops the whole
    # writable layer, so their ``/tmp`` is already reclaimed at teardown.
    # Binding it to the host would make that scratch *outlive* the container
    # it belongs to — turning a self-clearing directory into one more tree
    # needing a reaper. Only the session path persists its rootfs, so only
    # the session path has anything to exclude from it.
    #
    # A plain prefix test, NOT ``ids.sandbox_owner_kind`` — that helper is
    # exhaustive-and-raising, so routing through it here would turn an
    # unrecognised owner id into a failed provision. An owner we don't
    # recognise should simply not get the mount, which is what it had before.
    if session_id.startswith(f"{SESSION}_"):
        extra_mounts.append(
            Mount(
                host_path=ensure_session_tmp_dir(session_id),
                sandbox_path="/tmp",
                read_only=False,
            )
        )
        # ``/root/.cache`` (uv / pip / Playwright caches) gets the same
        # treatment (#2347): reconstructible, large, and otherwise committed
        # into the snapshot chain on every idle exit. Sessions only, for the
        # same bare-destroy reason as ``/tmp``.
        extra_mounts.append(
            Mount(
                host_path=ensure_session_cache_dir(session_id),
                sandbox_path="/root/.cache",
                read_only=False,
            )
        )

    # Bind-mount each attached memory store. Read-only attaches make the
    # kernel reject writes (bash + tools alike); read-write is the
    # default. The host source is shared across all attached sessions,
    # so a tool/API write in one session is visible to all.
    for memory_echo in memory_echoes:
        host_dir = memory_store_host_dir(memory_echo.memory_store_id)
        extra_mounts.append(
            Mount(
                host_path=host_dir,
                sandbox_path=f"/mnt/memory/{memory_echo.name}",
                read_only=memory_echo.access == "read_only",
            )
        )

    for github_echo in github_echoes:
        repo_host_dir = session_repo_working_tree_dir(session_id, github_echo.id)
        extra_mounts.append(
            Mount(
                host_path=repo_host_dir,
                sandbox_path=github_echo.mount_path,
                read_only=False,
            )
        )

    if tool_socket_host_path is not None:
        # Read-write so the sandbox can write request bytes through the
        # bound socket file. The kernel routes the actual I/O through
        # the AF_UNIX endpoint regardless of file mode, but Docker
        # still applies the read_only bit to the inode itself.
        extra_mounts.append(
            Mount(
                host_path=tool_socket_host_path,
                sandbox_path=TOOL_BROKER_SOCKET_SANDBOX_PATH,
                read_only=False,
            )
        )
        # Write the per-session secret to a sibling file and bind-mount it
        # read-only. The in-sandbox ``bin/tool`` CLI reads this file as a
        # fallback when ``TOOL_BROKER_SECRET`` isn't in the environment
        # (stale container reuse, bash scripts that strip env, etc. — see
        # issue #698).
        #
        # Use ``os.open`` with explicit 0o600 mode so the create + perms
        # are applied in one syscall — a separate ``write_text`` +
        # ``chmod`` would leave a brief umask-derived window where, under
        # ``umask 0``, the file would be world-writable. 0o600 is tighter
        # than the prior 0o644 since the bind-mounted file is read by
        # root inside the sandbox; no need for group/world read on host.
        secret_host_path = tool_socket_host_path.parent / f"{session_id}.secret"
        fd = os.open(secret_host_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, tool_broker_secret.encode("utf-8"))
        finally:
            os.close(fd)
        extra_mounts.append(
            Mount(
                host_path=secret_host_path,
                sandbox_path=TOOL_BROKER_SECRET_SANDBOX_PATH,
                read_only=True,
            )
        )

    labels = {
        MANAGED_LABEL_KEY: MANAGED_LABEL_VALUE,
        INSTANCE_LABEL_KEY: instance_id,
        SESSION_LABEL_KEY: session_id,
        # Durable session sandboxes (§5.1), inherited into committed images.
        # ``env_keys`` lists the NAMES of every run-injected env var so the
        # commit-time scrub empties exactly that set (never the base image's
        # PATH/HOME — those aren't here). Every name listed is re-injected via
        # ``docker run --env`` at resume, so emptying it in the image config
        # only sanitizes the artifact (no value leaks to ``docker save`` /
        # layer inspect) without affecting the resumed runtime. ``base_image``
        # records the chain root for resume base-drift detection and
        # unique-bytes accounting.
        ENV_KEYS_LABEL_KEY: ",".join(sorted(merged_env)),
        BASE_IMAGE_LABEL_KEY: image,
        # The vault-placeholder env keys injected by THIS provision
        # (eumemic/eumemic-ops#331). Names only — never a placeholder value,
        # never a credential id. The resume path diffs the snapshot's recorded
        # set against the current one and explicitly empties any key that is no
        # longer backed by an active credential, so a resumed container can
        # never inherit a stale, unexchangeable placeholder from its snapshot.
        VAULT_PLACEHOLDER_KEYS_LABEL_KEY: ",".join(sorted(placeholder_env)),
    }

    # Drift key is stamped from the ATTEMPTED github set (issue #1725):
    # a repo whose clone failed still counts toward the snapshot so the
    # provision-time key matches the step-time DB echo set (all attached
    # repos), instead of dropping below it and churning provision↔release
    # on every step forever for a permanently-failing clone.
    snapshot_github = (
        snapshot_github_echoes if snapshot_github_echoes is not None else github_echoes
    )
    snapshot = mount_snapshot_from_echoes(memory_echoes, snapshot_github, env_var_credentials)
    settings = get_settings()
    spec = SandboxSpec(
        session_id=session_id,
        instance_id=instance_id,
        workspace=Mount(host_path=workspace_path, sandbox_path="/workspace", read_only=False),
        extra_mounts=tuple(extra_mounts),
        environment=merged_env,
        labels=labels,
        network_policy=env_config.networking if env_config else None,
        host_gateway_alias=None if is_running_in_container() else WORKER_NETWORK_ALIAS,
        pinned_hosts=pinned_hosts or {},
        image=image,
        # Resume source (durable session sandboxes): the raw DB snapshot
        # pointer. The registry's provision path resolves it through the store
        # (verified-negative, base-drift checked) and replaces it with the
        # locally-runnable tag — or clears it to None on a detected reset —
        # before ``backend.create``. ``None`` ⇒ cold start.
        snapshot_image=snapshot_ref,
        mount_snapshot=snapshot,
        # Provision-time ``sessions.spec_version`` snapshot (issue #713):
        # the backend copies it onto the handle so the registry's warm-hit
        # probe can detect a between-steps resource mutation and recycle.
        spec_version=spec_version,
        # Resource caps come from deployment-wide settings (multi-tenancy
        # hardening — #367 PR 9). A future revision will let an account
        # override these via the management API; the spec-layer plumbing
        # is what makes that override-point cheap to add.
        cpu_quota=settings.sandbox_cpu_quota,
        memory_bytes=settings.sandbox_memory_bytes,
        pids_limit=settings.sandbox_pids_limit,
        # Per-session snapshot budget (durable session sandboxes, §5.7):
        # already resolved by the caller (environment override → global
        # default). The backend stamps it onto the handle as
        # ``disk_limit_bytes``; the release path passes it back to
        # ``backend.snapshot`` as the flatten trigger.
        snapshot_budget_bytes=snapshot_budget_bytes,
        # Authored seccomp deny-list (#807). Always set from settings (never
        # left at the dataclass "unconfined" fallback) so the backend ships
        # the deny-list profile by default; the literal "unconfined" only
        # appears via the AIOS_SANDBOX_SECCOMP_PROFILE emergency override.
        seccomp_profile=settings.sandbox_seccomp_profile,
        # ``net.ipv4.conf.all.route_localnet=1`` iff this session installs the
        # name-based credential chokepoint (#2422). The chokepoint NATs a
        # loopback-destined DNS flow (Docker's embedded resolver at
        # 127.0.0.11), and the reply is un-SNATed back to a 127/8 destination
        # before input routing — a martian destination without this sysctl.
        # Keyed on the SAME value that feeds the mount snapshot's
        # VAULT_CREDENTIAL tuples, so gaining or losing credentials recycles
        # the sandbox onto a container carrying the matching flag.
        route_localnet=bool(env_var_credentials),
        # Optional sandbox runtime (#1014). ``None`` leaves Docker's default in
        # place; operators can select gVisor with AIOS_SANDBOX_RUNTIME=runsc.
        runtime=settings.sandbox_runtime,
    )

    return ProvisioningPlan(
        spec=spec,
        env_config=env_config,
        memory_echoes=memory_echoes,
        github_echoes=github_echoes,
        git_proxy=git_proxy,
        env_var_credentials=env_var_credentials,
        secret_proxy=secret_proxy,
    )


# Runtime binding for ``SecretEgressProxy`` (see the TYPE_CHECKING note at the
# top). Bound at module bottom — after every def has run — for an
# ordering-robust, patchable ``aios.sandbox.spec.SecretEgressProxy`` attribute
# (unit tests patch it). The spec↔tools cycle itself is broken upstream:
# ``secret_egress_proxy`` defers its ``aios.tools`` import.
from aios.sandbox.secret_egress_proxy import SecretEgressProxy  # noqa: E402


class BrowserImageUnconfiguredError(SandboxBackendError):
    """No browser image is configured on this deployment.

    Raised by :func:`build_spec_from_browser` BEFORE any Docker call so a
    ``browser_*`` tool on a pre-browser deployment fails with a clean,
    model-visible "not available" rather than a docker-pull error.
    """


class BrowserRuntimeUnsupportedError(BrowserImageUnconfiguredError):
    """The configured browser container runtime is not supported.

    A subclass of :class:`BrowserImageUnconfiguredError` so it rides the same
    non-retryable "browser not usable on this deployment" path (``driver_call``
    passes it through distinctly rather than wrapping it as a retryable
    ``BrowserUnavailableError`` — a static config choice, retrying never helps).
    Raised by the registry BEFORE create when ``sandbox_browser_runtime`` is
    set: the browser's deny-internal egress lockdown installs iptables in the
    container's netns, which does not initialize under runsc's netstack, so a
    custom-runtime browser would otherwise fail closed at the egress sidecar
    with an opaque iptables error. Rejecting up front makes the illegal
    combination (custom runtime + always-on egress) explicit.
    """


def build_spec_from_browser(account_id: str) -> SandboxSpec:
    """Build the spec for an account's shared browser container (jarbot#106).

    Deliberately NOT via ``_assemble_plan``: the browser container gets none
    of the session/run apparatus — no tool-broker socket, no attachments or
    uploads mounts, no memory/github echoes, no env-var credentials, no
    egress CA, no snapshot machinery. Its only mount is the account's plane
    dir (profile/shots/frames/downloads/input) at ``/workspace``, its network
    is the ICC-off browser bridge, and it has no route to the worker
    (``host_gateway_alias=None``) — the worker reaches IT via ``docker exec``
    only (§6.2). Durable state (the profile — real logins) lives on the plane
    bind mount, so release is a bare destroy: nothing in the rootfs is worth
    committing.
    """
    from aios.ids import ACCOUNT
    from aios.sandbox.volumes import ensure_browser_plane_dir

    # Defense-in-depth: the plane dir and the container owner are keyed on
    # ``account_id``, so a caller passing a client-influenced value would get a
    # cross-account plane mount / browser hijack. Every real caller passes a
    # server-minted account id; assert the shape here so a future one can't
    # regress the invariant silently.
    if not account_id.startswith(f"{ACCOUNT}_"):
        raise ValueError(f"browser owner must be an account id (acc_…), got {account_id!r}")

    settings = get_settings()
    if not settings.sandbox_browser_image:
        raise BrowserImageUnconfiguredError(
            "no browser image is configured (AIOS_SANDBOX_BROWSER_IMAGE)"
        )
    plane = ensure_browser_plane_dir(account_id)
    return SandboxSpec(
        # Opaque owner label (``backends/base.py``): the account id IS the
        # owner id — one computer per account by construction.
        session_id=account_id,
        instance_id=settings.instance_id,
        workspace=Mount(host_path=plane, sandbox_path="/workspace", read_only=False),
        extra_mounts=(),
        environment={},
        labels={
            MANAGED_LABEL_KEY: MANAGED_LABEL_VALUE,
            INSTANCE_LABEL_KEY: settings.instance_id,
            SESSION_LABEL_KEY: account_id,
        },
        # No session/run egress-policy machinery here (``network_policy=None``):
        # the container is unreachable FROM sandboxes (inter-bridge isolation +
        # ICC-off) and runs no agent code, and its inability to drive the
        # control plane rests on topology — no published ports, no tool-broker
        # socket mounted, ``host_gateway_alias=None`` (no host.docker.internal
        # alias), and the API requires a bearer key. The OUTBOUND surface of the
        # untrusted web content it renders is locked down separately, AFTER
        # create, by the registry's L3 deny-internal egress sidecar
        # (``apply_browser_deny_internal``): metadata/RFC1918/CGNAT dropped,
        # public web open. A per-*site* allowlist remains driver-level future
        # work (jarbot#106 §5.2).
        network_policy=None,
        host_gateway_alias=None,
        image=settings.sandbox_browser_image,
        network_name=BROWSER_NETWORK_NAME,
        cpu_quota=settings.sandbox_browser_cpu_quota,
        memory_bytes=settings.sandbox_browser_memory_bytes,
        pids_limit=settings.sandbox_browser_pids_limit,
        seccomp_profile=settings.sandbox_browser_seccomp_profile,
        # The registry rejects a non-None sandbox_browser_runtime before this
        # builder is ever called (its egress lockdown does not work under a
        # custom runtime), so in production this threads None today; it re-carries
        # a value once egress-under-a-custom-runtime is supported.
        runtime=settings.sandbox_browser_runtime,
    )
