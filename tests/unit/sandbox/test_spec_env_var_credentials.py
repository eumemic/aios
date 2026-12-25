"""Env-var credential materialization into the sandbox env (#873 + #874).

Three properties of ``build_spec_from_session``:

* #874: a session's ``environment_variable`` secret surfaces in the
  container env as ``secret_name=<opaque placeholder>``; the decrypted
  secret reaches neither the env nor anywhere else on the spec;
* #874: the placeholder WINS over an operator/session env var of the
  same name — the security-load-bearing precedence (a plaintext value an
  operator set under that name must not reach the container);
* #873: credential resolution runs BEFORE the github-clones step, so its
  deliberate fail-hard (one corrupt blob aborts the provision) raises
  while no GitProxy is running and no broker secret is registered —
  otherwise every failed provision would leak a live proxy.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterable
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import BaseModel

from aios.errors import CryptoDecryptError
from aios.ids import VAULT_CREDENTIAL
from aios.models.environments import (
    EnvironmentConfig,
    LimitedNetworking,
    UnrestrictedNetworking,
)
from aios.models.vaults import RESERVED_SANDBOX_ENV_KEYS
from aios.sandbox.setup import PACKAGE_REGISTRY_HOSTS
from aios.sandbox.spec import _proxy_networking_mode, build_spec_from_session
from aios.services.vaults import ResolvedEnvVarCredential, mint_secret_placeholder
from tests.helpers.sandbox import limited_env, patch_build_spec_deps

# A distinctive sentinel rather than a real-looking token, so a leak is
# unambiguous in any diff (and never a plausible credential in CI logs).
_SENTINEL_SECRET = "SENTINEL_PLAINTEXT_DO_NOT_LEAK"


def _cred(allowed_hosts: Iterable[str]) -> ResolvedEnvVarCredential:
    return ResolvedEnvVarCredential(
        credential_id="vcred_01TEST",
        secret_name="GITHUB_TOKEN",
        secret_value=_SENTINEL_SECRET,
        allowed_hosts=tuple(allowed_hosts),
        updated_at=datetime(2026, 6, 10, tzinfo=UTC),
        placeholder="AIOS_SECRET_PLACEHOLDER_" + "ab" * 16,
    )


# A credential scoped to api.github.com, plus a Limited env that contains it —
# the #879 gate now requires both, so every test injecting this cred must also
# supply a containing env (or assert the gate's rejection).
_CRED = _cred(["api.github.com"])


# The default containing env for the _CRED above.
_LIMITED_GITHUB = limited_env("api.github.com")


async def test_placeholder_lands_in_env_secret_never_does() -> None:
    """The credential's ``secret_name`` surfaces set to its opaque
    placeholder; the decrypted secret appears nowhere on the spec."""
    with contextlib.ExitStack() as stack:
        for ctx in patch_build_spec_deps(
            # The #879 gate now requires a containing Limited env for any
            # env-var credential — supply one that covers the cred's host.
            env_config=_LIMITED_GITHUB,
            env_var_credentials=AsyncMock(return_value=(_CRED,)),
        ):
            stack.enter_context(ctx)
        plan = await build_spec_from_session("sess_01TEST")

    # The placeholder IS the value of the secret_name key...
    assert plan.spec.environment["GITHUB_TOKEN"] == _CRED.placeholder
    # ...and the key set is exactly the reserved keys plus the injected
    # secret_name — nothing extra leaked into it, and the secret_name is
    # disjoint from the reserved set (blocked from claiming one at create).
    runtime_reserved = RESERVED_SANDBOX_ENV_KEYS - {"AIOS_RUN_ID", "AIOS_IDEMPOTENCY_KEY"}
    assert set(plan.spec.environment) == {*runtime_reserved, "GITHUB_TOKEN"}
    # The decrypted secret reaches NOTHING on the spec. Membership, not
    # dataclass ``==``: secret_value is repr=False, but an equality diff
    # across differing secrets would still render the plaintext.
    assert _SENTINEL_SECRET not in str(plan.spec)
    assert _SENTINEL_SECRET not in " ".join(plan.spec.environment.values())
    # The decrypted creds still ride the plan for #876's egress swap
    # (the secret is off the spec but must remain in worker memory).
    assert plan.env_var_credentials == (_CRED,)


@pytest.mark.parametrize("layer", ["env_config", "session_env"])
async def test_vault_placeholder_wins_over_operator_env(
    layer: str, caplog: pytest.LogCaptureFixture
) -> None:
    """The security-load-bearing precedence: a plaintext value an operator
    set under the same name as a vault ``secret_name`` must NOT reach the
    container — the opaque placeholder wins, and the override is logged.

    Both operator-env layers are checked: the environment config's
    ``env`` and the per-session ``env`` override (they merge into one
    ``operator_env`` layer that the placeholder shadows)."""
    leak = "operator-plaintext-leak-do-not-ship"
    # Both layers carry a containing Limited env (the #879 gate requires one);
    # the env_config layer also stuffs the leak into ``env`` to prove the
    # placeholder still wins over an operator value set under the same name.
    networking = LimitedNetworking(type="limited", allowed_hosts=["api.github.com"])
    env_config = (
        EnvironmentConfig(networking=networking, env={"GITHUB_TOKEN": leak})
        if layer == "env_config"
        else EnvironmentConfig(networking=networking)
    )
    session_env = {"GITHUB_TOKEN": leak} if layer == "session_env" else None
    with contextlib.ExitStack() as stack:
        for ctx in patch_build_spec_deps(
            env_config=env_config,
            session_env=session_env,
            env_var_credentials=AsyncMock(return_value=(_CRED,)),
        ):
            stack.enter_context(ctx)
        with caplog.at_level(logging.WARNING):
            plan = await build_spec_from_session("sess_01TEST")

    assert plan.spec.environment["GITHUB_TOKEN"] == _CRED.placeholder
    assert leak not in str(plan.spec)
    # The override is logged — the colliding KEY name, never the operator's
    # plaintext value (which is itself a secret an operator may have set).
    shadow_log = next(
        r.getMessage()
        for r in caplog.records
        if "sandbox.vault_placeholder_shadows_env" in r.getMessage()
    )
    assert "GITHUB_TOKEN" in shadow_log
    assert leak not in shadow_log


async def test_no_creds_leaves_env_untouched() -> None:
    """The empty case is byte-identical to a no-vault provision: the env
    is exactly the reserved keys, nothing injected."""
    with contextlib.ExitStack() as stack:
        for ctx in patch_build_spec_deps(
            env_var_credentials=AsyncMock(return_value=()),
        ):
            stack.enter_context(ctx)
        plan = await build_spec_from_session("sess_01TEST")

    runtime_reserved = RESERVED_SANDBOX_ENV_KEYS - {"AIOS_RUN_ID", "AIOS_IDEMPOTENCY_KEY"}
    assert set(plan.spec.environment) == runtime_reserved


async def test_resolve_failure_aborts_before_git_proxy_or_broker_exist() -> None:
    clones = AsyncMock(return_value=([], [], None))
    broker = MagicMock()
    broker.port = 54321
    with contextlib.ExitStack() as stack:
        for ctx in patch_build_spec_deps(
            env_var_credentials=AsyncMock(side_effect=CryptoDecryptError("corrupt blob")),
            github_clones=clones,
            tool_broker=broker,
        ):
            stack.enter_context(ctx)

        with pytest.raises(CryptoDecryptError):
            await build_spec_from_session("sess_01TEST")

    # The fail-hard fired while nothing needed cleanup: no proxy was
    # started, no broker secret registered.
    clones.assert_not_awaited()
    broker.register_session.assert_not_called()


# ── #879 provision gate (the authoritative gate) ─────────────────────────────


async def _build_with(*, env_config: object, creds: tuple[ResolvedEnvVarCredential, ...]) -> object:
    """Run ``build_spec_from_session`` with the given env config + creds."""
    with contextlib.ExitStack() as stack:
        for ctx in patch_build_spec_deps(
            env_config=env_config,
            env_var_credentials=AsyncMock(return_value=creds),
        ):
            stack.enter_context(ctx)
        return await build_spec_from_session("sess_01TEST")


async def test_env_var_cred_with_unrestricted_networking_provisions() -> None:
    # Permit-with-warning (#1153): env-var creds under an Unrestricted env now
    # provision (the secret swap fires via the DNAT-only chokepoint). The
    # credential placeholder still lands in the env.
    env = EnvironmentConfig(networking=UnrestrictedNetworking())
    cred = _cred(["api.github.com"])
    plan = await _build_with(env_config=env, creds=(cred,))
    assert plan.spec.environment["GITHUB_TOKEN"] == cred.placeholder  # type: ignore[attr-defined]


async def test_env_var_cred_with_no_env_config_provisions() -> None:
    # No env config resolves to Unrestricted at runtime → permitted (#1153).
    cred = _cred(["api.github.com"])
    plan = await _build_with(env_config=None, creds=(cred,))
    assert plan.spec.environment["GITHUB_TOKEN"] == cred.placeholder  # type: ignore[attr-defined]


async def test_env_var_cred_under_unrestricted_logs_operator_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The permit-with-warning posture (#1153) logs a structured operator-facing
    # warning naming the exfil-containment trade. Fires from build_spec_from_session.
    env = EnvironmentConfig(networking=UnrestrictedNetworking())
    with caplog.at_level(logging.WARNING, logger="aios.sandbox.spec"):
        await _build_with(env_config=env, creds=(_cred(["api.github.com"]),))
    recs = [r for r in caplog.records if "sandbox.envvar_creds_open_egress" in r.getMessage()]
    assert len(recs) == 1


async def test_env_var_cred_under_limited_no_open_egress_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # A Limited env still contains exfiltration via the allowlist, so NO
    # open-egress warning is logged (#1153).
    with caplog.at_level(logging.WARNING, logger="aios.sandbox.spec"):
        await _build_with(
            env_config=limited_env("api.github.com"), creds=(_cred(["api.github.com"]),)
        )
    assert not [r for r in caplog.records if "sandbox.envvar_creds_open_egress" in r.getMessage()]


async def test_no_creds_under_unrestricted_no_open_egress_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # No credentials ⇒ no warning even under Unrestricted (#1153).
    env = EnvironmentConfig(networking=UnrestrictedNetworking())
    with caplog.at_level(logging.WARNING, logger="aios.sandbox.spec"):
        await _build_with(env_config=env, creds=())
    assert not [r for r in caplog.records if "sandbox.envvar_creds_open_egress" in r.getMessage()]


async def test_env_var_cred_uncovered_host_rejected_names_host() -> None:
    with pytest.raises(ValueError, match=r"evil\.example\.com"):
        await _build_with(
            env_config=limited_env("api.github.com"), creds=(_cred(["evil.example.com"]),)
        )


async def test_env_var_cred_covered_host_provisions() -> None:
    cred = _cred(["api.github.com"])
    plan = await _build_with(env_config=limited_env("api.github.com"), creds=(cred,))
    # A covered cred provisions and its placeholder lands in the env. Assert
    # against the injected cred's OWN placeholder, not the module-level _CRED's
    # — the two happen to match only because _cred() hardcodes the constant.
    assert plan.spec.environment["GITHUB_TOKEN"] == cred.placeholder  # type: ignore[attr-defined]


async def test_env_var_cred_path_prefix_provisions_host_only() -> None:
    # A path-prefixed cred is compared host-only against the env's host set.
    cred = _cred(["api.github.com/repos/eumemic"])
    plan = await _build_with(env_config=limited_env("api.github.com"), creds=(cred,))
    assert plan.spec.environment["GITHUB_TOKEN"] == cred.placeholder  # type: ignore[attr-defined]


async def test_vaults_but_no_env_var_creds_with_unrestricted_provisions() -> None:
    # Zero env-var creds ⇒ gate skipped entirely; Unrestricted is fine.
    plan = await _build_with(
        env_config=EnvironmentConfig(networking=UnrestrictedNetworking()), creds=()
    )
    runtime_reserved = RESERVED_SANDBOX_ENV_KEYS - {"AIOS_RUN_ID", "AIOS_IDEMPOTENCY_KEY"}
    assert set(plan.spec.environment) == runtime_reserved  # type: ignore[attr-defined]


async def test_env_multi_host_covers_each_cred_host_provisions() -> None:
    # NOTE: env ``allowed_hosts`` are bare hostnames only (HOSTNAME_RE rejects a
    # path prefix), so the plan's "env-side path prefix" case is unconstructable.
    # The host-only env parse is still exercised: a multi-host Limited env
    # covers a bare cred host that is one of several allowed.
    cred = _cred(["api.github.com"])
    plan = await _build_with(
        env_config=limited_env("pypi.org", "api.github.com"),
        creds=(cred,),
    )
    assert plan.spec.environment["GITHUB_TOKEN"] == cred.placeholder  # type: ignore[attr-defined]


# ── SecretEgressProxy lifecycle (#877) ───────────────────────────────────────


async def test_secret_proxy_constructed_and_started_when_creds_present() -> None:
    """A provision with env-var creds constructs the per-session
    ``SecretEgressProxy`` with those creds, awaits its ``start()``, and hands
    the live instance back on ``plan.secret_proxy`` for the registry to own."""
    proxy_instance = MagicMock()
    proxy_instance.start = AsyncMock()
    proxy_cls = MagicMock(return_value=proxy_instance)
    with contextlib.ExitStack() as stack:
        for ctx in patch_build_spec_deps(
            # The #879 gate requires a containing Limited env for any
            # env-var credential — supply one that covers the cred's host.
            env_config=_LIMITED_GITHUB,
            env_var_credentials=AsyncMock(return_value=(_CRED,)),
        ):
            stack.enter_context(ctx)
        stack.enter_context(patch("aios.sandbox.spec.SecretEgressProxy", proxy_cls))
        plan = await build_spec_from_session("sess_01TEST")

    # Constructed with the resolved creds and started exactly once.
    proxy_cls.assert_called_once_with((_CRED,), networking_mode="limited", owner_id="sess_01TEST")
    proxy_instance.start.assert_awaited_once()
    assert plan.secret_proxy is proxy_instance


# ── proxy networking-mode selection (aios#2138: unknown ⇒ strict) ────────────


class _FutureNetworking(BaseModel):
    """A networking shape ``_proxy_networking_mode`` has NOT been taught.

    Stands in for a class added to ``NetworkingConfig`` later. Deliberately not
    registered in the discriminated union — the point is what the SELECTOR does
    with a shape it does not recognize, not what pydantic accepts.
    """

    type: str = "frobnicated-egress"


@pytest.mark.parametrize(
    ("env_config", "expected"),
    [
        pytest.param(_LIMITED_GITHUB, "limited", id="limited"),
        pytest.param(
            EnvironmentConfig(networking=UnrestrictedNetworking()), "unrestricted", id="explicit"
        ),
        pytest.param(EnvironmentConfig(), "unrestricted", id="networking-none"),
        pytest.param(None, "unrestricted", id="env-config-none"),
    ],
)
def test_proxy_networking_mode_known_shapes(
    env_config: EnvironmentConfig | None, expected: str
) -> None:
    """The documented shapes map as specified.

    Absent config is UNRESTRICTED on purpose: it is the documented default for
    open egress, and every other consumer treats it that way (no filter DROP is
    installed, the #879 containment gate is skipped). Mapping it to ``limited``
    would make the proxy reset colliding SNIs on the default configuration.
    """
    assert _proxy_networking_mode(env_config) == expected


def test_proxy_networking_mode_unrecognized_shape_is_strict() -> None:
    """An unrecognized networking shape selects the STRICT mode.

    The old ternary was ``limited if isinstance(..., LimitedNetworking) else
    unrestricted`` — every not-yet-known shape fell to the permissive side.
    """
    cfg = MagicMock(spec=EnvironmentConfig)
    cfg.networking = _FutureNetworking()
    assert _proxy_networking_mode(cfg) == "limited"


async def test_secret_proxy_mode_unrestricted_when_no_networking_config() -> None:
    """End-to-end through build_spec: no networking config ⇒ ``unrestricted``
    reaches the proxy constructor (the positive control at the spec layer)."""
    proxy_instance = MagicMock()
    proxy_instance.start = AsyncMock()
    proxy_cls = MagicMock(return_value=proxy_instance)
    with contextlib.ExitStack() as stack:
        for ctx in patch_build_spec_deps(
            env_config=EnvironmentConfig(),
            env_var_credentials=AsyncMock(return_value=(_CRED,)),
        ):
            stack.enter_context(ctx)
        stack.enter_context(patch("aios.sandbox.spec.SecretEgressProxy", proxy_cls))
        await build_spec_from_session("sess_01TEST")

    proxy_cls.assert_called_once_with(
        (_CRED,), networking_mode="unrestricted", owner_id="sess_01TEST"
    )


async def test_secret_proxy_not_constructed_when_no_creds() -> None:
    """No env-var creds ⇒ the proxy is never constructed and the plan carries
    ``secret_proxy is None`` (the inert empty case)."""
    proxy_cls = MagicMock()
    with contextlib.ExitStack() as stack:
        for ctx in patch_build_spec_deps(
            env_var_credentials=AsyncMock(return_value=()),
        ):
            stack.enter_context(ctx)
        stack.enter_context(patch("aios.sandbox.spec.SecretEgressProxy", proxy_cls))
        plan = await build_spec_from_session("sess_01TEST")

    proxy_cls.assert_not_called()
    assert plan.secret_proxy is None


async def test_provision_time_fold_lands_cred_on_mount_snapshot() -> None:
    """The provision-time half of constraint A: the resolved cred's
    ``(VAULT_CREDENTIAL, credential_id, updated_at)`` tuple lands on
    ``plan.spec.mount_snapshot`` so the handle the backend stamps it onto
    matches the step-time echo set."""
    proxy_instance = MagicMock()
    proxy_instance.start = AsyncMock()
    with contextlib.ExitStack() as stack:
        for ctx in patch_build_spec_deps(
            # Containing Limited env: required by the #879 gate.
            env_config=_LIMITED_GITHUB,
            env_var_credentials=AsyncMock(return_value=(_CRED,)),
        ):
            stack.enter_context(ctx)
        stack.enter_context(
            patch("aios.sandbox.spec.SecretEgressProxy", MagicMock(return_value=proxy_instance))
        )
        plan = await build_spec_from_session("sess_01TEST")

    assert (
        VAULT_CREDENTIAL,
        _CRED.credential_id,
        _CRED.updated_at.isoformat(),
    ) in plan.spec.mount_snapshot


async def test_failure_after_proxy_starts_stops_both_proxies() -> None:
    """A raise in the post-proxy-start span (here the reserved-image gate)
    must tear down BOTH the git proxy and the secret-egress proxy.

    Both proxies and the broker secret are allocated BEFORE the spec is
    assembled; a single cleanup envelope must cover all of them so a
    failed provision can't leak a live proxy for the worker's lifetime.
    """
    git_proxy = MagicMock()
    git_proxy.stop = AsyncMock()
    secret_proxy = MagicMock()
    secret_proxy.start = AsyncMock()
    secret_proxy.stop = AsyncMock()
    broker = MagicMock()
    broker.port = 54321
    broker.register_session = MagicMock()
    broker.unregister_session = MagicMock()
    # A reserved-prefix image trips the cross-tenant snapshot gate's
    # ValueError after both proxies have started and the broker secret is
    # registered. ``MagicMock`` env_config bypasses the pydantic ``image``
    # validator so the gate (not construction) is what raises. Its
    # ``networking`` is a REAL LimitedNetworking covering the cred's host so
    # the #879 containment gate (which fires pre-envelope, before any proxy
    # exists) passes and the reserved-image gate is what raises.
    env_config = MagicMock()
    env_config.image = "aios-sbx-victim"
    env_config.networking = LimitedNetworking(type="limited", allowed_hosts=["api.github.com"])
    with contextlib.ExitStack() as stack:
        for ctx in patch_build_spec_deps(
            env_config=env_config,
            env_var_credentials=AsyncMock(return_value=(_CRED,)),
            github_clones=AsyncMock(return_value=([], [], git_proxy)),
            tool_broker=broker,
        ):
            stack.enter_context(ctx)
        stack.enter_context(
            patch("aios.sandbox.spec.SecretEgressProxy", MagicMock(return_value=secret_proxy))
        )
        with pytest.raises(ValueError, match="reserved"):
            await build_spec_from_session("sess_01TEST")

    # Everything allocated before the failure is torn down: both proxies
    # stopped and the broker secret unregistered.
    git_proxy.stop.assert_awaited_once()
    secret_proxy.stop.assert_awaited_once()
    broker.unregister_session.assert_called_once_with("sess_01TEST")


async def test_secret_proxy_start_failure_does_not_double_stop() -> None:
    """``SecretEgressProxy.start()`` self-cleans on failure (its own ``except``
    calls ``await self.stop()`` then re-raises). The outer cleanup envelope must
    NOT stop the proxy a SECOND time — a double ``stop()`` re-closes an
    already-closed httpx client and mis-logs a spurious cleanup failure.

    Modelled faithfully: the mock's ``start()`` calls its own ``stop()`` then
    raises, mirroring the real self-clean. ``stop`` is therefore expected
    exactly once (the self-clean); a second call would mean the outer ``except``
    re-stopped a proxy it should never have tracked.
    """
    secret_proxy = MagicMock()
    secret_proxy.stop = AsyncMock()

    async def _start_then_self_clean() -> None:
        # Mirror the real start(): on a bind failure it awaits self.stop()
        # before re-raising, so the caller must never call stop() again.
        await secret_proxy.stop()
        raise RuntimeError("bind failed")

    secret_proxy.start = AsyncMock(side_effect=_start_then_self_clean)
    broker = MagicMock()
    broker.port = 54321
    with contextlib.ExitStack() as stack:
        for ctx in patch_build_spec_deps(
            # Containing Limited env: required by the #879 gate.
            env_config=_LIMITED_GITHUB,
            env_var_credentials=AsyncMock(return_value=(_CRED,)),
            github_clones=AsyncMock(return_value=([], [], None)),
            tool_broker=broker,
        ):
            stack.enter_context(ctx)
        stack.enter_context(
            patch("aios.sandbox.spec.SecretEgressProxy", MagicMock(return_value=secret_proxy))
        )
        with pytest.raises(RuntimeError, match="bind failed"):
            await build_spec_from_session("sess_01TEST")

    # Exactly once: the self-clean inside start(). The outer cleanup must NOT
    # re-stop it (secret_proxy was never published past the failed start).
    secret_proxy.stop.assert_awaited_once()
    # The start failure fired before the broker secret was registered, so the
    # broker is never touched on this path either.
    broker.register_session.assert_not_called()


async def test_session_and_run_cleanup_share_one_envelope() -> None:
    """Drift-guard: BOTH ``build_spec_from_session`` and ``build_spec_from_run``
    route their post-``register_session`` failure cleanup through the single
    shared ``_release_provision_allocations`` helper.

    This is the thing that fails on master (where the helper doesn't exist, so
    the ``patch`` target is missing → ``AttributeError`` at patch time) and that
    would re-fail if someone later re-inlines a teardown into one envelope but
    not the other. Each builder is driven to a raise AFTER the broker secret is
    registered (the reserved-image gate), and we assert the helper is awaited
    exactly once with the path-appropriate ``owner_id`` / ``git_proxy``:
    the session passes its live ``git_proxy``; the run passes ``None``.
    """
    from aios.sandbox.spec import build_spec_from_run

    from .test_spec_run_env_var_credentials import _RUN_ID, _patch_run_spec_deps

    # --- session path: a started secret_proxy + a registered broker, then a
    # reserved-image ValueError trips the failure envelope. ---
    git_proxy = MagicMock()
    git_proxy.stop = AsyncMock()
    secret_proxy = MagicMock()
    secret_proxy.start = AsyncMock()
    secret_proxy.stop = AsyncMock()
    broker = MagicMock()
    broker.port = 54321
    broker.register_session = MagicMock()
    broker.unregister_session = MagicMock()
    env_config = MagicMock()
    env_config.image = "aios-sbx-victim"
    env_config.networking = LimitedNetworking(type="limited", allowed_hosts=["api.github.com"])

    with contextlib.ExitStack() as stack:
        for ctx in patch_build_spec_deps(
            env_config=env_config,
            env_var_credentials=AsyncMock(return_value=(_CRED,)),
            github_clones=AsyncMock(return_value=([], [], git_proxy)),
            tool_broker=broker,
        ):
            stack.enter_context(ctx)
        stack.enter_context(
            patch("aios.sandbox.spec.SecretEgressProxy", MagicMock(return_value=secret_proxy))
        )
        release = stack.enter_context(
            patch("aios.sandbox.spec._release_provision_allocations", new_callable=AsyncMock)
        )
        with pytest.raises(ValueError, match="reserved"):
            await build_spec_from_session("sess_01TEST")

    release.assert_awaited_once()
    assert release.await_args is not None
    session_kwargs = release.await_args.kwargs
    assert session_kwargs["owner_id"] == "sess_01TEST"
    assert session_kwargs["git_proxy"] is git_proxy

    # --- run path: same failure shape (reserved image), but the run never
    # allocates a GitProxy, so the shared helper receives git_proxy=None. ---
    run_broker = MagicMock()
    run_broker.port = 54321
    run_broker.register_session = MagicMock()
    run_broker.unregister_session = MagicMock()
    run_secret_proxy = MagicMock()
    run_secret_proxy.start = AsyncMock()
    run_secret_proxy.stop = AsyncMock()
    run_env_config = MagicMock()
    run_env_config.image = "aios-sbx-victim"
    run_env_config.networking = LimitedNetworking(type="limited", allowed_hosts=["api.github.com"])
    run_env_config.env = {}

    with contextlib.ExitStack() as stack:
        for ctx in _patch_run_spec_deps(
            env_config=run_env_config,
            env_var_credentials=AsyncMock(return_value=(_CRED,)),
            broker=run_broker,
            secret_proxy_instance=run_secret_proxy,
        ):
            stack.enter_context(ctx)
        release_run = stack.enter_context(
            patch("aios.sandbox.spec._release_provision_allocations", new_callable=AsyncMock)
        )
        with pytest.raises(ValueError, match="reserved"):
            await build_spec_from_run(_RUN_ID)

    release_run.assert_awaited_once()
    assert release_run.await_args is not None
    run_kwargs = release_run.await_args.kwargs
    assert run_kwargs["owner_id"] == _RUN_ID
    assert run_kwargs["git_proxy"] is None


def test_placeholder_is_stable_across_recycle() -> None:
    """The placeholder is a pure function of ``(account_salt, session_id,
    credential_id)`` — two mints with the same ids are equal.

    This locks the piece-4 reconstruction invariant: a recycled sandbox
    re-derives the SAME placeholder, so anything the agent persisted into
    /workspace keeps resolving through the fresh proxy. Already deterministic
    — no production change; this test documents/guards it.
    """
    salt = bytes(range(32))
    first = mint_secret_placeholder(salt, "sess_01TEST", "vcr_01")
    second = mint_secret_placeholder(salt, "sess_01TEST", "vcr_01")
    assert first == second


async def test_route_localnet_tracks_env_var_credentials() -> None:
    """#2422: the sandbox carries ``net.ipv4.conf.all.route_localnet=1``
    EXACTLY when it will get the name-based credential chokepoint.

    The chokepoint DNATs the sandbox's loopback-destined DNS (Docker's embedded
    resolver at 127.0.0.11) to the worker resolver and MASQUERADEs the request;
    the reply is un-SNATed back to a 127.0.0.1 DESTINATION before input routing,
    which the kernel discards as a martian destination without this sysctl. It
    cannot be set from the lockdown sidecar (unprivileged; Docker refuses
    ``--sysctl net.*`` for a shared netns), so it is a property of the sandbox's
    own ``docker run`` and therefore of the spec.

    Gated on the same value that feeds the mount snapshot's ``VAULT_CREDENTIAL``
    tuples, so attaching or detaching a credential recycles the session onto a
    container carrying the matching flag — the sysctl and the chokepoint cannot
    drift apart.
    """
    with contextlib.ExitStack() as stack:
        for ctx in patch_build_spec_deps(
            env_config=_LIMITED_GITHUB,
            env_var_credentials=AsyncMock(return_value=(_CRED,)),
        ):
            stack.enter_context(ctx)
        with_creds = await build_spec_from_session("sess_01TEST")
    assert with_creds.spec.route_localnet is True

    with contextlib.ExitStack() as stack:
        for ctx in patch_build_spec_deps(env_config=_LIMITED_GITHUB):
            stack.enter_context(ctx)
        no_creds = await build_spec_from_session("sess_01TEST")
    assert no_creds.spec.route_localnet is False


# --- pinned hosts ------------------------------------------------------------


async def _pinned(
    env_config: EnvironmentConfig | None, creds: tuple[ResolvedEnvVarCredential, ...] = ()
) -> dict[str, str]:
    """The names a session's sandbox is pinned on, with a stand-in address each."""

    async def pin(hosts: Iterable[str]) -> dict[str, str]:
        return dict.fromkeys(hosts, "203.0.113.7")

    with patch("aios.sandbox.spec.pin_hosts", pin):
        plan = await _build_with(env_config=env_config, creds=creds)
    return dict(plan.spec.pinned_hosts)  # type: ignore[attr-defined]


async def test_every_host_a_limited_environment_allows_is_pinned() -> None:
    env = EnvironmentConfig(
        networking=LimitedNetworking(
            type="limited", allowed_hosts=["a.example"], allow_package_managers=True
        )
    )
    assert set(await _pinned(env)) == {"a.example"} | PACKAGE_REGISTRY_HOSTS


async def test_a_credential_host_is_never_pinned() -> None:
    """Its name must keep resolving to the sentinel. A real address in the sandbox's
    hosts file would send the request around the proxy that swaps the secret in.
    Names compare without case, as the sandbox's own lookups do."""
    env = limited_env("API.example.com", "a.example", "api.example.com")
    assert set(await _pinned(env, (_cred(["api.example.com/repos"]),))) == {"a.example"}


async def test_nothing_is_pinned_when_egress_is_open() -> None:
    assert await _pinned(EnvironmentConfig(networking=UnrestrictedNetworking())) == {}
    assert await _pinned(None) == {}
