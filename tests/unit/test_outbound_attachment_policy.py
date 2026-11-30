"""Outbound-attachment gate (#2614): policy model + verify route.

The route is driven by calling the handler directly with a resolved
``RuntimeAuthDep`` tuple; the query layer is patched at the router import site.
The SQL attestation lookup itself is exercised against Postgres in
``tests/integration/test_outbound_attachment_attestations.py``.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any
from unittest import mock
from unittest.mock import AsyncMock

import pytest
from pydantic import TypeAdapter
from pydantic import ValidationError as PydanticValidationError

from aios.api.routers.connectors import (
    RuntimeAttestationVerifyRequest,
    post_runtime_attestations_verify,
)
from aios.errors import ForbiddenError
from aios.models.agents import AgentUpdate
from aios.models.outbound_attachment_policy import (
    KNOWN_CONNECTORS,
    OutboundAttachmentPolicy,
    RequireAttestation,
)

_SHA_A = "a" * 64
_SHA_B = "b" * 64
_POLICY = {
    "kind": "require_attestation",
    "workflow_id": "wf_gate",
    "script_sha": "c" * 64,
    "connectors": ["signal"],
}
_ADAPTER: TypeAdapter[OutboundAttachmentPolicy] = TypeAdapter(OutboundAttachmentPolicy)


class TestPolicyModel:
    def test_round_trip_defaults_window(self) -> None:
        p = _ADAPTER.validate_python(_POLICY)
        assert isinstance(p, RequireAttestation)
        assert p.window_days == 14
        assert _ADAPTER.validate_python(p.model_dump()) == p

    @pytest.mark.parametrize(
        "patch",
        [
            {"kind": "require_gate_attestation"},
            {"connectors": ["signl"]},
            {"connectors": []},
            {"script_sha": "nothex"},
            {"workflow_id": ""},
            {"window_days": 0},
            {"chat_ids": ["x"]},
        ],
    )
    def test_invalid_rejected(self, patch: dict[str, Any]) -> None:
        with pytest.raises(PydanticValidationError):
            _ADAPTER.validate_python({**_POLICY, **patch})

    def test_known_connectors_match_in_repo_connectors(self) -> None:
        import pathlib
        import re

        root = pathlib.Path(__file__).resolve().parents[2] / "connectors"
        found = set()
        for f in root.glob("*/**/connector.py"):
            if "tests" in f.parts:
                continue
            found.update(re.findall(r'^    connector = "([a-z_-]+)"', f.read_text(), re.M))
        assert found == KNOWN_CONNECTORS

    def test_agent_update_distinguishes_omitted_from_null(self) -> None:
        assert "outbound_attachment_policy" not in AgentUpdate(version=1).model_fields_set
        cleared = AgentUpdate(version=1, outbound_attachment_policy=None)
        assert "outbound_attachment_policy" in cleared.model_fields_set
        assert cleared.outbound_attachment_policy is None


class _FakePool:
    @asynccontextmanager
    async def acquire(self) -> Any:
        yield object()


def _patch(
    *, connector: str = "signal", bound: bool = True, policy: Any, attested: set[str]
) -> Any:
    connection = mock.Mock()
    connection.connector = connector
    lookup = AsyncMock(return_value=attested)
    return (
        lookup,
        mock.patch.multiple(
            "aios.api.routers.connectors.queries",
            get_connection=AsyncMock(return_value=connection),
            is_session_bound_to_connection=AsyncMock(return_value=bound),
            get_session_outbound_attachment_policy=AsyncMock(
                return_value=None if policy is None else _ADAPTER.validate_python(policy)
            ),
        ),
        mock.patch("aios.api.routers.connectors.wf_queries.list_attested_shas", new=lookup),
    )


async def _verify(shas: list[str], connector: str = "signal") -> Any:
    return await post_runtime_attestations_verify(
        RuntimeAttestationVerifyRequest(session_id="sess_1", connection_id="conn_1", shas=shas),
        _FakePool(),  # type: ignore[arg-type]
        ("rt", connector, "acc_1", None),
    )


async def test_no_policy_returns_null() -> None:
    lookup, p1, p2 = _patch(policy=None, attested=set())
    with p1, p2:
        resp = await _verify([_SHA_A])
    assert resp.policy is None
    assert resp.model_dump(exclude_unset=True) == {"policy": None}
    lookup.assert_not_awaited()


async def test_policy_for_other_connector_returns_null() -> None:
    lookup, p1, p2 = _patch(
        connector="telegram", policy={**_POLICY, "connectors": ["signal"]}, attested=set()
    )
    with p1, p2:
        resp = await _verify([_SHA_A], connector="telegram")
    assert resp.policy is None
    lookup.assert_not_awaited()


async def test_partitions_verified_and_missing() -> None:
    lookup, p1, p2 = _patch(policy=_POLICY, attested={_SHA_A})
    with p1, p2:
        resp = await _verify([_SHA_A, _SHA_B.upper()])
    assert resp.policy is not None
    assert resp.policy.workflow_id == "wf_gate"
    assert resp.verified == [_SHA_A]
    assert resp.missing == [_SHA_B]
    kwargs = lookup.await_args.kwargs
    assert kwargs["workflow_id"] == "wf_gate"
    assert kwargs["script_sha"] == "c" * 64
    assert kwargs["window_days"] == 14
    assert kwargs["account_id"] == "acc_1"


async def test_unbound_session_forbidden() -> None:
    _, p1, p2 = _patch(bound=False, policy=_POLICY, attested=set())
    with p1, p2, pytest.raises(ForbiddenError):
        await _verify([_SHA_A])


async def test_cross_connector_bearer_forbidden() -> None:
    _, p1, p2 = _patch(connector="signal", policy=_POLICY, attested=set())
    with p1, p2, pytest.raises(ForbiddenError):
        await _verify([_SHA_A], connector="telegram")


def test_request_rejects_non_hex_sha() -> None:
    with pytest.raises(PydanticValidationError):
        RuntimeAttestationVerifyRequest(session_id="s", connection_id="c", shas=["zz"])
