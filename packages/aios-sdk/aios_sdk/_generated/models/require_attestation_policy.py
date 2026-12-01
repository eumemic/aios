from __future__ import annotations

from collections.abc import Mapping
from typing import (
    Any,
    Literal,
    TypeVar,
    cast,
)

from attrs import define as _attrs_define

from ..types import UNSET, Unset

T = TypeVar("T", bound="RequireAttestationPolicy")


@_attrs_define
class RequireAttestationPolicy:
    """Outbound-attachment gate (#2617): every file a connector send carries must
    match a ``sha256`` attested by a recent completed run of an operator-pinned
    workflow.

    The connector SDK (``aios_connector_http`` runner) copies each ``SandboxPath``
    attachment once, hashes the copy, and asks
    ``POST /v1/connectors/runtime/attestations/verify`` which of those hashes are
    attested. Attested means: the hash appears in ``output.attestations[*].sha256``
    of a ``wf_runs`` row with ``workflow_id`` = ``workflow_id``, ``script_sha`` =
    ``script_sha``, ``status = 'completed'``, created within ``window_days``.

    **Gate workflow contract.** The pinned workflow returns
    ``{"attestations": [{"sha256": str, "filename": str, "gates_passed": [str, ...]}]}``
    and hashes **what it built** (the exact bytes it wrote), so the agent sends that
    output unchanged. Run records are platform-held, so the agent cannot forge them.

    Operator-only: settable via ``PUT /v1/agents/{id}``; the ``create_agent`` /
    ``update_agent`` model tools refuse it with 403. Scope boundary (v1): the
    policy binds only the agent that carries it.

        Attributes:
            workflow_id (str):
            script_sha (str):
            connectors (list[str]):
            kind (Literal['require_attestation'] | Unset):  Default: 'require_attestation'.
            window_days (int | Unset):  Default: 14.
    """

    workflow_id: str
    script_sha: str
    connectors: list[str]
    kind: Literal["require_attestation"] | Unset = "require_attestation"
    window_days: int | Unset = 14

    def to_dict(self) -> dict[str, Any]:
        workflow_id = self.workflow_id

        script_sha = self.script_sha

        connectors = self.connectors

        kind = self.kind

        window_days = self.window_days

        field_dict: dict[str, Any] = {}

        field_dict.update(
            {
                "workflow_id": workflow_id,
                "script_sha": script_sha,
                "connectors": connectors,
            }
        )
        if kind is not UNSET:
            field_dict["kind"] = kind
        if window_days is not UNSET:
            field_dict["window_days"] = window_days

        return field_dict

    @classmethod
    def from_dict(cls: type[T], src_dict: Mapping[str, Any]) -> T:
        d = dict(src_dict)
        workflow_id = d.pop("workflow_id")

        script_sha = d.pop("script_sha")

        connectors = cast(list[str], d.pop("connectors"))

        kind = cast(Literal["require_attestation"] | Unset, d.pop("kind", UNSET))
        if kind != "require_attestation" and not isinstance(kind, Unset):
            raise ValueError(
                f"kind must match const 'require_attestation', got '{kind}'"
            )

        window_days = d.pop("window_days", UNSET)

        require_attestation_policy = cls(
            workflow_id=workflow_id,
            script_sha=script_sha,
            connectors=connectors,
            kind=kind,
            window_days=window_days,
        )

        return require_attestation_policy
