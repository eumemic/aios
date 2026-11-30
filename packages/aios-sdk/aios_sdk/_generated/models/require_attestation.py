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

T = TypeVar("T", bound="RequireAttestation")


@_attrs_define
class RequireAttestation:
    """Require a gate attestation for every attachment sent via ``connectors``.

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

        require_attestation = cls(
            workflow_id=workflow_id,
            script_sha=script_sha,
            connectors=connectors,
            kind=kind,
            window_days=window_days,
        )

        return require_attestation
