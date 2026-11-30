from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TypeVar, cast

from attrs import define as _attrs_define
from attrs import field as _attrs_field

from ..types import UNSET, Unset

T = TypeVar("T", bound="RuntimeAttestationVerifyRequest")


@_attrs_define
class RuntimeAttestationVerifyRequest:
    """Body for ``POST /v1/connectors/runtime/attestations/verify`` (#2614).

    ``connection_id`` names the connection the send goes through: it scopes the
    bearer (like ``/runtime/tool-results``) and selects whether the agent's
    policy applies (``connection.connector in policy.connectors``). An empty
    ``shas`` list is a policy probe.

        Attributes:
            session_id (str):
            connection_id (str):
            shas (list[str] | Unset):
    """

    session_id: str
    connection_id: str
    shas: list[str] | Unset = UNSET
    additional_properties: dict[str, Any] = _attrs_field(init=False, factory=dict)

    def to_dict(self) -> dict[str, Any]:
        session_id = self.session_id

        connection_id = self.connection_id

        shas: list[str] | Unset = UNSET
        if not isinstance(self.shas, Unset):
            shas = self.shas

        field_dict: dict[str, Any] = {}
        field_dict.update(self.additional_properties)
        field_dict.update(
            {
                "session_id": session_id,
                "connection_id": connection_id,
            }
        )
        if shas is not UNSET:
            field_dict["shas"] = shas

        return field_dict

    @classmethod
    def from_dict(cls: type[T], src_dict: Mapping[str, Any]) -> T:
        d = dict(src_dict)
        session_id = d.pop("session_id")

        connection_id = d.pop("connection_id")

        shas = cast(list[str], d.pop("shas", UNSET))

        runtime_attestation_verify_request = cls(
            session_id=session_id,
            connection_id=connection_id,
            shas=shas,
        )

        runtime_attestation_verify_request.additional_properties = d
        return runtime_attestation_verify_request

    @property
    def additional_keys(self) -> list[str]:
        return list(self.additional_properties.keys())

    def __getitem__(self, key: str) -> Any:
        return self.additional_properties[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self.additional_properties[key] = value

    def __delitem__(self, key: str) -> None:
        del self.additional_properties[key]

    def __contains__(self, key: str) -> bool:
        return key in self.additional_properties
