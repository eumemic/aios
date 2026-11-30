from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, TypeVar, cast

from attrs import define as _attrs_define
from attrs import field as _attrs_field

from ..types import UNSET, Unset

if TYPE_CHECKING:
    from ..models.require_attestation import RequireAttestation


T = TypeVar("T", bound="RuntimeAttestationVerifyResponse")


@_attrs_define
class RuntimeAttestationVerifyResponse:
    """``{"policy": null}`` when no policy applies; otherwise the policy plus the
    partition of the requested shas into ``verified`` / ``missing``.

        Attributes:
            policy (None | RequireAttestation):
            verified (list[str] | Unset):
            missing (list[str] | Unset):
    """

    policy: None | RequireAttestation
    verified: list[str] | Unset = UNSET
    missing: list[str] | Unset = UNSET
    additional_properties: dict[str, Any] = _attrs_field(init=False, factory=dict)

    def to_dict(self) -> dict[str, Any]:
        from ..models.require_attestation import RequireAttestation

        policy: dict[str, Any] | None
        if isinstance(self.policy, RequireAttestation):
            policy = self.policy.to_dict()
        else:
            policy = self.policy

        verified: list[str] | Unset = UNSET
        if not isinstance(self.verified, Unset):
            verified = self.verified

        missing: list[str] | Unset = UNSET
        if not isinstance(self.missing, Unset):
            missing = self.missing

        field_dict: dict[str, Any] = {}
        field_dict.update(self.additional_properties)
        field_dict.update(
            {
                "policy": policy,
            }
        )
        if verified is not UNSET:
            field_dict["verified"] = verified
        if missing is not UNSET:
            field_dict["missing"] = missing

        return field_dict

    @classmethod
    def from_dict(cls: type[T], src_dict: Mapping[str, Any]) -> T:
        from ..models.require_attestation import RequireAttestation

        d = dict(src_dict)

        def _parse_policy(data: object) -> None | RequireAttestation:
            if data is None:
                return data
            try:
                if not isinstance(data, dict):
                    raise TypeError()
                policy_type_0 = RequireAttestation.from_dict(data)

                return policy_type_0
            except (TypeError, ValueError, AttributeError, KeyError):
                pass
            return cast(None | RequireAttestation, data)

        policy = _parse_policy(d.pop("policy"))

        verified = cast(list[str], d.pop("verified", UNSET))

        missing = cast(list[str], d.pop("missing", UNSET))

        runtime_attestation_verify_response = cls(
            policy=policy,
            verified=verified,
            missing=missing,
        )

        runtime_attestation_verify_response.additional_properties = d
        return runtime_attestation_verify_response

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
