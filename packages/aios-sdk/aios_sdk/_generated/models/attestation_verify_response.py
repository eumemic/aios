from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, TypeVar, cast

from attrs import define as _attrs_define
from attrs import field as _attrs_field

from ..types import UNSET, Unset

if TYPE_CHECKING:
    from ..models.require_attestation_policy import RequireAttestationPolicy


T = TypeVar("T", bound="AttestationVerifyResponse")


@_attrs_define
class AttestationVerifyResponse:
    """``policy`` is null when no gate applies; otherwise ``verified`` / ``missing``
    partition the requested ``shas`` (lower-cased, de-duplicated, request order).

        Attributes:
            policy (None | RequireAttestationPolicy):
            verified (list[str] | None | Unset):
            missing (list[str] | None | Unset):
    """

    policy: None | RequireAttestationPolicy
    verified: list[str] | None | Unset = UNSET
    missing: list[str] | None | Unset = UNSET
    additional_properties: dict[str, Any] = _attrs_field(init=False, factory=dict)

    def to_dict(self) -> dict[str, Any]:
        from ..models.require_attestation_policy import RequireAttestationPolicy

        policy: dict[str, Any] | None
        if isinstance(self.policy, RequireAttestationPolicy):
            policy = self.policy.to_dict()
        else:
            policy = self.policy

        verified: list[str] | None | Unset
        if isinstance(self.verified, Unset):
            verified = UNSET
        elif isinstance(self.verified, list):
            verified = self.verified

        else:
            verified = self.verified

        missing: list[str] | None | Unset
        if isinstance(self.missing, Unset):
            missing = UNSET
        elif isinstance(self.missing, list):
            missing = self.missing

        else:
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
        from ..models.require_attestation_policy import RequireAttestationPolicy

        d = dict(src_dict)

        def _parse_policy(data: object) -> None | RequireAttestationPolicy:
            if data is None:
                return data
            try:
                if not isinstance(data, dict):
                    raise TypeError()
                policy_type_0 = RequireAttestationPolicy.from_dict(data)

                return policy_type_0
            except (TypeError, ValueError, AttributeError, KeyError):
                pass
            return cast(None | RequireAttestationPolicy, data)

        policy = _parse_policy(d.pop("policy"))

        def _parse_verified(data: object) -> list[str] | None | Unset:
            if data is None:
                return data
            if isinstance(data, Unset):
                return data
            try:
                if not isinstance(data, list):
                    raise TypeError()
                verified_type_0 = cast(list[str], data)

                return verified_type_0
            except (TypeError, ValueError, AttributeError, KeyError):
                pass
            return cast(list[str] | None | Unset, data)

        verified = _parse_verified(d.pop("verified", UNSET))

        def _parse_missing(data: object) -> list[str] | None | Unset:
            if data is None:
                return data
            if isinstance(data, Unset):
                return data
            try:
                if not isinstance(data, list):
                    raise TypeError()
                missing_type_0 = cast(list[str], data)

                return missing_type_0
            except (TypeError, ValueError, AttributeError, KeyError):
                pass
            return cast(list[str] | None | Unset, data)

        missing = _parse_missing(d.pop("missing", UNSET))

        attestation_verify_response = cls(
            policy=policy,
            verified=verified,
            missing=missing,
        )

        attestation_verify_response.additional_properties = d
        return attestation_verify_response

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
