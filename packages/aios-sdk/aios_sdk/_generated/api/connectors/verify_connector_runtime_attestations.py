from http import HTTPStatus
from typing import Any

import httpx

from ... import errors
from ...client import AuthenticatedClient, Client
from ...models.attestation_verify_request import AttestationVerifyRequest
from ...models.attestation_verify_response import AttestationVerifyResponse
from ...models.http_validation_error import HTTPValidationError
from ...types import UNSET, Response, Unset


def _get_kwargs(
    *,
    body: AttestationVerifyRequest,
    authorization: None | str | Unset = UNSET,
) -> dict[str, Any]:
    headers: dict[str, Any] = {}
    if not isinstance(authorization, Unset):
        headers["Authorization"] = authorization

    _kwargs: dict[str, Any] = {
        "method": "post",
        "url": "/v1/connectors/runtime/attestations/verify",
    }

    _kwargs["json"] = body.to_dict()

    headers["Content-Type"] = "application/json"

    _kwargs["headers"] = headers
    return _kwargs


def _parse_response(
    *, client: AuthenticatedClient | Client, response: httpx.Response
) -> AttestationVerifyResponse | HTTPValidationError | None:
    if response.status_code == 200:
        response_200 = AttestationVerifyResponse.from_dict(response.json())

        return response_200

    if response.status_code == 422:
        response_422 = HTTPValidationError.from_dict(response.json())

        return response_422

    if client.raise_on_unexpected_status:
        raise errors.UnexpectedStatus(response.status_code, response.content)
    else:
        return None


def _build_response(
    *, client: AuthenticatedClient | Client, response: httpx.Response
) -> Response[AttestationVerifyResponse | HTTPValidationError]:
    return Response(
        status_code=HTTPStatus(response.status_code),
        content=response.content,
        headers=response.headers,
        parsed=_parse_response(client=client, response=response),
    )


def sync_detailed(
    *,
    client: AuthenticatedClient | Client,
    body: AttestationVerifyRequest,
    authorization: None | str | Unset = UNSET,
) -> Response[AttestationVerifyResponse | HTTPValidationError]:
    r"""Verify Runtime Attestations

     Outbound-attachment gate check (#2617), called by the connector SDK before a
    send that carries files.

    Returns ``{\"policy\": null}`` when the session's agent has no
    ``outbound_attachment_policy`` or the policy does not name the caller's connector
    type. Otherwise returns the policy plus which of ``shas`` are attested: a sha is
    attested when it appears in ``output.attestations[*].sha256`` of one of the newest
    200 ``completed`` runs of the pinned ``workflow_id`` whose ``script_sha`` equals the
    pin, created within ``window_days``. Inline runs (no ``workflow_id``) never attest.

    Authorization: a connector-runtime bearer, as for ``/runtime/calls``; the session
    must belong to the bearer's account.

    Args:
        authorization (None | str | Unset):
        body (AttestationVerifyRequest): Body for ``POST
            /v1/connectors/runtime/attestations/verify`` (#2617).

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[AttestationVerifyResponse | HTTPValidationError]
    """

    kwargs = _get_kwargs(
        body=body,
        authorization=authorization,
    )

    response = client.get_httpx_client().request(
        **kwargs,
    )

    return _build_response(client=client, response=response)


def sync(
    *,
    client: AuthenticatedClient | Client,
    body: AttestationVerifyRequest,
    authorization: None | str | Unset = UNSET,
) -> AttestationVerifyResponse | HTTPValidationError | None:
    r"""Verify Runtime Attestations

     Outbound-attachment gate check (#2617), called by the connector SDK before a
    send that carries files.

    Returns ``{\"policy\": null}`` when the session's agent has no
    ``outbound_attachment_policy`` or the policy does not name the caller's connector
    type. Otherwise returns the policy plus which of ``shas`` are attested: a sha is
    attested when it appears in ``output.attestations[*].sha256`` of one of the newest
    200 ``completed`` runs of the pinned ``workflow_id`` whose ``script_sha`` equals the
    pin, created within ``window_days``. Inline runs (no ``workflow_id``) never attest.

    Authorization: a connector-runtime bearer, as for ``/runtime/calls``; the session
    must belong to the bearer's account.

    Args:
        authorization (None | str | Unset):
        body (AttestationVerifyRequest): Body for ``POST
            /v1/connectors/runtime/attestations/verify`` (#2617).

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        AttestationVerifyResponse | HTTPValidationError
    """

    return sync_detailed(
        client=client,
        body=body,
        authorization=authorization,
    ).parsed


async def asyncio_detailed(
    *,
    client: AuthenticatedClient | Client,
    body: AttestationVerifyRequest,
    authorization: None | str | Unset = UNSET,
) -> Response[AttestationVerifyResponse | HTTPValidationError]:
    r"""Verify Runtime Attestations

     Outbound-attachment gate check (#2617), called by the connector SDK before a
    send that carries files.

    Returns ``{\"policy\": null}`` when the session's agent has no
    ``outbound_attachment_policy`` or the policy does not name the caller's connector
    type. Otherwise returns the policy plus which of ``shas`` are attested: a sha is
    attested when it appears in ``output.attestations[*].sha256`` of one of the newest
    200 ``completed`` runs of the pinned ``workflow_id`` whose ``script_sha`` equals the
    pin, created within ``window_days``. Inline runs (no ``workflow_id``) never attest.

    Authorization: a connector-runtime bearer, as for ``/runtime/calls``; the session
    must belong to the bearer's account.

    Args:
        authorization (None | str | Unset):
        body (AttestationVerifyRequest): Body for ``POST
            /v1/connectors/runtime/attestations/verify`` (#2617).

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[AttestationVerifyResponse | HTTPValidationError]
    """

    kwargs = _get_kwargs(
        body=body,
        authorization=authorization,
    )

    response = await client.get_async_httpx_client().request(**kwargs)

    return _build_response(client=client, response=response)


async def asyncio(
    *,
    client: AuthenticatedClient | Client,
    body: AttestationVerifyRequest,
    authorization: None | str | Unset = UNSET,
) -> AttestationVerifyResponse | HTTPValidationError | None:
    r"""Verify Runtime Attestations

     Outbound-attachment gate check (#2617), called by the connector SDK before a
    send that carries files.

    Returns ``{\"policy\": null}`` when the session's agent has no
    ``outbound_attachment_policy`` or the policy does not name the caller's connector
    type. Otherwise returns the policy plus which of ``shas`` are attested: a sha is
    attested when it appears in ``output.attestations[*].sha256`` of one of the newest
    200 ``completed`` runs of the pinned ``workflow_id`` whose ``script_sha`` equals the
    pin, created within ``window_days``. Inline runs (no ``workflow_id``) never attest.

    Authorization: a connector-runtime bearer, as for ``/runtime/calls``; the session
    must belong to the bearer's account.

    Args:
        authorization (None | str | Unset):
        body (AttestationVerifyRequest): Body for ``POST
            /v1/connectors/runtime/attestations/verify`` (#2617).

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        AttestationVerifyResponse | HTTPValidationError
    """

    return (
        await asyncio_detailed(
            client=client,
            body=body,
            authorization=authorization,
        )
    ).parsed
