from http import HTTPStatus
from typing import Any

import httpx

from ... import errors
from ...client import AuthenticatedClient, Client
from ...models.http_validation_error import HTTPValidationError
from ...models.runtime_attestation_verify_request import RuntimeAttestationVerifyRequest
from ...models.runtime_attestation_verify_response import (
    RuntimeAttestationVerifyResponse,
)
from ...types import UNSET, Response, Unset


def _get_kwargs(
    *,
    body: RuntimeAttestationVerifyRequest,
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
) -> HTTPValidationError | RuntimeAttestationVerifyResponse | None:
    if response.status_code == 200:
        response_200 = RuntimeAttestationVerifyResponse.from_dict(response.json())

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
) -> Response[HTTPValidationError | RuntimeAttestationVerifyResponse]:
    return Response(
        status_code=HTTPStatus(response.status_code),
        content=response.content,
        headers=response.headers,
        parsed=_parse_response(client=client, response=response),
    )


def sync_detailed(
    *,
    client: AuthenticatedClient | Client,
    body: RuntimeAttestationVerifyRequest,
    authorization: None | str | Unset = UNSET,
) -> Response[HTTPValidationError | RuntimeAttestationVerifyResponse]:
    r"""Post Runtime Attestations Verify

     Outbound-attachment gate verify (#2614).

    Resolves the live ``outbound_attachment_policy`` of ``session_id``'s agent.
    No policy, or a policy that does not list this connection's connector, is
    ``{\"policy\": null}`` — the connector sends unchanged. Otherwise each sha is
    ``verified`` iff a completed, registered (non-inline) run of the pinned
    ``workflow_id`` with the pinned ``script_sha``, created within
    ``window_days`` (newest 200 scanned), lists it in
    ``output.attestations[].sha256``; every other sha is ``missing``.

    Authorization mirrors ``/runtime/tool-results``: the bearer's connector
    must match the connection's, the connection must be within the bearer's
    allowlist, and the session must be bound to the connection.

    Args:
        authorization (None | str | Unset):
        body (RuntimeAttestationVerifyRequest): Body for ``POST
            /v1/connectors/runtime/attestations/verify`` (#2614).

            ``connection_id`` names the connection the send goes through: it scopes the
            bearer (like ``/runtime/tool-results``) and selects whether the agent's
            policy applies (``connection.connector in policy.connectors``). An empty
            ``shas`` list is a policy probe.

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[HTTPValidationError | RuntimeAttestationVerifyResponse]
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
    body: RuntimeAttestationVerifyRequest,
    authorization: None | str | Unset = UNSET,
) -> HTTPValidationError | RuntimeAttestationVerifyResponse | None:
    r"""Post Runtime Attestations Verify

     Outbound-attachment gate verify (#2614).

    Resolves the live ``outbound_attachment_policy`` of ``session_id``'s agent.
    No policy, or a policy that does not list this connection's connector, is
    ``{\"policy\": null}`` — the connector sends unchanged. Otherwise each sha is
    ``verified`` iff a completed, registered (non-inline) run of the pinned
    ``workflow_id`` with the pinned ``script_sha``, created within
    ``window_days`` (newest 200 scanned), lists it in
    ``output.attestations[].sha256``; every other sha is ``missing``.

    Authorization mirrors ``/runtime/tool-results``: the bearer's connector
    must match the connection's, the connection must be within the bearer's
    allowlist, and the session must be bound to the connection.

    Args:
        authorization (None | str | Unset):
        body (RuntimeAttestationVerifyRequest): Body for ``POST
            /v1/connectors/runtime/attestations/verify`` (#2614).

            ``connection_id`` names the connection the send goes through: it scopes the
            bearer (like ``/runtime/tool-results``) and selects whether the agent's
            policy applies (``connection.connector in policy.connectors``). An empty
            ``shas`` list is a policy probe.

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        HTTPValidationError | RuntimeAttestationVerifyResponse
    """

    return sync_detailed(
        client=client,
        body=body,
        authorization=authorization,
    ).parsed


async def asyncio_detailed(
    *,
    client: AuthenticatedClient | Client,
    body: RuntimeAttestationVerifyRequest,
    authorization: None | str | Unset = UNSET,
) -> Response[HTTPValidationError | RuntimeAttestationVerifyResponse]:
    r"""Post Runtime Attestations Verify

     Outbound-attachment gate verify (#2614).

    Resolves the live ``outbound_attachment_policy`` of ``session_id``'s agent.
    No policy, or a policy that does not list this connection's connector, is
    ``{\"policy\": null}`` — the connector sends unchanged. Otherwise each sha is
    ``verified`` iff a completed, registered (non-inline) run of the pinned
    ``workflow_id`` with the pinned ``script_sha``, created within
    ``window_days`` (newest 200 scanned), lists it in
    ``output.attestations[].sha256``; every other sha is ``missing``.

    Authorization mirrors ``/runtime/tool-results``: the bearer's connector
    must match the connection's, the connection must be within the bearer's
    allowlist, and the session must be bound to the connection.

    Args:
        authorization (None | str | Unset):
        body (RuntimeAttestationVerifyRequest): Body for ``POST
            /v1/connectors/runtime/attestations/verify`` (#2614).

            ``connection_id`` names the connection the send goes through: it scopes the
            bearer (like ``/runtime/tool-results``) and selects whether the agent's
            policy applies (``connection.connector in policy.connectors``). An empty
            ``shas`` list is a policy probe.

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[HTTPValidationError | RuntimeAttestationVerifyResponse]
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
    body: RuntimeAttestationVerifyRequest,
    authorization: None | str | Unset = UNSET,
) -> HTTPValidationError | RuntimeAttestationVerifyResponse | None:
    r"""Post Runtime Attestations Verify

     Outbound-attachment gate verify (#2614).

    Resolves the live ``outbound_attachment_policy`` of ``session_id``'s agent.
    No policy, or a policy that does not list this connection's connector, is
    ``{\"policy\": null}`` — the connector sends unchanged. Otherwise each sha is
    ``verified`` iff a completed, registered (non-inline) run of the pinned
    ``workflow_id`` with the pinned ``script_sha``, created within
    ``window_days`` (newest 200 scanned), lists it in
    ``output.attestations[].sha256``; every other sha is ``missing``.

    Authorization mirrors ``/runtime/tool-results``: the bearer's connector
    must match the connection's, the connection must be within the bearer's
    allowlist, and the session must be bound to the connection.

    Args:
        authorization (None | str | Unset):
        body (RuntimeAttestationVerifyRequest): Body for ``POST
            /v1/connectors/runtime/attestations/verify`` (#2614).

            ``connection_id`` names the connection the send goes through: it scopes the
            bearer (like ``/runtime/tool-results``) and selects whether the agent's
            policy applies (``connection.connector in policy.connectors``). An empty
            ``shas`` list is a policy probe.

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        HTTPValidationError | RuntimeAttestationVerifyResponse
    """

    return (
        await asyncio_detailed(
            client=client,
            body=body,
            authorization=authorization,
        )
    ).parsed
