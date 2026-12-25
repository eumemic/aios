"""Responses for fake servers (``httpx.MockTransport``)."""

from __future__ import annotations

import httpx


def unread(response: httpx.Response) -> httpx.Response:
    """``response`` as it comes from a network: with its body still to be read.

    One made with ``content=`` counts as read, and its raw bytes can't be streamed.
    """
    return httpx.Response(
        response.status_code,
        headers=response.headers,
        stream=httpx.ByteStream(response.content),
    )


def packed(packing: str, body: bytes, content_type: str = "text/plain") -> httpx.Response:
    """A response with ``body`` as its raw bytes, said to be packed with ``packing``."""
    return httpx.Response(
        200,
        headers={
            "content-type": content_type,
            "content-encoding": packing,
            "content-length": str(len(body)),
        },
        stream=httpx.ByteStream(body),
    )
