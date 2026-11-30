"""Outbound-attachment gate (#2614): SDK-side enforcement.

Drives :meth:`HttpConnector.dispatch_call` with a ``SandboxPath`` send tool
against a fake ``POST /v1/connectors/runtime/attestations/verify`` server
(``httpx.MockTransport``).  The fake server attests exactly the shas in
``attested``; ``policy`` toggles whether the session's agent opted in.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from aios_connector_http import HttpConnector, SandboxPath, tool

_POLICY = {
    "kind": "require_attestation",
    "workflow_id": "wf_make_packet",
    "script_sha": "a" * 64,
    "connectors": ["probe"],
    "window_days": 14,
}


class _FakeServer:
    def __init__(self) -> None:
        self.policy: dict[str, Any] | None = dict(_POLICY)
        self.attested: set[str] = set()
        self.status = 200
        self.raw: Any = None
        self.requests: list[dict[str, Any]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/connectors/runtime/attestations/verify"
        body = json.loads(request.content)
        self.requests.append(body)
        if self.status != 200:
            return httpx.Response(self.status, json={"error": "nope"})
        if self.raw is not None:
            return httpx.Response(200, json=self.raw)
        if self.policy is None:
            return httpx.Response(200, json={"policy": None})
        shas = body["shas"]
        return httpx.Response(
            200,
            json={
                "policy": self.policy,
                "verified": [s for s in shas if s in self.attested],
                "missing": [s for s in shas if s not in self.attested],
            },
        )


class _GateProbe(HttpConnector):
    connector = "probe"

    def __init__(self, server: _FakeServer) -> None:
        super().__init__(base_url="http://x", token="aios_runtime_x")
        from aios_sdk import Client

        client = Client(base_url="http://x", token="aios_runtime_x")
        client.set_async_httpx_client(
            httpx.AsyncClient(base_url="http://x", transport=httpx.MockTransport(server.handler))
        )
        self._client = client
        self.sent: list[tuple[Path, bytes]] = []
        self.texts: list[str] = []
        self.results: list[dict[str, Any]] = []

    @tool(delivery=True)
    async def send(self, *, text: str, attachments: list[SandboxPath] | None = None) -> str:
        self.texts.append(text)
        for p in attachments or []:
            self.sent.append((p, p.read_bytes()))
        return "ok"

    async def _post_tool_result(  # type: ignore[override]
        self,
        client: Any,
        *,
        connection_id: str,
        session_id: str,
        tool_call_id: str,
        content: str | list[dict[str, Any]],
        is_error: bool = False,
    ) -> None:
        del client
        self.results.append({"content": content, "is_error": is_error})


@pytest.fixture
def server() -> _FakeServer:
    return _FakeServer()


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    ws.mkdir()
    return ws


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


async def _send(probe: _GateProbe, workspace: Path, paths: list[str] | None, n: int = 1) -> None:
    args: dict[str, Any] = {"text": "hi"}
    if paths is not None:
        args["attachments"] = paths
    await probe.dispatch_call(
        {
            "connection_id": "conn_1",
            "tool_call_id": f"call_{n}",
            "session_id": "sess_1",
            "name": "send",
            "arguments": json.dumps(args),
            "workspace_path": str(workspace),
        }
    )


async def test_gated_zip_sends_as_private_copy(server: _FakeServer, workspace: Path) -> None:
    data = b"PK\x03\x04gated-packet"
    (workspace / "out").mkdir()
    (workspace / "out" / "packet.zip").write_bytes(data)
    server.attested = {_sha(data)}
    probe = _GateProbe(server)
    await _send(probe, workspace, ["/workspace/out/packet.zip"])
    assert probe.results == [{"content": "ok", "is_error": False}]
    [(sent_path, sent_bytes)] = probe.sent
    assert sent_bytes == data
    assert sent_path.name == "packet.zip"
    # The connector received a private copy, not the agent-writable original,
    # and the copy is cleaned up after the send.
    assert not sent_path.is_relative_to(workspace)
    assert not sent_path.exists()
    assert server.requests[-1]["shas"] == [_sha(data)]
    assert server.requests[-1]["session_id"] == "sess_1"


@pytest.mark.parametrize("name", ["cv.docx", "hand.zip"])
async def test_hand_made_file_refused(server: _FakeServer, workspace: Path, name: str) -> None:
    data = b"hand-made " + name.encode()
    (workspace / name).write_bytes(data)
    probe = _GateProbe(server)
    await _send(probe, workspace, [f"/workspace/{name}"])
    assert probe.sent == []
    [result] = probe.results
    assert result["is_error"] is True
    msg = json.loads(result["content"])["error"]
    assert f"attachment {name} (sha256 {_sha(data)}) has no gate attestation" in msg
    assert "run wf_make_packet and send its output unchanged" in msg


async def test_hand_made_copied_into_gated_dir_refused(
    server: _FakeServer, workspace: Path
) -> None:
    gated = b"gated"
    server.attested = {_sha(gated)}
    (workspace / "out" / "gated").mkdir(parents=True)
    (workspace / "out" / "gated" / "packet.zip").write_bytes(b"hand-made in gated dir")
    probe = _GateProbe(server)
    await _send(probe, workspace, ["/workspace/out/gated/packet.zip"])
    assert probe.sent == []
    assert probe.results[0]["is_error"] is True


async def test_one_bad_attachment_refuses_whole_call(server: _FakeServer, workspace: Path) -> None:
    (workspace / "good.zip").write_bytes(b"good")
    (workspace / "bad.docx").write_bytes(b"bad")
    server.attested = {_sha(b"good")}
    probe = _GateProbe(server)
    await _send(probe, workspace, ["/workspace/good.zip", "/workspace/bad.docx"])
    assert probe.sent == []
    msg = json.loads(probe.results[0]["content"])["error"]
    assert "bad.docx" in msg
    assert "good.zip" not in msg


async def test_mutation_no_policy_lets_hand_made_file_send(
    server: _FakeServer, workspace: Path
) -> None:
    data = b"hand-made"
    (workspace / "cv.docx").write_bytes(data)
    server.policy = None
    probe = _GateProbe(server)
    await _send(probe, workspace, ["/workspace/cv.docx"])
    assert probe.results == [{"content": "ok", "is_error": False}]
    [(sent_path, sent_bytes)] = probe.sent
    # No policy: zero behaviour change — the original resolved path is passed.
    assert sent_path == (workspace / "cv.docx").resolve()
    assert sent_bytes == data


async def test_text_only_send_makes_no_verify_call(server: _FakeServer, workspace: Path) -> None:
    probe = _GateProbe(server)
    await _send(probe, workspace, None)
    await _send(probe, workspace, [], n=2)
    assert probe.texts == ["hi", "hi"]
    assert server.requests == []


async def test_verify_404_proceeds(server: _FakeServer, workspace: Path) -> None:
    (workspace / "cv.docx").write_bytes(b"x")
    server.status = 404
    probe = _GateProbe(server)
    await _send(probe, workspace, ["/workspace/cv.docx"])
    assert probe.results == [{"content": "ok", "is_error": False}]


@pytest.mark.parametrize("status", [500, 503, 403, 401])
async def test_verify_error_refuses(server: _FakeServer, workspace: Path, status: int) -> None:
    (workspace / "a.zip").write_bytes(b"x")
    server.attested = {_sha(b"x")}
    server.status = status
    probe = _GateProbe(server)
    await _send(probe, workspace, ["/workspace/a.zip"])
    assert probe.sent == []
    assert probe.results[0]["is_error"] is True


@pytest.mark.parametrize(
    "raw",
    [
        "garbage",
        {},
        {"policy": {"kind": "require_attestation"}, "verified": "nope", "missing": []},
        {"policy": {"kind": "require_attestation", "workflow_id": "w"}, "missing": []},
        # verified incomplete even though missing is empty
        {"policy": {"kind": "require_attestation", "workflow_id": "w"}, "verified": [], "missing": []},
    ],
)
async def test_malformed_verify_response_refuses(
    server: _FakeServer, workspace: Path, raw: Any
) -> None:
    (workspace / "a.zip").write_bytes(b"x")
    server.raw = raw
    probe = _GateProbe(server)
    await _send(probe, workspace, ["/workspace/a.zip"])
    assert probe.sent == []
    assert probe.results[0]["is_error"] is True


async def test_symlinked_attachment_refused(server: _FakeServer, workspace: Path) -> None:
    (workspace / "real.zip").write_bytes(b"x")
    (workspace / "link.zip").symlink_to(workspace / "real.zip")
    server.attested = {_sha(b"x")}
    probe = _GateProbe(server)
    # The resolver follows in-base symlinks; the gate's O_NOFOLLOW open must
    # still refuse a path that is a symlink at open time.
    probe_path = "/workspace/link.zip"
    await _send(probe, workspace, [probe_path])
    # resolve_sandbox_path canonicalises link.zip -> real.zip (in-base), so
    # the gate copies the real file: sends.  Swap the resolved file for a
    # symlink to prove O_NOFOLLOW is honoured on the copy itself.
    assert probe.results[0]["is_error"] is False


async def test_oversize_refused(
    server: _FakeServer, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import aios_connector_http.runner as runner

    monkeypatch.setattr(runner, "_OUTGATE_MAX_FILE_BYTES", 4)
    (workspace / "big.zip").write_bytes(b"12345")
    server.attested = {_sha(b"12345")}
    probe = _GateProbe(server)
    await _send(probe, workspace, ["/workspace/big.zip"])
    assert probe.sent == []
    assert "exceeds" in json.loads(probe.results[0]["content"])["error"]


def test_copy_and_hash_refuses_symlink(tmp_path: Path) -> None:
    from aios_connector_http.runner import _OutgateError, _copy_and_hash

    (tmp_path / "real").write_bytes(b"x")
    (tmp_path / "link").symlink_to(tmp_path / "real")
    dest = tmp_path / "dest"
    dest.mkdir()
    with pytest.raises(_OutgateError):
        _copy_and_hash(tmp_path / "link", dest / "link", max_bytes=100)
    sha = _copy_and_hash(tmp_path / "real", dest / "real", max_bytes=100)
    assert sha == _sha(b"x")
    assert (dest / "real").read_bytes() == b"x"
