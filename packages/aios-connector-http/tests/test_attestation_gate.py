"""Outbound-attachment gate, SDK half (#2617).

A fake verify server stands in for ``POST /v1/connectors/runtime/attestations/verify``
and attests exactly the hashes in ``attested`` (the server side, which reads
``wf_runs``, is covered in ``tests/integration/test_attestation_verify.py``).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
from aios_connector_http import HttpConnector, SandboxPath, tool
from aios_connector_http import attestation_gate as gate

_POLICY = {
    "kind": "require_attestation",
    "workflow_id": "wf_make_packet",
    "script_sha": "s1",
    "connectors": ["test"],
    "window_days": 14,
}


class _Sender(HttpConnector):
    connector = "test"

    def __init__(self) -> None:
        super().__init__(base_url="http://x", token="aios_runtime_x")
        self.sent: list[dict[str, Any]] = []
        self.tool_results: list[dict[str, Any]] = []

    @tool()
    async def send(self, *, text: str = "", attachments: list[SandboxPath] | None = None) -> str:
        files = [(p, p.read_bytes()) for p in attachments or []]
        self.sent.append({"text": text, "files": files})
        return "sent"

    async def _post_tool_result(  # type: ignore[override]
        self, client: Any, *, content: Any, is_error: bool = False, **_: Any
    ) -> None:
        self.tool_results.append({"content": content, "is_error": is_error})


class _FakeVerify:
    def __init__(self, *, policy: dict[str, Any] | None, attested: set[str]) -> None:
        self.policy = policy
        self.attested = attested
        self.requests: list[dict[str, Any]] = []
        self.status = 200
        self.raw: Any = None

    def handler(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path == gate.VERIFY_PATH
        body = json.loads(request.content)
        self.requests.append(body)
        if self.status != 200:
            return httpx.Response(self.status)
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


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("AIOS_WORKSPACE_ROOT", str(tmp_path))
    w = tmp_path / "acc_1" / "sess_1"
    w.mkdir(parents=True)
    return w


def _sender(fake: _FakeVerify) -> _Sender:
    s = _Sender()
    s._client = MagicMock(
        get_async_httpx_client=MagicMock(
            return_value=httpx.AsyncClient(
                base_url="http://x", transport=httpx.MockTransport(fake.handler)
            )
        )
    )
    return s


async def _send(s: _Sender, ws: Path, *paths: str, text: str = "hi") -> None:
    args: dict[str, Any] = {"text": text}
    if paths:
        args["attachments"] = list(paths)
    await s.dispatch_call(
        {
            "tool_call_id": "c1",
            "session_id": "sess_1",
            "name": "send",
            "arguments": json.dumps(args),
            "workspace_path": str(ws),
        }
    )


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


GATED = b"PK gated packet v3"
HANDMADE = b"hand-built cv.docx"


class TestGate:
    async def test_gated_file_sends(self, ws: Path) -> None:
        (ws / "out").mkdir()
        (ws / "out" / "packet.zip").write_bytes(GATED)
        fake = _FakeVerify(policy=_POLICY, attested={_sha(GATED)})
        s = _sender(fake)
        await _send(s, ws, "/workspace/out/packet.zip")
        assert s.tool_results == [{"content": "sent", "is_error": False}]
        [sent] = s.sent
        [(path, data)] = sent["files"]
        assert data == GATED
        # The body got the verified copy, not the agent-writable original ...
        assert path.name == "packet.zip"
        assert not path.is_relative_to(ws)
        # ... and the per-call temp dir is gone afterwards.
        assert not path.exists()
        assert fake.requests[-1] == {"session_id": "sess_1", "shas": [_sha(GATED)]}

    async def test_hand_made_file_refused(self, ws: Path) -> None:
        (ws / "cv.docx").write_bytes(HANDMADE)
        s = _sender(_FakeVerify(policy=_POLICY, attested={_sha(GATED)}))
        await _send(s, ws, "/workspace/cv.docx")
        assert s.sent == []
        [result] = s.tool_results
        assert result["is_error"] is True
        assert json.loads(result["content"])["error"] == (
            f"attachment cv.docx (sha256 {_sha(HANDMADE)}) has no gate attestation: "
            "run wf_make_packet and send its output unchanged"
        )

    @pytest.mark.parametrize("dest", ["out/gated/packet.zip", "packet.zip", "deep/a/b/x.zip"])
    async def test_hand_made_file_copied_into_any_directory_refused(
        self, ws: Path, dest: str
    ) -> None:
        target = ws / dest
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(HANDMADE)
        s = _sender(_FakeVerify(policy=_POLICY, attested={_sha(GATED)}))
        await _send(s, ws, f"/workspace/{dest}")
        assert s.sent == []
        assert s.tool_results[0]["is_error"] is True

    async def test_one_unattested_file_refuses_whole_send(self, ws: Path) -> None:
        (ws / "packet.zip").write_bytes(GATED)
        (ws / "extra.docx").write_bytes(HANDMADE)
        s = _sender(_FakeVerify(policy=_POLICY, attested={_sha(GATED)}))
        await _send(s, ws, "/workspace/packet.zip", "/workspace/extra.docx")
        assert s.sent == []
        err = json.loads(s.tool_results[0]["content"])["error"]
        assert "extra.docx" in err and "packet.zip" not in err

    async def test_mutation_no_policy_hand_made_file_sends(self, ws: Path) -> None:
        (ws / "cv.docx").write_bytes(HANDMADE)
        s = _sender(_FakeVerify(policy=None, attested=set()))
        await _send(s, ws, "/workspace/cv.docx")
        assert s.tool_results == [{"content": "sent", "is_error": False}]
        [(path, data)] = s.sent[0]["files"]
        assert data == HANDMADE
        assert path == (ws / "cv.docx").resolve()  # args unchanged without a policy

    async def test_verify_404_fails_closed(self, ws: Path) -> None:
        # A 404 is ambiguous (unknown/deleted session, routing regression, or an
        # undeployed endpoint); it must never bypass an active policy.
        (ws / "cv.docx").write_bytes(HANDMADE)
        fake = _FakeVerify(policy=_POLICY, attested=set())
        fake.status = 404
        s = _sender(fake)
        await _send(s, ws, "/workspace/cv.docx")
        assert s.sent == []
        assert s.tool_results[0]["is_error"] is True
        err = json.loads(s.tool_results[0]["content"])["error"]
        assert "cv.docx" in err and "404" in err

    async def test_text_only_send_never_calls_verify(self, ws: Path) -> None:
        fake = _FakeVerify(policy=_POLICY, attested=set())
        s = _sender(fake)
        await _send(s, ws)
        assert fake.requests == []
        assert s.tool_results == [{"content": "sent", "is_error": False}]

    @pytest.mark.parametrize("status", [500, 401, 403, 502])
    async def test_verify_non_200_refuses(self, ws: Path, status: int) -> None:
        (ws / "packet.zip").write_bytes(GATED)
        fake = _FakeVerify(policy=_POLICY, attested={_sha(GATED)})
        fake.status = status
        s = _sender(fake)
        await _send(s, ws, "/workspace/packet.zip")
        assert s.sent == []
        assert s.tool_results[0]["is_error"] is True
        assert len(fake.requests) == 1  # no retry

    @pytest.mark.parametrize(
        "raw",
        [
            [],
            {"no_policy_key": 1},
            {"policy": "x"},
            {"policy": _POLICY, "verified": "abc", "missing": []},
            {"policy": _POLICY, "missing": []},
        ],
    )
    async def test_malformed_verify_response_refuses(self, ws: Path, raw: Any) -> None:
        (ws / "packet.zip").write_bytes(GATED)
        fake = _FakeVerify(policy=_POLICY, attested={_sha(GATED)})
        fake.raw = raw
        s = _sender(fake)
        await _send(s, ws, "/workspace/packet.zip")
        assert s.sent == []
        assert s.tool_results[0]["is_error"] is True

    async def test_verify_unreachable_refuses(self, ws: Path) -> None:
        (ws / "packet.zip").write_bytes(GATED)

        def boom(_r: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("down")

        s = _Sender()
        s._client = MagicMock(
            get_async_httpx_client=MagicMock(
                return_value=httpx.AsyncClient(
                    base_url="http://x", transport=httpx.MockTransport(boom)
                )
            )
        )
        await _send(s, ws, "/workspace/packet.zip")
        assert s.sent == []
        assert s.tool_results[0]["is_error"] is True

    async def test_symlink_refused_by_o_nofollow(self, ws: Path) -> None:
        (ws / "packet.zip").write_bytes(GATED)
        os.symlink(ws / "packet.zip", ws / "link.zip")
        s = _sender(_FakeVerify(policy=_POLICY, attested={_sha(GATED)}))
        # The sandbox resolver resolves symlinks, so exercise the copy directly.
        with pytest.raises(OSError):
            gate._copy_and_hash(ws / "link.zip", ws / "copy.zip")
        del s

    async def test_oversize_refused(self, ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(gate, "MAX_GATED_BYTES", 4)
        (ws / "packet.zip").write_bytes(GATED)
        s = _sender(_FakeVerify(policy=_POLICY, attested={_sha(GATED)}))
        await _send(s, ws, "/workspace/packet.zip")
        assert s.sent == []
        assert "copy failed" in json.loads(s.tool_results[0]["content"])["error"]

    async def test_temp_dir_removed_when_body_raises(self, ws: Path) -> None:
        (ws / "packet.zip").write_bytes(GATED)
        s = _FailingSender()
        s._client = _sender(_FakeVerify(policy=_POLICY, attested={_sha(GATED)}))._client
        await _send(s, ws, "/workspace/packet.zip")
        assert s.tool_results[0]["is_error"] is True
        assert s.seen and not s.seen[0].exists()


class _FailingSender(_Sender):
    def __init__(self) -> None:
        super().__init__()
        self.seen: list[Path] = []

    @tool()
    async def send(self, *, text: str = "", attachments: list[SandboxPath] | None = None) -> str:
        self.seen.extend(attachments or [])
        assert all(p.exists() for p in self.seen)
        raise RuntimeError("platform down")
