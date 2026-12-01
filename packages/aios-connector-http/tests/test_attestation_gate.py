"""Outbound-attachment gate, SDK half (#2617).

A fake verify server stands in for ``POST /v1/connectors/runtime/attestations/verify``
and attests exactly the hashes in ``attested`` (the server side, which reads
``wf_runs``, is covered in ``tests/integration/test_attestation_verify.py``).
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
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

    async def test_temp_dir_removed_on_refusal(
        self, ws: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # M5: the except-BaseException cleanup. On a REFUSAL (unattested sha) the
        # gate's temp copies (up to 100 MiB each) must be removed, not just on the
        # body-raises path. Pin mkdtemp into a test-owned dir so we can see whether
        # the per-call `aios-gate-*` tree survives the refusal.
        gate_root = tmp_path / "gate-roots"
        gate_root.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(gate_root))
        (ws / "cv.docx").write_bytes(HANDMADE)
        s = _sender(_FakeVerify(policy=_POLICY, attested={_sha(GATED)}))
        await _send(s, ws, "/workspace/cv.docx")
        # The send was refused ...
        assert s.sent == []
        assert s.tool_results[0]["is_error"] is True
        # ... and the temp copy was made (so cleanup is not vacuous) yet no
        # `aios-gate-*` dir remains afterwards.
        assert list(gate_root.glob("aios-gate-*")) == []

    async def test_temp_dir_removed_on_refusal_control(
        self, ws: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Over-correction guard for M5: cleanup must not mean "never copy". An
        # ATTESTED file must still be copied + sent (and its temp dir cleaned by
        # the runner's finally, which the body-raises test already pins).
        gate_root = tmp_path / "gate-roots"
        gate_root.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(gate_root))
        (ws / "packet.zip").write_bytes(GATED)
        s = _sender(_FakeVerify(policy=_POLICY, attested={_sha(GATED)}))
        await _send(s, ws, "/workspace/packet.zip")
        assert s.tool_results == [{"content": "sent", "is_error": False}]
        [(_path, data)] = s.sent[0]["files"]
        assert data == GATED
        assert list(gate_root.glob("aios-gate-*")) == []

    async def test_policy_vanishing_mid_check_refuses(self, ws: Path) -> None:
        # M4: the probe sees a policy but the second verify returns `policy: null`.
        # Without the `if body is None` guard, `body["verified"]` raises TypeError,
        # which escapes as a non-AttachmentGateRefused exception outside the runner's
        # refusal branch. The send must be refused as a gate-policy change.
        (ws / "packet.zip").write_bytes(GATED)

        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.path == gate.VERIFY_PATH
            body = json.loads(request.content)
            calls["n"] += 1
            if body["shas"] == []:
                # probe: a policy is pinned
                return httpx.Response(200, json={"policy": _POLICY, "verified": [], "missing": []})
            # second verify (with hashes): the policy vanished
            return httpx.Response(200, json={"policy": None})

        s = _Sender()
        s._client = MagicMock(
            get_async_httpx_client=MagicMock(
                return_value=httpx.AsyncClient(
                    base_url="http://x", transport=httpx.MockTransport(handler)
                )
            )
        )
        await _send(s, ws, "/workspace/packet.zip")
        assert s.sent == []
        assert s.tool_results[0]["is_error"] is True
        err = json.loads(s.tool_results[0]["content"])["error"]
        assert "gate policy changed during the check" in err
        assert calls["n"] == 2  # probe + second verify, no retry

    async def test_policy_vanishing_mid_check_control(self, ws: Path) -> None:
        # Over-correction guard for M4: refusing when the second verify is `null`
        # must not refuse the ordinary case where both verifies return the policy
        # and the hash is attested.
        (ws / "packet.zip").write_bytes(GATED)
        s = _sender(_FakeVerify(policy=_POLICY, attested={_sha(GATED)}))
        await _send(s, ws, "/workspace/packet.zip")
        assert s.tool_results == [{"content": "sent", "is_error": False}]

    async def test_fifo_refused_as_not_regular_file(self, ws: Path) -> None:
        # M3: _copy_and_hash must refuse a non-regular file (FIFO / device node).
        # O_NOFOLLOW only blocks symlinks, so the S_ISREG check is the guard.
        #
        # A background writer feeds the fifo a few bytes and closes it. That
        # unblocks the production O_RDONLY open AND means that if the S_ISREG guard
        # is removed the copy reads the bytes and *succeeds* (returning a hash)
        # rather than blocking forever on an empty fifo -- so this test fails
        # cleanly, not via a hang, when the guard is gone.
        fifo = ws / "packet.zip"
        os.mkfifo(fifo)

        def feed() -> None:
            wfd = os.open(fifo, os.O_WRONLY)
            try:
                os.write(wfd, b"fifo bytes")
            except BrokenPipeError:
                # Expected when the guard rejects the fifo and closes the read end
                # before we write. Only the guard-removed mutant actually reads.
                pass
            finally:
                os.close(wfd)

        writer = threading.Thread(target=feed, daemon=True)
        writer.start()
        try:
            with pytest.raises(OSError, match="not a regular file"):
                gate._copy_and_hash(fifo, ws / "copy.zip")
        finally:
            writer.join(timeout=5)
        # The copy must not have been created.
        assert not (ws / "copy.zip").exists()

    async def test_regular_file_copies_control(self, ws: Path) -> None:
        # Over-correction guard for M3: rejecting non-regular files must not reject
        # ordinary regular files.
        (ws / "packet.zip").write_bytes(GATED)
        sha = gate._copy_and_hash(ws / "packet.zip", ws / "copy.zip")
        assert sha == _sha(GATED)
        assert (ws / "copy.zip").read_bytes() == GATED


class _FailingSender(_Sender):
    def __init__(self) -> None:
        super().__init__()
        self.seen: list[Path] = []

    @tool()
    async def send(self, *, text: str = "", attachments: list[SandboxPath] | None = None) -> str:
        self.seen.extend(attachments or [])
        assert all(p.exists() for p in self.seen)
        raise RuntimeError("platform down")
