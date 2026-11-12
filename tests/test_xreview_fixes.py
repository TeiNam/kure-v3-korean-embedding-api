import asyncio
import json

from fastapi.testclient import TestClient

from conftest import FakeEncoder, make_settings, wait_until_ready
from kure_server.app import BodySizeLimitMiddleware, create_app
from kure_server.config import MAX_BODY_BYTES

CHUNK_BYTES = 500_000


def _run_middleware(chunks: list[bytes], content_length: bytes):
    """미들웨어를 ASGI 로 직접 호출해 (전송된 메시지, 앱이 받은 본문 또는 None) 을 돌려준다."""
    seen: dict = {}

    async def dummy_app(scope, receive, send):
        body = b""
        while True:
            msg = await receive()
            body += msg.get("body", b"")
            if not msg.get("more_body", False):
                break
        seen["body"] = body
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    messages = [{"type": "http.request", "body": c, "more_body": i < len(chunks) - 1}
                for i, c in enumerate(chunks)]
    feed = iter(messages)
    sent: list[dict] = []

    async def receive():
        return next(feed, {"type": "http.disconnect"})

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": "/", "headers": [(b"content-length", content_length)]}
    asyncio.run(BodySizeLimitMiddleware(dummy_app)(scope, receive, send))
    return sent, seen.get("body")


def test_declared_small_content_length_cannot_bypass_limit():
    chunks = [b"a" * CHUNK_BYTES] * (MAX_BODY_BYTES // CHUNK_BYTES + 2)
    for declared in (b"1", b"abc"):
        sent, body = _run_middleware(chunks, declared)
        assert sent[0]["status"] == 413 and body is None
        assert json.loads(sent[1]["body"])["error"]["type"] == "invalid_request_error"


def test_small_body_with_content_length_is_replayed_intact():
    sent, body = _run_middleware([b"hel", b"lo"], b"5")
    assert sent[0]["status"] == 200 and body == b"hello"


def test_unknown_model_message_is_truncated(client, auth):
    r = client.post("/v1/embeddings", headers=auth, json={"model": "m" * 10_000, "input": "a"})
    assert r.status_code == 404 and r.json()["error"]["code"] == "model_not_found"
    assert len(r.json()["error"]["message"]) < 200


def test_disconnected_client_skips_inference(auth, monkeypatch):
    async def always_disconnected(self):
        return True

    monkeypatch.setattr("starlette.requests.Request.is_disconnected", always_disconnected)
    encoder = FakeEncoder()
    with TestClient(create_app(make_settings(), lambda: encoder)) as c:
        wait_until_ready(c)
        c.post("/v1/embeddings", headers=auth, json={"model": "kure-v3", "input": "a"})
    assert encoder.max_active == 0
