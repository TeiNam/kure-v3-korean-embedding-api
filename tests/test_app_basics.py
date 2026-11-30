import threading

import pytest
from fastapi.testclient import TestClient

from conftest import FakeEncoder, make_settings, wait_until_ready
from kure_server.app import create_app
from kure_server.config import MODEL_REVISION


def test_health_ready(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "device": "fake",
                        "models": {"kure-v3": {"status": "ready", "revision": MODEL_REVISION}}}


def test_models_list(client, auth):
    d = client.get("/v1/models", headers=auth).json()["data"]
    assert d == [{"id": "kure-v3", "object": "model", "created": 0, "owned_by": "nlpai-lab",
                  "task": "embedding", "alias_for": None, "status": "active",
                  "sunset": None, "replacement": None}]


def test_missing_key(client):
    r = client.get("/v1/models")
    assert r.status_code == 401 and r.json()["error"]["code"] == "missing_api_key"


def test_invalid_key(client):
    r = client.get("/v1/models", headers={"Authorization": "Bearer wrong"})
    assert r.status_code == 401 and r.json()["error"]["code"] == "invalid_api_key"


@pytest.mark.parametrize("header", ["Basic dGVzdA==", "Bearer", "Bearer ", "bearer test-key ", "test-key"])
def test_malformed_auth_headers(client, header):
    r = client.get("/v1/models", headers={"Authorization": header})
    assert r.status_code == 401 and r.json()["error"]["code"] in {"missing_api_key", "invalid_api_key"}


def test_requests_before_model_ready_get_503(auth):
    gate = threading.Event()
    app = create_app(make_settings(), lambda: (gate.wait(), FakeEncoder())[1])
    with TestClient(app) as c:
        assert c.get("/health").status_code == 503
        r = c.post("/v1/embeddings", headers=auth, json={"model": "kure-v3", "input": "a"})
        assert r.status_code == 503 and r.json()["error"]["code"] == "api_unavailable"
        # 인증이 준비 상태보다 먼저, 본문 검증보다 앞선다
        assert c.post("/v1/embeddings", content="not json").status_code == 401
        assert c.post("/v1/embeddings", headers=auth, content="not json").status_code == 503
        gate.set()
        wait_until_ready(c)


def test_load_failure_keeps_503(auth):
    def boom():
        raise RuntimeError("secret-path /tmp/x")

    with TestClient(create_app(make_settings(), boom)) as c:
        for _ in range(3):
            r = c.get("/health")
            assert r.status_code == 503
        r = c.post("/v1/embeddings", headers=auth, json={})
        assert r.status_code == 503 and "secret" not in r.text


def test_unhandled_exception_is_generic_500(auth):
    app = create_app(make_settings(), FakeEncoder)

    @app.get("/boom")
    def boom():
        raise RuntimeError("leaky detail")

    with TestClient(app, raise_server_exceptions=False) as c:
        r = c.get("/boom")
    assert r.status_code == 500
    assert r.json()["error"]["code"] == "worker_error" and "leaky" not in r.text


def test_malformed_json_without_key_is_401():
    with TestClient(create_app(make_settings(), FakeEncoder)) as c:
        wait_until_ready(c)
        r = c.post("/v1/embeddings", content=b"not json")
    assert r.status_code == 401 and r.json()["error"]["code"] == "missing_api_key"


def test_malformed_json_before_ready_is_503(auth):
    gate = threading.Event()
    app = create_app(make_settings(), lambda: (gate.wait(), FakeEncoder())[1])
    with TestClient(app) as c:
        r = c.post("/v1/embeddings", headers=auth, content=b"not json")
        gate.set()
        wait_until_ready(c)
    assert r.status_code == 503 and r.json()["error"]["code"] == "api_unavailable"


@pytest.mark.parametrize("header", ["bearer test-key", "BEARER test-key"])
def test_bearer_scheme_is_case_insensitive(client, header):
    assert client.get("/v1/models", headers={"Authorization": header}).status_code == 200
