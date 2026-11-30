import json
import threading
from pathlib import Path

from fastapi.testclient import TestClient

from conftest import FakeSparseEncoder, make_multi_app, wait_for_status, wait_until_ready
from kure_server.config import MAX_BODY_BYTES, SPARSE_REVISION

FIXTURES = Path(__file__).parent / "fixtures"
SNAPSHOT_FIELDS = ("id", "alias_for")  # 공식 스냅샷 이름을 담는 필드


def _official_entry(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text())["models_entry"]


def test_models_lists_three_in_load_order(multi_client, auth):
    data = multi_client.get("/v1/models", headers=auth).json()["data"]
    assert [m["id"] for m in data] == ["kure-v3", "kure-reranker-nano", "kure-sparse-base"]
    for entry, fixture in ((data[1], "official_reranker_nano.json"), (data[2], "official_sparse_base.json")):
        official = _official_entry(fixture)
        assert {k: v for k, v in entry.items() if k not in SNAPSHOT_FIELDS} == \
               {k: v for k, v in official.items() if k not in SNAPSHOT_FIELDS}


def test_health_shape_all_ready(multi_client):
    j = multi_client.get("/health").json()
    assert j["status"] == "ok" and j["device"] == "fake"
    assert j["models"]["kure-sparse-base"] == {"status": "ready", "revision": SPARSE_REVISION}
    assert list(j["models"]) == ["kure-v3", "kure-reranker-nano", "kure-sparse-base"]


def test_health_503_while_any_loading(auth):
    gate = threading.Event()
    app = make_multi_app(sparse_factory=lambda: (gate.wait(), FakeSparseEncoder())[1])
    with TestClient(app) as c:
        wait_for_status(c, lambda j: j["models"]["kure-v3"]["status"] == "ready")
        r = c.get("/health")
        assert r.status_code == 503 and r.json()["status"] == "loading" and r.json()["device"] == "fake"
        assert c.post("/v1/embeddings", headers=auth, json={"model": "kure-v3", "input": "a"}).status_code == 200
        gate.set()
        wait_until_ready(c)


def test_one_model_failure_does_not_block_others(auth):
    def boom():
        raise RuntimeError("secret-path /tmp/x")

    with TestClient(make_multi_app(sparse_factory=boom)) as c:
        wait_for_status(c, lambda j: j["status"] != "loading")
        r = c.get("/health")
        assert r.status_code == 503 and r.json()["status"] == "failed"
        assert "secret" not in r.text
        assert r.json()["models"]["kure-sparse-base"]["status"] == "failed"
        assert c.post("/v1/embeddings", headers=auth, json={"model": "kure-v3", "input": "a"}).status_code == 200


def test_embeddings_with_other_task_model_404(multi_client, auth):
    r = multi_client.post("/v1/embeddings", headers=auth, json={"model": "kure-sparse-base", "input": "a"})
    assert r.status_code == 404 and r.json()["error"]["code"] == "model_not_found"
    assert "/v1/sparse-embeddings" in r.json()["error"]["message"]


def test_v3_only_app_serves_only_v3(client, auth):
    assert [m["id"] for m in client.get("/v1/models", headers=auth).json()["data"]] == ["kure-v3"]
    assert list(client.get("/health").json()["models"]) == ["kure-v3"]
    r = client.post("/v1/embeddings", headers=auth, json={"model": "kure-sparse-base", "input": "a"})
    assert r.status_code == 404 and "/v1/sparse-embeddings" not in r.text


def test_body_limit_is_10mb(multi_client, auth):
    assert MAX_BODY_BYTES == 10_000_000
    ok = multi_client.post("/v1/embeddings", headers=auth, content=b"x" * 9_500_000)
    assert ok.status_code != 413
    big = multi_client.post("/v1/embeddings", headers=auth, content=b"x" * (MAX_BODY_BYTES + 1))
    assert big.status_code == 413
