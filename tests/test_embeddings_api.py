import base64
import logging
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from fastapi.testclient import TestClient

from conftest import FakeEncoder, make_settings, wait_until_ready
from kure_server.app import create_app
from kure_server.config import MAX_BODY_BYTES


@pytest.fixture
def post(client, auth):
    return lambda **b: client.post("/v1/embeddings", headers=auth, json={"model": "kure-v3", **b})


def test_single_string_default_2048(post):
    j = post(input="안녕").json()
    assert j["object"] == "list" and j["model"] == "kure-v3"
    assert j["data"][0]["object"] == "embedding" and j["data"][0]["index"] == 0
    assert len(j["data"][0]["embedding"]) == 2048
    assert j["usage"] == {"prompt_tokens": 2, "total_tokens": 2}


def test_batch_order_and_usage_sum(post):
    texts = ["가", "나나", "다다다"]
    j = post(input=texts, input_type="query").json()
    assert [d["index"] for d in j["data"]] == [0, 1, 2]
    expected = sum(len("query: ") + len(t) for t in texts)
    assert j["usage"] == {"prompt_tokens": expected, "total_tokens": expected}
    single = [post(input=t, input_type="query").json()["data"][0]["embedding"] for t in texts]
    assert [d["embedding"] for d in j["data"]] == single


@pytest.mark.parametrize("dim", [256, 512, 768, 1024, 2048])
def test_dimensions_unit_norm(post, dim):
    v = post(input="안녕", dimensions=dim).json()["data"][0]["embedding"]
    assert len(v) == dim
    assert np.linalg.norm(v) == pytest.approx(1.0, abs=1e-4)


def test_base64_decodes_to_float_vector(post):
    f = post(input="안녕", dimensions=256).json()["data"][0]["embedding"]
    b = post(input="안녕", dimensions=256, encoding_format="base64").json()["data"][0]["embedding"]
    assert isinstance(b, str)
    decoded = np.frombuffer(base64.b64decode(b), dtype="<f4")
    assert decoded == pytest.approx(np.array(f), abs=1e-6)


def test_extra_fields_ignored(post):
    assert post(input="a", user="x").status_code == 200


def test_whitespace_only_text_is_allowed(post):
    assert post(input=" ").status_code == 200


@pytest.mark.parametrize("body,param", [
    ({"input": ""}, "input"), ({"input": []}, "input"), ({"input": ["a", ""]}, "input"),
    ({"input": ["a"] * 9}, "input"), ({"input": [[1, 2, 3]]}, "input"), ({"input": [1]}, "input"),
    ({"input": "a", "dimensions": 300}, "dimensions"), ({"input": "a", "dimensions": "1024"}, "dimensions"),
    ({"input": "a", "input_type": "passage"}, "input_type"),
    ({"input": "a", "encoding_format": "int8"}, "encoding_format")])
def test_validation_400(post, body, param):
    r = post(**body)
    e = r.json()["error"]
    assert r.status_code == 400 and e["param"] == param and e["code"] is None
    assert e["type"] == "invalid_request_error"


def test_missing_input_400(post):
    r = post()
    assert r.status_code == 400 and r.json()["error"]["param"] == "input"


def test_malformed_json_400(client, auth):
    r = client.post("/v1/embeddings", headers={**auth, "Content-Type": "application/json"}, content=b"{bad")
    e = r.json()["error"]
    assert r.status_code == 400 and e["param"] is None and e["code"] is None


def test_unknown_model_404(client, auth):
    r = client.post("/v1/embeddings", headers=auth, json={"model": "kure-v2", "input": "a"})
    assert r.status_code == 404 and r.json()["error"]["code"] == "model_not_found"


def test_token_limit_boundary(post):
    ok = "가" * (8192 - len("query: "))
    assert post(input=ok, input_type="query").status_code == 200
    r = post(input=["a", ok + "가"], input_type="query")
    e = r.json()["error"]
    assert r.status_code == 400 and e["code"] == "context_length_exceeded" and e["param"] == "input"


def test_oversized_body_413(client, auth):
    r = client.post("/v1/embeddings", headers={**auth, "Content-Type": "application/json"},
                    content=b'{"model":"kure-v3","input":"' + b"a" * (MAX_BODY_BYTES + 1) + b'"}')
    e = r.json()["error"]
    assert r.status_code == 413 and e["type"] == "invalid_request_error" and e["code"] is None


def test_oversized_chunked_body_413(client, auth):
    def gen():
        yield b'{"model":"kure-v3","input":"'
        for _ in range(MAX_BODY_BYTES // 100_000 + 1):
            yield b"a" * 100_000
        yield b'"}'
    r = client.post("/v1/embeddings", headers={**auth, "Content-Type": "application/json"}, content=gen())
    assert r.status_code == 413


def test_concurrent_requests_are_serialized():
    encoder = FakeEncoder(delay=0.2)
    with TestClient(create_app(make_settings(), lambda: encoder)) as c:
        wait_until_ready(c)
        headers = {"Authorization": "Bearer test-key"}

        def call(t):
            return c.post("/v1/embeddings", headers=headers, json={"model": "kure-v3", "input": t})

        texts = ["하나", "둘", "셋", "넷"]
        with ThreadPoolExecutor(4) as ex:
            results = list(ex.map(call, texts))
        assert all(r.status_code == 200 for r in results)
        for t, r in zip(texts, results):
            assert r.json()["data"][0]["embedding"] == call(t).json()["data"][0]["embedding"]
        assert encoder.max_active == 1


def test_logs_do_not_contain_input_text(post, caplog):
    with caplog.at_level(logging.INFO):
        post(input="비밀원고문장")
    assert "비밀원고문장" not in caplog.text
    assert "n_inputs=1" in caplog.text


class FailingEncoder(FakeEncoder):
    def encode(self, texts, input_type):
        raise RuntimeError("secret-boom")


def test_encoder_exception_500(auth):
    with TestClient(create_app(make_settings(), FailingEncoder), raise_server_exceptions=False) as c:
        wait_until_ready(c)
        r = c.post("/v1/embeddings", headers=auth, json={"model": "kure-v3", "input": "a"})
    e = r.json()["error"]
    assert r.status_code == 500 and e["code"] == "worker_error" and "secret-boom" not in r.text


def test_health_responds_while_requests_are_queued():
    import time

    encoder = FakeEncoder(delay=0.3)
    with TestClient(create_app(make_settings(), lambda: encoder)) as c:
        wait_until_ready(c)
        headers = {"Authorization": "Bearer test-key"}

        def call(i):
            return c.post("/v1/embeddings", headers=headers, json={"model": "kure-v3", "input": f"t{i}"})

        with ThreadPoolExecutor(50) as ex:
            futures = [ex.submit(call, i) for i in range(50)]
            time.sleep(0.5)  # 요청이 대기열에 쌓인 뒤
            started = time.perf_counter()
            assert c.get("/health").status_code == 200
            elapsed = time.perf_counter() - started
            assert all(f.result().status_code == 200 for f in futures)
        assert elapsed < 0.5  # 대기자가 스레드풀을 점유하면 수 초가 걸린다
        assert encoder.max_active == 1


def test_deeply_nested_json_is_400(client, auth):
    r = client.post("/v1/embeddings", headers={**auth, "Content-Type": "application/json"},
                    content=b'{"model":"kure-v3","input":' + b"[" * 400000 + b"]" * 400000 + b"}")
    assert r.status_code == 400 and r.json()["error"]["param"] is None


def test_docs_endpoints_disabled(client):
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404
