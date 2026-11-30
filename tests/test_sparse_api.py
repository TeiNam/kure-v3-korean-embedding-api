import threading

import pytest
from fastapi.testclient import TestClient

from conftest import (
    SPARSE_FX, ActivityProbe, FakeEncoder, FakeSparseEncoder, make_multi_app, wait_for_status, wait_until_ready,
)

URL = "/v1/sparse-embeddings"


def _post(client, auth, **body):
    return client.post(URL, headers=auth, json={"model": "kure-sparse-base", "input_type": "query", **body})


def test_sparse_shape_matches_official(multi_client, auth, sparse_fx):
    batch = sparse_fx["batch"]
    texts = [sparse_fx["samples"][i] for i in batch["text_indices"]]
    r = _post(multi_client, auth, input=texts, input_type=batch["input_type"])
    assert r.status_code == 200
    j, official = r.json(), batch["response"]
    assert set(j) == set(official)
    assert j["object"] == official["object"] and j["model"] == "kure-sparse-base"
    assert j["dimension"] == FakeSparseEncoder().dimension
    assert set(j["usage"]) == set(official["usage"])
    assert [d["index"] for d in j["data"]] == list(range(len(texts)))
    for d in j["data"]:
        assert set(d) == set(official["data"][0])
        assert d["indices"] == sorted(d["indices"]) and len(d["indices"]) == len(d["values"])
        assert all(v > 0 for v in d["values"])


def test_sparse_return_tokens(multi_client, auth):
    d = _post(multi_client, auth, input="가나다", return_tokens=True).json()["data"][0]
    assert len(d["tokens"]) == len(d["indices"])
    assert d["tokens"] == [f"t{i}" for i in d["indices"]]


def test_sparse_return_tokens_unsupported_400(auth):
    app = make_multi_app(sparse_factory=lambda: FakeSparseEncoder(supports_token_names=False))
    with TestClient(app) as c:
        wait_until_ready(c)
        r = _post(c, auth, input="a", return_tokens=True)
        assert r.status_code == 400 and r.json()["error"]["param"] == "return_tokens"
        assert _post(c, auth, input="a").status_code == 200


def test_sparse_max_nnz_keeps_largest(multi_client, auth):
    text = "aaaabbbcc" + "dde"  # 가중치: a4 b3 c2 d2 e1
    full = _post(multi_client, auth, input=text).json()["data"][0]
    cut = _post(multi_client, auth, input=text, max_nnz=3).json()["data"][0]
    top3 = sorted(zip(full["values"], full["indices"]), key=lambda p: -p[0])[:3]
    assert len(cut["indices"]) == 3
    assert sorted(cut["values"], reverse=True) == [v for v, _ in top3]
    assert cut["indices"] == sorted(cut["indices"])


def test_sparse_max_nnz_ties_prefer_lower_index(multi_client, auth):
    # 가중치가 모두 같으면(a·b·c 각 1) 인덱스가 작은 쪽이 남는다
    d = _post(multi_client, auth, input="cba", max_nnz=2).json()["data"][0]
    assert d["indices"] == [ord("a"), ord("b")]


def test_sparse_max_nnz_larger_than_nnz(multi_client, auth):
    full = _post(multi_client, auth, input="가나다라").json()["data"][0]
    big = _post(multi_client, auth, input="가나다라", max_nnz=10**6).json()["data"][0]
    assert big == full and all(v > 0 for v in big["values"])


def test_sparse_long_input_truncated_not_rejected(multi_client, auth):
    r = _post(multi_client, auth, input="가" * 9000)
    assert r.status_code == 200 and r.json()["usage"]["prompt_tokens"] == 8192


@pytest.mark.parametrize("case", SPARSE_FX["edge_cases"], ids=lambda c: c["name"])
def test_sparse_edge_cases_match_official(multi_client, auth, case):
    r = multi_client.post(URL, headers=auth, json=case["request"])
    assert r.status_code == case["status"]
    err = r.json()["error"]
    assert err["code"] == case["error_code"] and err["param"] == case["error_param"]


@pytest.mark.parametrize("extra,param", [({"max_nnz": "5"}, "max_nnz"), ({"return_tokens": "yes"}, "return_tokens"),
                                         ({"input": [1]}, "input")])
def test_sparse_validation_400(multi_client, auth, extra, param):
    r = _post(multi_client, auth, **{"input": "a", **extra})
    assert r.status_code == 400 and r.json()["error"]["param"] == param


def test_sparse_wrong_model_404_hint(multi_client, auth):
    r = multi_client.post(URL, headers=auth, json={"model": "kure-v3", "input": "a", "input_type": "query"})
    assert r.status_code == 404 and "/v1/embeddings" in r.json()["error"]["message"]


def test_sparse_503_while_sparse_loading(auth):
    gate = threading.Event()
    app = make_multi_app(sparse_factory=lambda: (gate.wait(), FakeSparseEncoder())[1])
    with TestClient(app) as c:
        wait_for_status(c, lambda j: j["models"]["kure-v3"]["status"] == "ready")
        r = _post(c, auth, input="a")
        assert r.status_code == 503 and r.json()["error"]["code"] == "api_unavailable"
        assert c.post("/v1/embeddings", headers=auth, json={"model": "kure-v3", "input": "a"}).status_code == 200
        gate.set()
        wait_until_ready(c)


def test_sparse_shares_inference_lock(auth):
    probe = ActivityProbe()
    app = make_multi_app(encoder_factory=lambda: FakeEncoder(delay=0.2, probe=probe),
                         sparse_factory=lambda: FakeSparseEncoder(delay=0.2, probe=probe))
    with TestClient(app) as c:
        wait_until_ready(c)
        results = []
        threads = [threading.Thread(target=lambda: results.append(_post(c, auth, input="a").status_code)),
                   threading.Thread(target=lambda: results.append(c.post(
                       "/v1/embeddings", headers=auth, json={"model": "kure-v3", "input": "a"}).status_code))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert results == [200, 200] and probe.max_active == 1
