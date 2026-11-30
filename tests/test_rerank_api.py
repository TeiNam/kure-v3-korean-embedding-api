import json

import pytest

from conftest import (
    RERANK_FX, ActivityProbe, FakeEncoder, FakeReranker, make_multi_app, wait_until_ready,
)
from fastapi.testclient import TestClient

URL = "/v1/rerank"
MODEL = "kure-reranker-nano"
QUERY = "가나다"


def _post(client, auth, **body):
    return client.post(URL, headers=auth, json={"model": MODEL, "query": QUERY, "documents": ["가", "가나", "가나다"], **body})


def test_rerank_shape_matches_official(multi_client, auth, rerank_fx):
    for key, extra in (("full", {"return_documents": True}), ("top_n", {"top_n": 3})):
        official = rerank_fx[key]["response"]
        r = _post(multi_client, auth, **extra)
        assert r.status_code == 200
        j = r.json()
        assert set(j) == set(official) and j["model"] == MODEL
        assert j["id"].startswith("rerank-") and len(j["id"]) == len(official["id"])
        assert set(j["usage"]) == set(official["usage"])
        assert set(j["results"][0]) == set(official["results"][0])


def test_rerank_sorted_desc_and_usage(multi_client, auth):
    j = _post(multi_client, auth).json()
    scores = [r["relevance_score"] for r in j["results"]]
    assert scores == sorted(scores, reverse=True)
    assert [r["index"] for r in j["results"]] == [2, 1, 0]
    assert j["usage"]["total_tokens"] == sum(len(QUERY) + len(d) for d in ["가", "가나", "가나다"])


def test_rerank_return_documents(multi_client, auth):
    results = _post(multi_client, auth, return_documents=True).json()["results"]
    assert results[0]["document"] == {"text": "가나다"}
    assert "document" not in _post(multi_client, auth).json()["results"][0]


def test_rerank_top_n(multi_client, auth):
    results = _post(multi_client, auth, top_n=2).json()["results"]
    assert [r["index"] for r in results] == [2, 1]


def test_rerank_duplicate_documents_keep_own_index(multi_client, auth):
    results = _post(multi_client, auth, documents=["a", "b", "a"], query="a").json()["results"]
    assert [r["index"] for r in results] == [0, 2, 1]


@pytest.mark.parametrize("case", RERANK_FX["edge_cases"], ids=lambda c: c["name"])
def test_rerank_edge_cases_match_official(multi_client, auth, case):
    r = multi_client.post(URL, headers=auth, json=case["request"])
    assert r.status_code == case["status"]
    if case["status"] == 200:
        assert len(r.json()["results"]) == len(case["response"]["results"])
    else:
        err = r.json()["error"]
        assert err["code"] == case["error_code"] and err["param"] == case["error_param"]


@pytest.mark.parametrize("body,param", [
    ({"top_n": "3"}, "top_n"), ({"return_documents": "yes"}, "return_documents"), ({"documents": [1]}, "documents"),
])
def test_rerank_validation_400(multi_client, auth, body, param):
    r = _post(multi_client, auth, **body)
    assert r.status_code == 400 and r.json()["error"]["param"] == param


def test_rerank_wrong_model_404_hint(multi_client, auth):
    r = _post(multi_client, auth, model="kure-sparse-base")
    assert r.status_code == 404 and "/v1/sparse-embeddings" in r.json()["error"]["message"]


def test_rerank_large_body_under_limit(multi_client, auth):
    docs = ["가" * 15_000] * 100
    payload = json.dumps({"model": MODEL, "query": QUERY, "documents": docs}, ensure_ascii=True)
    r = multi_client.post(URL, headers={**auth, "Content-Type": "application/json"}, content=payload)
    assert r.status_code == 200


def test_rerank_shares_inference_lock(auth):
    import threading
    probe = ActivityProbe()
    app = make_multi_app(encoder_factory=lambda: FakeEncoder(delay=0.2, probe=probe),
                         reranker_factory=lambda: FakeReranker(delay=0.2, probe=probe))
    with TestClient(app) as c:
        wait_until_ready(c)
        statuses = []
        calls = [lambda: c.post("/v1/embeddings", headers=auth, json={"model": "kure-v3", "input": "a"}),
                 lambda: _post(c, auth)]
        threads = [threading.Thread(target=lambda f=f: statuses.append(f().status_code)) for f in calls]
        [t.start() for t in threads]
        [t.join() for t in threads]
    assert statuses == [200, 200] and probe.max_active == 1


class _FakeTokenizer:
    """공백 단위 토큰과 오프셋만 흉내 내는 최소 토크나이저(모델 불필요)."""

    def __call__(self, texts, truncation, max_length, return_offsets_mapping, add_special_tokens):
        import re

        assert truncation and return_offsets_mapping and not add_special_tokens
        spans = [[m.span() for m in re.finditer(r"\S+", t)][:max_length] for t in texts]
        return {"offset_mapping": spans}


def test_truncate_to_max_tokens_cuts_at_last_kept_token(monkeypatch):
    from kure_server import reranker

    monkeypatch.setattr(reranker, "MAX_TOKENS", 3)
    out = reranker.truncate_to_max_tokens(_FakeTokenizer(), ["a b c d e", "a b", "", "xx yy zz"])
    assert out == ["a b c", "a b", "", "xx yy zz"]
    assert reranker.truncate_to_max_tokens(_FakeTokenizer(), []) == []
