import resource

import pytest
from fastapi.testclient import TestClient

from conftest import FakeEncoder, make_settings, wait_until_ready
from kure_server.app import create_app
from kure_server.config import RERANKER_PUBLIC_NAME, load_settings
from kure_server.reranker import KureReranker

pytestmark = pytest.mark.model

# 실측 최대 0.0131(문서 1건) — 공식 서빙의 수치 경로 차이, 순위는 동일
SCORE_TOL = 0.02
MEAN_SCORE_TOL = 0.003
MODEL_READY_TIMEOUT_SECONDS = 600.0


@pytest.fixture(scope="module")
def rr():
    return KureReranker.load(load_settings({"KURE_SERVER_API_KEYS": "x"}))


def _by_index(results) -> dict[int, float]:
    return {r["index"]: r["relevance_score"] for r in results}


def _assert_close(got: list[float], want_results) -> tuple[float, float]:
    """문서별 최대·평균 점수 차 기준과 순위 동일성을 검증하고 (max, mean) 을 돌려준다."""
    want = _by_index(want_results)
    diffs = [abs(got[i] - s) for i, s in want.items()]
    mx, mean = max(diffs), sum(diffs) / len(diffs)
    assert mx <= SCORE_TOL and mean <= MEAN_SCORE_TOL
    assert sorted(want, key=lambda i: -got[i]) == [r["index"] for r in want_results]
    return mx, mean


def test_rerank_scores_match_official(rr, rerank_fx):
    got = rr.score(rerank_fx["query"], rerank_fx["documents"])
    want = rerank_fx["full"]["response"]["results"]
    print(f"full ({rr.device}) max/mean |diff|: %.6f %.6f" % _assert_close(got, want))


def test_rerank_tokens_match_official(rr, rerank_fx):
    full = rr.count_tokens(rerank_fx["query"], rerank_fx["documents"])
    assert sum(full) == rerank_fx["full"]["response"]["usage"]["total_tokens"]
    lg = rerank_fx["long"]
    assert sum(rr.count_tokens(lg["query"], lg["documents"])) == lg["response"]["usage"]["total_tokens"]


def test_rerank_long_pair_matches_official(rr, rerank_fx):
    lg = rerank_fx["long"]
    got = rr.score(lg["query"], lg["documents"])
    print("long max/mean |diff|: %.6f %.6f" % _assert_close(got, lg["response"]["results"]))


def test_rerank_end_to_end(rr, rerank_fx):
    want = rerank_fx["full"]["response"]["results"]
    body = {"model": RERANKER_PUBLIC_NAME, "query": rerank_fx["query"], "documents": rerank_fx["documents"]}
    with TestClient(create_app(make_settings(), FakeEncoder, reranker_factory=lambda: rr)) as client:
        wait_until_ready(client, MODEL_READY_TIMEOUT_SECONDS)
        r = client.post("/v1/rerank", json=body, headers={"Authorization": "Bearer test-key"})
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["usage"]["total_tokens"] == rerank_fx["full"]["response"]["usage"]["total_tokens"]
    got = _by_index(data["results"])
    assert [x["index"] for x in data["results"]] == [x["index"] for x in want]
    _assert_close([got[i] for i in range(len(got))], want)


LONG_QUERY_BYTES = 1_200_000
LONG_QUERY_RSS_LIMIT_MB = 500


def test_rerank_long_query_memory_bounded(rr):
    # 긴 질의 × 문서 100건이 쌍 토크나이즈로 문서 수만큼 중복 처리되면 +4.7GB (실측)
    query = "스승의 배신을 알게 된 제자가 검을 뽑는다. " * (LONG_QUERY_BYTES // 60)
    docs = ["짧은 문서"] * 100
    peak_mb = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024  # macOS: 바이트
    base = peak_mb()
    counts = rr.count_tokens(query, docs)
    assert peak_mb() - base < LONG_QUERY_RSS_LIMIT_MB
    # 사전 절단한 질의와 결과가 같아야 한다
    cut = rr._truncate(query, docs)[0]
    assert rr.count_tokens(cut, docs) == counts
