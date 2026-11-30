"""공식 KURE API(v3 임베딩·sparse-base·reranker-nano) 응답을 fixture 로 수집한다. 키는 환경변수 KURE_API_KEY 에서만 읽는다."""
import argparse
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

BASE_URL = "https://kure.kullm.ai/api/v1"
URL = f"{BASE_URL}/embeddings"
FIXTURES = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
OUT = FIXTURES / "official_v3.json"
OUT_SPARSE = FIXTURES / "official_sparse_base.json"
OUT_RERANK = FIXTURES / "official_reranker_nano.json"
MAX_RETRIES = 5
PACE_SECONDS = 1.0  # sparse/rerank 수집은 분당 60회 제한을 피하려고 요청 간격을 둔다

# 짧은 질의 3, 문장 4, 500자 이상 문단 2, 영문 혼합 문장 1
_PARAGRAPH_A = (
    "한국어 임베딩 모델은 문장을 고정 길이의 벡터로 변환하여 의미적 유사도를 계산할 수 있게 한다. "
    "검색 시스템에서는 사용자의 질의와 문서를 각각 벡터로 바꾼 뒤 코사인 유사도로 가까운 문서를 찾는다. "
    "이때 질의와 문서의 길이 및 문체 차이가 크기 때문에, 모델은 입력 유형에 따라 서로 다른 접두 지시문을 "
    "붙여 비대칭 검색 성능을 높이기도 한다. 한국어는 조사와 어미 변화가 풍부하여 토큰화 방식에 따라 "
    "표현 효율이 크게 달라지며, 형태소 단위의 정보를 충분히 보존하는 것이 중요하다. 따라서 좋은 임베딩 모델은 어휘 범위와 문맥 이해, 그리고 도메인 일반화 능력을 모두 갖추어야 한다. 실제 서비스에서는 수백만 건의 문서를 미리 벡터로 변환해 색인에 저장해 두고, 질의가 들어올 때마다 근사 최근접 이웃 탐색으로 후보를 빠르게 추려낸 다음 재순위화 단계를 거쳐 최종 결과를 사용자에게 보여 준다. 이 과정 전체의 지연 시간과 정확도 사이의 균형을 맞추는 일이 운영의 핵심 과제이다. 모델 크기와 차원 수, 양자화 여부에 따라 비용 구조도 크게 달라진다."
)
_PARAGRAPH_B = (
    "서울의 사계절은 뚜렷하다. 봄에는 벚꽃이 도시 곳곳을 물들이고, 여름에는 장마와 무더위가 이어진다. "
    "가을에는 높고 맑은 하늘 아래 단풍이 산과 공원을 가득 채우며, 겨울에는 한강이 얼어붙을 만큼 매서운 "
    "추위가 찾아온다. 이러한 계절 변화는 시민들의 생활 방식과 소비 패턴에도 영향을 주어, 계절마다 "
    "인기 있는 음식과 여행지, 문화 행사가 크게 달라진다. 특히 가을철에는 전국에서 수많은 관광객이 "
    "몰려들어 도심의 고궁과 전통 시장이 평소보다 훨씬 붐비는 모습을 보인다. 이처럼 도시의 풍경과 일상은 계절의 흐름에 맞추어 끊임없이 새로운 모습으로 바뀌어 간다. 또한 지역마다 축제와 시장이 열리는 시기도 달라서, 여행 계획을 세울 때는 날씨 예보와 교통 상황, 숙박 요금의 변동 폭을 함께 살펴보는 것이 좋으며, 현지 주민들이 즐겨 찾는 식당과 골목길을 걸어 보는 경험이 여행의 만족도를 크게 높여 준다. 결국 여행의 즐거움은 계절과 장소, 그리고 함께하는 사람들에게서 나온다. 다음에 다시 찾아올 때에는 또 다른 계절의 얼굴을 만나게 될 것이라는 기대가 발걸음을 가볍게 한다."
)
SAMPLES = [
    "서울 날씨",
    "임베딩이란 무엇인가",
    "가장 가까운 지하철역은 어디야?",
    "오늘은 하늘이 맑고 바람이 시원해서 산책하기 좋은 날이다.",
    "인공지능 기술은 우리의 일상생활을 빠르게 바꾸고 있다.",
    "그는 어제 저녁에 친구들과 함께 새로 생긴 식당에서 맛있는 식사를 했다.",
    "한국어 자연어 처리 분야에서는 대규모 언어 모델의 등장으로 많은 과제가 해결되었다.",
    _PARAGRAPH_A,
    _PARAGRAPH_B,
    "이번 프로젝트에서는 Python 과 FastAPI 로 REST API 서버를 만들고 Docker 로 배포했다.",
]
INPUT_TYPES = ["query", "document", None]


def _send(client: httpx.Client, headers: dict, url: str, payload: dict, pace: float = 0.0) -> httpx.Response:
    """429 이면 retry-after 만큼 기다렸다가 재시도하고, 그 외 응답은 그대로 돌려준다."""
    for _ in range(MAX_RETRIES):
        resp = client.post(url, headers=headers, json=payload)
        if resp.status_code == 429:
            time.sleep(float(resp.headers.get("retry-after", "2")) + 0.5)
            continue
        time.sleep(pace)
        return resp
    raise RuntimeError("429 재시도 한도 초과")


def post(client: httpx.Client, headers: dict, url: str, payload: dict, pace: float = 0.0) -> dict:
    resp = _send(client, headers, url, payload, pace)
    if resp.status_code != 200:
        # 본문만 출력 (헤더/키 노출 방지)
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
    return resp.json()


def probe(client: httpx.Client, headers: dict, url: str, name: str, payload: dict) -> dict:
    """edge case 용: 4xx 도 예외 없이 상태·error.code·error.param 을 기록한다."""
    resp = _send(client, headers, url, payload, PACE_SECONDS)
    if resp.status_code >= 500:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
    body = resp.json()
    err = body.get("error") if isinstance(body, dict) and isinstance(body.get("error"), dict) else {}
    entry = {
        "name": name, "request": payload, "status": resp.status_code,
        "error_code": err.get("code"), "error_param": err.get("param"),
    }
    entry["response"] = body  # 200 이면 응답 전체, 4xx 이면 오류 본문
    return entry


def models_entry(client: httpx.Client, headers: dict, model: str) -> dict:
    resp = client.get(f"{BASE_URL}/models", headers=headers)
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
    entries = resp.json()["data"]
    return next(m for m in entries if m.get("id") == model)


def _long_text(unit: str, target_chars: int) -> str:
    return (unit * (target_chars // len(unit) + 1))[:target_chars]


def _write(path: Path, fixture: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fixture, ensure_ascii=False))
    print(f"저장 완료: {path}")


def collect_sparse(client: httpx.Client, headers: dict) -> None:
    url = f"{BASE_URL}/sparse-embeddings"
    model = "kure-sparse-base"

    def req(**kw) -> dict:
        return post(client, headers, url, {"model": model, **kw}, PACE_SECONDS)

    single = [
        {"text_index": i, "input_type": it,
         "response": req(input=text, input_type=it, return_tokens=True)}
        for i, text in enumerate(SAMPLES) for it in ("query", "document")
    ]
    idx = list(range(8))
    batch = {"text_indices": idx, "input_type": "document",
             "response": req(input=[SAMPLES[i] for i in idx], input_type="document", return_tokens=False)}
    max_nnz = {"text_index": 7, "input_type": "document", "max_nnz": 20,
               "response": req(input=SAMPLES[7], input_type="document", max_nnz=20)}
    long_text = _long_text(SAMPLES[7] + " " + SAMPLES[8] + " ", 25000)
    long = {"text": long_text, "input_type": "document",
            "response": req(input=long_text, input_type="document")}

    base = {"model": model, "input": SAMPLES[0], "input_type": "query"}
    without_type = {k: v for k, v in base.items() if k != "input_type"}
    cases = [
        ("input_type 누락", without_type),
        ("input_type passage", {**base, "input_type": "passage"}),
        ("max_nnz 0", {**base, "max_nnz": 0}),
        ("input 빈 문자열", {**base, "input": ""}),
        ("input 빈 배열", {**base, "input": []}),
        ("input 9개", {**base, "input": [f"문장 {i}" for i in range(9)]}),
    ]
    edge_cases = [probe(client, headers, url, n, p) for n, p in cases]

    _write(OUT_SPARSE, {
        "collected_at": datetime.now(timezone.utc).isoformat(), "model": model, "samples": SAMPLES,
        "models_entry": models_entry(client, headers, model),
        "single": single, "batch": batch, "max_nnz": max_nnz, "long": long, "edge_cases": edge_cases,
    })

    assert len(single) == 20
    for s in single:
        r = s["response"]["data"][0]
        assert all(v > 0 for v in r["values"]) and r["indices"] == sorted(r["indices"])


def collect_rerank(client: httpx.Client, headers: dict) -> None:
    url = f"{BASE_URL}/rerank"
    model = "kure-reranker-nano"
    query = "한국어 임베딩 모델을 이용한 문서 검색"
    docs = SAMPLES[:8]

    def req(**kw) -> dict:
        return post(client, headers, url, {"model": model, **kw}, PACE_SECONDS)

    full_req = {"return_documents": True}
    full = {"request": full_req, "response": req(query=query, documents=docs, **full_req)}
    top_req = {"top_n": 3}
    top_n = {"request": top_req, "response": req(query=query, documents=docs, **top_req)}
    long_query = "서울의 계절 변화와 여행"
    long_docs = [_long_text(SAMPLES[7] + " " + SAMPLES[8] + " ", 25000), SAMPLES[0]]
    long = {"query": long_query, "documents": long_docs,
            "response": req(query=long_query, documents=long_docs)}

    base = {"model": model, "query": query, "documents": docs}
    cases = [
        ("query 빈 문자열", {**base, "query": ""}),
        ("documents 빈 배열", {**base, "documents": []}),
        ("빈 문자열 문서", {**base, "documents": [docs[0], ""]}),
        ("문서 101개", {**base, "documents": [f"문서 {i}" for i in range(101)]}),
        ("top_n 0", {**base, "top_n": 0}),
        ("top_n 50 (문서 8개)", {**base, "top_n": 50}),
    ]
    edge_cases = [probe(client, headers, url, n, p) for n, p in cases]

    _write(OUT_RERANK, {
        "collected_at": datetime.now(timezone.utc).isoformat(), "model": model,
        "query": query, "documents": docs,
        "models_entry": models_entry(client, headers, model),
        "full": full, "top_n": top_n, "long": long, "edge_cases": edge_cases,
    })

    scores = [r["relevance_score"] for r in full["response"]["results"]]
    assert len(scores) == 8 and scores == sorted(scores, reverse=True)
    assert len(top_n["response"]["results"]) == 3


def collect_v3(client: httpx.Client, headers: dict) -> None:
    assert all(len(s) >= 500 for s in (SAMPLES[7], SAMPLES[8])), "문단은 500자 이상이어야 한다"
    if True:  # v3 본문 들여쓰기 유지
        single = []
        for i, text in enumerate(SAMPLES):
            for it in INPUT_TYPES:
                payload = {"model": "kure-v3", "input": text, "encoding_format": "float"}
                if it is not None:
                    payload["input_type"] = it
                data = post(client, headers, URL, payload)
                single.append({
                    "text_index": i,
                    "input_type": it,
                    "prompt_tokens": data["usage"]["prompt_tokens"],
                    "embedding": data["data"][0]["embedding"],
                })

        idx = list(range(8))
        data = post(client, headers, URL, {
            "model": "kure-v3", "input": [SAMPLES[i] for i in idx],
            "input_type": "document", "dimensions": 256, "encoding_format": "float",
        })
        batch = {
            "input_type": "document",
            "text_indices": idx,
            "prompt_tokens": data["usage"]["prompt_tokens"],
            "embeddings": [d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"])],
        }

        data = post(client, headers, URL, {
            "model": "kure-v3", "input": SAMPLES[0],
            "input_type": "query", "encoding_format": "base64",
        })
        b64 = {"text_index": 0, "input_type": "query", "embedding_b64": data["data"][0]["embedding"]}

    fixture = {
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "model": "kure-v3",
        "samples": SAMPLES,
        "single": single,
        "batch_dim256": batch,
        "base64_sample": b64,
    }
    _write(OUT, fixture)

    assert len(single) == 30
    assert all(len(s["embedding"]) == 2048 for s in single)
    assert len(batch["embeddings"]) == 8 and all(len(e) == 256 for e in batch["embeddings"])
    for e in [s["embedding"] for s in single] + batch["embeddings"]:
        assert abs(math.sqrt(sum(x * x for x in e)) - 1) < 1e-3, "L2 norm 이 1 이 아니다"


TARGETS = {"v3": collect_v3, "sparse": collect_sparse, "rerank": collect_rerank}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=TARGETS, default="v3")
    args = parser.parse_args()
    headers = {"Authorization": f"Bearer {os.environ['KURE_API_KEY']}"}
    with httpx.Client(timeout=120) as client:
        TARGETS[args.target](client, headers)


if __name__ == "__main__":
    main()
