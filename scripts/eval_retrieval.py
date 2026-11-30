"""공식 kure.kullm.ai API 로 dense / sparse / 하이브리드(RRF) / +rerank 검색 품질을 비교한다.

사용: uv run --env-file .env python scripts/eval_retrieval.py
입력: eval/corpus.json(조각), eval/queries.json(질의·정답). API 응답은 eval/.cache/ 에 저장해
재실행 때 토큰을 다시 쓰지 않는다. 키는 KURE_API_KEY 에서만 읽고 출력하지 않는다.
"""
import hashlib
import json
import os
import time
from pathlib import Path

import httpx
import numpy as np

API = "https://kure.kullm.ai/api/v1"
ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "eval" / ".cache"
BATCH = 8  # 공식 API 의 요청당 입력 상한
RRF_K = 60
RERANK_TOP = 20  # 리랭크할 1차 후보 수
MAX_RETRIES = 5
REQUEST_GAP_S = 1.05  # 분당 60회 한도 안에 머문다
DENSE_MODEL, SPARSE_MODEL, RERANK_MODEL = "kure-v3", "kure-sparse-base", "kure-reranker-nano"
CUTOFFS = (1, 5, 10)


def post(client: httpx.Client, path: str, payload: dict) -> dict:
    """캐시가 있으면 그것을, 없으면 API 를 부르고 저장한다. 429 는 retry-after 만큼 기다린다."""
    key = hashlib.sha256(json.dumps([path, payload], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    cached = CACHE / f"{key}.json"
    if cached.exists():
        return json.loads(cached.read_text())
    for _ in range(MAX_RETRIES):
        time.sleep(REQUEST_GAP_S)
        resp = client.post(f"{API}/{path}", json=payload)
        if resp.status_code == 429:
            time.sleep(float(resp.headers.get("retry-after", "2")) + 0.5)
            continue
        if resp.status_code != 200:
            raise RuntimeError(f"{path} HTTP {resp.status_code}: {resp.text[:300]}")  # 본문만(키 노출 방지)
        cached.write_text(resp.text)
        return resp.json()
    raise RuntimeError("429 재시도 한도 초과")


def batched(items: list, size: int = BATCH):
    return (items[i : i + size] for i in range(0, len(items), size))


def dense(client, texts: list[str], input_type: str) -> np.ndarray:
    rows = []
    for chunk in batched(texts):
        res = post(client, "embeddings", {"model": DENSE_MODEL, "input": chunk, "input_type": input_type})
        rows.extend(d["embedding"] for d in sorted(res["data"], key=lambda d: d["index"]))
    return np.asarray(rows, dtype=np.float32)


def sparse(client, texts: list[str], input_type: str) -> list[dict[int, float]]:
    out = []
    for chunk in batched(texts):
        res = post(client, "sparse-embeddings", {"model": SPARSE_MODEL, "input": chunk, "input_type": input_type})
        out.extend(dict(zip(d["indices"], d["values"])) for d in sorted(res["data"], key=lambda d: d["index"]))
    return out


def rerank(client, query: str, docs: list[str]) -> list[int]:
    """docs 안에서의 위치를 관련도 내림차순으로 돌려준다."""
    res = post(client, "rerank", {"model": RERANK_MODEL, "query": query, "documents": docs})
    return [r["index"] for r in res["results"]]


def rrf(*rankings: list[int], k: int = RRF_K) -> list[int]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking):
            scores[doc] = scores.get(doc, 0.0) + 1 / (k + rank + 1)
    return sorted(scores, key=lambda d: -scores[d])


def reranked(client, query: str, ranking: list[int], texts: list[str]) -> list[int]:
    head = ranking[:RERANK_TOP]
    order = rerank(client, query, [texts[i] for i in head])
    return [head[i] for i in order] + ranking[RERANK_TOP:]


def metrics(ranking: list[int], gold: set[int]) -> dict[str, float]:
    first = next((r for r, d in enumerate(ranking) if d in gold), None)
    out = {f"R@{c}": float(first is not None and first < c) for c in CUTOFFS}
    out["MRR@10"] = 1 / (first + 1) if first is not None and first < 10 else 0.0
    return out


def self_check() -> None:
    assert rrf([0, 1, 2], [1, 2, 0])[0] == 1  # 1위·2위에 걸친 문서가 1위·3위 문서를 앞선다
    assert metrics([5, 3, 9], {3}) == {"R@1": 0.0, "R@5": 1.0, "R@10": 1.0, "MRR@10": 0.5}
    assert metrics([5], {3})["MRR@10"] == 0.0


def table(rows: dict[str, list[dict]], qtypes: list[str]) -> str:
    cols = ["R@1", "R@5", "R@10", "MRR@10"]
    lines = ["| 방식 | 질의 | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for name, per_query in rows.items():
        for t in ["전체", *sorted(set(qtypes))]:
            picked = [m for m, qt in zip(per_query, qtypes) if t == "전체" or qt == t]
            avg = {c: sum(m[c] for m in picked) / len(picked) for c in cols}
            lines.append(f"| {name} | {t} ({len(picked)}) | " + " | ".join(f"{avg[c]:.2f}" for c in cols) + " |")
    return "\n".join(lines)


def main() -> None:
    self_check()
    CACHE.mkdir(parents=True, exist_ok=True)
    corpus = json.loads((ROOT / "eval" / "corpus.json").read_text())
    queries = json.loads((ROOT / "eval" / "queries.json").read_text())
    pos = {c["id"]: i for i, c in enumerate(corpus)}
    texts = [f"[작품: {c['title']}]\n{c['text']}" for c in corpus]  # 맥락 머리말
    qtexts = [q["query"] for q in queries]
    headers = {"Authorization": f"Bearer {os.environ['KURE_API_KEY']}"}
    with httpx.Client(timeout=120, headers=headers) as client:
        doc_vecs, q_vecs = dense(client, texts, "document"), dense(client, qtexts, "query")
        doc_sp, q_sp = sparse(client, texts, "document"), sparse(client, qtexts, "query")
        results: dict[str, list[dict]] = {k: [] for k in ("dense", "sparse", "hybrid", "dense+rerank", "hybrid+rerank")}
        for qi, q in enumerate(queries):
            gold = {pos[g] for g in q["gold"]}
            d_rank = list(np.argsort(-(doc_vecs @ q_vecs[qi])))
            s_scores = [sum(w * d.get(t, 0.0) for t, w in q_sp[qi].items()) for d in doc_sp]
            s_rank = list(np.argsort(-np.asarray(s_scores)))
            h_rank = rrf(d_rank, s_rank)
            rankings = {"dense": d_rank, "sparse": s_rank, "hybrid": h_rank,
                        "dense+rerank": reranked(client, q["query"], d_rank, texts),
                        "hybrid+rerank": reranked(client, q["query"], h_rank, texts)}
            for name, ranking in rankings.items():
                results[name].append(metrics([int(i) for i in ranking], gold))
    print(table(results, [q["type"] for q in queries]))


if __name__ == "__main__":
    main()
