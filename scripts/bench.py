"""임베딩 지연 시간 벤치마크. 키는 KURE_SERVER_API_KEYS 의 첫 번째 값을 쓴다."""
import argparse
import os
import statistics
import subprocess
import sys
import time

import httpx

REPEATS = 5
QUERY = "한국어 임베딩 모델의 성능을 측정하는 짧은 질의입니다."
DOC = "한국어 문서 임베딩 지연 시간을 재기 위한 문장입니다. " * 40
# (이름, 경로, 요청 본문). 모델별 엔드포인트가 달라 본문까지 함께 둔다
CASES = {
    "질의 1건 (~30토큰)": ("/embeddings", {"model": "kure-v3", "input": [QUERY]}),
    "문서 1건 (~500토큰)": ("/embeddings", {"model": "kure-v3", "input": [DOC]}),
    "문서 8건 배치": ("/embeddings", {"model": "kure-v3", "input": [DOC] * 8}),
    "sparse 8건 (~500토큰)": (
        "/sparse-embeddings", {"model": "kure-sparse-base", "input": [DOC] * 8, "input_type": "document"},
    ),
    "rerank 20문서 (~500토큰)": (
        "/rerank", {"model": "kure-reranker-nano", "query": QUERY, "documents": [DOC] * 20},
    ),
}


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--pid", type=int, help="서버 PID (주어지면 RSS 를 출력)")
    args = parser.parse_args()

    keys = [k.strip() for k in os.environ.get("KURE_SERVER_API_KEYS", "").split(",") if k.strip()]
    if not keys:
        sys.exit("KURE_SERVER_API_KEYS 가 필요합니다")
    headers = {"Authorization": f"Bearer {keys[0]}"}

    with httpx.Client(base_url=args.url, headers=headers, timeout=120) as client:
        listed = {m["id"] for m in client.get("/models").json()["data"]}
        # 프로파일에 따라 일부 모델이 없을 수 있다: 목록에 없는 케이스는 건너뛴다
        skipped = [n for n, (_, b) in CASES.items() if b["model"] not in listed]
        if skipped:
            print("건너뜀(모델 미적재): " + ", ".join(skipped))
        for name, (path, body) in CASES.items():
            if name in skipped:
                continue
            client.post(path, json=body).raise_for_status()  # 워밍업
            times = []
            for _ in range(REPEATS):
                start = time.perf_counter()
                client.post(path, json=body).raise_for_status()
                times.append((time.perf_counter() - start) * 1000)
            print(f"{name}: p50={statistics.median(times):.0f}ms p95={percentile(times, 0.95):.0f}ms")

    if args.pid:
        rss_kb = subprocess.check_output(["ps", "-o", "rss=", "-p", str(args.pid)], text=True)
        print(f"RSS: {int(rss_kb) / 1024:.0f} MB")


if __name__ == "__main__":
    main()
